"""OpenAI Batch API adapter.

The main attacker P is ``gpt-4o-mini-2024-07-18`` over the Batch API (§4.6b), which is half price and has
no GPU cost, and the Tier 1 evaluation is ~37k requests — far past the point where a synchronous loop is
sensible.  The shape is an append-only store, ``estimate_usd``, ``submit``, ``collect``, metered into the
project's spend ledger (``rtg.text.usage``).

Four properties are built in rather than left to discipline, because each is a way a paid run goes wrong:

* **nothing is sent before ``paid_guard.arm``**, which refuses the pool outright until the prereg is frozen
  and its hash matches, and which sets the budget group and cap the meter then enforces;
* **the store is append-only and keyed by request content**, so a crash loses nothing and a rerun pays for
  the answers it does not already have — not for the ones it does;
* **the meter records what the batch really used**, read from the output file, not the estimate, and with
  the 50% batch discount applied.  An estimate written into the ledger would either trip the cap early or,
  worse, let a run exceed it;
* **``--dry-run`` sends nothing at all** — it prints the request count and the estimate and stops, which is
  the only way to see what a run would cost before it costs it.

    from rtg.text.openai_batch import BatchStore, estimate_usd, submit, collect

Nothing here calls the network at import time, and the client is injected, so the whole module is testable
offline — see ``rtg/tests/test_openai_batch.py``.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

ENDPOINT = "/v1/chat/completions"
#: OpenAI's own ceiling for a batch window; a batch that misses it is returned expired, not charged.
COMPLETION_WINDOW = "24h"
MAX_FAILURES = 2          # a request that failed this often is an error, not a retry candidate

# ... but only when the request is what failed.  A dead server is not an answer: on 2026-12-02 a vLLM
# worker died of a CUDA launch failure, 2,075 attacker questions came back "Connection error." twice,
# and the store then reported "12,435 answered, 0 to ask" and would have handed `--score` 2,075 empty
# guesses -- scoring the baseline as if the attacker had recovered nothing from it.  Transport failures
# say nothing about the request, so they are recorded and not counted.  A request the service refuses
# on its own terms (too long, malformed, filtered) still exhausts its retries.
_TRANSPORT = re.compile(
    r"connection error|connection reset|connection aborted|remote end closed|server disconnected"
    r"|timed out|timeout|read operation|internal server error|bad gateway|service unavailable"
    r"|temporarily unavailable|rate.?limit|engine.?dead|too many requests"
    r"|\b50[0234]\b", re.I)


def is_transport_failure(row: Dict) -> bool:
    """Did the transport fail, rather than the request?  Reads the row's recorded error text."""
    return bool(_TRANSPORT.search(str(row.get("error") or "")))
#: Requests per batch.  Not a platform limit — a batch may hold 50 000 — but a tail limit: a batch returns
#: its output file only when *every* request in it is done, so on 2026-11-11 a run of 1 594 had 34 requests
#: hanging for forty minutes while holding the other 1 560 results hostage, and cancelling to resend would
#: have paid for those 1 560 twice.  Smaller batches cap how much a slow tail can hold.
CHUNK = 250
IN_FLIGHT = 8               # batches submitted at once; the service queues them in parallel
TERMINAL = ("completed", "failed", "expired", "cancelled")


def request_key(body: Dict) -> str:
    """A stable id for one request, so the same question is never paid for twice.

    Keyed by the *content* of the request, not by position: the λ grid re-asks many identical questions
    across conditions, and a positional key would buy each one again.
    """
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:24]


@dataclass
class BatchStore:
    """Answers received so far and batches in flight, in a directory of append-only files."""

    path: Path
    answers: Dict[str, Dict] = field(default_factory=dict)
    failures: Counter = field(default_factory=Counter)
    transport: Counter = field(default_factory=Counter)
    seen: set = field(default_factory=set)

    def __post_init__(self):
        self.path = Path(self.path)
        self.path.mkdir(parents=True, exist_ok=True)
        f = self.path / "answers.jsonl"
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._apply(json.loads(line))

    def _apply(self, row: Dict) -> None:
        self.seen.add((row.get("batch"), row["key"]))
        if row.get("status") == "succeeded":
            self.answers[row["key"]] = row
        elif is_transport_failure(row):
            self.transport[row["key"]] += 1
        else:
            self.failures[row["key"]] += 1

    def record(self, row: Dict) -> None:
        with open(self.path / "answers.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._apply(row)

    def in_flight(self) -> List[str]:
        p = self.path / "in_flight.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

    def set_in_flight(self, ids: Sequence[str]) -> None:
        (self.path / "in_flight.json").write_text(json.dumps(list(ids)), encoding="utf-8")

    def pending(self, bodies: Dict[str, Dict]) -> Dict[str, Dict]:
        """The requests of ``bodies`` that are neither answered nor failed past ``MAX_FAILURES``."""
        return {k: b for k, b in bodies.items()
                if k not in self.answers and self.failures[k] < MAX_FAILURES}

    def abandoned(self, bodies: Dict[str, Dict]) -> List[str]:
        """Requests this store will never ask again: unanswered and out of retries.

        ``pending`` leaves these out, so a caller that prints ``len(bodies) - len(pending)`` as
        "answered" counts them as answers.  Every caller must print this instead of trusting that
        nothing to ask means nothing missing.
        """
        return [k for k in bodies
                if k not in self.answers and self.failures[k] >= MAX_FAILURES]


def estimate_usd(model: str, bodies: Iterable[Dict], out_tokens: int = 120) -> float:
    """What ``bodies`` would cost on the Batch API: input counted exactly, output assumed, 50% off.

    The tokenizer is o200k_base, which is what gpt-4o* and gpt-4.1* use.  A wrong estimate here cannot
    overspend — the cap is enforced by the meter against *real* usage — but it is what the operator sees
    before agreeing, so it counts input exactly rather than guessing.
    """
    from .usage import BATCH_DISCOUNT, cost_usd, price_of

    bodies = list(bodies)
    if price_of(model) is None:
        return 0.0
    text = []
    for b in bodies:
        for m in b.get("messages", []):
            c = m.get("content")
            text.append(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
    joined = "\n".join(text)
    try:
        import tiktoken

        t_in = len(tiktoken.get_encoding("o200k_base").encode(joined))
    except Exception:                                   # no tiktoken or no cached encoding: 4 chars/token
        t_in = len(joined) // 4
    return (cost_usd(model, t_in, out_tokens * len(bodies)) or 0.0) * BATCH_DISCOUNT


def submit(client, store: BatchStore, bodies: Dict[str, Dict], model: str,
           keys: Optional[Sequence[str]] = None) -> Optional[str]:
    """Upload one batch and return its id, or None when there is nothing to ask.

    ``keys`` restricts it to part of ``bodies``, which is how ``run`` chunks.  ``client`` is an
    ``openai.OpenAI``; it is injected so this is testable without the network.  The caller must have armed
    the spend guard already — arming belongs once per command, not once per batch.
    """
    todo = store.pending(bodies)
    if keys is not None:
        todo = {k: v for k, v in todo.items() if k in set(keys)}
    if not todo:
        return None
    lines = [json.dumps({"custom_id": k, "method": "POST", "url": ENDPOINT,
                         "body": {**b, "model": model}}, ensure_ascii=False)
             for k, b in sorted(todo.items())]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    # A named .jsonl rather than bare bytes: the SDK accepts either, but the batch endpoint is
    # documented against a .jsonl upload and a nameless blob is the kind of thing that fails on their
    # side after the request is already spent.
    up = client.files.create(file=("batch.jsonl", payload), purpose="batch")
    batch = client.batches.create(input_file_id=up.id, endpoint=ENDPOINT,
                                  completion_window=COMPLETION_WINDOW)
    store.set_in_flight(sorted(set(store.in_flight()) | {batch.id}))
    return batch.id


def _meter_row(model: str, usage: Dict) -> None:
    """Record one response's real usage, with the batch discount, in the spend ledger."""
    from .usage import BATCH_DISCOUNT, cost_usd, meter, price_of

    if price_of(model) is None or not usage:
        return
    t_in = usage.get("prompt_tokens") or 0
    total = usage.get("total_tokens") or 0
    t_out = max(total - t_in, usage.get("completion_tokens") or 0)
    usd = (cost_usd(model, t_in, t_out) or 0.0) * BATCH_DISCOUNT
    meter().add(model, t_in, t_out, usd)


def collect(client, store: BatchStore, batch_id: str, poll: float = 30.0,
            sleep: Callable[[float], None] = time.sleep) -> str:
    """Wait for ``batch_id``, record every answer, meter what it really used, return its final status.

    Every line of the output file becomes a store row — succeeded or not — so a request that keeps failing
    is counted in ``failures`` and eventually stops being re-asked, instead of being bought on every run.
    """
    while True:
        b = client.batches.retrieve(batch_id)
        if b.status in TERMINAL:
            break
        sleep(poll)

    out_id = getattr(b, "output_file_id", None)
    if out_id:
        text = client.files.content(out_id).text
        for line in text.splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = r.get("custom_id")
            resp = (r.get("response") or {}).get("body") or {}
            err = r.get("error") or (r.get("response") or {}).get("status_code") not in (200, None)
            if err or not resp.get("choices"):
                store.record({"batch": batch_id, "key": key, "status": "failed",
                              "error": json.dumps(r.get("error"))[:400]})
                continue
            model = resp.get("model", "")
            _meter_row(model, resp.get("usage") or {})
            store.record({"batch": batch_id, "key": key, "status": "succeeded", "model": model,
                          "text": (resp["choices"][0].get("message") or {}).get("content") or ""})
    store.set_in_flight([i for i in store.in_flight() if i != batch_id])
    return b.status


def run(client, store: BatchStore, bodies: Dict[str, Dict], model: str, group: str, instance: str,
        dry_run: bool = False, what: str = "", poll: float = 30.0, out_tokens: int = 200,
        chunk: int = CHUNK, in_flight: int = IN_FLIGHT) -> Dict[str, Dict]:
    """The whole cycle behind one guard: estimate, arm, submit, collect, return the answers.

    Returns the answers it has, which on a dry run is whatever was already stored — so a caller can be
    written once and run dry first.
    """
    from rtg.text.paid_guard import arm

    todo = store.pending(bodies)
    # The same assumption the caller quoted: the guard must price what the operator agreed to, or the two
    # numbers disagree and neither is the one that was approved.  This prices everything still pending,
    # including anything an interrupted run left in flight below — which over-states the cost, because
    # that part is already paid for.  Over-stating is the safe direction for a cap.
    est = estimate_usd(model, todo.values(), out_tokens=out_tokens)
    if not arm(group, instance, est, dry_run=dry_run,
               what=what or f"{len(todo):,} requests on {model} via the Batch API"):
        return dict(store.answers)              # dry run: arm printed the estimate and we send nothing

    # Only now: ``collect`` meters real usage, and ``rtg.text.usage.Meter`` binds the group and the cap the
    # first time it is built.  Metering before ``arm`` opens the meter on 'untagged' and ``arm`` then
    # refuses the whole run — which is what happened on 2026-11-12, after a fix that collected first.
    #
    # A batch submitted and not collected is money already committed: the key was invalidated between
    # ``submit`` and the first poll, leaving 250 requests running on the service with their batch id in
    # ``in_flight.json`` and nothing reading it.  ``run`` used to go straight to ``submit``, so the next
    # attempt would have bought those 250 again and orphaned the first.
    for bid in list(store.in_flight()):
        status = collect(client, store, bid, poll=poll)
        print(f"[openai_batch] recovered a batch left in flight: {bid} {status}; "
              f"{len(store.answers):,} answers held", flush=True)
    todo = store.pending(bodies)                # the recovery may have answered some of it

    # One batch per CHUNK requests, with up to ``in_flight`` of them on the service at once.  Submitting
    # a chunk and waiting for it before submitting the next made the wall clock the sum of the chunks'
    # queue times, and those are the Batch API's own, not ours: on 2026-11-17 a 250-request chunk took
    # 77 minutes, which for the 7,515-request attacker would have been 38 hours of mostly idle waiting.
    # The service runs batches concurrently, so the queue times now overlap.  Each is collected in the
    # order submitted, which keeps the progress line honest and bounds how much work one slow tail holds.
    keys = sorted(todo)
    parts = [keys[i:i + chunk] for i in range(0, len(keys), chunk)]
    live: List[str] = []
    sent = collected = 0
    while sent < len(parts) or live:
        while sent < len(parts) and len(live) < in_flight:
            try:
                bid = submit(client, store, bodies, model, keys=parts[sent])
            except Exception as e:                  # noqa: BLE001 — the message is the service's
                # Usually the per-model enqueued-token limit: wait for room by collecting what is
                # already out, then try the same chunk again.  With nothing out, there is no room to
                # wait for and the caller should see the error.
                if not live:
                    raise
                print(f"[openai_batch] could not submit chunk {sent + 1}/{len(parts)} with "
                      f"{len(live)} in flight ({type(e).__name__}: {str(e)[:160]}); "
                      f"collecting one and retrying", flush=True)
                break
            sent += 1
            if bid:
                live.append(bid)
        if not live:
            break
        status = collect(client, store, live.pop(0), poll=poll)
        collected += 1
        print(f"[openai_batch] chunk {collected}/{len(parts)}: {status}; "
              f"{len(store.answers):,} answers held, {len(live)} batches still in flight", flush=True)
    return dict(store.answers)
