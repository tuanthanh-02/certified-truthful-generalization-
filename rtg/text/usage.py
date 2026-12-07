"""The spend ledger and the budget cap that ``rtg.text.paid_guard`` arms.

Every paid call is metered from the response's own usage numbers and appended to a ledger, one row per
(model, mode) per flush.  A run stops itself (exit code 3) once the cost recorded under its budget group
reaches the group's cap.  Tags of the form "group/item" share the group's budget.

    python -m rtg.text.usage                   # ledger totals per tag and model
    python -m rtg.text.usage --tag rtg-final

Environment (set by ``paid_guard.arm``; there is no reason to set them by hand):
    RTG_RUN_TAG       the budget group of this run (default "untagged")
    RTG_BUDGET_USD    the group's cap; unset means no cap
    RTG_USAGE_LEDGER  the ledger (default runs/rtg/api_usage.jsonl)

The ledger was started on 2026-12-08 from the rows this project had written, under its own three groups,
into the ledger it previously shared; so the caps keep counting what was already spent.
"""

import argparse
import atexit
import json
import os
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# USD per 1M tokens (input, output); output includes reasoning tokens.  Read from the providers' pricing
# pages on 2026-10-01 and 2026-10-16.  A model missing here is treated as free and is NOT metered, so
# the table is kept whole rather than trimmed to the models this project has used.
PRICES = {
    'gpt-4o-mini': (0.15, 0.6),
    'gpt-4o': (2.5, 10.0),
    'gpt-4.1': (2.0, 8.0),
    'gpt-4.1-mini': (0.4, 1.6),
    'gpt-5.6-luna': (0.2, 1.2),
    'gemini-2.5-flash-lite': (0.1, 0.4),
    'gemini-2.5-flash': (0.3, 2.5),
    'gemini-2.5-pro': (1.25, 10.0),
    'gemini-3.5-flash-lite': (0.3, 2.5),
    'gemini-3.8-flash': (0.75, 3.75),
    'gemini-3.1-pro-preview': (2.0, 12.0),
    'claude-opus-5-5': (4.0, 20.0),
    'claude-sonnet-5-5': (2.0, 10.0),
    'claude-haiku-5-5': (0.1, 0.5),
    'claude-sonnet-4-6': (3.0, 15.0),
    'claude-sonnet-4-5': (3.0, 15.0),
    'claude-haiku-4-5': (1.0, 5.0),
}
FREE_PROVIDERS = {'ollama', 'vllm'}
BATCH_DISCOUNT = 0.5


def price_of(model):
    if model in PRICES:
        return PRICES[model]
    for name in sorted(PRICES, key=len, reverse=True):  # dated snapshots, e.g. gpt-4o-mini-2024-07-18
        if model.startswith(name + "-"):
            return PRICES[name]
    return None


def cost_usd(model, tokens_in, tokens_out):
    p_in, p_out = price_of(model)
    return (tokens_in * p_in + tokens_out * p_out) / 1e6


def ledger_path():
    return Path(os.environ.get("RTG_USAGE_LEDGER", ROOT / "runs" / "rtg" / "api_usage.jsonl"))


def read_ledger(path=None):
    path = Path(path or ledger_path())
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Meter:
    """Process-wide accumulator; flushes deltas to the ledger and enforces the group's budget."""

    def __init__(self):
        self.lock = threading.Lock()
        self.tag = os.environ.get("RTG_RUN_TAG", "untagged")
        budget = os.environ.get("RTG_BUDGET_USD")
        self.budget = float(budget) if budget else None
        group = self.tag.split("/")[0]
        self.prior = sum(r["cost_usd"] for r in read_ledger() if r.get("tag", "").split("/")[0] == group)
        # (model, mode) -> calls, tokens in, tokens out, USD (not yet in the ledger)
        self.pending = defaultdict(lambda: [0, 0, 0, 0.0])
        self.spent = 0.0  # this process
        self.since_flush = 0
        atexit.register(self.close)

    def check_budget(self):
        if self.budget is not None and self.prior + self.spent >= self.budget:
            self.flush()
            sys.stderr.write(f"\n[usage] BUDGET REACHED for group '{self.tag.split('/')[0]}': "
                             f"${self.prior + self.spent:.4f} of ${self.budget:.2f}. Stopping; partial outputs "
                             f"are kept.\n")
            sys.stderr.flush()
            os._exit(3)

    def add(self, model, tokens_in, tokens_out, usd=None, mode=""):
        """usd: the call's cost when the plain price table does not apply (the batch discount)."""
        if price_of(model) is None:
            return
        if usd is None:
            usd = cost_usd(model, tokens_in, tokens_out)
        with self.lock:
            row = self.pending[(model, mode)]
            for i, v in enumerate((1, tokens_in, tokens_out, usd)):
                row[i] += v
            self.spent += usd
            self.since_flush += 1
            if self.since_flush >= 25:
                self._flush_locked()

    def flush(self):
        with self.lock:
            self._flush_locked()

    def _flush_locked(self):
        if not self.pending:
            return
        path = ledger_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for (model, mode), (calls, t_in, t_out, usd) in self.pending.items():
                row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": self.tag, "model": model,
                       "calls": calls, "tokens_in": t_in, "tokens_out": t_out, "cost_usd": round(usd, 6)}
                if mode:
                    row["mode"] = mode
                f.write(json.dumps({**row, "cmd": " ".join(sys.argv[:3])}) + "\n")
        self.pending.clear()
        self.since_flush = 0

    def close(self):
        self.flush()
        if self.spent:
            cap = f" of ${self.budget:.2f}" if self.budget is not None else ""
            sys.stderr.write(f"[usage] this command: ${self.spent:.4f}; budget group '{self.tag.split('/')[0]}' "
                             f"total: ${self.prior + self.spent:.4f}{cap}\n")


_METER = None


def meter():
    global _METER
    if _METER is None:
        _METER = Meter()
    return _METER


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--ledger", default=None)
    args = ap.parse_args()
    rows = [r for r in read_ledger(args.ledger)
            if args.tag is None or r.get("tag") == args.tag or r.get("tag", "").startswith(args.tag + "/")]
    agg = defaultdict(lambda: [0, 0, 0, 0.0])
    for r in rows:
        a = agg[(r["tag"], r["model"] + (f" [{r['mode']}]" if r.get("mode") else ""))]
        a[0] += r["calls"]
        a[1] += r["tokens_in"]
        a[2] += r["tokens_out"]
        a[3] += r["cost_usd"]
    print(f"{'tag':18s} {'model':30s} {'calls':>7s} {'input tok':>12s} {'output tok':>11s} {'USD':>9s}")
    for (tag, model), (c, i, o, usd) in sorted(agg.items()):
        print(f"{tag:18s} {model:30s} {c:7d} {i:12,d} {o:11,d} {usd:9.4f}")
    print(f"TOTAL USD {sum(a[3] for a in agg.values()):.4f}")


if __name__ == "__main__":
    main()
