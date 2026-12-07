"""The two models of §4.4: the truthful gate and the phrase fallback.  Both need a GPU, so they live apart
from rtg.text.render, which is a rule and a sampler and stays testable on a CPU.

NliGate       cross-encoder/nli-deberta-v3-large (labels 0 contradiction, 1 entailment, 2 neutral).  Premise =
              the original sentence, hypothesis = the rendered one; entailed when P(entailment) ≥ threshold.
              ⊤ is never asked: render_document skips the gate there, since ⊤ holds by construction.
              Scores are cached by a digest of the pair, so the same sentence across a ρ grid is paid once,
              and ``warm`` scores a whole list in batches — which is the only way the GPU is used well, as
              ``__call__`` has to answer one pair at a time.
PhraseFallback
              Qwen3-8B at T = 0 behind an OpenAI-compatible endpoint, for the few spans ``render.fit`` cannot
              inflect (build 2026-10-30: 66 of 26 052, mostly a plural span with a proper-noun phrase, "the
              Kurds" + "Kurdish").  Cached by (span, node).

    from rtg.text.gate import NliGate
    gate = NliGate()
    gate.warm(pairs)                      # batch the first-attempt pairs
    log = render_document(doc, text, targets, gate=gate)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

NLI_MODEL = "cross-encoder/nli-deberta-v3-large"
PHRASE_MODEL = "qwen3-8b"
ENTAIL = 1          # id2label of the checkpoint: {0: contradiction, 1: entailment, 2: neutral}


def _digest(*parts: str) -> str:
    return hashlib.blake2b("\x1f".join(parts).encode("utf-8"), digest_size=16).hexdigest()


class ScoreCache:
    """Append-only JSONL of {"k": digest, "v": value}, loaded once."""

    def __init__(self, path: Optional[Path] = None):
        self.path, self.lock, self.data = path, threading.Lock(), {}
        if path and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.data[r["k"]] = r["v"]

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value) -> None:
        with self.lock:
            self.data[key] = value
            if self.path:
                # flock, not just the threading.Lock above: two *processes* appending to the same
                # cache (a render and a baseline sweep, or two baseline sweeps on two GPUs) can
                # interleave halves of a line and leave JSON that will not parse.
                import fcntl
                with open(self.path, "a", encoding="utf-8") as f:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                    f.write(json.dumps({"k": key, "v": value}) + "\n")


class NliGate:
    """Entailment of the rendered sentence by the original (§4.4)."""

    def __init__(self, model: str = NLI_MODEL, threshold: float = 0.5, batch: int = 32,
                 cache: Optional[Path] = None, device: str = "cpu", max_length: int = 384):
        self.model_name, self.threshold, self.batch, self.max_length = model, threshold, batch, max_length
        self.cache = ScoreCache(cache)
        self._device = device or "cpu"
        self._tok = self._model = None
        self.calls = 0          # pairs that reached the model, i.e. cache misses

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        # "cpu" by default on purpose: a GPU is never taken unless the caller asks for one, so a CPU-side
        # experiment cannot occupy a card by accident (2026-10-30: it did).
        dev = self._device
        if dev.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' but torch sees no CUDA device")
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(dev).eval()
        self._device = dev
        lab = {int(k): v for k, v in self._model.config.id2label.items()}
        if lab.get(ENTAIL, "").lower() != "entailment":
            raise ValueError(f"{self.model_name}: expected label {ENTAIL} to be entailment, got {lab}")

    def score_many(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        """P(entailment) for each (premise, hypothesis), in batches, straight from the model."""
        import torch

        self._load()
        out: List[float] = []
        for i in range(0, len(pairs), self.batch):
            chunk = pairs[i:i + self.batch]
            enc = self._tok([p for p, _ in chunk], [h for _, h in chunk], padding=True, truncation=True,
                            max_length=self.max_length, return_tensors="pt").to(self._device)
            with torch.no_grad():
                probs = self._model(**enc).logits.softmax(-1)[:, ENTAIL]
            out.extend(float(x) for x in probs.cpu())
        self.calls += len(pairs)
        return out

    def warm(self, pairs: Sequence[Tuple[str, str]]) -> int:
        """Score every pair not already cached.  Returns how many went to the model."""
        todo, keys = [], []
        seen = set()
        for premise, hypothesis in pairs:
            k = _digest(premise, hypothesis)
            if self.cache.get(k) is None and k not in seen:
                seen.add(k)
                todo.append((premise, hypothesis))
                keys.append(k)
        for k, v in zip(keys, self.score_many(todo)):
            self.cache.put(k, v)
        return len(todo)

    def score(self, premise: str, hypothesis: str) -> float:
        k = _digest(premise, hypothesis)
        v = self.cache.get(k)
        if v is None:
            v = self.score_many([(premise, hypothesis)])[0]
            self.cache.put(k, v)
        return v

    def __call__(self, premise: str, hypothesis: str) -> bool:
        return self.score(premise, hypothesis) >= self.threshold


def collect_pairs(logs) -> List[Tuple[str, str]]:
    """The (premise, hypothesis) pairs of a gate-free pass, to hand to ``warm`` before the real one."""
    from .render import REDACTED, sentence_bounds

    out = []
    for log, targets in logs:
        for e in log.edits:
            tgt = targets.get(e.family)
            if tgt is None or e.node in (tgt.lattice.top, REDACTED):
                continue
            s0, s1 = sentence_bounds(log.text, e.start, e.end)
            premise = log.text[s0:s1]
            out.append((premise, premise[:e.start - s0] + e.surface + premise[e.end - s0:]))
    return out


PHRASE_PROMPT = """Put the phrase into the grammatical form of the expression it replaces, changing nothing else.

Expression: "{span}"
Phrase: "{phrase}"

Keep the phrase's meaning exactly; only its number, article and capitalisation may change. Answer with the phrase alone, on one line, no quotes."""


# Qwen3 is a hybrid-thinking model: it emits <think>…</think> unless the chat template is told not to.  The
# first run without this put the literal string "<think>" into the rendered text (2026-10-30), so the switch
# and the filter are both here, as everywhere else in the project.
THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}
_THINK = re.compile(r"<think>.*?</think>", re.S)


def clean_phrase(raw: str, phrase: str) -> str:
    """The model's answer, or ``phrase`` when the answer is not a phrase: it must inflect, not invent."""
    out = _THINK.sub("", raw or "").strip().strip('"').strip()
    out = out.splitlines()[0].strip().strip('"').strip() if out else ""
    if not out or "<" in out or ">" in out or len(out) > 2 * len(phrase) + 20:
        return phrase
    return out


class PhraseFallback:
    """Qwen3-8B at T = 0 for the spans ``render.fit`` cannot inflect.  Cached by (span, node)."""

    def __init__(self, base_url: str, model: str = PHRASE_MODEL, cache: Optional[Path] = None,
                 timeout: int = 120):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
                             timeout=timeout, max_retries=3)
        self.model = model
        self.cache = ScoreCache(cache)
        self.calls = 0

    def __call__(self, span: str, node: str, phrase: str) -> str:
        k = _digest(span, node, phrase)
        got = self.cache.get(k)
        if got is not None:
            return got
        self.calls += 1
        try:
            resp = self.client.chat.completions.create(
                model=self.model, temperature=0.0, max_tokens=256, extra_body=THINKING_OFF,
                messages=[{"role": "user", "content": PHRASE_PROMPT.format(span=span, phrase=phrase)}])
            raw = resp.choices[0].message.content or ""
        except Exception:
            raw = ""
        out = clean_phrase(raw, phrase)
        self.cache.put(k, out)
        return out
