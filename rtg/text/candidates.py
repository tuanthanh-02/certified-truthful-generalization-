"""Candidate expressions of a document from the lister's runs (docs/experiments.md §4.1, §4.2).

For every expression any run lists under any heading: the spans where it occurs in the document (rtg.text.spans,
strict steps only, since render rewrites exactly these spans), the number of runs that list it (conf =
votes / runs), how often each heading listed it, and the replacements proposed.  Expressions that cannot be
located strictly (rewritten by the model, copied from the prompt's example) are dropped.

    python -m rtg.text.candidates --instance r1-build      # → runs/rtg/norm/<instance>/candidates.jsonl
"""

from __future__ import annotations
import os

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

from .lister import OUT_ROOT, load_runs
from .spans import STRICT, example_expressions, locate_expression

NORM_ROOT = OUT_ROOT.parent / "norm"


def doc_candidates(runs: Dict[int, Dict[str, Dict]], doc_id: str, text: str, examples=()) -> List[Dict]:
    votes: Counter = Counter()
    heads: Dict[str, Counter] = {}
    repls: Dict[str, Counter] = {}
    for recs in runs.values():
        rec = recs.get(doc_id)
        if rec is None:
            continue
        seen = set()
        for h, res in rec["headings"].items():
            for o, r in res["pairs"]:
                heads.setdefault(o, Counter())[h] += 1
                repls.setdefault(o, Counter())[r] += 1
                seen.add(o)
        votes.update(seen)
    out = []
    for expr in sorted(votes, key=lambda e: (-votes[e], e)):
        spans, step = locate_expression(text, expr, examples)
        if step not in STRICT:
            continue
        out.append({"expr": expr, "spans": [list(s) for s in spans], "step": step, "votes": votes[expr],
                    "conf": votes[expr] / len(runs), "headings": dict(heads[expr]),
                    "replacements": dict(repls[expr].most_common(3))})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    args = ap.parse_args()
    from .lister import instance_docs

    runs = load_runs(OUT_ROOT / args.instance)
    texts = dict(instance_docs(args.instance, args.tab))
    examples = example_expressions()
    out = NORM_ROOT / args.instance
    out.mkdir(parents=True, exist_ok=True)
    n_items = 0
    with open(out / "candidates.jsonl", "w", encoding="utf-8") as f:
        for doc_id in sorted(texts):
            items = doc_candidates(runs, doc_id, texts[doc_id], examples)
            n_items += len(items)
            f.write(json.dumps({"doc_id": doc_id, "n_runs": len(runs), "items": items}, ensure_ascii=False) + "\n")
    print(f"{args.instance}: {len(texts)} documents, {n_items} candidate expressions → {out / 'candidates.jsonl'}")


if __name__ == "__main__":
    main()
