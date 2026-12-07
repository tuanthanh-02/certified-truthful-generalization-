"""Do the five versions of a document really hide the same non-protected detail?

experiments/attr_attack.py builds five versions of each held-out document and sends the same attacker
at all of them.  The comparison is only meaningful if the versions differ *only* in what they do to the
protected families: a name or a case number that one version keeps and the others hide would let the
attacker identify the case from that version alone and recall the protected values from memory, and the
version that kept it would be charged for a leak it did not make.

The pipeline enforces this by rewriting every non-protected span the lister found, at its character
offsets, identically in every version.  That works for *top*, *rtg*, *dp1* and *dp10*, which edit the
original text in place.  It cannot work for *llm*: the anonymizer rewrites whole sentences, so the
original offsets no longer exist in its output and nothing can be substituted at them.  Whatever detail
the anonymizer chose to repeat while rephrasing therefore survives.

This script measures how large that residual is, because the appendix claims the versions are equalised
and the claim has to carry a number.  For every non-protected span that the pipeline rewrote, it asks
whether the span's original surface form still occurs verbatim in each version.

Counted two ways, both reported:

  raw      every rewritten non-protected span;
  roles    the same, less a fixed list of generic party words ("the applicant", "the court", ...) that
           the anonymizer writes itself when it rephrases, and which identify nobody.

The list is frozen here, not tuned: it is the one rtg/tests/test_experiment_invariants.py has used
since 2026-11-16.  Widening it would shrink the residual without changing what survives.

    python experiments/variant_fairness.py --instance r1-pool

Output: runs/rtg/e1/variant_fairness.<instance>.{json,md}
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from attr_attack import CERTIFIED, VARIANTS, edits_file, read_jsonl  # noqa: E402

OUT = ROOT / "runs" / "rtg" / "e1"

# Generic party roles: words the anonymizer produces while rephrasing, not detail it kept from the
# source.  Frozen -- see the docstring.
ROLES = {"the applicant", "the applicant's", "the applicant’s", "the applicants",
         "the applicants'", "the applicants’", "the government", "the court", "the commission",
         "the convention", "the constitution", "the trial", "authority", "delegate", "the delegate"}

MIN_LEN = 8        # shorter strings match inside unrelated words too often to mean anything


def measure(instance):
    vp = OUT / f"attr_attack.{instance}.variants.jsonl"
    rows = {r["doc_id"]: r for r in read_jsonl(vp)}
    base = {r["doc_id"]: r for r in read_jsonl(edits_file(instance)) if r["doc_id"] in rows}

    counts = {mode: collections.Counter() for mode in ("raw", "roles")}
    spans = {"raw": 0, "roles": 0}
    survivors = collections.Counter()
    for d, r in base.items():
        texts = rows[d]["texts"]
        for e in r["edits"]:
            o = e.get("original") or ""
            if e["family"] in CERTIFIED or len(o) < MIN_LEN or e["surface"] == o:
                continue
            modes = ["raw"] + ([] if o.lower() in ROLES else ["roles"])
            for mode in modes:
                spans[mode] += 1
                for v in VARIANTS:
                    if o in texts.get(v, ""):
                        counts[mode][v] += 1
            if "roles" in modes and o in texts.get("llm", "") and o not in texts.get("rtg", ""):
                survivors[o] += 1
    return dict(
        instance=instance,
        documents=len(base),
        spans=spans,
        by_variant={mode: {v: counts[mode][v] for v in VARIANTS} for mode in counts},
        ratio_llm_over_rtg={mode: (counts[mode]["llm"] / counts[mode]["rtg"]
                                   if counts[mode]["rtg"] else None) for mode in counts},
        top_survivors=[{"text": s, "documents": c} for s, c in survivors.most_common(30)],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="r1-pool")
    args = ap.parse_args()
    res = measure(args.instance)
    (OUT / f"variant_fairness.{args.instance}.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    names = {"top": "everything as the root", "rtg": "RTG", "dp1": "sanitizer, eps = 1",
             "dp10": "sanitizer, eps = 10", "llm": "LLM anonymizer"}
    L = [f"# Do the five versions hide the same non-protected detail? — {args.instance}", "",
         f"{res['documents']:,} documents. For every non-protected span the pipeline rewrote, how often "
         f"does its original surface form still occur verbatim in each version? The first four versions "
         f"edit the original text at the span's offsets, so they cannot keep it; the anonymizer rewrites "
         f"whole sentences, so it can.", "",
         "| version | survives (all spans) | survives (less generic party words) |", "|---|---|---|"]
    for v in VARIANTS:
        L.append(f"| {names.get(v, v)} | {res['by_variant']['raw'][v]:,} | "
                 f"{res['by_variant']['roles'][v]:,} |")
    L += ["",
          f"Denominators: {res['spans']['raw']:,} rewritten non-protected spans, "
          f"{res['spans']['roles']:,} after the generic party words are removed. The anonymizer keeps "
          f"{res['ratio_llm_over_rtg']['roles']:.2f} times as many as RTG's version does.", "",
          "## What survives in the anonymizer's version and not in RTG's", "",
          "| detail | documents |", "|---|---|"]
    for s in res["top_survivors"]:
        L.append(f"| `{s['text'][:60]}` | {s['documents']} |")
    (OUT / f"variant_fairness.{args.instance}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n[fairness] → {OUT / f'variant_fairness.{args.instance}.json'}")


if __name__ == "__main__":
    main()
