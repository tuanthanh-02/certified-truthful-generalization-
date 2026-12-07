"""Why the INTACT-style baseline leaks: its generalizations often keep what identifies.

`experiments/attr_attack.py` measures what an attacker recovers.  This asks what is left in the text for
it to recover, with no attacker and no judge: how often a replacement that the baseline accepted still
carries a token that identifies the original.  A generalization must drop what identifies; an unbounded
filter keeps whatever its own one-shot attacker happened to miss.

A token counts as identifying only if it is **rare** among that family's originals -- under
``--df-max`` of its spans.  The first version of this measurement counted any shared capitalised token
and reported 39.3%, which is wrong: `court`, `health` and `insurance` name the family, not the entity.
With family-generic tokens excluded the figure is a third of that.  Both are printed, because the gap
between them is what the loose proxy was overstating.

    python experiments/intact_specificity.py

Output: runs/rtg/e1/intact_specificity.{json,md}
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "runs" / "rtg" / "e1"

STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "and", "for", "by", "mr", "mrs", "ms"}
TOK = re.compile(r"\b[A-Z][\w'’‐-―-]+|\b\d{2,}\b")


def toks(s):
    """Capitalised words and multi-digit numbers: what carries the identity of a court, place or date."""
    return {t.lower() for t in TOK.findall(s) if t.lower() not in STOP}


def flat(s):
    return re.sub(r"[^a-z0-9]+", " ", re.sub(r"^\s*(the|a|an)\s+", "", s.strip().lower())).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-pool")
    ap.add_argument("--df-max", type=float, default=0.02,
                    help="a token is identifying if it appears in fewer than this share of the "
                         "family's original spans")
    args = ap.parse_args()

    from attr_attack import CERTIFIED, edits_file, read_jsonl
    from llm_generalizer import FAMILY_NAME

    fall = set(FAMILY_NAME.values()) | {"a detail"}
    p = OUT / f"llm_generalizer.{args.instance}.jsonl"
    if not p.exists():
        raise SystemExit(f"[spec] {p} is missing -- run experiments/gpu/llm_generalizer.sh first")
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    base = {r["doc_id"]: r for r in read_jsonl(edits_file(args.instance))}
    meta = {}
    for d, r in base.items():
        for e in r["edits"]:
            if e["family"] in CERTIFIED and e.get("original"):
                meta[(d, e["start"], e["end"])] = (e["family"], e["original"])

    df, nfam = collections.defaultdict(collections.Counter), collections.Counter()
    for fam, orig in meta.values():
        nfam[fam] += 1
        for t in toks(orig):
            df[fam][t] += 1
    rare = {f: {t for t, c in df[f].items() if c / nfam[f] < args.df_max} for f in df}

    per = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    for r in rows:
        for sp in r["spans"]:
            key = (r["doc_id"], sp["start"], sp["end"])
            if key not in meta:
                continue
            fam, orig = meta[key]
            rel, c = sp["surface"], per[fam]
            c["spans"] += 1
            if rel in fall:
                c["fallback"] += 1
                continue
            c["generalized"] += 1
            o, rl = toks(orig), toks(rel)
            if o & rl:
                c["loose"] += 1
            ident = (o & rl) & rare[fam]
            if ident:
                c["identifying"] += 1
                if len(examples[fam]) < 3:
                    examples[fam].append(dict(original=orig, released=rel, kept=sorted(ident)))
            if flat(orig) == flat(rel):
                c["no_op"] += 1

    tot = collections.Counter()
    for c in per.values():
        tot.update(c)
    g = tot["generalized"]
    out = dict(instance=args.instance, df_max=args.df_max,
               spans=tot["spans"], generalized=g, fallback=tot["fallback"],
               identifying=tot["identifying"], loose=tot["loose"], no_op=tot["no_op"],
               pct_identifying=100 * tot["identifying"] / g,
               pct_loose=100 * tot["loose"] / g,
               pct_no_op=100 * tot["no_op"] / g,
               pct_fallback=100 * tot["fallback"] / tot["spans"],
               per_family={f: dict(c) for f, c in per.items()},
               examples={f: e for f, e in examples.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "intact_specificity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    L = ["# What the INTACT-style baseline left in the text", "",
         f"{tot['spans']:,} protected spans on {args.instance}; {tot['fallback']:,} "
         f"({out['pct_fallback']:.1f}%) fell back to the family name and the other {g:,} kept a "
         f"generalization.  Of those:", "",
         f"- **{out['pct_identifying']:.1f}%** still carry a token that is rare among that family's "
         f"originals (under {100 * args.df_max:.0f}% of its spans), so the identifying content survived;",
         f"- {out['pct_loose']:.1f}% share any capitalised token, the loose proxy, which counts "
         f"family-generic words such as `court` and is therefore an overstatement;",
         f"- {out['pct_no_op']:.1f}% are the original again up to case, articles and punctuation.", "",
         "| family | spans | fallback | kept a rare token |", "|---|---|---|---|"]
    for f, c in sorted(per.items(), key=lambda kv: -kv[1]["spans"]):
        gg = c["generalized"]
        L.append(f"| {f} | {c['spans']:,} | {100 * c['fallback'] / c['spans']:.1f}% | "
                 f"{(100 * c['identifying'] / gg if gg else 0):.1f}% |")
    (OUT / "intact_specificity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[spec] {tot['spans']:,} spans, {out['pct_identifying']:.1f}% keep a rare identifying token "
          f"(loose proxy {out['pct_loose']:.1f}%)")
    print(f"[spec] -> {OUT / 'intact_specificity.json'}")


if __name__ == "__main__":
    main()
