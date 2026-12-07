"""E0 row 3 — recall of the base lister against gold, per family (docs/experiments.md §4.1, §5 E0).  CPU only.

Input: runs/rtg/lister/<instance>/run*.jsonl from experiments/gpu/lister.sh.
Gold.  R1 (TAB): the gold entities of rtg.data.tab; an entity is found when one of its mentions overlaps an
occurrence of a listed expression (rtg.data.tab.entity_recall); partial overlap counts,
where replacing "Istanbul" also removes "Istanbul State Security Court".  R2 (DB-Bio): the stated Wikidata/DBpedia values
whose surface string occurs in the text (rtg.data.dbbio, field "surface"); SEX is skipped (pronouns).
Listed expressions are located with rtg.text.spans (exact, then case-insensitive, without a determiner, or the
longest word n-gram; expressions of the prompt's examples never count).
Rows: run 0 (T = 0) alone, then the union of runs at conf ≥ τ, τ = 1/6 … 6/6, where conf = share of the six
runs that list the expression under any heading.  A second table per heading: lines per document, cut-off
rate, retries, and recall of the family the heading is meant for (rtg.text.lister.HEADING_FAMILY).

    python experiments/lister_recall.py --instance r1-build
"""

import argparse
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtg.data.tab import _overlaps, locate  # noqa: E402
from rtg.text.lister import HEADING_FAMILY, OUT_ROOT, load_runs  # noqa: E402
from rtg.text.spans import example_expressions, locate_expression  # noqa: E402

EXAMPLES = set()


def spans_of(text, exprs):
    """Spans of the listed expressions: rtg.text.spans (exact → case → determiner → n-gram; examples never)."""
    return [s for e in exprs for s in locate_expression(text, e, EXAMPLES)[0]]

R2_FAMILIES = ("OCCUPATION", "CITIZENSHIP", "BIRTHPLACE", "BIRTH_DECADE")


def gold_spans(instance, tab_root=None):
    """doc_id → {family: [[(start, end), …] per gold entity]} and doc_id → text."""
    gold, texts = {}, {}
    if instance.startswith("r1-"):
        from rtg.data.tab import load_tab
        for i, d in load_tab(tab_root).items():
            texts[i] = d.text
            g = collections.defaultdict(list)
            for e in d.entities:
                g[e.family].append([(m.start, m.end) for m in e.mentions])
            gold[i] = dict(g)
    else:
        from rtg.data.dbbio import enrich, load_dbbio
        bios = load_dbbio()
        enrich(bios)
        for b in bios:
            texts[b.doc_id] = b.text
            g = collections.defaultdict(list)
            for fam in R2_FAMILIES:
                for v in b.gold.get(fam, []):
                    if v.get("surface"):
                        g[fam].append(locate(b.text, v["surface"]))
            gold[b.doc_id] = dict(g)
    return gold, texts


def recall(gold_doc, spans):
    out = {}
    for fam, ents in gold_doc.items():
        hit = sum(1 for ms in ents if any(_overlaps(m, s) for m in ms for s in spans))
        out[fam] = (hit, len(ents))
    return out


def add(acc, rec):
    for fam, (h, t) in rec.items():
        acc[fam][0] += h
        acc[fam][1] += t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--dir", default=None, help=f"default {OUT_ROOT}/<instance>")
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    args = ap.parse_args()
    EXAMPLES.update(example_expressions())
    d = Path(args.dir) if args.dir else OUT_ROOT / args.instance
    runs = load_runs(d)
    if not runs:
        raise SystemExit(f"no run*.jsonl in {d}")
    gold, texts = gold_spans(args.instance, args.tab)
    docs = sorted(set.intersection(*(set(r) for r in runs.values())))
    n_runs = len(runs)
    print(f"{args.instance}: {len(docs)} documents present in all {n_runs} runs ({sorted(runs)})")

    rows = {}
    acc = collections.defaultdict(lambda: [0, 0])
    if 0 in runs:
        for i in docs:
            listed = {o for res in runs[0][i]["headings"].values() for o, _ in res["pairs"]}
            add(acc, recall(gold[i], spans_of(texts[i], listed)))
        rows["run 0 (T = 0)"] = dict(acc)
    for k in range(1, n_runs + 1):
        acc = collections.defaultdict(lambda: [0, 0])
        for i in docs:
            votes = collections.Counter()
            for recs in runs.values():
                votes.update({o for res in recs[i]["headings"].values() for o, _ in res["pairs"]})
            listed = {o for o, v in votes.items() if v >= k}
            add(acc, recall(gold[i], spans_of(texts[i], listed)))
        rows[f"conf ≥ {k}/{n_runs}"] = dict(acc)

    fams = sorted({f for r in rows.values() for f in r}, key=lambda f: -next(iter(rows.values())).get(f, [0, 0])[1])
    lines = [f"# Lister recall — {args.instance} ({len(docs)} documents, {n_runs} runs)", "",
             "Entity recall per family (found / gold).", "",
             "| | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
    for name, r in rows.items():
        cells = [f"{r[f][0] / r[f][1]:.2f} ({r[f][1]})" if r.get(f, [0, 0])[1] else "—" for f in fams]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    # per heading, run 0 if present
    ref = runs.get(0) or next(iter(runs.values()))
    stats = collections.defaultdict(lambda: dict(lines=0, cut=0, retries=0, docs=0, hit=0, tot=0))
    for i in docs:
        for h, res in ref[i]["headings"].items():
            st = stats[h]
            st["docs"] += 1
            st["lines"] += len(res["pairs"])
            st["cut"] += int(not res["closed"])
            st["retries"] += res.get("retries", 0)
            fam = HEADING_FAMILY.get(h) if args.instance.startswith("r1-") else None
            if fam and fam in gold[i]:
                h_, t_ = recall({fam: gold[i][fam]}, spans_of(texts[i], [o for o, _ in res["pairs"]]))[fam]
                st["hit"] += h_
                st["tot"] += t_
    lines += ["", "Per heading (run 0): lines per document, share of answers cut off after retries, retries per "
              "document, and recall of the heading's own family.", "",
              "| heading | family | lines/doc | cut | retries/doc | own-family recall |", "|---|---|---|---|---|---|"]
    for h, st in stats.items():
        fam = HEADING_FAMILY.get(h, "—") if args.instance.startswith("r1-") else "—"
        rec = f"{st['hit'] / st['tot']:.2f} ({st['tot']})" if st["tot"] else "—"
        lines.append(f"| {h} | {fam} | {st['lines'] / st['docs']:.1f} | {st['cut'] / st['docs']:.2f} | "
                     f"{st['retries'] / st['docs']:.2f} | {rec} |")
    text = "\n".join(lines) + "\n"
    (d / "recall.md").write_text(text)
    (d / "recall.json").write_text(json.dumps({k: {f: v for f, v in r.items()} for k, r in rows.items()}, indent=1))
    print(text)


if __name__ == "__main__":
    main()
