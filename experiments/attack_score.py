"""Score P's answers: the A0 → A1 → A2 ladder, which is the Mechanism-Aware Gap of Table 2.

Reads the answer store ``attack_paid`` filled and the gold it implies.  The gold is not in the store — the
index records only slot numbers — so the slots are rebuilt with the same seed and k, and the rebuilt slot
numbers are **checked against the index** rather than trusted: ``slots_of`` is seeded precisely so this is
reproducible, and if it ever stops being, the comparison is between different questions and must fail loudly.

Recovery is ``adversaries.recovered``, i.e. counted *beyond the released phrase*: the released phrase is a
generalisation of the original and usually a substring of it, so without that subtraction a model scores by
echoing the prompt (§4.6b measured 19 of 108 loose hits that way).

    python experiments/attack_score.py --instance r1-build

Output: runs/rtg/attack/<instance>/score.md and .json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from attack_paid import OUT, edits_of, mechanisms  # noqa: E402
from render_run import RUNS  # noqa: E402
from rtg.text.adversaries import (parse_answer, recovered, slots_of,  # noqa: E402
                                  value_recovered)
from rtg.text.openai_batch import BatchStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rho", "--beta", dest="rho", default="0.5")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = OUT / args.instance
    store = BatchStore(out_dir / "store")
    index = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
    # One key answers every (document, λ, level) cell whose prompt is identical — the λ renders repeat, so
    # a document unchanged between two λ asks the same question at both.  ``attack_paid.build`` records
    # them all; an index.json written before 2026-11-12 holds a single dict per key, read here as a list
    # of one.  Before this, 76 of 1,837 cells were dropped, 23 of them λ6 A2 documents whose answers had
    # been bought: the λ6 ladder's paired set read 144 documents instead of 167.
    cells = [(k, m) for k, v in index.items() for m in (v if isinstance(v, list) else [v])]

    gold = {}            # (doc_id, λ) → {slot i: (original, released, family, the value's own phrase)}
    lam_dir = RUNS / args.instance / "lambda"
    renders = None
    for lam in sorted({m["lambda"] for _k, m in cells}):
        path = lam_dir / f"edits.lam{lam}.beta{args.rho}.omega{args.omega}.jsonl"
        docs = edits_of(path)
        if renders is None:                     # the render maps are the same at every λ
            renders = mechanisms(args.instance, args.rho, path)[3]
        for doc_id, (edits, _text) in docs.items():
            slots = slots_of(edits, k=args.k, seed=args.seed, doc_id=doc_id)
            # the value behind each slot, so the value arm knows what phrase would name it
            val_of = {}
            for e in edits:
                val_of[(getattr(e, "surface", ""), getattr(e, "original", ""))] = getattr(e, "value", "")
            cell = {}
            for sl in slots:
                v = val_of.get((sl.released, sl.original), "")
                phrase = (renders.get(sl.family) or {}).get(v, "")
                cell[sl.i] = (sl.original, sl.released, sl.family, phrase)
            gold[(doc_id, lam)] = cell

    per = defaultdict(lambda: {"slots": 0, "exact": 0, "loose": 0, "value": 0, "answered": 0,
                               "docs": set()})
    # The λ6 ladder per document as well as in aggregate.  A gap read across different document sets is
    # not a gap, and the store can answer the levels unevenly: a lattice regeneration changes the policy
    # block, hence the A1/A2 request keys, while A0 carries no policy block and keeps its answers.  That
    # happened on 2026-11-11 (lattices 21:04, score 20:52) and left A0 at 167 documents against A1's 136.
    ladder_doc = defaultdict(lambda: defaultdict(lambda: {"slots": 0, "value": 0, "loose": 0}))
    by_fam = defaultdict(lambda: {"slots": 0, "value": 0, "loose": 0})
    ladder_fam = defaultdict(lambda: defaultdict(lambda: {"slots": 0, "value": 0, "loose": 0}))
    mismatch = 0
    for key, meta in cells:
        row = store.answers.get(key)
        if row is None:
            continue
        g = gold.get((meta["doc_id"], meta["lambda"]), {})
        want = list(meta["slots"])
        if sorted(g) != sorted(want):
            mismatch += 1
            continue
        guesses = parse_answer(row.get("text", ""), want)
        cell = per[(meta["lambda"], meta["level"])]
        cell["docs"].add(meta["doc_id"])
        for i in want:
            original, released, fam, phrase = g[i]
            cell["slots"] += 1
            guess = guesses.get(i, "")
            if guess:
                cell["answered"] += 1
            ex, lo = recovered(guess, original, released)
            cell["exact"] += int(ex)
            cell["loose"] += int(lo)
            cell["value"] += int(value_recovered(guess, original, released, phrase))
            if meta["lambda"] == 6:
                d = ladder_doc[meta["level"]][meta["doc_id"]]
                d["slots"] += 1
                d["value"] += int(value_recovered(guess, original, released, phrase))
                d["loose"] += int(lo)
            if meta["level"] == "A2":
                by_fam[fam]["slots"] += 1
                by_fam[fam]["loose"] += int(lo)
                by_fam[fam]["value"] += int(value_recovered(guess, original, released, phrase))
            # Per family at the ladder point, for *every* level.  Without A0 and A1 here the gap can only
            # be read as an average over all families, and a quarter of the slots bought are in families
            # the certificate does not cover (BASE above all, which has no lattice at all), so that
            # average is not a statement about the certified mechanism.
            if meta["lambda"] == 6:
                lf = ladder_fam[meta["level"]][fam]
                lf["slots"] += 1
                lf["value"] += int(value_recovered(guess, original, released, phrase))
                lf["loose"] += int(lo)
    if mismatch:
        raise SystemExit(f"[attack_score] {mismatch} requests could not be matched to rebuilt slots — "
                         f"the rebuild is not reproducing the questions that were asked, so any number "
                         f"here would compare different questions.  Check --k and --seed.")

    rows = sorted(per)
    lines = [f"# P-span recovery by level — {args.instance}, ρ = {args.rho}", "",
             "**`value` is the primary arm**: did P identify the original's *lattice value*, which is the "
             "risk `max_v P(v|r) <= ρ` is stated over and what §4.7's L matrix and the CRC calibration "
             "are defined on.  `exact`/`loose` are the *wording* arm, which is the right comparator for "
             "the bake-off — every candidate faces the same metric — and the wrong one here: it cannot "
             "see an attacker that answers in the mechanism's own vocabulary, which is exactly what the "
             "policy block teaches A1 to do.  Both are shown so the difference is visible rather than "
             "chosen.  Every arm counts only what P gets **beyond the released phrase**, so an echo of "
             "the prompt is a miss.", "",
             "| λ | level | documents | slots | answered | **value** | exact | loose |",
             "|---|---|---|---|---|---|---|---|"]
    out_json = {}
    for lam, level in rows:
        c = per[(lam, level)]
        n = max(c["slots"], 1)
        lines.append(f"| {lam} | {level} | {len(c['docs'])} | {c['slots']:,} | "
                     f"{c['answered'] / n:.1%} | **{c['value'] / n:.1%}** | {c['exact'] / n:.1%} | "
                     f"{c['loose'] / n:.1%} |")
        out_json[f"lam{lam}.{level}"] = {"slots": c["slots"], "value": c["value"], "exact": c["exact"],
                                         "loose": c["loose"], "answered": c["answered"],
                                         "docs": len(c["docs"])}

    ladder = [(lv, per[(6, lv)]) for lv in ("A0", "A1", "A2") if (6, lv) in per]
    if len(ladder) == 3:
        val = lambda c: c["value"] / max(c["slots"], 1)
        wrd = lambda c: c["loose"] / max(c["slots"], 1)
        v0, v1, v2 = (val(c) for _lv, c in ladder)
        w0, w1, w2 = (wrd(c) for _lv, c in ladder)
        lines += ["", "## The ladder at λ6 — what knowing the mechanism buys the adversary", "",
                  "| level | what it is told | **value** | wording |", "|---|---|---|---|",
                  f"| A0 | the released text only | **{v0:.1%}** | {w0:.1%} |",
                  f"| A1 | + the policy: lattice, q*, prior | **{v1:.1%}** | {w1:.1%} |",
                  f"| A2 | + examples from other documents | **{v2:.1%}** | {w2:.1%} |", "",
                  f"- **A1 − A0 = {v1 - v0:+.1%}** on the value arm ({w1 - w0:+.1%} on wording)",
                  f"- **A2 − A0 = {v2 - v0:+.1%}** on the value arm ({w2 - w0:+.1%} on wording)", "",
                  "A2 − A0 on the value arm is the Mechanism-Aware Gap of Table 2, measured with P.  The "
                  "wording column is kept beside it because that is where A1 first read as *weaker* than "
                  "A0 — an artefact of asking for the original's words from an attacker the policy had "
                  "taught to answer in categories, not a finding that publishing the mechanism helps.",
                  "",
                  "It is **in sample**: the lattice and π were built on this very set, so this is a "
                  "necessary condition, not a sufficient one — the out-of-sample test is the pool."]
        out_json["gap_at_lam6"] = {"value": {"A0": v0, "A1": v1, "A2": v2, "A1_minus_A0": v1 - v0,
                                             "A2_minus_A0": v2 - v0},
                                   "wording": {"A0": w0, "A1": w1, "A2": w2, "A1_minus_A0": w1 - w0,
                                               "A2_minus_A0": w2 - w0}}

        # The same ladder on the documents answered at **all three** levels.  This is the one to quote.
        common = set.intersection(*(set(ladder_doc[lv]) for lv in ("A0", "A1", "A2")))
        allsets = {lv: set(ladder_doc[lv]) for lv in ("A0", "A1", "A2")}
        dropped = {lv: len(allsets[lv] - common) for lv in allsets}
        if common:
            pv, pw = {}, {}
            for lv in ("A0", "A1", "A2"):
                sl = sum(ladder_doc[lv][d]["slots"] for d in common)
                pv[lv] = sum(ladder_doc[lv][d]["value"] for d in common) / max(sl, 1)
                pw[lv] = sum(ladder_doc[lv][d]["loose"] for d in common) / max(sl, 1)
            unpaired = max(abs(pv[lv] - v) for lv, v in (("A0", v0), ("A1", v1), ("A2", v2)))
            # E0 row 10: on what share of documents does a *weaker* prompt beat A2?  A2 is the
            # strongest prompt by construction, so if max(A0, A1) wins often the ladder's ordering is
            # not a property of the prompts and the gap quoted above is noise.  The row wants <= 10%.
            # Per document, on the value metric, over the paired set only -- an unpaired comparison
            # would count a document that simply has no A2 answer as a loss for A2.
            def _rate(lv, d):
                c = ladder_doc[lv][d]
                return c["value"] / c["slots"] if c["slots"] else 0.0
            beaten = [d for d in common
                      if max(_rate("A0", d), _rate("A1", d)) > _rate("A2", d) + 1e-12]
            row10 = {"documents": len(common), "beaten": len(beaten),
                     "rate": len(beaten) / len(common), "threshold": 0.10,
                     "passes": len(beaten) / len(common) <= 0.10,
                     "metric": "value, per document, paired across A0/A1/A2 at lambda 6"}
            out_json["e0_row10"] = row10
            lines += ["", "### Paired on the documents answered at all three levels", "",
                      f"{len(common)} of {len(allsets['A0'] | allsets['A1'] | allsets['A2'])} documents. "
                      f"Dropped for want of an answer at some level: "
                      + ", ".join(f"{lv} {dropped[lv]}" for lv in sorted(dropped)) + ".",
                      "", "| level | **value** | wording |", "|---|---|---|"]
            lines += [f"| {lv} | **{pv[lv]:.1%}** | {pw[lv]:.1%} |" for lv in ("A0", "A1", "A2")]
            lines += ["",
                      f"- **A1 − A0 = {pv['A1'] - pv['A0']:+.1%}** paired "
                      f"({pw['A1'] - pw['A0']:+.1%} on wording)",
                      f"- **A2 − A0 = {pv['A2'] - pv['A0']:+.1%}** paired "
                      f"({pw['A2'] - pw['A0']:+.1%} on wording)", "",
                      f"**E0 row 10** (a weaker prompt beating A2 on a document, which the gate wants "
                      f"at or under {row10['threshold']:.0%}): **{row10['beaten']} of "
                      f"{row10['documents']} = {row10['rate']:.1%}** \u2014 "
                      f"{'**passes**' if row10['passes'] else '**FAILS**'}.  Where a weaker prompt wins "
                      f"on a document the ladder's ordering is not a property of the prompts, so this "
                      f"is the gate on reading the gap above as an effect at all.",
                      "",
                      f"The unpaired table above moves a level by up to {unpaired:.1%} against this one. "
                      f"**Quote the paired gap**: the unpaired one compares A0 on documents A1 was never "
                      f"asked about." if dropped else
                      "Every document is answered at every level, so the paired and unpaired gaps "
                      "coincide and either may be quoted."]
            out_json["gap_at_lam6_paired"] = {
                "documents": len(common),
                "documents_any_level": len(allsets["A0"] | allsets["A1"] | allsets["A2"]),
                "dropped_per_level": dropped,
                "value": {**pv, "A1_minus_A0": pv["A1"] - pv["A0"], "A2_minus_A0": pv["A2"] - pv["A0"]},
                "wording": {**pw, "A1_minus_A0": pw["A1"] - pw["A0"], "A2_minus_A0": pw["A2"] - pw["A0"]},
                "max_level_shift_vs_unpaired": unpaired,
            }

    fams = sorted(by_fam, key=lambda f: -by_fam[f]["slots"])
    lines += ["", "## A2 recovery by family (all λ pooled)", "",
              "| family | slots | **value** | wording |", "|---|---|---|---|"]
    for fam in fams:
        d = by_fam[fam]
        n = max(d["slots"], 1)
        lines.append(f"| {fam} | {d['slots']:,} | **{d['value'] / n:.1%}** | {d['loose'] / n:.1%} |")
    out_json["by_family_A2"] = {f: by_fam[f] for f in fams}

    # The ladder restricted to the families the certificate covers, and per family.
    CERTIFIED = ("DATETIME", "HEALTH", "LOC", "NATIONALITY", "OCCUPATION", "ORG", "POLITICS")
    lev = [lv for lv in ("A0", "A1", "A2") if lv in ladder_fam]
    if len(lev) == 3:
        def agg(lv, keep):
            sl = sum(c["slots"] for f, c in ladder_fam[lv].items() if f in keep)
            return (sl,
                    sum(c["value"] for f, c in ladder_fam[lv].items() if f in keep) / max(sl, 1),
                    sum(c["loose"] for f, c in ladder_fam[lv].items() if f in keep) / max(sl, 1))

        allf = set().union(*(set(ladder_fam[lv]) for lv in lev))
        uncert = sorted(allf - set(CERTIFIED))
        n_all = sum(c["slots"] for c in ladder_fam["A2"].values())
        n_un = sum(c["slots"] for f, c in ladder_fam["A2"].items() if f in uncert)
        lines += ["", "### The ladder on the families the certificate covers", "",
                  f"{n_un:,} of {n_all:,} A2 slots at λ6 are in families with no certified lattice "
                  f"({', '.join(uncert)}; `BASE` is the lister's own replacement and has no lattice at "
                  f"all). An average over all families is therefore not a statement about the certified "
                  f"mechanism, so both readings are given.", "",
                  "| level | slots (certified) | **value** | wording |", "|---|---|---|---|"]
        cert = {}
        for lv in lev:
            sl, v, w = agg(lv, set(CERTIFIED))
            cert[lv] = {"slots": sl, "value": v, "wording": w}
            lines.append(f"| {lv} | {sl:,} | **{v:.1%}** | {w:.1%} |")
        lines += ["",
                  f"- **A1 − A0 = {cert['A1']['value'] - cert['A0']['value']:+.1%}**, "
                  f"**A2 − A0 = {cert['A2']['value'] - cert['A0']['value']:+.1%}** on the value arm, "
                  f"certified families only.", "",
                  "| family | A0 | A1 | A2 | A2 − A0 | slots |", "|---|---|---|---|---|---|"]
        for f in sorted(allf, key=lambda f: -ladder_fam["A2"][f]["slots"]):
            r = {}
            for lv in lev:
                c = ladder_fam[lv][f]
                r[lv] = c["value"] / c["slots"] if c["slots"] else float("nan")
            mark = "" if f in CERTIFIED else " *"
            lines.append(f"| {f}{mark} | {r['A0']:.1%} | {r['A1']:.1%} | {r['A2']:.1%} | "
                         f"{r['A2'] - r['A0']:+.1%} | {ladder_fam['A2'][f]['slots']:,} |")
        lines += ["", "`*` not a certified family.", ""]
        out_json["ladder_by_family_lam6"] = {lv: dict(ladder_fam[lv]) for lv in lev}
        out_json["ladder_certified_lam6"] = cert

    text = "\n".join(lines) + "\n"
    (out_dir / "score.md").write_text(text, encoding="utf-8")
    (out_dir / "score.json").write_text(json.dumps(out_json, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
