"""The numbers a reader needs to know what was measured on what: corpora, splits, and coverage.

Section 3 used to describe the data in a clause, and the first question anyone asked about this paper
was whether the text results are on all of TAB or a part of it.  They are on a part, for a reason worth
stating, so the parts are counted here rather than typed into the paper.

What this does NOT read: ``echr_dev.json``.  It is excluded from both splits by the pre-registration and
stays unopened; the size of the whole TAB corpus is \\citet{pilan2022tab}'s own figure and is cited, not
recounted here.

    python experiments/corpus_stats.py

Output: runs/rtg/e1/corpus_stats.{json,md}
"""
import os
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "runs" / "rtg" / "e1"
RENDER = ROOT / "runs" / "rtg" / "render"


def main():
    from rtg.data.adult import load_adult
    from rtg.text.lister import instance_docs

    out = {}

    # --- the text corpus, by split ---------------------------------------------------------------
    for inst in ("r1-build", "r1-pool"):
        out[f"{inst}_documents"] = len(dict(instance_docs(inst)))

    # how many of the held-out documents were rendered, and how many carry a complete adversary row
    ed = RENDER / "r1-pool" / "edits.beta0.5.omega0.jsonl"
    if ed.exists():
        out["pool_rendered"] = sum(1 for l in ed.open(encoding="utf-8") if l.strip())
    lm = RENDER / "r1-pool" / "lambda" / "l_matrix.release.json"
    if lm.exists():
        d = json.loads(lm.read_text(encoding="utf-8"))
        out["pool_scored"] = d.get("documents")
        out["pool_members"] = len([k for k in d.get("per_member", {}) if k != "L"])
        out["pool_dropped_incomplete"] = d.get("dropped_incomplete")
    if "pool_rendered" in out and out.get("pool_scored"):
        out["pool_unscored"] = out["pool_rendered"] - out["pool_scored"]

    # --- the tabular corpus ----------------------------------------------------------------------
    cols = load_adult(str(ROOT / "data" / "adult" / "raw"))
    any_col = next(iter(cols.values()))
    out["adult_rows"] = int(len(any_col))
    import exp_mech as E
    got = E.lattices_adult(str(ROOT / "data" / "adult" / "raw"))
    out["adult_families"] = len(got)
    out["adult_family_values"] = {f: len(got[f][0].values) for f in sorted(got)}
    tab = E.lattices_tab()
    out["tab_families"] = len(tab)
    out["tab_family_values"] = {f: len(tab[f][0].values) for f in sorted(tab)}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "corpus_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    L = ["# Corpora, splits and coverage", "",
         f"- development split: **{out.get('r1-build_documents', '?')}** documents; "
         f"held-out split: **{out.get('r1-pool_documents', '?')}**; `echr_dev.json` is excluded from "
         f"both by the pre-registration and is never opened.",
         f"- of the held-out split, **{out.get('pool_rendered', '?')}** documents were rendered at every "
         f"point of the nested family and **{out.get('pool_scored', '?')}** carry a row from all "
         f"{out.get('pool_members', '?')} adversaries, which is what the certificate and the attacker "
         f"table are read on; {out.get('pool_unscored', '?')} were rendered and not scored, and "
         f"{out.get('pool_dropped_incomplete', '?')} were dropped for an incomplete row.",
         f"- Adult: **{out.get('adult_rows', 0):,}** rows after dropping those with a missing value in "
         f"workclass, occupation or native-country; {out.get('adult_families', '?')} sensitive columns.",
         f"- lattice sizes (values per family) --- TAB: {out.get('tab_family_values')}",
         f"  Adult: {out.get('adult_family_values')}", ""]
    (OUT / "corpus_stats.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    for k in ("r1-build_documents", "r1-pool_documents", "pool_rendered", "pool_scored",
              "pool_unscored", "pool_members", "adult_rows", "adult_families", "tab_families"):
        print(f"  {k:26s} {out.get(k)}")
    print(f"[corpus] -> {OUT / 'corpus_stats.json'}")


if __name__ == "__main__":
    main()
