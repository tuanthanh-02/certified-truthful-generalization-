#!/usr/bin/env python
"""Out-of-sample reading of normalisation: build (326) against pool (780), counted by the same code.

The R1 lattices, the ICD routing rules and the rendered phrases were all tuned on the build split — four
HEALTH lattice revisions and three phrase bake-off rounds.  So build's own normalisation figures flatter
themselves, and the honest number is what the same pipeline does on documents it was never shown.  This
script is that comparison, generated rather than written down, because a figure typed into a document has
twice gone stale in this project while the artifact under it moved.

What may and may not be read off it
-----------------------------------
**Recall is comparable across the splits.**  Its denominator is gold entities, so it is conditioned on the
thing being recalled and does not move when a split happens to contain more or fewer of them.  A recall drop
from build to pool is a real out-of-sample cost.

**Precision is not comparable when the base rate moves.**  Its denominator is candidates the pipeline
assigned, which does not scale with how many gold entities the split holds; a family that is five times
rarer in pool loses precision even from a detector that behaves identically.  The base-rate ratio is printed
beside every precision figure for exactly this reason, and no adjusted precision is computed here: a crude
rescaling would look like a correction without being one.

Composition is checked too (annotators, document length, TAB file), because a difference there would be a
confound in both columns, not just in precision.

    python experiments/pool_shift.py            # → runs/rtg/norm/pool_shift.md
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from normalize_eval import ART9, counts_r1                      # noqa: E402
from render_run import families, tally                          # noqa: E402
from rtg.data.tab import load_tab, r1_ids                       # noqa: E402
from rtg.lattices_text import load as load_lattice              # noqa: E402
from rtg.text.render import REDACTED                            # noqa: E402
from rtg.text.normalize import NORM_ROOT                        # noqa: E402

RENDER_ROOT = NORM_ROOT.parent / "render"
RHOS = ("0.2", "0.5", "0.8")

SPLITS = ("r1-build", "r1-pool")


def load_instance(inst):
    path = NORM_ROOT / inst / "normalized.jsonl"
    if not path.exists():
        raise SystemExit(f"[pool_shift] {path} is missing: run --task assemble for {inst} first")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def pct(x):
    return f"{x * 100:.0f}%"


def edit_rows(instance, rho):
    path = RENDER_ROOT / instance / f"edits.beta{rho}.omega0.jsonl"
    if not path.exists():
        return None
    return [json.loads(l)["edits"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


#: Where each R1 lattice's *value space* comes from, which is what decides whether it covers another split.
#: Not the structure — every one of these has a sound structure — but the set of leaves the mechanism has a
#: q row for.  This is the axis the out-of-sample result sorts along, so it is recorded here rather than
#: inferred by the reader.
LATTICE_SOURCE = {
    "ORG": "external tree",
    "OCCUPATION": "ISCO-08",
    "NATIONALITY": "UN M49",
    "HEALTH": "ICD-10-CM",
    "DATETIME": "induced + entry rule",
    "LOC": "induced + entry rule",
    "POLITICS": "hand-drafted",
    "ETHNIC": "hand-drafted",
}
EXCLUDED = {"ETHNIC"}        # prereg reported_families: its lattice is degenerate, kept only to report that


def render_section():
    """Build against pool on the released text, both counted by ``render_run.tally``.

    These columns are comparable in a way the normalisation precision columns are not: ``tally`` counts the
    pipeline's own edits, so neither side depends on how many gold entities TAB happens to hold.

    ⊤ is split by *cause*, which is the whole point.  An entity reaches ⊤ either because its value is not in
    the frozen lattice at all (``OOV ⊤``) or because the mechanism, having a q row for it, drew ⊤ anyway
    (``mech ⊤``).  Only the second is the method generalising or failing to; the first is lattice coverage,
    and it is a property of how the lattice's value space was built, not of the mechanism.

    What is not comparable without saying so: DATETIME and LOC items whose value is outside the lattice now
    enter at an ancestor (``rtg.lattices_text.entry_value``), so a pool month is protected at month
    granularity where a build day was protected at day granularity.  ``entered above`` counts those.
    """
    lats = {f: load_lattice(p) for f, p in families("r1-build").items()}
    tops = {f: v[0].top for f, v in lats.items()}
    vals = {f: set(v[2]) for f, v in lats.items()}
    L = ["", "## The released text — build against pool, by ρ", "",
         "`OOV ⊤` is the share of generalised entities released as ⊤ because the frozen lattice has no q row",
         "for their value; `mech ⊤` is the share the mechanism drew ⊤ for while *having* a row.  `1st try` is",
         "the share of claims the truthful gate entailed without backing off.  `Δ mech` is the only column",
         "that reads on the method: the others read on how each lattice's value space was built.", ""]
    dmech: Dict[str, Dict[str, float]] = collections.defaultdict(dict)
    oov_pair: Dict[str, Tuple[float, float]] = {}
    for rho in RHOS:
        b, pl = edit_rows("r1-build", rho), edit_rows("r1-pool", rho)
        if b is None or pl is None:
            L += [f"### ρ = {rho}", "", "_one of the two renders is missing_", ""]
            continue
        cnt = {}
        for name, rows in (("b", b), ("p", pl)):
            gen, oov, mech, ent = (collections.Counter() for _ in range(4))
            for edits in rows:
                for e in edits:
                    f = e["family"]
                    if f not in tops or e["node"] in ("(lister)",) or e["node"] != e["node"]:
                        continue
                    if e["node"] == REDACTED:
                        continue
                    gen[f] += 1
                    if e.get("entry"):
                        ent[f] += 1
                    if e["first_node"] != tops[f]:
                        continue
                    v = e.get("value")
                    if not v or (v not in vals[f] and not e.get("entry")):
                        oov[f] += 1
                    else:
                        mech[f] += 1
            cnt[name] = (gen, oov, mech, ent)
        pb, pp = tally(b, tops), tally(pl, tops)
        L += [f"### ρ = {rho}", "",
              "| family | value space | OOV ⊤ build | OOV ⊤ pool | mech ⊤ build | mech ⊤ pool | Δ mech "
              "| 1st try build | 1st try pool | entered above |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        tot = collections.Counter()
        for f in sorted(tops, key=lambda f: -cnt["p"][0].get(f, 0)):
            gb, ob, mb, _eb = (c.get(f, 0) for c in cnt["b"])
            gp, op, mp, ep = (c.get(f, 0) for c in cnt["p"])
            if not gb or not gp:
                continue
            for k, v in (("gb", gb), ("ob", ob), ("mb", mb), ("gp", gp), ("op", op), ("mp", mp), ("ep", ep)):
                tot[k] += v
            cb, cp = pb.get(f, {}), pp.get(f, {})
            tb = f"{cb['entailed'] / cb['claims']:.3f}" if cb.get("claims") else "—"
            tp = f"{cp['entailed'] / cp['claims']:.3f}" if cp.get("claims") else "—"
            dmech[f][rho] = mp / gp - mb / gb
            oov_pair[f] = (ob / gb, op / gp)
            name = f + (" *" if f in EXCLUDED else "")
            L.append(f"| {name} | {LATTICE_SOURCE.get(f, '?')} | {ob / gb:.3f} | {op / gp:.3f} "
                     f"| {mb / gb:.3f} | {mp / gp:.3f} | {mp / gp - mb / gb:+.3f} | {tb} | {tp} "
                     f"| {ep:,} |")
            tot["cb"] += cb.get("claims", 0)
            tot["eb"] += cb.get("entailed", 0)
            tot["cp"] += cp.get("claims", 0)
            tot["epl"] += cp.get("entailed", 0)
        L.append(f"| **all** | — | {tot['ob'] / tot['gb']:.3f} | {tot['op'] / tot['gp']:.3f} "
                 f"| {tot['mb'] / tot['gb']:.3f} | {tot['mp'] / tot['gp']:.3f} "
                 f"| {tot['mp'] / tot['gp'] - tot['mb'] / tot['gb']:+.3f} "
                 f"| {tot['eb'] / tot['cb']:.3f} | {tot['epl'] / tot['cp']:.3f} | {tot['ep']:,} |")
        L.append("")
    L += ["`*` excluded from the reported families by the prereg: ETHNIC's lattice has one intermediate node",
          "whose pre-image is all seven values, so no non-trivial truthful mechanism exists on it and every",
          "comparison over it is vacuous.  It is listed because its OOV column is part of the finding.", ""]

    # Every number in the paragraph below is read back out of the tables above rather than written down: the
    # last two versions of this text each stated a bound that a later run had already broken.
    OOV_BIG = 0.20                       # above this move, mech ⊤ is a different population, not a delta
    moved = {f: v for f, v in oov_pair.items() if v[1] - v[0] > OOV_BIG}
    held = [f for f in dmech if f not in moved and f not in EXCLUDED]
    worst = max(((abs(d), f, r) for f in held for r, d in dmech[f].items()), default=(0.0, "", ""))
    order = sorted(oov_pair, key=lambda f: oov_pair[f][1] - oov_pair[f][0])
    # The first version called this list "the order of how each value space was built".  It was sorted
    # by the very quantity being reported, so it was ordered by construction and proved nothing about
    # provenance -- and the sentence after it ("external covers, induced does not") is contradicted by
    # the table itself: DATETIME is induced and barely moves, HEALTH is external and moves more.  What
    # the data supports is narrower: the hand-drafted spaces collapse and nothing else does.
    hand = [f for f in oov_pair if "hand" in LATTICE_SOURCE.get(f, "")]
    rest = [f for f in oov_pair if f not in hand]
    mv = {f: oov_pair[f][1] - oov_pair[f][0] for f in oov_pair}
    L += ["**The finding.** What degrades out of sample is `OOV ⊤` — lattice value coverage. Moves, "
          "development → held out: "
          + "; ".join(f"{f} ({LATTICE_SOURCE.get(f, '?')}) {oov_pair[f][0]:.3f} → {oov_pair[f][1]:.3f}"
                      for f in order) + ".", "",
          (f"**Only the hand-drafted value spaces collapse**: {', '.join(sorted(hand))} move by "
           f"{min(mv[f] for f in hand):.3f}–{max(mv[f] for f in hand):.3f}, while every other family "
           f"moves by at most {max(mv[f] for f in rest):.3f}. Provenance does **not** order the rest: "
           f"an induced space can move less than an external taxonomy, so do not claim that it does."
           if hand and rest else ""), ""]
    L += [f"`Δ mech` stays within **{worst[0]:.3f}** at every ρ for "
          + ", ".join(sorted(held)) + f" (the largest is {worst[1]} at ρ = {worst[2]}), which is the",
          "mechanism transferring on the population it still has q rows for.", ""]
    if moved:
        L += ["**Where the OOV column moved by more than "
              f"{OOV_BIG:.2f}, no column is comparable**: "
              + ", ".join(f"{f}'s OOV share rose {(oov_pair[f][1] - oov_pair[f][0]) * 100:.1f} points, "
                          f"to {oov_pair[f][1]:.1%} of its entities" for f in sorted(moved))
              + ".  Their `mech ⊤` is computed over the selected remainder — the values build happened to",
              "contain — and not over build's population, so a `Δ mech` beside a large OOV move compares two",
              "different populations whatever its sign.", ""]
    L += ["POLITICS admits no entry rule of the kind DATETIME and LOC have: an unseen political organisation",
          "has no determined chain to climb, unlike a day (→ month → year) or a place (→ its country), so",
          "the limitation is reported rather than repaired.", ""]
    facts = {
        "rhos": list(RHOS),
        "lattice_source": LATTICE_SOURCE,
        "excluded": sorted(EXCLUDED),
        "oov_share": {f: {"build": round(v[0], 4), "pool": round(v[1], 4)} for f, v in oov_pair.items()},
        "delta_mech": {f: {r: round(d, 4) for r, d in by.items()} for f, by in dmech.items()},
        "oov_move_threshold": OOV_BIG,
        "comparable": sorted(held),
        "not_comparable": sorted(moved),
        "delta_mech_bound_over_comparable": round(worst[0], 4),
        "delta_mech_bound_at": {"family": worst[1], "rho": worst[2]},
        "entered_above_total": int(tot["ep"]),
    }
    return L, facts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    ap.add_argument("--out", default=str(NORM_ROOT / "pool_shift.md"))
    args = ap.parse_args()

    tab = load_tab(args.tab)
    build_ids, pool_ids = r1_ids(tab)
    ids = {"r1-build": build_ids, "r1-pool": pool_ids}
    docs = {s: load_instance(s) for s in SPLITS}
    cnt = {s: counts_r1(docs[s], tab) for s in SPLITS}
    ndoc = {s: len(docs[s]) for s in SPLITS}

    L = [f"# Normalisation out of sample — build {ndoc['r1-build']} vs pool {ndoc['r1-pool']} documents", "",
         "Generated by `experiments/pool_shift.py`; both splits counted by `normalize_eval.counts_r1`, so the",
         "difference is not two implementations of the same table.  The R1 lattices, the ICD routing rules and",
         "the rendered phrases were tuned on build, so build is the in-sample side.", ""]

    # ---------------------------------------------------------------------------- composition
    L += ["## Composition (a difference here would confound both columns)", "",
          "| | build | pool |", "|---|---|---|"]
    rows = []
    for s in SPLITS:
        ann = collections.Counter(tab[i].annotator for i in ids[s])
        tot = sum(ann.values())
        lens = sorted(len(tab[i].text) for i in ids[s])
        rows.append({
            "documents": str(tot),
            "annotators": f"{len(ann)}, top " + ", ".join(f"{k} {pct(v / tot)}" for k, v in ann.most_common(3)),
            "TAB file": ", ".join(f"{k} {v}" for k, v in sorted(collections.Counter(
                tab[i].tab_file for i in ids[s]).items())),
            "characters (median / p90)": f"{lens[len(lens) // 2]} / {lens[int(len(lens) * 0.9)]}",
        })
    for k in rows[0]:
        L.append(f"| {k} | {rows[0][k]} | {rows[1][k]} |")

    # ---------------------------------------------------------------------------- recall
    L += ["", "## Recall, by TAB family — comparable across the splits", "",
          "Conditioned on gold entities, so it does not move with the base rate.  `any` = overlapped by some",
          "candidate; `family` = overlapped by one the pipeline also filed under an acceptable family.", "",
          "| TAB family | gold build | gold pool | any build | any pool | Δ any | family build | family pool | Δ family |",
          "|---|---|---|---|---|---|---|---|---|"]
    fam_b, fam_p = cnt["r1-build"][0], cnt["r1-pool"][0]
    for f in sorted(set(fam_b) | set(fam_p), key=lambda f: -(fam_p.get(f, [0])[0] + fam_b.get(f, [0])[0])):
        nb, ob, rb = fam_b.get(f, [0, 0, 0])
        np_, op, rp = fam_p.get(f, [0, 0, 0])
        if not nb or not np_:
            L.append(f"| {f} | {nb or '—'} | {np_ or '—'} | — | — | — | — | — | only one split |")
            continue
        L.append(f"| {f} | {nb} | {np_} | {ob / nb:.2f} | {op / np_:.2f} | {op / np_ - ob / nb:+.2f} "
                 f"| {rb / nb:.2f} | {rp / np_:.2f} | {rp / np_ - rb / nb:+.2f} |")

    # ---------------------------------------------------------------------------- precision
    L += ["", "## Precision on the Art. 9 families — **not** comparable where the base rate moved", "",
          "`base rate` is gold entities of that family per document.  Where the ratio is far from 1, the",
          "precision columns beside it are measuring the rarity of the family as much as the pipeline.", "",
          "| family | assigned build | assigned pool | base rate build | base rate pool | ratio "
          "| precision build | precision pool | Δ | reading |", "|---|---|---|---|---|---|---|---|---|---|"]
    a_b, a_p = cnt["r1-build"][1], cnt["r1-pool"][1]
    for f in ART9:
        nb, hb, _ = a_b.get(f, [0, 0, 0])
        np_, hp, _ = a_p.get(f, [0, 0, 0])
        if not nb or not np_:
            continue
        gb = sum(len(tab[i].entities_of(f)) for i in ids["r1-build"]) / ndoc["r1-build"]
        gp = sum(len(tab[i].entities_of(f)) for i in ids["r1-pool"]) / ndoc["r1-pool"]
        ratio = gp / gb if gb else float("nan")
        read = ("base rate held, so Δ is the pipeline" if 0.8 <= ratio <= 1.25 else
                f"base rate moved {ratio:.2f}×, Δ not attributable")
        L.append(f"| {f} | {nb} | {np_} | {gb:.2f} | {gp:.2f} | {ratio:.2f}× "
                 f"| {hb / nb:.2f} | {hp / np_:.2f} | {hp / np_ - hb / nb:+.2f} | {read} |")

    # ---------------------------------------------------------------------------- values
    L += ["", "## Where HEALTH values land, and OOV", "",
          "The check that the lattice does not degenerate out of sample: if the pipeline stopped resolving to",
          "ICD blocks it would fall back on chapters and on `icd:ANY`, which hides without discriminating.", "",
          "| HEALTH value level | build | pool |", "|---|---|---|"]
    lv = {}
    for s in SPLITS:
        lv[s] = collections.Counter(
            "OOV" if not it.get("value") else "a health matter (ANY)" if it["value"] == "icd:ANY"
            else "chapter" if it["value"].startswith("icd:CH") else "block"
            for d in docs[s] for it in d["items"] if it["family"] == "HEALTH")
    for level in ("block", "chapter", "a health matter (ANY)", "OOV"):
        cells = []
        for s in SPLITS:
            t = sum(lv[s].values())
            cells.append(f"{lv[s][level]} ({pct(lv[s][level] / t)})" if t else "—")
        L.append(f"| {level} | {cells[0]} | {cells[1]} |")

    L += ["", "| family | OOV build | OOV pool | Δ |", "|---|---|---|---|"]
    o_b, o_p = cnt["r1-build"][2], cnt["r1-pool"][2]
    for f in sorted(set(o_b) | set(o_p), key=lambda f: -o_p.get(f, [0, 0])[1]):
        ob, tb = o_b.get(f, [0, 0])
        op, tp = o_p.get(f, [0, 0])
        if not tb or not tp:
            continue
        L.append(f"| {f} | {ob / tb:.2f} | {op / tp:.2f} | {op / tp - ob / tb:+.2f} |")

    L += ["", "Neither column above is a measurement of the released text: those are the normalisation inputs,",
          "before the mechanism, the gate or any adversary.", ""]
    body, facts = render_section()
    L += body
    L += ["", "Nothing here is a certified-risk figure: no adversary has read these releases.  The risk reading",
          "is E2/E3, which attacks them.", ""]

    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    # Machine-readable beside the prose, so paper_tables.py can quote these numbers instead of carrying its
    # own copy of them — the rule every other figure in runs/rtg/paper already follows.
    facts["documents"] = {s: ndoc[s] for s in SPLITS}
    jpath = Path(args.out).with_suffix(".json")
    jpath.write_text(json.dumps(facts, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[pool_shift] → {args.out}")
    print(f"[pool_shift] → {jpath}")


if __name__ == "__main__":
    main()
