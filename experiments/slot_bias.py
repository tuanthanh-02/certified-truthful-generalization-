"""Is P's slot sample comparable to the free members' entity set?  Measured, before P joins the ensemble.

§4.7 defines the certifying ensemble as `L = max{A2 on P, A1 on S, A3⁺, Bayes}`, and `max` only means
something if every row estimates the same quantity.  It does not, yet:

* the free members (`A3⁺`, `BayesRealised`) are scored by ``node_losses`` over **every** entity of a
  document — on build about 63 per document, of which DATETIME and ORG are most;
* `P` is asked about **`slots_of`'s k = 8 slots**, which is not a uniform sample.  It keeps only spans the
  mechanism actually *changed* (``original != surface``) and then round-robins over families on purpose, so
  that a document's commonest two families do not take the whole sample.

Those two choices pull in opposite directions.  Round-robin over-weights the rare Art. 9 families, where P
recovers far more (ETHNIC 73%, POLITICS 49% against DATETIME 16%), which pushes a row built on slots **up**.
Dropping unchanged spans removes entities released at their own value, whose release-attributable loss is by
definition large, which pushes it **down**.  Neither is an argument; the net is a number.

This script measures it with the adversary held fixed: `A3⁺` is scored twice at each λ, once over all
entities and once over P's slots alone.  Same model, same scorer, same metric — so the difference is the
sampling and nothing else.  Run before deciding how P enters the ensemble; `rtg/crc.py` already has
``crc_select_groupwise``, which is one of the ways out if the gap is large.

    python experiments/slot_bias.py --instance r1-build
"""
import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from a3plus import lattices_of, load_pairs  # noqa: E402
from render_run import RUNS as RENDER  # noqa: E402
from rtg.text.adversaries import A3Plus, slots_of, split_docs  # noqa: E402
from rtg.text.score import Scorer  # noqa: E402

POINTS = [1, 2, 3, 4, 5, 6, 7, 8, 9]


def edits_by_doc(path):
    from types import SimpleNamespace

    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[r["doc_id"]] = [SimpleNamespace(**e) for e in r["edits"]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rho", "--beta", dest="rho", type=float, default=0.5)
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--holdout", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--metric", default="release")
    ap.add_argument("--points", default=None)
    args = ap.parse_args()

    out_dir = RENDER / args.instance
    lam_dir = out_dir / "lambda"
    lattices, _priors = lattices_of(args.instance)
    scorer = Scorer(lattices=lattices, instance=args.instance, out_dir=None)
    pts = [int(x) for x in args.points.split(",")] if args.points else POINTS
    paths = {k: lam_dir / f"edits.lam{k}.beta{args.rho}.omega{args.omega}.jsonl" for k in pts}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit("missing edit files (run render.sh with LAMBDA=1):\n  " + "\n  ".join(missing))

    rows, fam_rows, fam_delta = [], {}, {}
    for k in pts:
        pairs = load_pairs(paths[k], lattices)
        docs_all = sorted({d for _f, d, _v, _r in pairs})
        train, test = split_docs(docs_all, args.holdout, args.seed)
        a3 = A3Plus(lattices).fit([p for p in pairs if p[1] in set(train)], docs=train)

        # P's questions, rebuilt exactly as attack_paid builds them
        slots = {d: slots_of(es, k=args.k, seed=args.seed, doc_id=d)
                 for d, es in edits_by_doc(paths[k]).items()}
        # A slot is one *mention*; the free members are scored over *entities* — one pair per
        # (document, family, value), released at the finest node any mention shows, with redacted spans
        # and unknown nodes dropped (``load_pairs``'s docstring).  So a slot is mapped to its entity and
        # the entity's own pair is used: that removes the mention/entity mismatch (ORG repeats 5.72
        # mentions per entity) and the redacted slots in one step, instead of scoring P's questions on a
        # path of their own.
        by_entity = {(f, d, v): (f, d, v, r) for f, d, v, r in pairs}
        val_of = {}
        for d, es in edits_by_doc(paths[k]).items():
            for e in es:
                val_of[(d, getattr(e, "surface", ""), getattr(e, "original", ""))] = getattr(e, "value", "")
        slot_pairs, dropped = [], collections.Counter()
        seen_ent = set()
        for d, sl in slots.items():
            for s in sl:
                v = val_of.get((d, s.released, s.original), "")
                if not v:
                    dropped["slot carries no value (redacted, or a lister span)"] += 1
                    continue
                key = (s.family, d, v)
                if key not in by_entity:
                    dropped["entity not in load_pairs (redacted or unknown node)"] += 1
                    continue
                if key in seen_ent:
                    dropped["second mention of an entity already counted"] += 1
                    continue
                seen_ent.add(key)
                slot_pairs.append(by_entity[key])

        l_all = a3.losses(pairs, scorer, docs=test, metric=args.metric)
        l_slot = a3.losses(slot_pairs, scorer, docs=test, metric=args.metric)
        common = sorted(set(l_all) & set(l_slot))
        rows.append({
            "lam": k,
            "slots_dropped": dict(dropped),
            "entities_all": sum(1 for p in pairs if p[1] in set(test)),
            "entities_slots": sum(1 for p in slot_pairs if p[1] in set(test)),
            "docs": len(common),
            "mean_all": statistics.fmean(l_all[d] for d in common) if common else float("nan"),
            "mean_slots": statistics.fmean(l_slot[d] for d in common) if common else float("nan"),
        })
        if k == 6:
            for name, ps in (("all", pairs), ("slots", slot_pairs)):
                c = collections.Counter(p[0] for p in ps if p[1] in set(test))
                t = sum(c.values())
                fam_rows[name] = {f: n / t for f, n in c.items()}
            # Within a family, does the slot sample still differ?  Family stratification disappears if the
            # certificate is per family, but "changed spans only" does not: an entity released at its own
            # value is never asked about, and its release-attributable loss is by construction large.  This
            # is the residual that decides whether a per-family ensemble is sound.
            fams = sorted({p[0] for p in pairs})
            for f in fams:
                pa = [p for p in pairs if p[0] == f]
                psl = [p for p in slot_pairs if p[0] == f]
                if not pa or not psl:
                    continue
                la = a3.losses(pa, scorer, docs=test, metric=args.metric)
                ls = a3.losses(psl, scorer, docs=test, metric=args.metric)
                com = sorted(set(la) & set(ls))
                if not com:
                    continue
                fam_delta[f] = {
                    "entities_all": sum(1 for p in pa if p[1] in set(test)),
                    "entities_slots": sum(1 for p in psl if p[1] in set(test)),
                    "docs": len(com),
                    "mean_all": statistics.fmean(la[d] for d in com),
                    "mean_slots": statistics.fmean(ls[d] for d in com),
                }

    L = [f"# Is P's slot sample comparable to the free members' entity set? — {args.instance}, "
         f"ρ = {args.rho}, metric `{args.metric}`", "",
         "`A3⁺` scored twice at each λ: once over every entity, once over `slots_of`'s k = "
         f"{args.k} slots alone. The adversary, the scorer and the metric are identical, so the difference "
         "is the sampling.", "",
         "| λ | documents | entities (all) | entities (slots) | mean loss (all) | mean loss (slots) | Δ |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['lam']} | {r['docs']} | {r['entities_all']:,} | {r['entities_slots']:,} "
                 f"| {r['mean_all']:.4f} | {r['mean_slots']:.4f} | "
                 f"{r['mean_slots'] - r['mean_all']:+.4f} |")
    L += [""]
    for r in rows:
        if r["slots_dropped"]:
            L.append(f"λ{r['lam']}: slots not scoreable as entities — "
                     + ", ".join(f"{v} {kk}" for kk, v in sorted(r["slots_dropped"].items())) + ".")
    worst = max(rows, key=lambda r: abs(r["mean_slots"] - r["mean_all"]))
    L += ["", f"Largest gap: **{worst['mean_slots'] - worst['mean_all']:+.4f}** at λ{worst['lam']} "
              f"({worst['mean_all']:.4f} → {worst['mean_slots']:.4f}).", ""]
    if fam_rows:
        fams = sorted(set(fam_rows["all"]) | set(fam_rows["slots"]))
        L += ["## Family composition at λ6 — why the two sets differ", "",
              "| family | share of all entities | share of P's slots |", "|---|---|---|"]
        for f in sorted(fams, key=lambda f: -fam_rows["all"].get(f, 0)):
            L.append(f"| {f} | {fam_rows['all'].get(f, 0):.1%} | {fam_rows['slots'].get(f, 0):.1%} |")
        L += [""]
    if fam_delta:
        L += ["## Within one family, at λ6 — the residual after family composition is removed", "",
              "If a per-family certificate is used, the composition above stops mattering. What does not "
              "stop mattering is that P is only ever asked about spans the mechanism **changed**.", "",
              "| family | entities (all) | entities (slots) | mean loss (all) | mean loss (slots) | Δ |",
              "|---|---|---|---|---|---|"]
        for f, d in sorted(fam_delta.items(), key=lambda kv: -kv[1]["entities_all"]):
            L.append(f"| {f} | {d['entities_all']:,} | {d['entities_slots']:,} | {d['mean_all']:.4f} "
                     f"| {d['mean_slots']:.4f} | {d['mean_slots'] - d['mean_all']:+.4f} |")
        w = max(fam_delta.items(), key=lambda kv: abs(kv[1]["mean_slots"] - kv[1]["mean_all"]))
        L += ["", f"Largest within-family gap: **{w[1]['mean_slots'] - w[1]['mean_all']:+.4f}** on {w[0]}. "
                  f"A per-family ensemble is sound only to the extent these are small; where one is large, "
                  f"P's row for that family still estimates a different quantity from the free members'.",
              ""]
    L += ["**How to read it.** A gap near zero would mean P's row may join the ensemble as it is. A large "
          "one means `max` would be taken over rows estimating different quantities, and the ensemble has "
          "to be rebuilt per family (`rtg.crc.crc_select_groupwise`) or restricted to the slots — either "
          "of which moves the frozen α grid and the E0 row 6 rate, because both were derived from the "
          "all-entity rows. That is a pre-registration decision, not a coding one.", ""]
    text = "\n".join(L) + "\n"
    (out_dir / "slot_bias.md").write_text(text, encoding="utf-8")
    (out_dir / "slot_bias.json").write_text(
        json.dumps({"metric": args.metric, "k": args.k, "rows": rows,
                    "family_share_lam6": fam_rows, "within_family_lam6": fam_delta}, indent=1) + "\n", encoding="utf-8")
    print(text)
    print(f"[slot_bias] → {out_dir / 'slot_bias.md'}")


if __name__ == "__main__":
    main()
