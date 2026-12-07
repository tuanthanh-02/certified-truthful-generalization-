"""Tier A: RTG against ℓ-diversity, t-closeness and β-likeness, each read at the posterior it achieves.

Every baseline is the *cheapest* deterministic generalization satisfying its own model on this lattice
(MILP, certified against the dual bound where the solver closes the gap), so none of them is a straw man.
Then, and only then, RTG is solved at the posterior that baseline attains:

    cost(RTG @ p(b)) ≤ cost(Det-OPT @ p(b)) ≤ cost(b)

The comparison is **never** made at a shared ρ, because none of these three models bounds max P(v|r): a
classical partition can be cheaper than Det-OPT at the same ρ while leaking more, and reading it at a
nominal ρ would credit it with a guarantee it never had.  ``rtg/tests/test_classical.py`` pins both the
inequality and that failure mode.

    python experiments/tier_a.py --dataset adult
    python experiments/tier_a.py --dataset tab

Output: runs/rtg/e1/tier_a[_<dataset>].md and .json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from rtg.classical import CITATION, PARAM_NAME, solve_classical  # noqa: E402
from rtg.compare import gains, reportable_lattices  # noqa: E402
from rtg.rtg import feasible_thresholds, solve_rtg  # noqa: E402

OUT = ROOT / "runs" / "rtg" / "e1"
GRID = [("ldiversity", 2.0), ("ldiversity", 3.0), ("ldiversity", 5.0),
        ("tcloseness", 0.2), ("tcloseness", 0.5), ("tcloseness", 0.8),
        ("blikeness", 0.5), ("blikeness", 1.0), ("blikeness", 2.0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="adult", choices=["tab", "adult", "r2"])
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--raw", default="data/adult/raw")
    ap.add_argument("--families", default=None)
    ap.add_argument("--time-limit", type=float, default=240.0)
    ap.add_argument("--max-values", type=int, default=600,
                    help="skip a family larger than this: the ℓ-diversity and t-closeness MILPs add one "
                         "binary per node, and an uncertified row is worth less than an honest skip")
    args = ap.parse_args()

    if args.dataset == "adult":
        from rtg.data.adult import SENSITIVE, adult_lattice, empirical_prior, load_adult
        data = load_adult(args.raw)
        lat_all = {c: adult_lattice(c) for c in SENSITIVE}
        priors = {c: empirical_prior(data[c], lat_all[c]) for c in SENSITIVE}
        label = f"UCI Adult, {len(data['occupation']):,} rows"
    elif args.dataset == "r2":
        from a3plus import lattices_of
        inst = args.instance if args.instance.startswith("r2-") else "r2-build"
        lat_all, priors = lattices_of(inst)
        label = f"DB-Bio (R2), {inst}"
    else:
        from a3plus import lattices_of
        lat_all, priors = lattices_of(args.instance)
        label = f"TAB/ECHR, {args.instance}"

    fams = ([f.strip() for f in args.families.split(",")] if args.families
            else reportable_lattices(lat_all)[0])
    rows, skipped = [], []
    for fam in fams:
        lat, pr = lat_all[fam], priors[fam]
        if len(lat.values) > args.max_values:
            skipped.append(f"{fam} (|V| = {len(lat.values):,})")
            print(f"  {fam:14s} SKIPPED: |V| = {len(lat.values):,} > {args.max_values}", flush=True)
            continue
        bmin = feasible_thresholds(pr)["beta_min"]
        for model, param in GRID:
            b = solve_classical(lat, pr, model, param, family=fam, time_limit=args.time_limit)
            rec = {"family": fam, "model": model, "param": param, "beta_min": float(bmin),
                   "status": b.status, "certified": b.certified, "cost": b.cost,
                   "posterior": b.posterior, "seconds": round(b.seconds, 1)}
            if b.mech is None:
                rows.append(rec)
                print(f"  {fam:14s} {model}({param}) -> {b.status}", flush=True)
                continue
            p_b = max(b.posterior, bmin)
            rtg = solve_rtg(lat, pr, p_b)
            gb, gr = gains(b.mech, lat, pr), gains(rtg, lat, pr)
            top_cost = lat.cost[lat.top]
            rec.update({"rtg_beta": p_b, "rtg_cost": rtg.expected_cost(),
                        # posterior 1 makes the comparison vacuous: identity matches such a baseline at
                        # cost 0, so these rows are marked † and left out of the win count (design.md
                        # Table 1 already requires this).  A baseline forced to ⊤ is a different thing —
                        # a real and interesting loss for the classical class — so it is counted.
                        "vacuous": bool(b.posterior >= 1.0 - 1e-9),
                        "base_is_top": bool(abs(b.cost - top_cost) < 1e-9),
                        "rtg_is_top": bool(abs(rtg.expected_cost() - top_cost) < 1e-9),
                        "rtg_posterior": rtg.max_value_posterior(),
                        "base_suppressed": gb["suppressed"], "rtg_suppressed": gr["suppressed"],
                        "base_mi": gb["mutual_information"], "rtg_mi": gr["mutual_information"],
                        "base_v": gb["bayes_vulnerability"], "rtg_v": gr["bayes_vulnerability"],
                        "saved": b.cost - rtg.expected_cost()})
            rows.append(rec)
            print(f"  {fam:14s} {model}({param}): posterior {b.posterior:.4f}  cost {b.cost:.3f} "
                  f"-> RTG {rtg.expected_cost():.3f}  saved {rec['saved']:+.3f}"
                  f"{'' if b.certified else '  [UNCERTIFIED]'}", flush=True)

    ok = [r for r in rows if r.get("rtg_cost") is not None]
    cert = [r for r in ok if r["certified"]]
    vac = [r for r in cert if r["vacuous"]]
    live = [r for r in cert if not r["vacuous"]]
    wins = [r for r in live if r["saved"] > 1e-9]
    ties = [r for r in live if abs(r["saved"]) <= 1e-9]
    losses = [r for r in live if r["saved"] < -1e-9]
    mute = [r for r in live if r["base_is_top"] and not r["rtg_is_top"]]
    lines = [f"# Tier A — RTG against the classical models, each at its own posterior — {label}", "",
             "Each baseline is the **cheapest** deterministic generalization satisfying its own model on "
             "this lattice (MILP; a row is marked uncertified when the solver did not close the dual gap), "
             "so none is a straw man — `rtg/tests/test_classical.py` checks the MILP against exhaustive "
             "enumeration.  RTG is then solved at `ρ = max(posterior the baseline achieves, ρ_min)`, never "
             "at a shared ρ: none of the three models bounds max P(v|r), so a classical partition can be "
             "cheaper than Det-OPT at the same ρ while leaking more.", "",
             "t-closeness is the **variational-distance** definition, under which the constraint on a "
             "partition is exactly `class mass ≥ 1 − t` (derived and tested in `rtg/classical.py`); the "
             "EMD definition does not reduce this way and is not what is reported here.  β-likeness's "
             "`β_L` is **multiplicative** — P(v|r) ≤ (1+β_L)π(v) — a different quantity from this "
             "project's additive ρ of the same letter.", "",
             f"{len(cert)} of {len(ok)} solved cells are certified optimal for their class.  "
             f"{len(vac)} are marked † — the baseline achieves posterior 1, where identity matches it at "
             f"cost 0 and the comparison says nothing — and are excluded.  Of the {len(live)} that remain, "
             f"RTG is strictly cheaper in **{len(wins)}**, ties in {len(ties)} and loses in {len(losses)}.  "
             f"In **{len(mute)}** of them the baseline is driven all the way to ⊤ — it publishes nothing — "
             f"while RTG still releases something at the same posterior; that, not the size of the cost "
             f"gap, is the comparison worth making.", "",
             "| family | model | param | cite | posterior achieved | ρ used for RTG | cost base → RTG | "
             "saved | suppressed base → RTG | MI base → RTG |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("rtg_cost") is None:
            lines.append(f"| {r['family']} | {r['model']} | {PARAM_NAME[r['model']]} = {r['param']:g} | "
                         f"`{CITATION[r['model']]}` | — | — | {r['status']} | — | — | — |")
            continue
        mark = ("" if r["certified"] else " ⚠") + (" †" if r["vacuous"] else "")
        note = " (⊤)" if r["base_is_top"] else ""
        lines.append(f"| {r['family']} | {r['model']} | {PARAM_NAME[r['model']]} = {r['param']:g} | "
                     f"`{CITATION[r['model']]}` | {r['posterior']:.4f}{mark} | {r['rtg_beta']:.4f} | "
                     f"{r['cost']:.3f}{note} → **{r['rtg_cost']:.3f}** | **{r['saved']:+.3f}** | "
                     f"{r['base_suppressed']:.1%} → {r['rtg_suppressed']:.1%} | "
                     f"{r['base_mi']:.3f} → {r['rtg_mi']:.3f} |")
    lines += ["", "† = the baseline achieves posterior 1, so identity matches it at cost 0 and the row "
                  "carries no information; (⊤) = the baseline is the top node, i.e. it publishes nothing."]
    if skipped:
        lines += ["", "**Families skipped** (the ℓ-diversity and t-closeness MILPs add one binary per "
                      "node, and an uncertified row is worth less than an honest skip): " +
                  ", ".join(skipped) + "."]
    OUT.mkdir(parents=True, exist_ok=True)
    base = "tier_a" if args.dataset == "tab" else f"tier_a_{args.dataset}"
    (OUT / f"{base}.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / f"{base}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
