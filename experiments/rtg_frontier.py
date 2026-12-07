"""M1: how much protection RTG buys at no cost, on an axis the ρ guarantee never covered.

The cost gap against Det-OPT is an integrality gap — same objective, strictly larger feasible set — so its
only empirical content is its size, and a reviewer is right to discount it.  This script reports something
that is not a relaxation artifact.

Bayes vulnerability V = Σ_r max_v π(v) q(r|v) is the average success of a mechanism-aware guesser.  The RTG
guarantee bounds the *worst-case* posterior and leaves V free, and RTG spends that slack: it loses to
Det-OPT on V in 46 of the 82 certified cells of the two ρ sweeps.  ``rtg.rtg.build_lp_vuln`` caps V inside
the LP (linear, one auxiliary variable per node).  For a deterministic g there is nothing to cap —
V = Σ_r max_{v ∈ g⁻¹(r)} π(v) is pinned by the partition — so the deterministic class holds isolated points
where RTG holds a frontier.

Per (family, ρ), with both rows at the posterior Det-OPT achieves:

    V_det, cost_det     the certified optimal deterministic point
    V_free              RTG with no cap: cheaper, usually *more* vulnerable
    V_eq                the smallest cap RTG can meet while its cost stays ≤ cost_det

``V_eq`` is the number with no trade-off left in it: at the same posterior and no worse utility, RTG is
that much less vulnerable, and Det-OPT demonstrably cannot be — it is already optimal for its class.

    python experiments/rtg_frontier.py --dataset adult
    python experiments/rtg_frontier.py --dataset tab

Output: runs/rtg/e1/rtg_frontier[_<dataset>].md and .json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from rtg.compare import rho_at, compare, gains, reportable_lattices  # noqa: E402
from rtg.rtg import solve_rtg  # noqa: E402

OUT = ROOT / "runs" / "rtg" / "e1"


def min_cap_at_no_extra_cost(lat, pr, rho, cost_budget, v_hi, iters=14):
    """Bisect the vulnerability cap for the smallest V whose optimal cost is still ≤ ``cost_budget``.

    The optimal cost is non-decreasing as the cap tightens (a tighter cap shrinks the feasible set), which
    is what makes a bisection valid here.
    """
    def feasible_at(cap):
        m = solve_rtg(lat, pr, rho, vuln_cap=cap)
        if m.status != "ok":
            return None
        g = gains(m, lat, pr)
        if g["bayes_vulnerability"] > cap + 1e-7:
            return None
        return g if g["cost"] <= cost_budget + 1e-9 else False

    top = feasible_at(v_hi)
    if not top:
        return None, None                   # cannot even match Det-OPT's own V within its cost
    lo, hi, best = 0.0, v_hi, top
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        got = feasible_at(mid)
        if got:
            hi, best = mid, got
        else:
            lo = mid
    return hi, best


def build_report(rows, label):
    """The .md text for ``rows``.  Separate from the solving so a wording change needs no re-solve."""
    ok = [r for r in rows if r["v_drop"] is not None]
    # The bisection drives the capped cost *up* to cost_det, so cost_eq ≈ cost_det by construction and
    # whether it lands 1e-6 either side of it is HiGHS slack, not a saving.  The claim therefore rests on
    # the V drop alone, with the cost reported as "no worse"; CHEAP_TOL marks the few cells where the
    # capped mechanism happens to be materially cheaper as well.
    CHEAP_TOL = 1e-4
    strict = [r for r in ok if r["v_drop"] > 1e-6]
    cheaper = [r for r in strict if r["cost_eq"] < r["cost_det"] - CHEAP_TOL]
    lines = [f"# Protection bought at no utility cost — {label}", "",
             "Both rows at the posterior Det-OPT achieves; Det-OPT certified optimal for its class.  "
             "`V` is Bayes vulnerability Σ_r max_v π(v)q(r|v).  `V at cost ≤ det` is the smallest V an RTG "
             "mechanism can meet while its expected cost stays no worse than Det-OPT's — so the drop is "
             "paid for by nothing, and Det-OPT cannot follow because it is already optimal for its class.",
             "",
             f"{len(ok)} of {len(rows)} cells admit such a mechanism; in **{len(strict)}** of them the cap "
             f"is strictly tighter than Det-OPT's own V at no extra cost.  The remaining "
             f"{len(ok) - len(strict)} sit at the V their ρ already forces, so there is nothing to buy.  "
             f"The capped cost equals the Det-OPT budget to within solver slack by construction; in "
             f"{len(cheaper)} cells it is also materially cheaper (by more than {CHEAP_TOL:g}), and the "
             f"free-RTG cost gain is the separate `rtg_gains` table.", "",
             "| family | room | cost det | cost of capped RTG | V det | V RTG free | "
             "**V at cost ≤ det** | drop |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        def f(x, n=3):
            return "—" if x is None else f"{x:.{n}f}"
        lines.append(f"| {r['family']} | {r['room']} | {r['cost_det']:.3f} | {f(r['cost_eq'])} | "
                     f"{r['v_det']:.3f} | {r['v_free']:.3f} | **{f(r['v_eq'])}** | {f(r['v_drop'])} |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="adult", choices=["tab", "adult", "r2"])
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--raw", default="data/adult/raw")
    ap.add_argument("--rooms", default="0.02,0.05,0.1,0.2,0.35,0.5,0.7")
    ap.add_argument("--families", default=None)
    ap.add_argument("--time-limit", type=float, default=240.0)
    ap.add_argument("--out", default=None,
                    help="basename under runs/rtg/e1 (default: rtg_frontier[_<dataset>]).  Re-running one "
                         "family into its own file and merging beats re-solving the sweep: a lattice "
                         "change usually touches one family, and DATETIME alone costs hours here.")
    ap.add_argument("--from-json", action="store_true",
                    help="rewrite the .md from the saved rows instead of re-solving")
    args = ap.parse_args()

    base = args.out or ("rtg_frontier" if args.dataset == "tab" else f"rtg_frontier_{args.dataset}")
    if args.from_json:
        saved = json.loads((OUT / f"{base}.json").read_text(encoding="utf-8"))
        if args.dataset == "tab":
            label = f"TAB/ECHR, {args.instance}"
        elif args.dataset == "r2":
            label = "DB-Bio (R2), r2-build"
        else:                                  # the header carries the row count, so read the data
            from rtg.data.adult import load_adult
            label = f"UCI Adult, {len(load_adult(args.raw)['occupation']):,} rows"
        text = "\n".join(build_report(saved, label))
        (OUT / f"{base}.md").write_text(text, encoding="utf-8")
        print(text)
        return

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

    # an explicit --families list is honoured as given; the default drops the degenerate ones
    fams = ([f.strip() for f in args.families.split(",")] if args.families
            else reportable_lattices(lat_all)[0])
    rooms = [float(x) for x in args.rooms.split(",")]
    rows = []
    for fam in fams:
        lat, pr = lat_all[fam], priors[fam]
        sparse = len(lat.nodes) > 600
        for room in rooms:
            c = compare(lat, pr, rho_at(pr, room), family=fam, sparse=sparse,
                        time_limit=args.time_limit)
            if not c.certified:
                print(f"  {fam:12s} room={room:<5} DROPPED: {c.status}", flush=True)
                continue
            d = gains(c.det_mech, lat, pr)
            free = gains(c.rtg_mech, lat, pr)
            v_eq, at_eq = min_cap_at_no_extra_cost(lat, pr, c.rho, d["cost"],
                                                   d["bayes_vulnerability"])
            row = {"family": fam, "room": room, "beta": c.rho, "posterior": c.det_post,
                   "cost_det": d["cost"], "v_det": d["bayes_vulnerability"],
                   "cost_free": free["cost"], "v_free": free["bayes_vulnerability"],
                   "v_eq": v_eq, "cost_eq": None if at_eq is None else at_eq["cost"],
                   "v_drop": None if v_eq is None else d["bayes_vulnerability"] - v_eq}
            rows.append(row)
            drop = "—" if row["v_drop"] is None else f"{row['v_drop']:+.3f}"
            print(f"  {fam:12s} room={room:<5} V det {d['bayes_vulnerability']:.3f} free "
                  f"{free['bayes_vulnerability']:.3f} → at cost ≤ det: {('—' if v_eq is None else f'{v_eq:.3f}')}"
                  f"  drop {drop}", flush=True)

    lines = build_report(rows, label)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{base}.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / f"{base}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
