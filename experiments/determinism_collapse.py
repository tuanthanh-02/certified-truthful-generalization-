"""Where the deterministic class is *empty of useful mechanisms* — not merely more expensive.

The RTG-vs-Det-OPT cost gap is an integrality gap: RTG is the LP, Det-OPT the same LP with binary
variables, so cost(RTG) ≤ cost(Det-OPT) holds by construction and the only empirical content is its
size.  This script measures something that is not a relaxation artifact.

For a deterministic truthful g the posterior is pinned by the partition:

    P(v | g(v)) = π(v) / mass(g⁻¹(g(v)))

so meeting max_v P(v|r) ≤ ρ forces the group holding the heaviest value v* to carry
mass ≥ π(v*)/ρ = ρ_min/ρ.  At ρ = ρ_min that is mass ≥ 1: the only feasible deterministic mechanism is
the trivial one, g ≡ ⊤, which releases zero bits.  Randomization has no such collapse — it can split a
heavy value's mass across nodes instead of merging the nodes.

So define, per family:

    ρ_min    = max π, the feasibility floor for *any* mechanism
    ρ*_det   = the smallest ρ at which Det-OPT releases a non-trivial mechanism (I(V;R) > 0)
    ρ*_rtg   = the same for RTG

and the claim to test is that [ρ_min, ρ*_det) is a wide interval on which every deterministic truthful
mechanism — hence ℓ-diversity, t-closeness and β-likeness too, which are conditions satisfied by
deterministic partitions — carries no information at all, while RTG does.

    python experiments/determinism_collapse.py --dataset tab
    python experiments/determinism_collapse.py --dataset adult
    python experiments/determinism_collapse.py --dataset r2

Output: runs/rtg/e1/determinism_collapse[_<dataset>].md and .json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from rtg.compare import rho_at, gains, reportable  # noqa: E402
from rtg.rtg import feasible_thresholds, solve_rtg  # noqa: E402

OUT = ROOT / "runs" / "rtg" / "e1"
EPS = 1e-6          # bits below which a release is "says nothing"


def det_at(lat, pr, rho, time_limit):
    """Det-OPT at ρ, or None when the MILP proves nothing in the budget."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    from rtg.rtg import build_lp, build_lp_sparse, deterministic_mechanism

    build = build_lp_sparse if len(lat.nodes) > 600 else build_lp
    lp = build(lat, pr, rho)
    cons = [LinearConstraint(lp.A_eq, lp.b_eq, lp.b_eq)]
    if lp.A_ub.shape[0]:
        cons.append(LinearConstraint(lp.A_ub, -np.inf, lp.b_ub))
    integrality = np.zeros(lp.c.shape[0])
    integrality[:len(lp.pairs)] = 1
    res = milp(lp.c, constraints=cons, integrality=integrality, bounds=Bounds(0, 1),
               options={"time_limit": time_limit})
    if res.x is None:
        return None
    g = {}
    for k, (v, r) in enumerate(lp.pairs):
        if res.x[k] > 0.5:
            g.setdefault(v, r)
    if len(g) != len(lat.values):
        return None
    return deterministic_mechanism(lat, pr, g, name=f"DetOPT({rho:.4f})")


def smallest_informative_room(lat, pr, solve, iters, time_limit):
    """Bisect room ∈ [0, 1] for the smallest ρ whose mechanism carries any information."""
    def informative(room):
        m = solve(lat, pr, rho_at(pr, room), time_limit)
        if m is None:
            return None
        # bool(): the priors are numpy scalars, so the comparison yields np.bool_ and
        # ``np.True_ is not True`` — which silently aborted the first run of this script
        return bool(gains(m, lat, pr)["mutual_information"] > EPS)

    if informative(1.0) is not True:
        return None, None            # no ρ in range makes this class informative at all
    lo, hi = 0.0, 1.0
    if informative(0.0) is True:
        return 0.0, rho_at(pr, 0.0)  # informative already at ρ_min, no collapse
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok = informative(mid)
        if ok is None:                 # unsolved: treat as uninformative, the conservative direction
            lo = mid
        elif ok:
            hi = mid
        else:
            lo = mid
    return hi, rho_at(pr, hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="tab", choices=["tab", "adult", "r2"])
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--raw", default="data/adult/raw")
    ap.add_argument("--families", default=None)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--time-limit", type=float, default=120.0)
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

    # an explicit --families list is honoured as given; the default drops the degenerate ones
    fams = ([f.strip() for f in args.families.split(",")] if args.families
            else reportable(sorted(lat_all)))
    rows = []
    for fam in fams:
        lat, pr = lat_all[fam], priors[fam]
        bmin = feasible_thresholds(pr)["beta_min"]
        r_det, b_det = smallest_informative_room(
            lat, pr, lambda l, p, b, t: det_at(l, p, b, t), args.iters, args.time_limit)
        r_rtg, b_rtg = smallest_informative_room(
            lat, pr, lambda l, p, b, _t: solve_rtg(l, p, b), args.iters, args.time_limit)
        row = {"family": fam, "nvals": len(lat.values), "beta_min": bmin,
               "room_det": r_det, "rho_det": b_det, "room_rtg": r_rtg, "rho_rtg": b_rtg,
               "width_room": (None if r_det is None or r_rtg is None else r_det - r_rtg)}
        rows.append(row)
        print(f"  {fam:12s} |V|={len(lat.values):<5} rho_min={bmin:.4f}  "
              f"det informative from room {r_det}  rtg from room {r_rtg}  "
              f"width={row['width_room']}", flush=True)

    lines = [f"# Where determinism carries no information at all — {label}", "",
             "`ρ_min = max π` is the feasibility floor for any mechanism.  `ρ*` is the smallest ρ at which "
             "that class releases more than zero bits; `room` places ρ that fraction of the way from ρ_min "
             "to 1.  The interval between the two `room` columns is where **every** deterministic truthful "
             "mechanism — so ℓ-diversity, t-closeness and β-likeness too — says nothing, and RTG does not.",
             "",
             "| family | \\|V\\| | ρ_min | Det-OPT informative from | RTG informative from | gap (room) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        def f(x, n=4):
            return "—" if x is None else f"{x:.{n}f}"
        lines.append(f"| {r['family']} | {r['nvals']:,} | {r['beta_min']:.4f} | "
                     f"room {f(r['room_det'], 3)} (ρ={f(r['rho_det'])}) | "
                     f"room {f(r['room_rtg'], 3)} (ρ={f(r['rho_rtg'])}) | "
                     f"**{f(r['width_room'], 3)}** |")
    OUT.mkdir(parents=True, exist_ok=True)
    base = "determinism_collapse" if args.dataset == "tab" else f"determinism_collapse_{args.dataset}"
    (OUT / f"{base}.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / f"{base}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
