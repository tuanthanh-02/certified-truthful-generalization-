"""Does RTG reach the vulnerability floor V = ρ_min *with* positive information?

The floor theorem: every mechanism has V = Σ_r max_v π(v)q(r|v) ≥ π(v*) = ρ_min, and for a deterministic g,
V = Σ_r max_{v ∈ g⁻¹(r)} π(v) exceeds ρ_min strictly as soon as two groups are non-empty.  So
"deterministic and V = ρ_min" ⟺ one group ⟺ g ≡ ⊤ ⟺ zero bits released.  A cell where RTG sits at the
floor with I(V; R) > 0 is therefore a *qualitative* separation, not an integrality gap.

``rtg_frontier`` answers this only up to its bisection resolution (v_hi / 2^iters ≈ 5e-5), which is far too
loose to call a cell "at the floor".  Here the cap is set to ρ_min exactly and the LP either is feasible or
is not — no tolerance to argue about.

    python experiments/vuln_floor.py --dataset adult
    python experiments/vuln_floor.py --dataset tab

Output: runs/rtg/e1/vuln_floor[_<dataset>].md and .json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from rtg.compare import rho_at, gains, reportable_lattices  # noqa: E402
from rtg.rtg import solve_rtg  # noqa: E402

OUT = ROOT / "runs" / "rtg" / "e1"
EPS = 1e-9


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="adult", choices=["tab", "adult", "r2"])
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--raw", default="data/adult/raw")
    ap.add_argument("--rooms", default="0.02,0.05,0.1,0.2,0.35,0.5,0.7")
    ap.add_argument("--families", default=None)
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

    # The family filter derives the degeneracy instead of reading a name list, so a new benchmark
    # needs no curation: R2's SEX (4 values straight under the root, no usable release node) is caught
    # this way, and R2's OCCUPATION -- which shares a name with R1's -- is not confused with it.
    if args.families:
        fams, dropped = [f.strip() for f in args.families.split(",")], {}
    else:
        fams, dropped = reportable_lattices(lat_all)
    for f, why in sorted(dropped.items()):
        print(f"  [skip] {f}: {why}", flush=True)
    rows = []
    for fam in fams:
        lat, pr = lat_all[fam], priors[fam]
        floor = max(pr[v] for v in lat.values)          # ρ_min = π(v*)
        for room in [float(x) for x in args.rooms.split(",")]:
            rho = rho_at(pr, room)
            m = solve_rtg(lat, pr, rho, vuln_cap=floor)
            ok = m.status == "ok"
            g = gains(m, lat, pr) if ok else None
            # the cap is an inequality, so confirm the solution really honours it
            honoured = ok and g["bayes_vulnerability"] <= floor + 1e-7
            rows.append({"family": fam, "room": room, "beta": rho, "beta_min": floor,
                         "feasible": bool(ok), "honoured": bool(honoured),
                         "v": None if not ok else g["bayes_vulnerability"],
                         "mi": None if not ok else g["mutual_information"],
                         "cost": None if not ok else g["cost"],
                         "status": m.status})
            tag = ("infeasible" if not ok else
                   f"V {g['bayes_vulnerability']:.6f}  MI {g['mutual_information']:.4f}  "
                   f"cost {g['cost']:.3f}" + ("" if honoured else "  CAP NOT HONOURED"))
            print(f"  {fam:14s} room={room:<5} ρ_min={floor:.4f}  {tag}", flush=True)

    at_floor = [r for r in rows if r["honoured"]]
    informative = [r for r in at_floor if r["mi"] > EPS]
    lines = [f"# RTG at the vulnerability floor V = ρ_min — {label}", "",
             "The cap is set to ρ_min *exactly*, so a cell is either feasible or not — unlike the bisection "
             "in `rtg_frontier`, whose resolution (v_hi / 2^iters ≈ 5e-5) cannot settle the question.  A "
             "deterministic mechanism at V = ρ_min must be g ≡ ⊤ and release **zero** bits, so every row "
             "below with `MI > 0` is a point the deterministic class cannot reach at all.", "",
             f"{len(at_floor)} of {len(rows)} cells admit an RTG mechanism at the floor; **{len(informative)}** "
             f"of them release positive information there.", "",
             "| family | room | ρ | ρ_min | V | MI | cost |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r["feasible"]:
            lines.append(f"| {r['family']} | {r['room']} | {r['beta']:.4f} | {r['beta_min']:.4f} | "
                         f"infeasible | — | — |")
            continue
        mi = f"**{r['mi']:.4f}**" if r["mi"] > EPS else f"{r['mi']:.4f}"
        lines.append(f"| {r['family']} | {r['room']} | {r['beta']:.4f} | {r['beta_min']:.4f} | "
                     f"{r['v']:.6f} | {mi} | {r['cost']:.3f} |")
    OUT.mkdir(parents=True, exist_ok=True)
    base = "vuln_floor" if args.dataset == "tab" else f"vuln_floor_{args.dataset}"
    (OUT / f"{base}.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / f"{base}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
