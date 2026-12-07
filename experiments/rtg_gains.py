"""Every axis RTG might win on, swept over ρ — because the three do not peak in the same place.

`rtg_usefulness.py` found where E[cost] gains most.  Reading the other axes *at that ρ* was a mistake I
made first: the ρ chosen to maximise one objective says nothing about where another peaks.  So this sweeps
ρ for all of them at once and reports each axis's own peak.

The axes (``rtg.compare.gains``):

    cost                   E[cost] — the generalisation the reader has to accept
    suppressed             share of values sent to ⊤ with probability 1, i.e. values the release
                           says nothing whatever about
    mutual_information     bits a legitimate reader gets
    worst_value_cost       the value that fares worst
    bayes_vulnerability    a Bayes guesser's success — reported because it does *not* favour RTG

Both rows sit at the same posterior (``rtg.compare.compare`` matches there, never at ρ), and Det-OPT is
certified optimal by the MILP's dual bound; a cell that is not certified is dropped rather than reported,
because an early-stopped MILP has a higher cost and would flatter RTG.

    python experiments/rtg_gains.py
    python experiments/rtg_gains.py --rooms 0.02,0.1,0.5 --families ORG,LOC

Output: runs/rtg/e1/rtg_gains.md and .json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from rtg.compare import rho_at, compare, gains, reportable_lattices  # noqa: E402

OUT = ROOT / "runs" / "rtg" / "e1"
# higher is better for the reader on mutual_information; lower is better on the rest
BETTER_LOW = {"cost", "suppressed", "worst_value_cost", "worst_value_share", "cost_p90",
              "bayes_vulnerability"}
AXES = ["cost", "suppressed", "worst_value_share", "cost_p90", "mutual_information",
        "worst_value_cost", "bayes_vulnerability"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="tab", choices=["tab", "adult", "r2"],
                    help="tab = the ECHR/TAB text instance; adult = the UCI Adult columns of E1")
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--raw", default="data/adult/raw", help="--dataset adult only")
    ap.add_argument("--out", default=None, help="basename under runs/rtg/e1 (default: rtg_gains[_<dataset>])")
    ap.add_argument("--rooms", default="0.02,0.05,0.1,0.2,0.35,0.5,0.7")
    ap.add_argument("--families", default=None)
    ap.add_argument("--time-limit", type=float, default=240.0)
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
            d, r = gains(c.det_mech, lat, pr), gains(c.rtg_mech, lat, pr)
            row = {"family": fam, "room": room, "beta": c.rho, "beta_min": c.rho_min,
                   "posterior": c.det_post, "nvals": len(lat.values), "nodes": len(lat.nodes),
                   "det": d, "rtg": r, "seconds": c.seconds}
            rows.append(row)
            print(f"  {fam:12s} room={room:<5} cost {d['cost']:.3f}→{r['cost']:.3f}  "
                  f"supp {d['suppressed']:.1%}→{r['suppressed']:.1%}  "
                  f"MI {d['mutual_information']:.3f}→{r['mutual_information']:.3f}  [{c.seconds:.0f}s]",
                  flush=True)

    lines = [f"# Every axis, swept over ρ — {label}", "",
             "Both rows at the same posterior; Det-OPT certified optimal.  `room` places ρ that fraction of "
             "the way from ρ_min up to 1.  Each axis is reported at **its own** peak, because they do not "
             "peak together.", ""]
    for axis in AXES:
        low = axis in BETTER_LOW
        lines += [f"## {axis}" + ("  (lower is better)" if low else "  (higher is better)"), "",
                  "| family | best room | Det-OPT | RTG | gain | wins / ties / losses over the sweep |",
                  "|---|---|---|---|---|---|"]
        for fam in fams:
            fr = [r for r in rows if r["family"] == fam]
            if not fr:
                continue
            def gain(r):
                a, b = r["det"][axis], r["rtg"][axis]
                return (a - b) if low else (b - a)
            best = max(fr, key=gain)
            w = sum(1 for r in fr if gain(r) > 1e-9)
            lo = sum(1 for r in fr if gain(r) < -1e-9)
            lines.append(f"| {fam} | {best['room']} | {best['det'][axis]:.3f} | {best['rtg'][axis]:.3f} | "
                         f"**{gain(best):+.3f}** | {w} / {len(fr) - w - lo} / {lo} |")
        lines.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    base = args.out or ("rtg_gains" if args.dataset == "tab" else f"rtg_gains_{args.dataset}")
    (OUT / f"{base}.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / f"{base}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
