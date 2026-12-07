"""How big a lattice does this scale to, and what does the LP cost? -- the table a reviewer asks for.

The paper reports a cell on DATETIME with |V| = 4,037 values and never says what solving it costs.  That
is a selling point left on the floor: a reader who assumes an LP over a 4,000-value lattice is intractable
will assume it was approximated.  It was not.

Two things this measures, and the second is the one worth a paragraph:

1. **The solve times**, for the RTG LP and for Det-OPT, which is the same programme with binary variables.
   Det-OPT is a MILP and is the expensive one; where it is skipped the table says so rather than leaving a
   blank a reader reads as zero.
2. **Why the formulation matters.** The direct LP writes one posterior row per (value, node) pair against
   every pair, so its constraint matrix is |pairs| x |pairs| -- quadratic, and on DATETIME that is 390
   million entries, about 3.1 GB dense.  ``build_lp_sparse`` adds one mass variable per node, m_r = sum_u
   pi(u) q(r|u), which turns each posterior row into two nonzeros and the matrix linear in |pairs|.  That
   reformulation, not the solver, is what makes the largest cell run; ``rtg.rtg.SPARSE_FROM`` switches to
   it automatically.

    python experiments/runtime.py
    python experiments/runtime.py --room 0.35 --max-det-vars 4000

Output: runs/rtg/e1/runtime.md and .json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from rtg.baselines import optimal_deterministic_mechanism  # noqa: E402
from rtg.compare import reportable, rho_at  # noqa: E402
from rtg.rtg import SPARSE_FROM, build_lp_sparse, solve_rtg  # noqa: E402

OUT = ROOT / "runs" / "rtg" / "e1"


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--raw", default="data/adult/raw")
    ap.add_argument("--room", type=float, default=0.35)
    ap.add_argument("--max-det-vars", type=int, default=4000,
                    help="skip the Det-OPT MILP above this many binaries, and say so in the table")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    from a3plus import lattices_of
    from rtg.data.adult import SENSITIVE, adult_lattice, empirical_prior, load_adult

    sets = []
    lat_all, priors = lattices_of(args.instance)
    sets.append(("TAB", [(f, lat_all[f], priors[f]) for f in reportable(sorted(lat_all))]))
    if Path(args.raw).exists():
        data = load_adult(args.raw)
        sets.append(("Adult", [(c, adult_lattice(c), empirical_prior(data[c], adult_lattice(c)))
                               for c in SENSITIVE]))

    rows = []
    for bench, fams in sets:
        for fam, lat, pr in fams:
            rho = rho_at(pr, args.room)
            lp, t_build = timed(lambda: build_lp_sparse(lat, pr, rho))
            n_pairs = len(lp.pairs)
            _m, t_lp = timed(lambda: solve_rtg(lat, pr, rho))
            if n_pairs <= args.max_det_vars:
                mdet, t_det = timed(lambda: optimal_deterministic_mechanism(lat, pr, rho))
                det_status = mdet.status
            else:
                t_det, det_status = None, "skipped"
            rows.append(dict(
                benchmark=bench, family=fam, n_values=len(lat.values), n_nodes=len(lat.nodes),
                n_pairs=n_pairs, rho=float(rho),
                dense_rows=n_pairs, dense_entries=n_pairs * n_pairs,
                dense_gib=n_pairs * n_pairs * 8 / 2**30,
                sparse_nnz=int(lp.A_ub.nnz) if hasattr(lp.A_ub, "nnz") else int(lp.A_ub.size),
                t_build=t_build, t_lp=t_lp, t_det=t_det, det_status=det_status,
                lp_status=_m.status))
            print(f"  {bench:6s} {fam:15s} |V|={len(lat.values):5d} vars={n_pairs:6d} "
                  f"build={t_build:7.3f}s  LP={t_lp:7.3f}s  "
                  f"MILP={'skipped' if t_det is None else format(t_det, '7.3f') + 's'}", flush=True)

    big = max(rows, key=lambda r: r["n_pairs"])
    done_det = [r for r in rows if r["t_det"] is not None]
    skipped = [r for r in rows if r["t_det"] is None]
    # A ratio taken on a cell that solves in under a few milliseconds is timer noise, not a
    # measurement: the first run of this file reported "0.8x to 23.2x", and the 0.8x was
    # Adult/occupation at 0.001 s against 0.002 s -- an invitation to a reviewer to reply that the
    # MILP is sometimes faster.
    FLOOR = 0.010
    timed_cells = [r for r in done_det if r["t_lp"] >= FLOOR]
    noise_cells = [r for r in done_det if r["t_lp"] < FLOOR]
    ratio = [(r["t_det"] / r["t_lp"]) for r in timed_cells]

    L = [f"# What the LP costs, and how far it scales", "",
         f"Both benchmarks at ρ placed {args.room:g} of the way from ρ_min to 1, on one machine, "
         f"two threads.  Times are a single wall-clock measurement each, so read them as orders of "
         f"magnitude rather than benchmarks.", "",
         "| benchmark | family | \\|V\\| | nodes | LP variables | build | **RTG (LP)** | "
         "Det-OPT (MILP) |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["n_pairs"]):
        det = ("*skipped*" if r["t_det"] is None else f"{r['t_det']:.2f} s")
        L.append(f"| {r['benchmark']} | {r['family']} | {r['n_values']:,} | {r['n_nodes']:,} | "
                 f"{r['n_pairs']:,} | {r['t_build']:.2f} s | **{r['t_lp']:.2f} s** | {det} |")
    L += ["", "## The largest cell", "",
          f"**{big['benchmark']}/{big['family']}** carries {big['n_values']:,} values over "
          f"{big['n_nodes']:,} nodes, giving **{big['n_pairs']:,} LP variables**, and RTG solves it in "
          f"**{big['t_lp']:.2f} s**.  Say this in the paper: a reader who assumes an exact LP over a "
          f"four-thousand-value lattice is out of reach will assume the cell was approximated, and it "
          f"was not.", "",
          "## Why the formulation is the thing that scales, not the solver", "",
          f"The direct LP puts one posterior row per (value, node) pair against every pair, so its "
          f"inequality matrix is |pairs| × |pairs|.  On {big['family']} that is "
          f"**{big['dense_entries']:,} entries, about {big['dense_gib']:.1f} GiB dense**, and the cost is "
          f"quadratic in the lattice.  `build_lp_sparse` introduces one mass variable per node, "
          f"`m_r = Σ_u π(u) q(r|u)`, which reduces each posterior row to two nonzeros: "
          f"**{big['sparse_nnz']:,} nonzeros**, linear in |pairs|.  `rtg.rtg.SPARSE_FROM = "
          f"{SPARSE_FROM:,}` switches to it automatically.  This is a modelling step, not an "
          f"implementation detail, and it belongs in §4 beside the LP.", ""]
    if ratio:
        L += ["## The price of integrality, in seconds", "",
              f"Det-OPT is the same programme with binary variables.  On the {len(timed_cells)} cells "
              f"whose LP takes at least {FLOOR * 1000:.0f} ms — below that the ratio is timer noise "
              f"rather than a measurement — the MILP takes **{min(ratio):.1f}× to "
              f"{max(ratio):.1f}×** the LP's time"
              + (f", and it was skipped on {len(skipped)} cell(s) above {args.max_det_vars:,} binaries ("
                 + ", ".join(f"{r['benchmark']}/{r['family']}" for r in skipped) + ")"
                 if skipped else "")
              + ".  The integrality gap in *cost* is reported in Table 1; this is its price in time, "
                "and the two should not be confused.", ""]
        if noise_cells:
            L += [f"The other {len(noise_cells)} cells solve in under {FLOOR * 1000:.0f} ms on both "
                  f"formulations and are excluded from that range rather than averaged into it: "
                  + ", ".join(f"{r['benchmark']}/{r['family']} (LP {r['t_lp'] * 1000:.0f} ms, MILP "
                              f"{r['t_det'] * 1000:.0f} ms)" for r in noise_cells)
                  + ".  At that size the comparison says nothing either way.", ""]
    L += [f"Source: this script.  Machine-dependent, so the paper quotes the order of magnitude and the "
          f"formulation argument, not the seconds.", ""]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "runtime.json").write_text(json.dumps(
        dict(room=args.room, sparse_from=SPARSE_FROM, max_det_vars=args.max_det_vars,
             rows=rows), indent=1), encoding="utf-8")
    (out / "runtime.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n[runtime] → {out / 'runtime.md'}")


if __name__ == "__main__":
    main()
