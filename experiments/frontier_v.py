"""The privacy-utility frontier on real lattices: information released as the vulnerability cap loosens.

The separation of Theorem 1 is a statement about one point, V = rho_min.  A reader can fairly ask whether
that point matters, since nobody need operate exactly at the floor.  This sweeps the cap on Bayes
vulnerability from the floor upward and records how much information each mechanism releases there, so
the whole curve is visible: where a deterministic mechanism starts releasing anything, how fast each one
rises, and where they meet.

For every family and every cap c = rho_min + t (1 - rho_min), each mechanism is the cheapest of its class
with V <= c (no posterior bound, rho = 1, so that the figure is about vulnerability alone):

    RTG      the linear program with the vulnerability cap (rtg.rtg.build_lp_vuln)
    Det-OPT  the same program with binary q, a mixed-integer program solved with HiGHS
    EM       the truncated exponential mechanism, given its best truncation level and epsilon

Information is mutual information I(V;R), reported as a fraction of the prior's entropy H(V), so that
families of different sizes can be averaged: 0 is the root, 1 is releasing every value exactly.

A family enters the averages only if all three mechanisms were solved at every cap, so each curve is
over the same families.  Det-OPT is not attempted above MAX_BINARIES binary variables (DATETIME), and a
mixed-integer solve that does not close its gap within the time limit drops the family the same way.

    python experiments/frontier_v.py                # all three benchmarks
    python experiments/frontier_v.py --dataset adult

Output: runs/rtg/e1/frontier_v.{json,md}
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "runs" / "rtg" / "e1"
GRID = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
MAX_BINARIES = 4000          # the same limit the runtime table uses for Det-OPT
HI_EPS = 2048.0


def entropy(prior):
    return -sum(p * math.log2(p) for p in prior.values() if p > 0)


def det_opt_vcap(lat, pr, cap, time_limit):
    """The cheapest deterministic truthful mechanism with V <= cap, or None if unsolved."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    from rtg.rtg import build_lp_vuln, deterministic_mechanism

    lp = build_lp_vuln(lat, pr, 1.0, cap)
    cons = [LinearConstraint(lp.A_eq, lp.b_eq, lp.b_eq)]
    if lp.A_ub.shape[0]:
        cons.append(LinearConstraint(lp.A_ub, -np.inf, lp.b_ub))
    integ = np.zeros(lp.c.shape[0])
    integ[:len(lp.pairs)] = 1
    ub = np.full(lp.c.shape[0], np.inf)
    ub[:len(lp.pairs)] = 1.0
    res = milp(lp.c, constraints=cons, integrality=integ, bounds=Bounds(0, ub),
               options={"time_limit": time_limit, "mip_rel_gap": 1e-3})
    if res.x is None or res.status not in (0,):
        return None
    g = {}
    for k, (v, r) in enumerate(lp.pairs):
        if res.x[k] > 0.5:
            g.setdefault(v, r)
    if len(g) != len(lat.values):
        return None
    return deterministic_mechanism(lat, pr, g)


def em_vcap(lat, pr, cap):
    """The cheapest truncated exponential mechanism with V <= cap, over truncation level and epsilon."""
    from rtg.dp_baseline import _lattice_tables, exp_mech

    best = None
    for lvl in sorted(set(_lattice_tables(lat)[1].values())):
        m = exp_mech(lat, pr, HI_EPS, min_level=lvl)
        if m.bayes_vulnerability() > cap + 1e-9:
            m0 = exp_mech(lat, pr, 0.0, min_level=lvl)
            if m0.bayes_vulnerability() > cap + 1e-9:
                continue                       # even the flattest member of this truncation is too sharp
            lo, hi = 0.0, HI_EPS               # V rises with epsilon at fixed truncation: bisect it
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if exp_mech(lat, pr, mid, min_level=lvl).bayes_vulnerability() <= cap + 1e-9:
                    lo = mid
                else:
                    hi = mid
            m = exp_mech(lat, pr, lo, min_level=lvl)
            if m.bayes_vulnerability() > cap + 1e-9:
                continue
        c = m.expected_cost()
        if best is None or c < best[0] - 1e-12:
            best = (c, m)
    return None if best is None else best[1]


def families(dataset):
    import exp_mech as E
    from rtg.compare import reportable_lattices

    # each loader returns family -> (lattice, render map, prior), the triple rtg.lattices_text.load gives
    got = {"tab": E.lattices_tab, "adult": lambda: E.lattices_adult("data/adult/raw"),
           "r2": E.lattices_r2}[dataset]()
    # The structural test, not the name list: reportable() is name-based and only safe within R1, so it
    # let DB-Bio's SEX through.  SEX has no node between one value and all of them, the paper excludes it
    # everywhere else, and in this rho = 1 sweep it is also where RTG looks best (0.53 at the floor), so
    # keeping it would have flattered the DB-Bio curve.
    keep, _why = reportable_lattices({f: got[f][0] for f in got})
    return {f: (got[f][0], got[f][2]) for f in keep}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="all", choices=["all", "tab", "adult", "r2"])
    ap.add_argument("--time-limit", type=float, default=120.0)
    args = ap.parse_args()

    from rtg.compare import gains
    from rtg.rtg import feasible_thresholds, solve_rtg

    sets = ("tab", "adult", "r2") if args.dataset == "all" else (args.dataset,)
    label = {"tab": "TAB", "adult": "Adult", "r2": "DB-Bio"}
    rows, dropped = [], []
    for ds in sets:
        for fam, (lat, pr) in families(ds).items():
            n_pairs = sum(len(lat.valid_nodes(v)) for v in lat.values)
            if n_pairs > MAX_BINARIES:
                dropped.append((label[ds], fam, f"{n_pairs:,} binaries > {MAX_BINARIES:,}"))
                print(f"[frontier] {label[ds]}/{fam}: skipped, {n_pairs:,} binaries", flush=True)
                continue
            H = entropy(pr)
            rmin = feasible_thresholds(pr)["beta_min"]
            fam_rows, ok = [], True
            for t in GRID:
                cap = rmin + t * (1.0 - rmin)
                got = {}
                m = solve_rtg(lat, pr, 1.0, vuln_cap=cap)
                got["rtg"] = None if m is None else gains(m, lat, pr)["mutual_information"]
                d = det_opt_vcap(lat, pr, cap, args.time_limit)
                got["det"] = None if d is None else gains(d, lat, pr)["mutual_information"]
                e = em_vcap(lat, pr, cap)
                got["em"] = None if e is None else gains(e, lat, pr)["mutual_information"]
                if any(v is None for v in got.values()):
                    ok = False
                fam_rows.append(dict(benchmark=label[ds], family=fam, t=t, cap=cap, rho_min=rmin,
                                     entropy=H, **{k: v for k, v in got.items()},
                                     # mutual information is >= 0; a solver's -1e-12 prints as -0.000
                                     **{f"{k}_frac": (None if v is None or H <= 0 else max(0.0, v) / H)
                                        for k, v in got.items()}))
                print(f"[frontier] {label[ds]}/{fam} t={t:<4} cap={cap:.4f}  "
                      + "  ".join(f"{k}={'—' if v is None else f'{v:.3f}'}" for k, v in got.items()),
                      flush=True)
            if not ok:
                dropped.append((label[ds], fam, "a mechanism unsolved at some cap"))
            for r in fam_rows:
                r["paired"] = ok
            rows += fam_rows

    # averages over the families every mechanism solved, per benchmark and cap
    summary = {}
    for b in sorted({r["benchmark"] for r in rows}):
        for t in GRID:
            rs = [r for r in rows if r["benchmark"] == b and r["t"] == t and r["paired"]]
            if not rs:
                continue
            summary.setdefault(b, {})[str(t)] = {
                k: sum(r[f"{k}_frac"] for r in rs) / len(rs) for k in ("rtg", "det", "em")}
            summary[b][str(t)]["families"] = len(rs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frontier_v.json").write_text(json.dumps(dict(grid=GRID, rows=rows, summary=summary,
                                                         dropped=dropped, max_binaries=MAX_BINARIES),
                                                    indent=1), encoding="utf-8")
    L = ["# Information released as the vulnerability cap loosens", "",
         "Cap c = rho_min + t(1 - rho_min); each mechanism is the cheapest of its class with V <= c. "
         "Information is I(V;R) as a fraction of H(V), averaged over the families all three solved.", ""]
    for b, by_t in summary.items():
        L += [f"## {b}", "", "| t | families | Det-OPT | exponential mech. | RTG |", "|---|---|---|---|---|"]
        for t, v in by_t.items():
            L.append(f"| {t} | {v['families']} | {v['det']:.3f} | {v['em']:.3f} | **{v['rtg']:.3f}** |")
        L.append("")
    if dropped:
        L += ["## Families left out of the averages", ""] + [f"- {b}/{f}: {why}" for b, f, why in dropped]
    (OUT / "frontier_v.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
