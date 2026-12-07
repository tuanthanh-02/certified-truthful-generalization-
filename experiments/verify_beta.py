"""Does ρ hold on what was actually released?  (docs/experiments.md §4.7)

For each render, family and ρ: every (released node, value) pair at the entity unit is tested against the
bound, P(v | r) ≤ ρ, by a one-sided binomial test, Bonferroni-corrected over the pairs of that family.  A share
above ρ is not by itself a violation: where the LP's constraint binds, half the nodes will sit above it by
chance.  Utility is read off the same entities, so a fix that buys ρ by sending things to ⊤ shows up here.

Build is in sample for this check: the prior and the kernel were estimated on these documents, so a clean
result here is necessary, not sufficient.  The out-of-sample test is the pool, after the freeze.

    python experiments/verify_beta.py --dirs r1-build.entity-plain r1-build --rhos 0.2,0.5,0.8
"""

import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from scipy.stats import binomtest  # noqa: E402

from a3plus import lattices_of, wilson  # noqa: E402
from rtg.rtg import feasible_thresholds  # noqa: E402
from rtg.text.channel import entities  # noqa: E402

RENDER = ROOT / "runs" / "rtg" / "render"


def check(ents, lat, rho, alpha=0.05):
    by_node = collections.defaultdict(collections.Counter)
    for e in ents:
        by_node[e.released][e.value] += 1
    tests = []
    for r, c in by_node.items():
        n = sum(c.values())
        for v, k in c.items():
            tests.append((binomtest(k, n, rho, alternative="greater").pvalue, r, v, k, n))
    m = max(len(tests), 1)
    bad = sorted(t for t in tests if t[0] * m < alpha)
    point = {t[1] for t in tests if t[3] / t[4] > rho + 1e-12 and t[4] >= 10}
    return m, bad, point, by_node


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", required=True, help="render directories under runs/rtg/render")
    ap.add_argument("--rhos", "--betas", dest="rhos", default="0.2,0.5,0.8")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--json", default=None, help="also write the per-family results here")
    args = ap.parse_args()
    rows = []
    lattices, priors = lattices_of("r1-build")
    for rho0 in [float(b) for b in args.rhos.split(",")]:
        print(f"\n## ρ = {rho0}\n")
        print(f"{'family':12} {'render':34} {'ents':>6} {'E[cost]':>8} {'at ⊤':>6} {'distinct r':>10} "
              f"{'pairs':>6} {'share>ρ n≥10':>13} {'sig. violations':>16}  worst")
        for fam in sorted(lattices, key=lambda f: -len(lattices[f].values)):
            lat = lattices[fam]
            rho = max(rho0, feasible_thresholds(priors[fam])["beta_min"])
            for d in args.dirs:
                path = RENDER / d / f"edits.beta{rho0}.omega{args.omega}.jsonl"
                ents = [e for e in entities(path, {fam: lat})[0]]
                if not ents:
                    continue
                m, bad, point, by_node = check(ents, lat, rho)
                n = len(ents)
                cost = sum(lat.cost[e.released] for e in ents) / n
                top = sum(e.released == lat.top for e in ents) / n
                worst = ""
                if bad:
                    _p, r, v, k, nn = bad[0]
                    lo, hi = wilson(k, nn)
                    worst = f"{r[:22]} ← {v[:22]} {k}/{nn}={k / nn:.2f} [{lo:.2f},{hi:.2f}]"
                rows.append(dict(rho=rho0, rho_used=rho, family=fam, render=d, entities=n,
                                 pairs=m, share_above=len(point), significant=len(bad)))
                print(f"{fam:12} {d[:34]:34} {n:6,} {cost:8.3f} {top:6.3f} {len(by_node):10,} {m:6,} "
                      f"{len(point):13,} {len(bad):16,}  {worst}")

    if args.json:
        import json
        Path(args.json).write_text(json.dumps(dict(dirs=args.dirs, omega=args.omega, alpha=0.05,
            test="one-sided binomial per (node, value) pair, Bonferroni over the pairs of a family",
            rows=rows), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
