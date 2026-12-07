"""Does the floor result survive a prior that was estimated on one split and deployed on another?

Every quantity in the lattice results is defined against a prior: the floor is rho_min = max pi, the
posterior bound is read against pi, and the mechanism is the linear program's solution for that pi.  The
priors are empirical frequencies counted on the development split and frozen in the lattice files, so the
honest question is what happens when the same mechanism meets data whose true prior is different.  The
project already knows the priors move -- experiments/verify_beta.py finds (node, value) pairs whose
realised posterior exceeds rho out of sample, and none in sample.

This does not test \\cref{thm:floor}, which is a statement about any prior and needs no data: a
deterministic truthful mechanism is at the floor only if it releases nothing, whatever pi is.  What is
empirical, and what this measures, is whether the *solution* RTG ships still sits where it was designed
to sit:

  * rho_min itself, build against pool, since the mode's mass is what defines the floor;
  * V(q*) under the pool prior, against the pool's own floor -- the slack is how far the shipped
    mechanism has drifted off the floor it was solved for;
  * the largest posterior under the pool prior, against the rho it was given, which is the bound a
    deployment would actually be relying on;
  * the information it still releases.

Values the pool holds but the lattice does not are dropped from the pool prior and counted, because a
prior over a fixed lattice cannot represent them; the share is reported, since a large one makes the
rest of the row a statement about a biased sample.

    python experiments/prior_shift.py                 # every family with a lattice, at the grid's rho
    python experiments/prior_shift.py --rho 0.5

Output: runs/rtg/e1/prior_shift.{json,md}
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "runs" / "rtg" / "e1"
RENDER = ROOT / "runs" / "rtg" / "render"


def observed_prior(instance, families, rho_tag="0.5"):
    """family -> (counts over lattice values, how many values fell outside it)."""
    path = RENDER / instance / f"edits.beta{rho_tag}.omega0.jsonl"
    if not path.exists():
        raise SystemExit(f"[prior_shift] no render at {path}")
    counts = collections.defaultdict(collections.Counter)
    outside = collections.Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        for e in json.loads(line)["edits"]:
            fam, val = e.get("family"), e.get("value")
            if fam not in families:
                continue
            if not val:
                outside[fam] += 1          # no value at all: the lister marked it, the normaliser failed
            elif val in families[fam]:
                counts[fam][val] += 1
            else:
                outside[fam] += 1
    return counts, outside


def entropy(p):
    return -sum(x * math.log2(x) for x in p.values() if x > 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--build", default="r1-build")
    ap.add_argument("--pool", default="r1-pool")
    args = ap.parse_args()

    from render_run import families as fam_paths
    from rtg.compare import gains
    from rtg.lattices_text import load
    from rtg.rtg import Mechanism, feasible_thresholds, solve_rtg

    lat_of, prior_of = {}, {}
    for fam, p in fam_paths(args.build).items():
        lat, _render, prior = load(p)
        lat_of[fam], prior_of[fam] = lat, prior
    values = {f: set(lat_of[f].values) for f in lat_of}

    counts, outside = observed_prior(args.pool, values)
    rows = []
    for fam in sorted(lat_of):
        lat, pi_b = lat_of[fam], prior_of[fam]
        seen = counts.get(fam, collections.Counter())
        n_in = sum(seen.values())
        if n_in < 50:
            rows.append(dict(family=fam, skipped=f"only {n_in} in-lattice mentions on the pool"))
            continue
        # the pool's own prior over the same lattice; values it never shows keep a floor of zero mass,
        # which is what the LP's own convention does for an unseen value
        pi_p = {v: seen.get(v, 0) / n_in for v in lat.values}
        rmin_b = feasible_thresholds(pi_b)["beta_min"]
        rmin_p = max(pi_p.values())

        m = solve_rtg(lat, pi_b, args.rho, vuln_cap=rmin_b)
        if m is None:
            rows.append(dict(family=fam, skipped="no solution at the floor on build"))
            continue
        # the same q, read against the prior the data actually has
        m_pool = Mechanism(lattice=lat, prior=pi_p, q=m.q, name=f"{fam}@pool")
        v_pool = m_pool.bayes_vulnerability()
        post = 0.0
        for r in {r for v in m.q for r in m.q[v]}:
            j = {v: pi_p[v] * m.q[v].get(r, 0.0) for v in lat.values}
            z = sum(j.values())
            if z > 0:
                post = max(post, max(j.values()) / z)
        rows.append(dict(
            family=fam, mentions=n_in, outside=outside.get(fam, 0),
            outside_share=outside.get(fam, 0) / max(n_in + outside.get(fam, 0), 1),
            rho_min_build=rmin_b, rho_min_pool=rmin_p,
            vuln_pool=v_pool, slack=v_pool - rmin_p,
            rho=args.rho, max_posterior_pool=post, bound_held=bool(post <= args.rho + 1e-9),
            # rho_min is a floor on the posterior for *every* mechanism, so a family whose pool floor
            # already exceeds rho is one where no mechanism of any kind could meet the bound there.
            # Counting those as failures of this mechanism would be wrong.
            feasible_on_pool=bool(rmin_p <= args.rho + 1e-9),
            mi_build=gains(m, lat, pi_b)["mutual_information"],
            mi_pool=gains(m_pool, lat, pi_p)["mutual_information"],
            entropy_build=entropy(pi_b), entropy_pool=entropy(pi_p)))
        print(f"[prior_shift] {fam:12s} rho_min {rmin_b:.4f}→{rmin_p:.4f}  V(pool) {v_pool:.4f} "
              f"(slack {v_pool - rmin_p:+.4f})  maxpost {post:.3f} {'ok' if post <= args.rho + 1e-9 else 'OVER'}"
              f"  I {gains(m, lat, pi_b)['mutual_information']:.3f}→"
              f"{gains(m_pool, lat, pi_p)['mutual_information']:.3f}", flush=True)

    live = [r for r in rows if "skipped" not in r]
    feas = [r for r in live if r["feasible_on_pool"]]
    held = sum(r["bound_held"] for r in feas)
    infeasible = [r["family"] for r in live if not r["feasible_on_pool"]]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prior_shift.json").write_text(json.dumps(
        dict(rho=args.rho, build=args.build, pool=args.pool, families=len(live),
             feasible_on_pool=len(feas), bound_held=held, infeasible=infeasible, rows=rows),
        indent=1), encoding="utf-8")

    L = [f"# The shipped mechanism under the prior the held-out data actually has (ρ = {args.rho})", "",
         f"The mechanism is solved on `{args.build}`'s frozen prior at its own floor, then read against "
         f"the prior counted on `{args.pool}`. \\cref{{thm:floor}} is not at stake here — it holds for "
         "any prior — but the mechanism we ship is a solution *for one prior*, and this is where it "
         "lands when the prior moves.", "",
         "| family | pool mentions | outside lattice | ρ_min build → pool | V on pool | slack over floor "
         "| max posterior | ≤ ρ? | I build → pool |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "skipped" in r:
            L.append(f"| {r['family']} | — | — | — | — | — | — | — | *{r['skipped']}* |")
            continue
        L.append(f"| {r['family']} | {r['mentions']:,} | {r['outside_share']:.1%} | "
                 f"{r['rho_min_build']:.4f} → {r['rho_min_pool']:.4f} | {r['vuln_pool']:.4f} | "
                 f"{r['slack']:+.4f} | {r['max_posterior_pool']:.3f} | "
                 f"{'yes' if r['bound_held'] else ('**no**' if r['feasible_on_pool'] else 'n/a')} | "
                 f"{r['mi_build']:.3f} → {r['mi_pool']:.3f} |")
    L += ["", f"In {len(infeasible)} of {len(live)} families the pool's own floor already exceeds ρ "
              f"({', '.join(infeasible) if infeasible else 'none'}), so **no** mechanism of any class "
              f"could meet the bound there and the column reads n/a. Among the "
              f"{len(feas)} where a mechanism could, the bound designed on build holds for "
              f"**{held}**.", "",
          "The floor itself moves: that is the point. ρ_min is the mass of the prior's mode, so a "
          "prior counted on new documents moves the floor the whole result is defined against, and a "
          "bound read against the old prior is not the bound the data obeys. The conformal certificate "
          "of §6 does not read the prior at all, which is why the text result does not inherit this."]
    (OUT / "prior_shift.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-2:]))
    print(f"\n[prior_shift] → {OUT / 'prior_shift.md'}")


if __name__ == "__main__":
    main()
