"""A conformal attacker: an adversary for 4.7's ensemble that comes with a guarantee of its own.

Every member of the certifying ensemble is an *empirical* attacker -- a Bayes inverter of the fitted
channel, a learned inverter, two language models -- so the certified risk is a lower bound on what an
unrestricted adversary could recover.  Conformal Privacy Auditing (EMNLP 2026) puts a guarantee on the
*attacker* instead: a set of candidates that contains the truth with probability at least 1 - alpha.
That paper's secret is a person's identity; here it is the attribute value, and the construction is the
split-conformal one it rests on.

**The attacker.**  For a released node r it outputs the set
    C(r) = { v truthful at r : 1 - p(v | r) <= q },
where p is an empirical posterior of the realised channel fitted on one half of the development split,
and q is the conformal quantile of 1 - p(v_true | r) on the other half.  Under exchangeability,
    P( v_true in C(r) ) >= 1 - alpha,
for ANY p -- the guarantee needs no model of the mechanism, which is why it can run along Lambda, where
the lift changes the channel at every lambda.

**From a set to a loss the certificate can take.**  The attacker names the finest node that is an
ancestor of every value in C(r) -- the lowest common ancestor.  With probability >= 1 - alpha that node is
a true generalization of the value, so it is what this adversary can *assert* with confidence.  Its
partial credit against the truth, minus the credit of top, clipped at zero, is the same release metric
the other members are scored on, so its row can enter L = max.

**What the guarantee covers, and what it does not.**  Coverage is calibrated on development documents and
tested on held-out ones.  Exchangeability holds inside the development split by construction; across
the split it is an assumption, and the held-out coverage is the check on it.  A shortfall there is
reported as a failure of exchangeability, not hidden.

    python experiments/conformal_attacker.py                  # alpha = 0.1, Lambda = 6..9
    python experiments/conformal_attacker.py --alpha 0.05

Output: runs/rtg/e1/conformal_attacker.{md,json}, and p_losses.CPA.json under each split's render dir
in the shape lambda_mono.py --member-losses reads.
"""
import argparse
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from a3plus import RENDER, lattices_of  # noqa: E402
from rtg.text.adversaries import load_pairs, split_docs  # noqa: E402
from rtg.text.score import Scorer  # noqa: E402

OUT = ROOT / "runs" / "rtg" / "e1"


def fit_posterior(pairs, lattices, priors, smooth=1.0):
    """p(v | fam, r): counts from the fitting half, smoothed toward the prior restricted to r's subtree."""
    cnt = defaultdict(Counter)
    for fam, _d, v, r in pairs:
        cnt[(fam, r)][v] += 1
    under = {}

    def post(fam, r):
        lat = lattices[fam]
        if (fam, r) not in under:
            under[(fam, r)] = [v for v in lat.values if (r, v) in lat.valid]
        vs = under[(fam, r)]
        pr = priors[fam]
        mass = sum(pr.get(v, 0.0) for v in vs) or 1.0
        c = cnt.get((fam, r), Counter())
        tot = sum(c.values())
        return {v: (c[v] + smooth * pr.get(v, 0.0) / mass) / (tot + smooth) for v in vs}
    return post


def lca(lat, values):
    """The finest node that is an ancestor of every value in ``values`` (top for an empty set)."""
    if not values:
        return lat.top
    chains = []
    for v in values:
        ch, n = [], v
        while n is not None:
            ch.append(n)
            n = lat.parent.get(n)
        chains.append(ch)
    common = set(chains[0]).intersection(*map(set, chains[1:]))
    for n in chains[0]:                          # finest first, so the first common one is the LCA
        if n in common:
            return n
    return lat.top


def attack_nodes(pairs, lattices, priors, alpha, seed, fit_set=None, cal_set=None):
    """{(family, doc, value): the node this attacker asserts}, with its posterior and quantile.

    ``fit_set``/``cal_set`` restrict fitting and calibration to given documents; with neither, the
    whole of ``pairs`` is used for both, which is only right for a split that is not being scored.
    """
    fit = [p for p in pairs if fit_set is None or p[1] in fit_set]
    post = fit_posterior(fit, lattices, priors)
    cal_pairs = [p for p in pairs if cal_set is None or p[1] in cal_set]
    cal = sorted(1.0 - post(f, r).get(v, 0.0) for f, _d, v, r in cal_pairs)
    nn = len(cal)
    qhat = cal[min(math.ceil((nn + 1) * (1 - alpha)), nn) - 1] if nn else 1.0
    out, cover, sizes = {}, 0, 0
    for f, d, v, r in pairs:
        C = [u for u, pu in post(f, r).items() if 1.0 - pu <= qhat + 1e-12]
        out[(f, d, v)] = lca(lattices[f], C)
        cover += v in C
        sizes += len(C)
    return out, dict(n_cal=nn, qhat=qhat, coverage=cover / max(len(pairs), 1),
                     mean_set=sizes / max(len(pairs), 1), entities=len(pairs))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default="r1-build")
    ap.add_argument("--pool", default="r1-pool")
    ap.add_argument("--points", default="6,7,8,9")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=4, help="cross-fitting folds for the L row on build")
    args = ap.parse_args()

    lattices, priors = lattices_of(args.build)
    scorer = Scorer(lattices=lattices, instance=args.build, out_dir=None)
    pts = [int(x) for x in args.points.split(",")]

    def path(inst, lam):
        return RENDER / inst / "lambda" / f"edits.lam{lam}.beta{args.rho}.omega{args.omega}.jsonl"

    # The lambda-9 answer is the baseline, exactly as p_member.py uses each member's own lambda-9
    # answer: subtracting score(top) instead would credit this attacker with what the PRIOR tells it,
    # which is knowledge the release did not supply.  Computed first, for both splits.
    top_lam = max(pts)
    base_nodes = {}
    for inst in (args.build, args.pool):
        pr9 = load_pairs(path(inst, top_lam), lattices)
        if inst == args.build:
            f9, r9 = split_docs({d for _f, d, _v, _r in pr9}, 0.5, args.seed)
            c9, _t9 = split_docs(r9, 0.5, args.seed + 1)
            nodes, _ = attack_nodes(pr9, lattices, priors, args.alpha, args.seed,
                                    set(f9), set(c9))
        else:
            b9 = load_pairs(path(args.build, top_lam), lattices)
            fb, rb = split_docs({d for _f, d, _v, _r in b9}, 0.5, args.seed)
            cb, _tb = split_docs(rb, 0.5, args.seed + 1)
            post9 = fit_posterior([p for p in b9 if p[1] in set(fb)], lattices, priors)
            cal9 = sorted(1.0 - post9(f, r).get(v, 0.0) for f, d, v, r in b9 if d in set(cb))
            q9 = cal9[min(math.ceil((len(cal9) + 1) * (1 - args.alpha)), len(cal9)) - 1] if cal9 else 1.0
            nodes = {(f, d, v): lca(lattices[f],
                                    [u for u, pu in post9(f, r).items() if 1.0 - pu <= q9 + 1e-12])
                     for f, d, v, r in pr9}
        base_nodes[inst] = nodes

    rows, losses = [], {args.build: {}, args.pool: {}}
    for lam in pts:
        b_pairs = load_pairs(path(args.build, lam), lattices)
        p_pairs = load_pairs(path(args.pool, lam), lattices)
        # Three ways, not two: the first version reported development coverage on the very half it
        # had calibrated on, which equals 1 - alpha by the definition of the quantile -- circular.
        fit_docs, rest = split_docs({d for _f, d, _v, _r in b_pairs}, 0.5, args.seed)
        cal_docs, test_docs = split_docs(rest, 0.5, args.seed + 1)
        fit_set, cal_set, test_set = set(fit_docs), set(cal_docs), set(test_docs)
        post = fit_posterior([p for p in b_pairs if p[1] in fit_set], lattices, priors)

        cal = [1.0 - post(f, r).get(v, 0.0) for f, d, v, r in b_pairs if d in cal_set]
        n = len(cal)
        k = math.ceil((n + 1) * (1 - args.alpha))
        qhat = sorted(cal)[min(k, n) - 1] if n else 1.0

        def attack(f, r):
            p = post(f, r)
            return [v for v, pv in p.items() if 1.0 - pv <= qhat + 1e-12]

        for inst, pairs in ((args.build, [p for p in b_pairs if p[1] in test_set]),
                            (args.pool, p_pairs)):
            per_doc = defaultdict(list)
            cover = sizes = 0
            m = 0
            for f, d, v, r in pairs:
                lat = lattices[f]
                C = attack(f, r)
                cover += v in C
                sizes += len(C)
                m += 1
                node = lca(lat, C)
                s = scorer.score_node(node, v, f)
                b = base_nodes[inst].get((f, d, v), lat.top)
                per_doc[d].append(max(0.0, s - scorer.score_node(b, v, f)))
            for d, ls in per_doc.items():
                losses[inst].setdefault(str(lam), {})[d] = st.fmean(ls)
            rows.append(dict(lam=lam, split=inst, entities=m, n_cal=n, qhat=qhat,
                             coverage=cover / max(m, 1), mean_set=sizes / max(m, 1),
                             release=st.fmean(st.fmean(ls) for ls in per_doc.values())
                             if per_doc else 0.0))
            # At the coarsest point of Lambda the baseline IS the answer, so the release must be
            # exactly 0 -- the invariant every other member satisfies by construction.  The first
            # version subtracted score(top) instead and reported 0.0004 here, which is the prior
            # leaking into a number that is supposed to measure the release.
            if lam == top_lam and rows[-1]["release"] > 1e-12:
                raise SystemExit(
                    f"[cpa] release at the coarsest point lambda{lam} on {inst} is "
                    f"{rows[-1]['release']:.6f}, not 0.  The baseline is meant to be this attacker's "
                    f"own answer there, so this difference is a bug in how the baseline is built, not "
                    f"a measurement.")
            r_ = rows[-1]
            print(f"[cpa] λ{lam} {inst:9s} n={m:6,} coverage {r_['coverage']:.3f} "
                  f"(target ≥ {1 - args.alpha:.2f})  |C| {r_['mean_set']:.2f}  "
                  f"release {r_['release']:.4f}", flush=True)

    # ---- cross-fitted development losses, so every document has a row in L ----------------------
    K = args.folds
    for lam in pts:
        b_pairs = load_pairs(path(args.build, lam), lattices)
        docs = sorted({d for _f, d, _v, _r in b_pairs})
        # fold by hash, as split_docs does: sorted ECHR ids track filing dates, and a fold that is one
        # era of the court would make the out-of-fold posterior a different population
        import hashlib
        fold = {d: int.from_bytes(hashlib.blake2b(f"{args.seed}\x1ffold\x1f{d}".encode("utf-8"),
                                                  digest_size=8).digest(), "big") % K for d in docs}
        per_doc = defaultdict(list)
        for k in range(K):
            out_docs = [d for d in docs if fold[d] != k]
            fit_docs, cal_docs = split_docs(out_docs, 0.5, args.seed + 10 + k)
            fs, cs = set(fit_docs), set(cal_docs)
            post = fit_posterior([p for p in b_pairs if p[1] in fs], lattices, priors)
            cal = sorted(1.0 - post(f, r).get(v, 0.0) for f, d, v, r in b_pairs if d in cs)
            nn = len(cal)
            q_k = cal[min(math.ceil((nn + 1) * (1 - args.alpha)), nn) - 1] if nn else 1.0
            for f, d, v, r in b_pairs:
                if fold[d] != k:
                    continue
                lat = lattices[f]
                C = [u for u, pu in post(f, r).items() if 1.0 - pu <= q_k + 1e-12]
                s_ = scorer.score_node(lca(lat, C), v, f)
                b = base_nodes[args.build].get((f, d, v), lat.top)
                per_doc[d].append(max(0.0, s_ - scorer.score_node(b, v, f)))
        losses[args.build][str(lam)] = {d: st.fmean(ls) for d, ls in per_doc.items()}
        print(f"[cpa] λ{lam} cross-fitted development losses on {len(per_doc)} documents "
              f"({K} folds), mean {st.fmean(losses[args.build][str(lam)].values()):.4f}", flush=True)

    # loss files in the shape lambda_mono --member-losses reads
    for inst in (args.build, args.pool):
        (RENDER / inst / "p_losses.CPA.json").write_text(json.dumps(
            dict(instance=inst, rho=float(args.rho), level=f"conformal(alpha={args.alpha})",
                 metric="release", sampler="entity", member="CPA", losses=losses[inst]), indent=1),
            encoding="utf-8")

    held = [r for r in rows if r["split"] == args.pool]
    worst = min(held, key=lambda r: r["coverage"]) if held else None
    L = ["# A conformal attacker: guaranteed coverage, measured along Λ", "",
         f"Split conformal over the attribute value, α = {args.alpha}: an empirical posterior of the "
         f"realised channel fitted on half of `{args.build}`, calibrated on a quarter, and tested on the remaining quarter (the `{args.build}` rows) and on "
         f"`{args.pool}`. The set C(r) contains the true value with probability ≥ {1 - args.alpha:.2f} "
         f"under exchangeability; the attacker names the set's lowest common ancestor, scored with the "
         f"release metric.", "",
         "| λ | split | entities | coverage | mean \\|C(r)\\| | release |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        flag = "" if r["coverage"] >= 1 - args.alpha - 1e-9 else " **below target**"
        L.append(f"| λ{r['lam']} | {r['split']} | {r['entities']:,} | {r['coverage']:.3f}{flag} | "
                 f"{r['mean_set']:.2f} | {r['release']:.4f} |")
    L += ["", "## How to read it", "",
          f"**Coverage is the guarantee, and the held-out column is its test.** Inside `{args.build}` "
          f"calibration and test are exchangeable by construction, so coverage there should sit at or "
          f"above {1 - args.alpha:.2f}. On `{args.pool}` exchangeability is an assumption"
          + (f"; the lowest held-out coverage is {worst['coverage']:.3f} at λ{worst['lam']}"
             + (" — at or above target, so the assumption survives the check." if worst['coverage'] >=
                1 - args.alpha - 1e-9 else " — **below target**, so on this split the guarantee does "
                "not hold and must not be claimed.") if worst else ".") + "", "",
          "**Set size is the leakage.** A small C(r) means the attacker narrows the value to a few "
          "candidates with guaranteed confidence. It should grow along Λ, since a larger λ generalizes "
          "more.", "",
          "**Release is the bridge to the certificate.** It is what this attacker can assert, scored the "
          "way every member of L is. Where it exceeds the ensemble's row it should join L; where it does "
          "not, its value is the guarantee it carries, which no other member has.", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "conformal_attacker.json").write_text(json.dumps(
        dict(alpha=args.alpha, build=args.build, pool=args.pool, rows=rows), indent=1),
        encoding="utf-8")
    (OUT / "conformal_attacker.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n[cpa] → {OUT / 'conformal_attacker.md'}")


if __name__ == "__main__":
    main()
