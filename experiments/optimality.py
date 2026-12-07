"""Is the certified adversary strong enough to be worth certifying against?  (docs/experiments.md §4.7)

A certificate is only as convincing as the attacker it survives, and the cheapest way to make a mechanism
look private is to certify it against a weak one.  ``a3plus.py --decompose`` already prints A3⁺ beside
Bayes(q̃ᵛ, π_ent) — the optimal inverter of the channel the text actually realised — and the two family means
sit on top of each other.  Family means can agree by cancellation, so this script asks the question one level
down, where cancellation cannot hide:

    same decision     the share of held-out entities where A3⁺ and the Bayes rule name the *same* value
    discordant w / l  entities where exactly one of them is right
    McNemar           exact two-sided binomial on those discordant pairs, Bonferroni over the cells

Agreement on the decision is the claim that matters.  Two adversaries with the same mean can differ on half
the entities; two that name the same value on almost every entity *are* the same adversary, and then "the
attacker was weak" is not available as an objection — no inverter on (released node, prior) does better,
because the Bayes rule is by definition the best one.

Two companion numbers come out of the same pass, both about how much the realism of §4.7 buys:

    slack to ρ        ρ minus the largest max-posterior any model assigns, per family.  The LP promises
                      ≤ ρ; a certificate that lands far below it is sound but loose, and the distance says
                      how much utility the bound is leaving on the table.
    design error      Bayes(q*, π) against Bayes(q̃ᵛ, π_ent).  Certifying on the designed channel is the
                      shortcut this project did not take, and the gap is what that shortcut would have cost.

Build is in sample here exactly as it is for ``verify_beta.py``: π_ent, the kernels and both inverters are
fitted on the other half of the documents, but the lattice and its prior were built on all of build.  A clean
result is necessary, not sufficient; the out-of-sample test is the pool, after the freeze.

    python experiments/optimality.py --instance r1-build --rhos 0.2,0.5,0.8
"""

import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from scipy.stats import binomtest  # noqa: E402

from a3plus import RENDER, lattices_of, render_kernels, wilson  # noqa: E402
from rtg.lattices_r1 import PRIOR_ALPHA  # noqa: E402
from rtg.lattices_text import smoothed_prior  # noqa: E402
from rtg.rtg import feasible_thresholds, solve_rtg  # noqa: E402
from rtg.text.adversaries import A3Plus, split_docs  # noqa: E402

MIN_NODE = 30            # a node with fewer held-out entities cannot settle anything about the bound


def cells(lattices, priors, path, rho, holdout, seed):
    """One row per family: the decision-level comparison, the slack, and the design-channel error."""
    from rtg.text.channel import backoff_kernel, entities, posterior, realised_channel, sweep_entities

    ents, _report = entities(path, lattices)
    used = render_kernels(path)
    docs = sorted({e.doc_id for e in ents})
    train, test = split_docs(docs, holdout, seed)
    trs, tes = set(train), set(test)
    k_val = backoff_kernel(sweep_entities(Path(path).parent, lattices) or ents,
                           docs=train, identity=True, value=True)
    a3 = A3Plus(lattices).fit([(e.family, e.doc_id, e.value, e.released) for e in ents], docs=train)

    out = []
    for fam in sorted(lattices, key=lambda f: -sum(1 for e in ents if e.family == f)):
        held = [e for e in ents if e.family == fam and e.doc_id in tes]
        if not held:
            continue
        lat, pr = lattices[fam], priors[fam]
        # the LP cannot promise less than the commonest value's share, so the threshold that actually
        # binds is max(ρ, ρ_min) — comparing a posterior against the nominal ρ instead reads a family
        # whose ρ_min is above ρ (OCCUPATION: 0.446 at ρ = 0.2) as a violation when it is at its bound
        bmin = feasible_thresholds(pr)["beta_min"]
        rho_eff = max(rho, bmin)
        q = solve_rtg(lat, pr, rho_eff, kernel=used.get(fam)).q
        pe = smoothed_prior(collections.Counter(e.value for e in ents
                                                if e.family == fam and e.doc_id in trs), lat.values, PRIOR_ALPHA)
        q_val = realised_channel(q, k_val.get(fam, {}), lat)
        cache = {}

        def top1(qq, pp, r, tag):
            if (tag, r) not in cache:
                p_ = posterior(qq, pp, r)
                cache[(tag, r)] = (max(p_, key=lambda v: (p_[v], v)) if p_ else None,
                                   max(p_.values(), default=float("nan")))
            return cache[(tag, r)][0]

        def maxpost(qq, pp, r, tag):
            top1(qq, pp, r, tag)
            return cache[(tag, r)][1]

        same = win = lose = both = neither = 0
        a3_hit = bayes_hit = design_hit = 0
        for e in held:
            a = a3.top1(fam, e.released)
            b = top1(q_val, pe, e.released, "v")
            d = top1(q, pr, e.released, "d")
            same += a == b
            ha, hb = a == e.value, b == e.value
            a3_hit += ha
            bayes_hit += hb
            design_hit += d == e.value
            both += ha and hb
            win += ha and not hb
            lose += hb and not ha
            neither += not ha and not hb
        n = len(held)
        disc = win + lose
        p = binomtest(min(win, lose), disc, 0.5).pvalue if disc else 1.0

        # the slack is read where the bound can actually be tested: nodes with enough held-out entities
        by_node = collections.defaultdict(collections.Counter)
        for e in held:
            by_node[e.released][e.value] += 1
        worst = worst_node = realised = None
        for r, c in by_node.items():
            m = sum(c.values())
            if m < MIN_NODE:
                continue
            mp = maxpost(q_val, pe, r, "v")
            if mp == mp and (worst is None or mp > worst):
                worst, worst_node, realised = mp, r, max(c.values()) / m
        out.append({"family": fam, "n": n, "a3": a3_hit / n, "bayes": bayes_hit / n, "design": design_hit / n,
                    "same": same / n, "win": win, "lose": lose, "both": both, "neither": neither, "p": p,
                    "worst": worst, "worst_node": worst_node, "realised": realised,
                    "beta_eff": rho_eff, "bmin": bmin})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rhos", "--betas", dest="rhos", default="0.2,0.5,0.8")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--holdout", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    lattices, priors = lattices_of(args.instance)
    rhos = [float(b) for b in args.rhos.split(",")]
    rows = {}
    for rho in rhos:
        path = RENDER / args.instance / f"edits.beta{rho}.omega{args.omega}.jsonl"
        if not path.exists():
            print(f"[optimality] no render at ρ={rho}: {path}")
            continue
        rows[rho] = cells(lattices, priors, path, rho, args.holdout, args.seed)
        print(f"[optimality] ρ={rho}: {len(rows[rho])} families", flush=True)

    n_cells = sum(len(v) for v in rows.values())
    lines = [f"# Is A3⁺ the strongest inverter available?  — {args.instance} (ω = {args.omega})", "",
             "A3⁺ against Bayes(q̃ᵛ, π_ent), the optimal inverter of the realised channel, on the held-out half.",
             f"McNemar is exact and two-sided on the discordant entities; Bonferroni over the {n_cells} cells, "
             f"so a cell is 'different' only at p < {0.05 / max(n_cells, 1):.4f}.", ""]
    for rho, rs in rows.items():
        lines += [f"## ρ = {rho}", "",
                  "| family | held-out | A3⁺ | Bayes(q̃ᵛ) | gap | same decision | A3⁺ only / Bayes only | McNemar p |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rs:
            flag = " ⚠" if r["p"] < 0.05 / max(n_cells, 1) else ""
            lines.append(f"| {r['family']} | {r['n']:,} | {r['a3']:.3f} | {r['bayes']:.3f} | "
                         f"{r['a3'] - r['bayes']:+.3f} | {r['same']:.3f} | {r['win']} / {r['lose']} | "
                         f"{r['p']:.3f}{flag} |")
        lines.append("")
    diff = [(b, r) for b, rs in rows.items() for r in rs if r["p"] < 0.05 / max(n_cells, 1)]
    gaps = [abs(r["a3"] - r["bayes"]) for rs in rows.values() for r in rs]
    sames = [r["same"] for rs in rows.values() for r in rs]
    lines += [f"**{n_cells - len(diff)} of {n_cells} cells show no significant difference** between A3⁺ and the "
              f"Bayes rule after Bonferroni; the largest score gap in either direction is {max(gaps):.3f}, and "
              f"the two name the same value on {min(sames):.3f}–{max(sames):.3f} of held-out entities.", ""]
    if diff:
        lines.append("Cells where they differ: " + ", ".join(f"{f['family']} at ρ={b}" for b, f in diff) + ".")
        lines.append("")

    lines += ["## Slack: what the bound promises against what the realised channel allows", "",
              f"Per family, the node with the largest posterior over nodes with ≥ {MIN_NODE} held-out entities.  "
              "ρ_eff = max(ρ, ρ_min) is the threshold that binds, because the LP cannot promise less than the "
              "commonest value's share.  `realised` is the top value's share at that node, `Bayes(q̃ᵛ)` the "
              "posterior the optimal inverter assigns there.  Slack near zero is the mechanism sitting on its "
              "bound — tight, no utility wasted; **negative slack is the realised channel above the designed "
              "threshold at that node**, which is a model statement and not itself a violation: the empirical "
              "test is `verify_beta.py`.", "",
              "| ρ | family | ρ_min | ρ_eff | node | realised | Bayes(q̃ᵛ) max post | slack to ρ_eff |",
              "|---|---|---|---|---|---|---|---|"]
    tight = over = 0
    for rho, rs in rows.items():
        for r in rs:
            if r["worst"] is None:
                continue
            slack = r["beta_eff"] - r["worst"]
            tight += abs(slack) <= 0.01
            over += slack < -0.01
            lines.append(f"| {rho} | {r['family']} | {r['bmin']:.3f} | {r['beta_eff']:.3f} | "
                         f"{r['worst_node'][:28]} | {r['realised']:.3f} | {r['worst']:.3f} | {slack:+.3f} |")
    lines += ["", f"{tight} of those nodes sit within 0.01 of ρ_eff; {over} sit more than 0.01 above it."]
    lines += ["", "## What certifying on the designed channel would have cost", "",
              "Bayes(q*, π) is the certificate as the LP states it; Bayes(q̃ᵛ, π_ent) is the same bound on the "
              "channel the render realised.  The ratio is the factor by which the shortcut would have been wrong.", "",
              "| ρ | family | Bayes(q*, π) | Bayes(q̃ᵛ, π_ent) | ratio |", "|---|---|---|---|---|"]
    for rho, rs in rows.items():
        for r in rs:
            ratio = (r["bayes"] / r["design"]) if r["design"] else float("inf")
            lines.append(f"| {rho} | {r['family']} | {r['design']:.3f} | {r['bayes']:.3f} | {ratio:.2f}× |")
    lines += ["", "Build is in sample: the lattice and π were built on all of build, so this is necessary and not "
                  "sufficient.  The out-of-sample test is the pool, after the freeze."]
    import json as _json
    (RENDER / args.instance / "optimality.json").write_text(_json.dumps(dict(
        cells=n_cells, different=len(diff), max_gap=max(gaps), same_min=min(sames), same_max=max(sames),
        rows={str(k): v for k, v in rows.items()}), indent=1, default=float), encoding="utf-8")
    out = RENDER / args.instance / "optimality.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[optimality] → {out}")


if __name__ == "__main__":
    main()
