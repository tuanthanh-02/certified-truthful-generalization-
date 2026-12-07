"""A3⁺ on the build renders (docs/experiments.md §4.6, §4.7): the free member of the certifying ensemble.

A3⁺ is the learned inverter given the released node exactly — logistic regression on one-hot(r) → v.  It
needs no LLM and no GPU, so it is the first adversary that produces a real row of the L matrix at no cost,
and it is one of the two free members §4.7 certifies with:
L = max{A2 on P, A1 on S, **A3⁺**, Bayes(q̃ᵛ, π_ent)} — the fourth is ``experiments/bayes_member.py``.

It is also the adversary RTG is *supposed* to be hard against: it knows the mechanism's output alphabet
perfectly and learns the empirical posterior, so its accuracy is close to the Bayes bound the LP is solved
against.  Comparing the two says whether the LP's guarantee survives contact with the real prior.

    python experiments/a3plus.py --instance r1-build                 # every ρ present
    python experiments/a3plus.py --instance r1-build --rhos 0.5
    python experiments/a3plus.py --instance r1-build --in-sample     # labelled optimistic, for debugging

Output: runs/rtg/render/<instance>/a3plus.md and a3plus.<rho>.json (per-document losses, i.e. an L row).
"""

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rtg.adversary import BayesMechanismAwareAdversary  # noqa: E402
from rtg.lattices_text import OUT as LATTICE_DIR, load, smoothed_prior  # noqa: E402
from rtg.rtg import feasible_thresholds, solve_rtg  # noqa: E402
from rtg.lattices_r1 import PRIOR_ALPHA  # noqa: E402
from rtg.text.adversaries import A3Plus, load_pairs, split_docs  # noqa: E402
from rtg.text.score import Scorer  # noqa: E402

RENDER = ROOT / "runs" / "rtg" / "render"
R1 = {"HEALTH": "r1_health", "ORG": "r1_org", "OCCUPATION": "r1_occupation", "LOC": "r1_location",
      "NATIONALITY": "r1_nationality", "DATETIME": "r1_date", "ETHNIC": "r1_ethnic",
      "POLITICS": "r1_politics"}
R2 = {"OCCUPATION": "r2_occupation", "CITIZENSHIP": "r2_citizenship", "BIRTHPLACE": "r2_birthplace",
      "BIRTH_DECADE": "r2_birth_decade", "SEX": "r2_sex"}


def lattices_of(instance: str):
    fams = R2 if instance.startswith("r2-") else R1
    out, priors = {}, {}
    for fam, name in fams.items():
        p = LATTICE_DIR / f"{name}.json"
        if p.exists():
            lat, _render, prior = load(p)
            out[fam], priors[fam] = lat, prior
    return out, priors


def render_kernels(path) -> dict:
    """The gate kernel the render at ``path`` was solved with, or {} for a plain-LP render.

    A render made with ``--kernel-from`` drew r from the gate-aware LP's q, so reconstructing that q with
    the plain LP would analyse a mechanism that never ran.  render_run.py saves the kernel beside the edits.
    """
    from rtg.text.channel import kernel_from_json

    rho_tag = Path(path).name.split("edits.")[1].split(".omega")[0]       # "beta0.5" — the on-disk spelling, see the docs notation note
    kp = Path(path).parent / f"kernel.{rho_tag}.json"
    return kernel_from_json(json.loads(kp.read_text())) if kp.exists() else {}


def bayes_bound(lattices, priors, rho: float, pairs):
    """Top-1 accuracy of the exact Bayes adversary on the same released nodes — the LP's own bound.

    A3⁺ learns P(v | r) from a finite sample; Bayes is handed q* and π.  The gap between them is how much
    the attacker loses by having to learn rather than being told, on this much data.

    Both columns are **top-1 accuracy**, not the §4.7 score.  Reporting the score for A3⁺ against top-1
    for Bayes manufactured part of the gap on the first run: the score pays 0.5 for naming the parent, and
    for LOC that was 16% of its entities, so A3⁺ looked 0.077 better than an optimal adversary.
    """
    by_fam = collections.defaultdict(list)
    for fam, _doc, value, node in pairs:
        by_fam[fam].append((value, node))
    out = {}
    for fam, fp in by_fam.items():
        lat, prior = lattices[fam], priors[fam]
        bmin = feasible_thresholds(prior)["beta_min"]
        m = solve_rtg(lat, prior, max(rho, bmin))
        adv = BayesMechanismAwareAdversary(m, prior=prior)
        hit = sum(1 for value, node in fp if adv.top1(node) == value)
        out[fam] = (hit / len(fp), len(fp))
    return out


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)


def decompose(lattices, priors, path, rho: float, holdout: float, seed: int):
    """Split the gap between the certificate and the attacker into its causes (§4.7, 2026-10-30).

    Everything is at the entity unit (one CRN draw per document, family and value) and everything that is
    fitted — the prior π_ent, the gate kernels, both inverters — is fitted on the other half of the
    documents.  The lattice's own prior π is *not* clean here: it was counted over all of build, held-out
    documents included, so Bayes(q*, π) has seen the values it is scored on.  It is kept as the
    certificate as stated, not as a fair competitor.

        Bayes(q*, π)        the certificate as the LP states it
        Bayes(q*, π_ent)    designed channel, clean prior
        Bayes(q̃, π_ent)     realised channel, gate kernel pooled per sampled node
        Bayes(q̃ᴵ, π_ent)    realised channel, gate kernel split by identity release (r = v) or not
        Bayes(q̃ᵛ, π_ent)    realised channel, gate kernel per (r, v), shrunk towards the row above
        A3⁺                 learned inverter on the entity's finest released node
        A3⁺ all             learned inverter on every node the entity's mentions show

    A learned inverter cannot beat the Bayes adversary of the channel and prior that generated the data, so
    the first Bayes column that stops losing to A3⁺ names the model that describes the mechanism; and
    A3⁺ all against A3⁺ says whether the pattern of the gate's refusals leaks beyond the finest node.
    """
    from rtg.text.adversaries import A3PlusAllMentions
    from rtg.text.channel import backoff_kernel, entities, posterior, realised_channel, sweep_entities

    ents, report = entities(path, lattices)
    used = render_kernels(path)              # non-empty when the render came from the gate-aware LP
    docs = sorted({e.doc_id for e in ents})
    train, test = split_docs(docs, holdout, seed)
    trs, tes = set(train), set(test)
    k_pool = backoff_kernel(ents, docs=train, identity=False)
    k_iden = backoff_kernel(ents, docs=train, identity=True)
    k_val = backoff_kernel(sweep_entities(Path(path).parent, lattices) or ents, docs=train, identity=True, value=True)
    a3 = A3Plus(lattices).fit([(e.family, e.doc_id, e.value, e.released) for e in ents], docs=train)
    a3all = A3PlusAllMentions(lattices).fit(ents, docs=train)

    lines = [f"Entities: {len(ents):,} ({sum(e.mentions for e in ents):,} mentions); "
             f"{len(train)} documents fit everything, {len(test)} are scored. "
             f"q is the {'gate-aware' if used else 'plain'} LP's, as the render was."]
    if sum(report.values()):
        lines.append(f"Set aside: {dict(report)}")
    lines += ["", "| family | held-out | Bayes(q*, π) | Bayes(q*, π_ent) | Bayes(q̃, π_ent) | "
                  "Bayes(q̃ᴵ, π_ent) | Bayes(q̃ᵛ, π_ent) | A3⁺ | A3⁺ all | A3⁺ beats / loses to Bayes(q̃ᵛ, π_ent) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    cert = ["", "| family | node | held-out | realised [95%] | (q*, π) | (q*, π_ent) | (q̃ᴵ, π_ent) | (q̃ᵛ, π_ent) |",
            "|---|---|---|---|---|---|---|---|"]
    for fam in sorted(lattices, key=lambda f: -sum(1 for e in ents if e.family == f)):
        held = [e for e in ents if e.family == fam and e.doc_id in tes]
        if not held:
            continue
        lat, pr = lattices[fam], priors[fam]
        q = solve_rtg(lat, pr, max(rho, feasible_thresholds(pr)["beta_min"]), kernel=used.get(fam)).q
        models = {
            "q*pi": (q, pr),
            "q*pe": (q, None),
            "qtpe": (realised_channel(q, k_pool.get(fam, {}), lat), None),
            "qIpe": (realised_channel(q, k_iden.get(fam, {}), lat), None),
            "qVpe": (realised_channel(q, k_val.get(fam, {}), lat), None),
        }
        pe = smoothed_prior(collections.Counter(e.value for e in ents
                                                if e.family == fam and e.doc_id in trs), lat.values, PRIOR_ALPHA)
        models = {k: (qq, pp if pp is not None else pe) for k, (qq, pp) in models.items()}
        cache = {}

        def post(tag, r):
            if (tag, r) not in cache:
                qq, pp = models[tag]
                cache[(tag, r)] = posterior(qq, pp, r)
            return cache[(tag, r)]

        def top1(tag, r):
            p_ = post(tag, r)
            return max(p_, key=lambda v: (p_[v], v)) if p_ else None

        hits = collections.Counter()
        win = lose = 0
        for e in held:
            for tag in models:
                hits[tag] += top1(tag, e.released) == e.value
            a = a3.top1(fam, e.released) == e.value
            b = top1("qVpe", e.released) == e.value
            hits["a3"] += a
            hits["a3all"] += a3all.top1(fam, e.released_all or (e.released,)) == e.value
            win += a and not b
            lose += b and not a
        n = len(held)
        lines.append(f"| {fam} | {n:,} | {hits['q*pi'] / n:.3f} | {hits['q*pe'] / n:.3f} | "
                     f"{hits['qtpe'] / n:.3f} | {hits['qIpe'] / n:.3f} | **{hits['qVpe'] / n:.3f}** | {hits['a3'] / n:.3f} | "
                     f"{hits['a3all'] / n:.3f} | {win} / {lose} |")

        by_node = collections.defaultdict(collections.Counter)
        for e in held:
            by_node[e.released][e.value] += 1
        for r, c in sorted(by_node.items(), key=lambda kv: -sum(kv[1].values()))[:3]:
            m = sum(c.values())
            if m < 30:
                continue
            k = max(c.values())
            lo, hi = wilson(k, m)
            cells = []
            for tag in ("q*pi", "q*pe", "qIpe", "qVpe"):
                cv = max(post(tag, r).values(), default=float("nan"))
                cells.append(f"{cv:.3f}{' ⚠' if cv < lo else ''}")
            cert.append(f"| {fam} | {r[:28]} | {m} | {k / m:.3f} [{lo:.3f}, {hi:.3f}] | " + " | ".join(cells) + " |")
    cert += ["", "⚠ = the model's max posterior lies below the 95% lower bound of what the held-out entities "
                 "realised, i.e. that model understates leakage at that node."]
    return lines + cert



def fold_of(docs, seed, k):
    """Hash-assigned folds, the convention conformal_attacker.py uses.

    Not a contiguous split: sorted ECHR ids track filing dates, so a fold that is one era of the court
    would make the out-of-fold posterior a different population.
    """
    import hashlib

    return {d: int.from_bytes(hashlib.blake2b(f"{seed}\x1ffold\x1f{d}".encode("utf-8"),
                                             digest_size=8).digest(), "big") % k for d in docs}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rhos", "--betas", dest="rhos", default=None, help="comma separated; default every edits file present")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--holdout", type=float, default=0.5, help="share of documents held out for scoring")
    ap.add_argument("--folds", type=int, default=0, help='cross-fit the L row over K hash-assigned folds instead of one 50/50 split, so every document is scored by a model that never saw it and the row covers the whole split. Default 0 keeps the single holdout, which is what the frozen runs used.')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--in-sample", action="store_true",
                    help="fit and score on the same documents; the number is optimistic and is labelled")
    ap.add_argument("--bayes", action="store_true", help="also compute the exact Bayes bound (solves the LP)")
    ap.add_argument("--decompose", action="store_true",
                    help="split the certificate's gap into gate, prior and noise (solves the LP)")
    args = ap.parse_args()

    out_dir = RENDER / args.instance
    lattices, priors = lattices_of(args.instance)
    scorer = Scorer(lattices=lattices, instance=args.instance, out_dir=None)

    if args.rhos:
        rhos = [float(b) for b in args.rhos.split(",")]
    else:
        rhos = sorted(float(p.name.split("beta")[1].split(".omega")[0])
                       for p in out_dir.glob(f"edits.beta*.omega{args.omega}.jsonl"))
    if not rhos:
        sys.exit(f"no edit files in {out_dir}; run experiments/gpu/render.sh first")

    lines = [f"# A3⁺ — {args.instance} (ω = {args.omega})", "",
             f"Learned inverter on one-hot(released node), per family. "
             f"{'**In sample**: fitted and scored on the same documents, so these are upper bounds, not '
              'estimates.' if args.in_sample else f'Fitted on {1 - args.holdout:.0%} of documents and '
              f'scored on the held-out {args.holdout:.0%}.'}", ""]
    for rho in rhos:
        path = out_dir / f"edits.beta{rho}.omega{args.omega}.jsonl"
        pairs = load_pairs(path, lattices)
        docs = sorted({d for _f, d, _v, _r in pairs})
        if args.folds and not args.in_sample:
            # One model per fold, each fitted on the other folds; the row then covers every document
            # without any of them being scored by a model that saw it.  The single 50/50 split scores
            # only half the documents, which is why the pool's L matrix covered 398 of 780.
            fold = fold_of(docs, args.seed, args.folds)
            losses, model, train, test = {}, None, docs, docs
            for k in range(args.folds):
                fit_docs = [d for d in docs if fold[d] != k]
                sc_docs = [d for d in docs if fold[d] == k]
                mk = A3Plus(lattices).fit(pairs, docs=fit_docs)
                losses.update(mk.losses(pairs, scorer, docs=sc_docs))
                model = model or mk          # the per-family tables of fold 0, for the report only
        else:
            train, test = (docs, docs) if args.in_sample else split_docs(docs, args.holdout, args.seed)
            model = A3Plus(lattices).fit(pairs, docs=train)
            losses = model.losses(pairs, scorer, docs=test)

        per = collections.defaultdict(lambda: [0, 0.0])
        for fam, doc_id, value, node in pairs:
            if doc_id not in set(test):
                continue
            pred = model.top1(fam, node)
            c = per[fam]
            c[0] += 1
            if pred is not None:
                c[1] += scorer.score_node(lattices[fam].most_specific_valid(pred), value, fam)
        tot_n = sum(c[0] for c in per.values())
        tot_s = sum(c[1] for c in per.values())

        (out_dir / f"a3plus.beta{rho}.omega{args.omega}.json").write_text(
            json.dumps({"instance": args.instance, "beta": rho, "omega": args.omega,
                        "in_sample": args.in_sample, "holdout": args.holdout, "folds": args.folds,
                        "n_train_docs": len(train), "n_test_docs": len(test),
                        "losses": losses}, ensure_ascii=False, indent=1))
        lines += [f"## ρ = {rho}", "",
                  f"{len(train)} documents fitted, {len(test)} scored, {tot_n:,} entities, "
                  f"mean score **{tot_s / max(tot_n, 1):.3f}**, "
                  f"per-document loss mean {statistics.fmean(losses.values()) if losses else float('nan'):.3f}",
                  "", "| family | entities | mean score |", "|---|---|---|"]
        for fam in sorted(per, key=lambda f: -per[f][0]):
            n, sc = per[fam]
            lines.append(f"| {fam} | {n:,} | {sc / n:.3f} |")
        if model.unseen_values:
            lines += ["", f"Values the inverter never saw in training: {dict(model.unseen_values)} "
                          f"(scored 0, which is what an attacker trained on build would get)."]
        if args.bayes:
            lines += ["", "Top-1 accuracy for both columns (the §4.7 score is not comparable with it).", "",
                      "| family | A3⁺ top-1 | exact Bayes top-1 | gap |", "|---|---|---|---|"]
            held = set(test)
            bb = bayes_bound(lattices, priors, rho, [p for p in pairs if p[1] in held])
            top1 = collections.Counter()
            seen = collections.Counter()
            for fam, doc_id, value, node in pairs:
                if doc_id not in held:
                    continue
                seen[fam] += 1
                top1[fam] += (model.top1(fam, node) == value)
            for fam in sorted(bb, key=lambda f: -bb[f][1]):
                acc, _n = bb[fam]
                a3 = top1[fam] / seen[fam] if seen[fam] else float("nan")
                flag = "  **A3⁺ > Bayes**" if a3 > acc + 1e-9 else ""
                lines.append(f"| {fam} | {a3:.3f} | {acc:.3f} | {acc - a3:+.3f}{flag} |")
            lines += ["", "A3⁺ cannot beat Bayes on the distribution Bayes was given: where it does, the "
                          "prior the LP was solved against does not match the data (see §4.7)."]
        lines.append("")
        print(f"[a3plus] ρ={rho}: {tot_n:,} entities over {len(test)} held-out documents, "
              f"mean score {tot_s / max(tot_n, 1):.3f}", flush=True)

    if args.decompose:
        for rho in rhos:
            path = out_dir / f"edits.beta{rho}.omega{args.omega}.jsonl"
            lines += [f"## Decomposition, ρ = {rho}", ""]
            lines += decompose(lattices, priors, path, rho, args.holdout, args.seed)
            lines.append("")
            print(f"[a3plus] ρ={rho}: decomposition done", flush=True)

    text = "\n".join(lines)
    (out_dir / "a3plus.md").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
