"""E0 row 6: is the certificate's path Λ really nested, and is the adversary's loss non-increasing along it?

§4.5 builds Λ so that growing λ can only generalise more: λ1…λ6 admit more items (the lister's threshold
τ falls from 6/6 to 1/6) and λ7…λ9 raise every released node to an ancestor.  Two things follow, and this
script measures both rather than assuming either.

**The mechanism's nesting** is the exact claim, and it holds per entity: an entity present at λ_i and at
λ_j > λ_i must be released at the same node or a coarser one.  It is checkable without any adversary, and
it is the one that can fail for a reason the design note did not anticipate: an entity's released node is
the *finest node any of its mentions shows*, so a lower τ that admits a new mention of an entity already
in the edit set could expose a finer node than before — the draw is shared (``crn_u`` keys on doc, family
and value, not on λ) but the per-mention back-off is not.  Any such pair is printed with its nodes.

**The adversary's loss** is the weaker, noisier consequence, and the one §4.7 monotonizes: a document's
L_ij must be non-increasing in λ.  It need not be, even under perfect nesting, because L is a *mean* over
the document's entities and the τ filter changes that set — a document whose new entities are easier to
invert than its old ones has a rising curve with no nesting violation at all.  So the curve is reported
twice: over every entity the λ point admits (what §4.7 certifies) and over the entities common to all
nine points (the nesting claim alone, with the denominator held still).

    python experiments/lambda_mono.py --instance r1-build --rho 0.5

Output: runs/rtg/render/<instance>/lambda/monotonicity.md
"""

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from a3plus import RENDER, lattices_of, render_kernels  # noqa: E402
from rtg.text.adversaries import A3Plus, BayesRealised, load_pairs, split_docs  # noqa: E402
from rtg.text.score import Scorer, ensemble, monotonize, violation_rate  # noqa: E402

POINTS = list(range(1, 10))


def curve_stats(curves):
    """Violation rate over the λ grid, per document and pooled."""
    bad = pairs = 0
    per_doc = []
    for c in curves:
        n = len(c)
        if n < 2:
            continue
        p = n * (n - 1) // 2
        _mono, b = monotonize(c)
        bad += b
        pairs += p
        per_doc.append(b / p)
    return bad, pairs, (bad / pairs if pairs else float("nan")), per_doc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rho", "--beta", dest="rho", type=float, default=0.5)
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--holdout", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=0,
                    help="cross-fit the two fitted members over K hash-assigned folds instead of one "
                         "holdout, so the L matrix covers every document of the split rather than half "
                         "of it.  A3+ and Bayes are fitted here, not read from a file, so a single "
                         "holdout is why the pool's matrix covered 398 of 780.  Default 0 keeps the "
                         "single holdout, which is what the frozen runs used.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--points", default=None, help="comma separated subset of 1..9")
    ap.add_argument("--lam-dir", default=None,
                    help="the directory holding the λ edit files (default: <render>/lambda)")
    ap.add_argument("--sweep-from", default=None,
                    help="the render directory whose --sweep the BayesRealised member reads (default: the "
                         "instance's own).  The pool has no sweep of its own on purpose: the prereg fixes "
                         "its gate kernel to build's sweep, so nothing about the pool fits the mechanism, "
                         "and the certifying member has to read the same one.")
    ap.add_argument("--member-losses", default=None,
                    help="comma separated NAME=PATH, each a p_losses.json from experiments/p_member.py: "
                         "adds those members to the certifying ensemble.  §4.7 defines L as "
                         "max{A2 on P, A1 on S, A3+, Bayes}; pass both to get all four.")
    ap.add_argument("--p-losses", default=None,
                    help="a p_losses.json from experiments/p_member.py: adds **P** to the certifying "
                         "ensemble.  §4.7 defines L as max{A2 on P, A1 on S, A3+, Bayes} and this script "
                         "built only the last two, so the certificate it calibrates was about a weaker "
                         "adversary than the paper defines.  Measured on build: P exceeds A3+ at three of "
                         "the four lift-family points, by +0.075 at lambda7, so leaving it out understates "
                         "the risk rather than erring safe.")
    ap.add_argument("--dump-l", action="store_true",
                    help="write the per-document L matrix to l_matrix.<metric>.json.  CRC needs the matrix, "
                         "not its column means, and nothing persisted it before.")
    ap.add_argument("--metrics", default="release,score",
                    help="which losses to report; 'release' is the one the certificate uses")
    args = ap.parse_args()

    from rtg.text.channel import entities, sweep_entities

    out_dir = RENDER / args.instance
    lam_dir = Path(args.lam_dir) if args.lam_dir else out_dir / "lambda"
    lattices, priors = lattices_of(args.instance)
    scorer = Scorer(lattices=lattices, instance=args.instance, out_dir=None)
    pts = [int(x) for x in args.points.split(",")] if args.points else POINTS
    paths = {k: lam_dir / f"edits.lam{k}.beta{args.rho}.omega{args.omega}.jsonl" for k in pts}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        sys.exit("missing edit files, run experiments/gpu/render.sh with LAMBDA=1:\n  " + "\n  ".join(missing))

    sweep_dir = Path(args.sweep_from) if args.sweep_from else out_dir
    sweep = sweep_entities(sweep_dir, lattices)
    if not sweep:
        sys.exit(f"no sweep under {sweep_dir}: BayesRealised needs one.  For a pool instance pass "
                 f"--sweep-from runs/rtg/render/r1-build, which is the kernel the prereg fixes it to.")
    if args.sweep_from:
        print(f"[lambda] sweep from {sweep_dir} ({len(sweep):,} forced entities)", flush=True)
    per_point = {}          # k -> {(fam, doc, value): released}
    for k in pts:
        per_point[k] = {(f, d, v): r for f, d, v, r in load_pairs(paths[k], lattices)}

    # ---------------------------------------------------------------- the mechanism's nesting, per entity
    checked = viol = 0
    examples = collections.Counter()
    shown = []
    for i_idx, i in enumerate(pts):
        for j in pts[i_idx + 1:]:
            a, b = per_point[i], per_point[j]
            for key in set(a) & set(b):
                fam = key[0]
                lat = lattices[fam]
                checked += 1
                ra, rb = a[key], b[key]
                if rb == ra:
                    continue
                if rb in lat.ancestors(ra, inclusive=True):
                    continue
                viol += 1
                examples[fam] += 1
                if len(shown) < 12:
                    shown.append((f"λ{i}→λ{j}", fam, key[1], key[2], ra, rb))

    # ------------------------------------------------------------------- the adversary's loss along Λ
    all_docs = sorted({d for k in pts for _f, d, _v in per_point[k]})
    train, test = split_docs(all_docs, args.holdout, args.seed)
    held = set(test)
    # Hash-assigned folds, the convention conformal_attacker.py uses: sorted ECHR ids track filing
    # dates, so a contiguous fold would be one era of the court and the out-of-fold posterior would be
    # a different population.
    folds = None
    if args.folds and args.folds > 1:
        import hashlib

        folds = {d: int.from_bytes(hashlib.blake2b(f"{args.seed}\x1ffold\x1f{d}".encode("utf-8"),
                                                   digest_size=8).digest(), "big") % args.folds
                 for d in all_docs}
        test = list(all_docs)
        held = set(test)
        print(f"[lambda] cross-fitting A3+ and Bayes over {args.folds} folds: "
              f"{len(all_docs)} documents all scored, none by a model that saw it", flush=True)
    common = set.intersection(*(set(per_point[k]) for k in pts)) if pts else set()

    specs = []
    if args.member_losses:
        for part in args.member_losses.split(","):
            name, _, path = part.partition("=")
            if not path:
                sys.exit(f"--member-losses wants NAME=PATH, got {part!r}")
            specs.append((name.strip(), path.strip()))
    if args.p_losses:
        specs.append(("P", args.p_losses))
    extra_rows = {}
    for name, path in specs:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("metric") != "release":
            sys.exit(f"{path} holds metric {d.get('metric')!r}; an ensemble row must be 'release', the "
                     f"one the certificate uses.")
        rowsd = {int(k): v for k, v in d["losses"].items()}
        miss = [k for k in pts if k not in rowsd]
        if miss:
            sys.exit(f"{path} has no row for λ{miss}: {name} must be scored at every point of Λ or the "
                     f"ensemble is a max over different axes.")
        if d.get("member") and d["member"] != name:
            sys.exit(f"{path} says member {d['member']!r} but was passed as {name!r}; a mislabelled row "
                     f"would be averaged into the wrong member.")
        extra_rows[name] = rowsd
        print(f"[lambda] {name} from {path} ({d.get('sampler')}, k={d.get('k')})", flush=True)

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    members = ("a3plus", "bayes") + tuple(sorted(extra_rows)) + ("L",)
    rows = {m: {n: collections.defaultdict(lambda: [float("nan")] * len(pts))
                for n in members} for m in metrics}
    rows_common = {m: {n: collections.defaultdict(lambda: [float("nan")] * len(pts))
                       for n in members} for m in metrics}
    member_means = {m: collections.defaultdict(list) for m in metrics}

    for col, k in enumerate(pts):
        pairs = [(f, d, v, r) for (f, d, v), r in per_point[k].items()]
        ents, _rep = entities(paths[k], lattices)
        if folds is None:
            a3 = A3Plus(lattices).fit([p for p in pairs if p[1] in set(train)], docs=train)
            bay = BayesRealised(lattices, priors, args.rho,
                                kernels=render_kernels(paths[k])).fit(ents, docs=train, sweep=sweep)
        else:
            # One model per fold, each fitted on the other folds.  `_Folded` answers losses() by asking
            # whichever fold's model did not see that document, so the call sites below are unchanged.
            fitted = []
            for kk in range(args.folds):
                fit_docs = [d for d in all_docs if folds[d] != kk]
                fs = set(fit_docs)
                fitted.append((
                    kk,
                    A3Plus(lattices).fit([p for p in pairs if p[1] in fs], docs=fit_docs),
                    BayesRealised(lattices, priors, args.rho,
                                  kernels=render_kernels(paths[k])).fit(ents, docs=fit_docs,
                                                                       sweep=sweep)))

            class _Folded:
                def __init__(self, which):
                    self.which = which

                def losses(self, prs, sc, docs=None, metric="release"):
                    want = set(docs) if docs is not None else set(all_docs)
                    out = {}
                    for kk, a, b in fitted:
                        mine = [d for d in want if folds[d] == kk]
                        if not mine:
                            continue
                        m = a if self.which == "a3" else b
                        out.update(m.losses(prs, sc, docs=mine, metric=metric))
                    return out

            a3, bay = _Folded("a3"), _Folded("bay")
        sub = [p for p in pairs if p[:3] in common]
        for met in metrics:
            la = a3.losses(pairs, scorer, docs=test, metric=met)
            lb = bay.losses(pairs, scorer, docs=test, metric=met)
            # The LLM members only have a row for the metric the certificate uses; mixing one into
            # another metric would be a max over different quantities.
            held = set(test)
            lx = ({n: {d: v for d, v in r.get(k, {}).items() if d in held} for n, r in extra_rows.items()}
                  if met == "release" else {})
            ca = a3.losses(sub, scorer, docs=test, metric=met)
            cb = bay.losses(sub, scorer, docs=test, metric=met)
            keep = set(ca) | set(cb)
            parts = {"a3plus": la, "bayes": lb, **lx}
            cparts = {"a3plus": ca, "bayes": cb,
                      **{n: {d: v for d, v in r.items() if d in keep} for n, r in lx.items()}}
            lm, cm = ensemble(parts), ensemble(cparts)
            triples = [("a3plus", la, ca), ("bayes", lb, cb)]
            triples += [(n, lx[n], cparts[n]) for n in sorted(lx)]
            triples.append(("L", lm, cm))
            for name, d_all, d_com in triples:
                for d, v in d_all.items():
                    rows[met][name][d][col] = v
                for d, v in d_com.items():
                    rows_common[met][name][d][col] = v
                member_means[met][name].append(
                    statistics.fmean(d_all.values()) if d_all else float("nan"))
        print(f"[lambda_mono] λ{k} done", flush=True)

    lines = [f"# Λ monotonicity — {args.instance}, ρ = {args.rho}, ω = {args.omega} (E0 row 6)", "",
             f"{len(pts)} λ points, {len(all_docs)} documents, fitted on {len(train)} and scored on "
             f"{len(test)}.  {len(common):,} entities appear at every λ point.", ""]

    lines += ["## The mechanism's nesting (exact, no adversary)", "",
              f"{checked:,} (entity, λ_i < λ_j) pairs where the entity appears at both.  A violation is a "
              f"released node at λ_j that is **not** the same as, or an ancestor of, the node at λ_i.", "",
              f"**{viol:,} violations ({viol / checked:.4%})**" if checked else "no pairs to check", ""]
    if shown:
        lines += ["| λ pair | family | document | value | node at λ_i | node at λ_j |", "|---|---|---|---|---|---|"]
        lines += [f"| {a} | {f} | {d} | {v[:30]} | {ra[:28]} | {rb[:28]} |" for a, f, d, v, ra, rb in shown]
        lines += ["", "by family: " + ", ".join(f"{f} {n}" for f, n in examples.most_common()), ""]

    for met in metrics:
        what = ("release-attributable, max(0, score(r) − score(⊤)) — the loss the certificate uses"
                if met == "release" else "raw §4.7 partial-credit score")
        lines += [f"## The adversary's loss along Λ — metric `{met}`", "", f"{what}.", "",
                  "| member | " + " | ".join(f"λ{k}" for k in pts) + " |",
                  "|---" * (len(pts) + 1) + "|"]
        absent = [n for n in members if not member_means[met][n]]
        for name in members:
            if not member_means[met][name]:
                continue            # an LLM member has a row for 'release' only; a blank row reads as 0
            lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in member_means[met][name]) + " |")
        if absent:
            lines += ["", f"**{', '.join(absent)} {'is' if len(absent) == 1 else 'are'} not in this "
                          f"table.** Those members are scored by experiments/p_member.py on the "
                          f"`release` metric alone — the one the certificate uses — so they have no row "
                          f"here, and `L` above is the max over the members that do."]
        lines += ["", "### Out-of-order pairs (E0 row 6 wants ≤ 5%)", "",
                  "| member | entities counted | documents | out-of-order pairs | rate | docs with any |",
                  "|---|---|---|---|---|---|"]
        for label, table in (("every entity at that λ", rows[met]),
                             ("entities common to all λ", rows_common[met])):
            for name in members:
                curves = [[x for x in c if x == x] for c in table[name].values()]
                curves = [c for c in curves if len(c) == len(pts)]
                bad, pairs_n, rate, per_doc = curve_stats(curves)
                any_bad = sum(1 for r in per_doc if r > 0)
                lines.append(f"| {name} | {label} | {len(curves)} | {bad:,} / {pairs_n:,} | "
                             f"**{rate:.2%}** | {any_bad} |")
        # "nine" was hardcoded here, which printed "all nine points" on a --points 6,7,8,9 run (4 points)
        lines += ["", f"A document is counted only where it has a loss at all {len(pts)} λ points of this "
                      "run; the suffix-max of §4.7 repairs the rest, and this is the rate it repairs.", ""]

    (lam_dir / "monotonicity.md").write_text("\n".join(lines), encoding="utf-8")
    json.dump({"instance": args.instance, "beta": args.rho, "omega": args.omega, "points": pts,
               "nesting_checked": checked, "nesting_violations": viol,
               "member_means": {m: dict(v) for m, v in member_means.items()},
               "n_common_entities": len(common)},
              open(lam_dir / "monotonicity.json", "w"), indent=1)
    if args.dump_l:
        # The matrix, not its column means.  CRC calibrates on rows — one per document, one column per λ —
        # and this is the only place it exists.  ``members`` is written with it so a consumer cannot mistake
        # a two-member L for the four-member one §4.7 defines.
        for met in metrics:
            # Sorted by document id: the insertion order here is inherited from dicts further down and
            # varied between identical runs, so the file changed bytes without changing a number and
            # `git status` could not tell a new result from a re-run.
            doc_rows = {d: rows[met]["L"][d] for d in sorted(rows[met]["L"])
                        if not any(x != x for x in rows[met]["L"][d])}   # a document missing a λ: CRC needs a full row
            path = lam_dir / f"l_matrix.{met}.json"
            json.dump({"instance": args.instance, "beta": args.rho, "omega": args.omega,
                       "points": pts, "metric": met, "members": list(members),
                       "member_losses_from": dict(specs),
                       "documents": len(doc_rows), "dropped_incomplete": len(rows[met]["L"]) - len(doc_rows),
                       "rows": doc_rows,
                       "per_member": {m: {d: rows[met][m][d] for d in doc_rows if d in rows[met][m]}
                                      for m in members}},
                      open(path, "w"), indent=0)
            print(f"[lambda_mono] → {path} ({len(doc_rows)} rows × {len(pts)} λ)", flush=True)
    print("\n".join(lines))
    print(f"\n[lambda_mono] → {lam_dir / 'monotonicity.md'}")


if __name__ == "__main__":
    main()
