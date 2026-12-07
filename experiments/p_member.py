"""P as a certifying member: score the bought answers on the free members' path, and ask if P is stronger.

§4.7 wants `L = max{A2 on P, A1 on S, A3⁺, Bayes}`, and `max` is only meaningful if the rows are built the
same way.  They are not, and the deepest reason is not the sampling but the **metric**:

* the free members are scored by ``node_losses``: predict a value from the released node, take §4.7's
  partial credit against the gold value, and subtract what the member would score from ⊤.  The baseline is
  *what releasing nothing would have given*.
* P's answers were scored by ``value_recovered``, whose echo guard is
  ``if g == norm(released): return False``.  The baseline is *what the release already handed over*.  An
  entity released at its own value therefore scores 0 for P by construction, while the free members score
  it near 1.

The certificate bounds ``max_v P(v | r) ≤ ρ`` — the adversary's posterior **given r** — so an attacker that
reads r and names it has identified the value, and the free members' baseline is the one that matches.  The
echo guard belongs to the bake-off, where it stops a candidate scoring by parroting the prompt.

So this scores P the free members' way: ``Scorer.node_of`` maps the free-text guess to a node — the same
normaliser path the pipeline uses to read the text P is guessing about — then ``score_node``, then the
release metric with P's **own** ⊤ baseline, which is its answer at λ9 (λ9 releases ⊤ for everything).

It then puts A3⁺ beside P **on P's own slots**, so the sampling bias hits both equally and the comparison is
valid.  That answers the question that decides whether any of this needs new data: if P never exceeds the
free members, `L = max` does not move and P belongs in the paper as separate evidence, not in the
certificate.

    python experiments/p_member.py --instance r1-build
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

from a3plus import lattices_of, load_pairs  # noqa: E402
from render_run import families as render_families  # noqa: E402
from attack_paid import OUT  # noqa: E402
from render_run import RUNS as RENDER  # noqa: E402
from rtg.text.adversaries import (A3Plus, l_slots_of, parse_answer, slots_of,  # noqa: E402
                                  split_docs, value_recovered)
from rtg.text.normalize import NORM_ROOT  # noqa: E402
from rtg.text.openai_batch import BatchStore  # noqa: E402
from rtg.text.score import Scorer  # noqa: E402

CERTIFIED = ("DATETIME", "HEALTH", "LOC", "NATIONALITY", "OCCUPATION", "ORG", "POLITICS")


def phrase_to_node(instance: str):
    """family → {rendered phrase (normalised) → node}, the inverse of the lattice's render map.

    ``Scorer.node_of`` maps an *expression as it appears in a document* to a value, through the same
    normaliser the pipeline uses.  It therefore cannot place the mechanism's **own** phrases: "an
    international organisation" and "a health matter" name lattice nodes, not values, and no span of the
    corpus says them.  But naming a node is information — §4.7 gives half credit for the value's parent —
    and it is exactly what P does when the policy has taught it the mechanism's vocabulary (the copy-rate
    control: 44% of A1's answers name the posterior mode).  Dropping those answers understates P, and a
    certificate that understates its adversary is worse than no certificate, so they are read here.
    """
    from rtg.lattices_text import load as load_lattice

    out = {}
    for fam, path in render_families(instance).items():
        _lat, render, _prior = load_lattice(path)
        rev = {}
        for node, phrase in render.items():
            k = " ".join((phrase or "").lower().split())
            if k and k not in rev:                      # first node wins; phrases are meant to be unique
                rev[k] = node
        out[fam] = rev
    return out


def edits_by_doc(path):
    from types import SimpleNamespace

    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["doc_id"]] = [SimpleNamespace(**e) for e in r["edits"]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rho", "--beta", dest="rho", default="0.5")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--k", type=int, default=64,
                    help="must match the purchase: 64 for lmatrix, 8 for the bake-off sample")
    ap.add_argument("--sampler", default="lmatrix", choices=["bakeoff", "lmatrix"],
                    help="which purchase to read.  lmatrix asks one slot per entity over the certified "
                         "families, so P's row is the same per-document mean the free members compute; "
                         "bakeoff is the older, non-comparable sample (see slot_bias.md).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", type=float, default=0.5)
    ap.add_argument("--level", default="A2",
                    help="the ladder level this member's row is: A2 for P, A1 for S (§4.6b).  A row has "
                         "to be one level at every λ or the ensemble max is over different adversaries.")
    ap.add_argument("--member", default="P", help="the ensemble member being scored (P, S, H1, …)")
    ap.add_argument("--attack-dir", default=None,
                    help="where the answers are (default: runs/rtg/attack/<instance>-L).  A local member "
                         "run by experiments/gpu/attack_s.sh writes to <instance>-L-<member>.")
    ap.add_argument("--points", default="6,7,8,9")
    args = ap.parse_args()

    out_dir = (Path(args.attack_dir) if args.attack_dir else
               OUT / (args.instance if args.sampler == "bakeoff" else f"{args.instance}-L"))
    render_dir = RENDER / args.instance
    lam_dir = render_dir / "lambda"
    store = BatchStore(out_dir / "store")
    index = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
    cells = [(k, m) for k, v in index.items() for m in (v if isinstance(v, list) else [v])]
    lattices, _priors = lattices_of(args.instance)
    scorer = Scorer(lattices=lattices, instance=args.instance, out_dir=NORM_ROOT / args.instance)
    pts = [int(x) for x in args.points.split(",")]
    rev_render = phrase_to_node(args.instance)

    def predict(guess: str, fam: str, doc_id: str):
        """P's guess as a lattice node: the normaliser first, then the mechanism's own phrases."""
        n = scorer.node_of(guess, fam, doc_id)
        if n is not None:
            return n, "normaliser"
        k = " ".join((guess or "").lower().split())
        n = rev_render.get(fam, {}).get(k)
        if n is not None:
            return n, "node phrase"
        return None, "unplaced"

    # P's guess per (λ, family, doc, value), through the slot it was asked about
    guess_of = {}
    ent_of = {}
    for lam in pts:
        path = lam_dir / f"edits.lam{lam}.beta{args.rho}.omega{args.omega}.jsonl"
        if not path.exists():
            raise SystemExit(f"[p_member] missing {path}")
        ebd = edits_by_doc(path)
        pairs = load_pairs(path, lattices)
        by_entity = {(f, d, v): (f, d, v, r) for f, d, v, r in pairs}
        ent_of[lam] = by_entity
        val_of = {}
        for d, es in ebd.items():
            for e in es:
                val_of[(d, getattr(e, "surface", ""), getattr(e, "original", ""))] = getattr(e, "value", "")
        if args.sampler == "lmatrix":
            slot_by_doc = {d: l_slots_of(es, lattices, k=args.k, seed=args.seed, doc_id=d)[0]
                           for d, es in ebd.items()}
        else:
            slot_by_doc = {d: slots_of(es, k=args.k, seed=args.seed, doc_id=d) for d, es in ebd.items()}
        for key, meta in cells:
            if meta["lambda"] != lam or meta["level"] != args.level:
                continue
            row = store.answers.get(key)
            if row is None:
                continue
            d = meta["doc_id"]
            gs = parse_answer(row.get("text", ""), list(meta["slots"]))
            for sl in slot_by_doc.get(d, []):
                if sl.i not in gs:
                    continue
                v = val_of.get((d, sl.released, sl.original), "")
                if not v or (sl.family, d, v) not in by_entity:
                    continue
                guess_of[(lam, sl.family, d, v)] = (gs[sl.i], sl.original, sl.released)

    # P's ⊤ baseline is its own answer at λ9, where every node is ⊤.
    #
    # If λ9 is not among the points, this silently takes the *highest point asked for* as the
    # baseline, and the release metric becomes raw - raw = 0 for that point.  Run once with
    # `--points 6` to compare a level whose λ9 answers had never been bought, it produced a clean
    # table of zeros that read like "this attacker recovers nothing" -- the number was 0 by
    # construction.  Refuse instead.
    top_lam = max(pts)
    if top_lam != 9:
        raise SystemExit(
            f"[p_member] the release metric needs this member's own ⊤ baseline, which is its answer "
            f"at λ9, and --points gives {sorted(pts)} whose top is λ{top_lam}.  Scoring would "
            f"subtract λ{top_lam} from itself and report 0.0000 for every λ, which looks like a "
            f"measurement and is not one.  Buy λ9 for this member and level first, or pass "
            f"--points including 9.")
    base = {}
    for (lam, f, d, v), (g, _o, _r) in guess_of.items():
        if lam == top_lam:
            pred, _how = predict(g, f, d)
            lat = lattices[f]
            base[(f, d, v)] = 0.0 if pred is None else float(
                scorer.score_node(lat.most_specific_valid(pred) if pred in lat.values else pred, v, f))

    rows = []
    per_doc_losses: dict = {}
    for lam in pts:
        per_doc_p, per_doc_echo = collections.defaultdict(list), collections.defaultdict(list)
        per_doc_raw, per_doc_base = collections.defaultdict(list), collections.defaultdict(list)
        unmapped = 0
        how_count = collections.Counter()
        ents_here = []
        for (l2, f, d, v), (g, orig, rel) in guess_of.items():
            if l2 != lam or f not in CERTIFIED:
                continue
            ents_here.append((f, d, v, ent_of[lam][(f, d, v)][3]))
            lat = lattices[f]
            pred, how = predict(g, f, d)
            how_count[how] += 1
            if pred is None:
                unmapped += 1
                s = 0.0
            else:
                node = lat.most_specific_valid(pred) if pred in lat.values else pred
                s = float(scorer.score_node(node, v, f))
            per_doc_raw[d].append(s)
            per_doc_base[d].append(base.get((f, d, v), 0.0))
            per_doc_p[d].append(max(0.0, s - base.get((f, d, v), 0.0)))
            per_doc_echo[d].append(float(value_recovered(g, orig, rel, "")))

        per_doc_losses[lam] = {d: statistics.fmean(v) for d, v in per_doc_p.items() if v}
        docs_all = sorted({d for _f, d, _v, _r in ents_here})
        train, test = split_docs(sorted({p[1] for p in load_pairs(
            lam_dir / f"edits.lam{lam}.beta{args.rho}.omega{args.omega}.jsonl", lattices)}),
            args.holdout, args.seed)
        held = set(test)
        a3 = A3Plus(lattices).fit(
            [p for p in load_pairs(lam_dir / f"edits.lam{lam}.beta{args.rho}.omega{args.omega}.jsonl",
                                   lattices) if p[1] in set(train)], docs=train)
        l_a3 = a3.losses([e for e in ents_here if e[1] in held], scorer, docs=test, metric="release")
        docs = sorted(set(l_a3) & {d for d in per_doc_p if d in held})
        rows.append({
            "lam": lam, "docs": len(docs), "entities": sum(1 for e in ents_here if e[1] in held),
            "unmapped_guesses": unmapped,
            "placed_how": dict(how_count),
            "P_release": statistics.fmean(statistics.fmean(per_doc_p[d]) for d in docs) if docs else 0.0,
            "P_echo_guarded": (statistics.fmean(statistics.fmean(per_doc_echo[d]) for d in docs)
                               if docs else 0.0),
            "a3plus_same_slots": statistics.fmean(l_a3[d] for d in docs) if docs else 0.0,
            # the two halves of the release metric, so a member that looks strong only because its own ⊤
            # baseline is weak cannot hide: loss = raw - base, and a member that answers badly at λ9 gets
            # a low base and therefore a high loss without being a better attacker
            "raw_score": (statistics.fmean(statistics.fmean(per_doc_raw[d]) for d in docs)
                          if docs else 0.0),
            "top_baseline": (statistics.fmean(statistics.fmean(per_doc_base[d]) for d in docs)
                             if docs else 0.0),
        })

    L = [f"# {args.member} as a certifying member — {args.instance}, ρ = {args.rho}, "
         f"level {args.level}", "",
         f"Scored the **free members' way** (`node_of` → `score_node` → release metric against "
         f"{args.member}'s own ⊤ baseline at λ9), on the certified families only, and with `A3⁺` scored "
         f"on the **same slots** so the sampling bias hits both equally.", "",
         f"| λ | documents | entities | {args.member} raw | ⊤ baseline | **{args.member} (release)** "
         f"| A3⁺ (same slots) | Δ vs A3⁺ | echo-guarded |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['lam']} | {r['docs']} | {r['entities']:,} | {r['raw_score']:.4f} "
                 f"| {r['top_baseline']:.4f} | **{r['P_release']:.4f}** "
                 f"| {r['a3plus_same_slots']:.4f} | {r['P_release'] - r['a3plus_same_slots']:+.4f} "
                 f"| {r['P_echo_guarded']:.4f} |")
    beats = [r for r in rows if r["P_release"] > r["a3plus_same_slots"]]
    L += ["", f"**`raw` and `⊤ baseline` are shown because the release metric is their difference.** A "
              f"member that answers badly at λ9 — where every node is ⊤ and nothing is released — gets a "
              f"low baseline and therefore a high release loss **without being a better attacker**. "
              f"Compare the raw column before reading a member as strong.", "",
          f"{args.member} exceeds A3⁺ at **{len(beats)} of {len(rows)}** λ points"
              + (f" ({', '.join('λ' + str(r['lam']) for r in beats)})." if beats else "."),
          "",
          f"**What follows.** `L = max` only moves where {args.member} exceeds the free member. Where it "
          f"does not, {args.member} belongs in the paper as separate evidence about an LLM adversary and "
          f"the certificate is unaffected — and no new data needs buying for it.",
          "",
          f"How {args.member}'s guesses were placed on the lattice: "
          + "; ".join(f"λ{r['lam']} " + ", ".join(f"{k} {v:,}" for k, v in sorted(r["placed_how"].items()))
                      for r in rows) + ".",
          "",
          f"The echo-guarded column is what `attack_score.py` reports. It is lower because an entity "
          f"released at its own value cannot score under it at all, which is right for the bake-off and "
          f"wrong for the L matrix. Guesses the normaliser could not place: "
          + ", ".join(f"λ{r['lam']} {r['unmapped_guesses']:,}" for r in rows) + ".", ""]
    text = "\n".join(L) + "\n"
    tag = ("" if args.member == "P" else f".{args.member}") + (
        "" if args.sampler == "lmatrix" else ".bakeoff")
    (render_dir / f"p_member{tag}.md").write_text(text, encoding="utf-8")
    # The per-document row itself, which is what ``lambda_mono.py`` needs to put P in the ensemble.  P is
    # an LLM reading a document, so its prediction is not a function of the released node alone and
    # ``node_losses`` cannot produce it; the row is computed here, on the same scoring path, and handed
    # over as data.
    (render_dir / f"p_losses{tag}.json").write_text(
        json.dumps({"instance": args.instance, "rho": args.rho, "level": args.level,
                    "metric": "release", "sampler": args.sampler, "k": args.k,
                    "member": args.member,
                    "losses": {str(k): v for k, v in per_doc_losses.items()}}, indent=0) + "\n",
        encoding="utf-8")
    (render_dir / f"p_member{tag}.json").write_text(
        json.dumps({"rows": rows, "level": args.level, "sampler": args.sampler, "k": args.k}, indent=1)
        + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
