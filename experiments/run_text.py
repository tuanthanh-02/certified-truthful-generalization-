"""The nested path Λ of §4.5: one render per λ, de-duplicated for the attack queue (docs/experiments.md §8).

``render_run.py`` sweeps ρ, the privacy knob.  Λ is the other axis, the one the certificate is *selective*
over: it decides how much of the document the mechanism touches at all.

    λ1…λ6   the edit set is the expressions the lister voted for at conf ≥ τ, τ = 6/6 … 1/6, cumulative
    λ7…λ9   as λ6, then every released node is raised to an ancestor at least ℓ steps above the value,
            ℓ ∈ {1, 2, ⊤}

Nesting is the property the whole construction rests on: the edit set grows with λ and the released node only
ever gets coarser, so an adversary's loss must be non-increasing along Λ (``rtg.text.score.monotonize``, E0
row 6 wants ≤ 5% of pairs out of order).  Two things here protect it.  The τ filter is a filter on items, so
the entity that survives at τ = 5/6 is the same entity at τ = 1/6 and draws the same u (``crn_u`` keys on
doc, family and value — not on λ).  And the raise for λ7…λ9 is applied *after* the draw, through
``render_document(lift=…)``: folding it into q would move mass between nodes, the inverse-CDF would send the
same u somewhere else, and the path would stop being nested.

Renders repeat across Λ — at τ = 6/6 and τ = 5/6 most documents come out identical — so each distinct
rendered text is written once and ``queue.json`` maps its hash to the λ points that produced it.  That is
what makes the paid attacker affordable: it answers per distinct text, not per λ.

    # GPU host (the NLI gate); one ρ at a time, the same ω as the ρ sweep
    python experiments/run_text.py --instance r1-build --rho 0.5 --device cuda
    # CPU, no model: the sampling and the rules only, to see the shape
    python experiments/run_text.py --instance r1-build --rho 0.5 --no-gate
    # rebuild report and queue from the edit files of an earlier run
    python experiments/run_text.py --instance r1-build --rho 0.5 --report-only

Output, under runs/rtg/render/<instance>/lambda/: edits.lam<k>.beta<ρ>.omega<ω>.jsonl, queue.json,
report.md.  The filename says `beta` because ρ was called β before 2026-11-11 and the prereg keeps the
on-disk spelling on purpose; `attack_paid.py` reads exactly this name.
"""

import os
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from render_run import RUNS, families, table, tally, targets_for  # noqa: E402
from rtg.lattices_text import load  # noqa: E402

# λ1…λ6 are thresholds on the lister's vote; λ7…λ9 reuse λ6's edit set and raise the node instead
TAUS = [6 / 6, 5 / 6, 4 / 6, 3 / 6, 2 / 6, 1 / 6]
LIFTS = [1, 2, "top"]


def lam_points():
    """The nine points of Λ as (name, τ, ℓ)."""
    out = [(f"lam{i + 1}", t, None) for i, t in enumerate(TAUS)]
    out += [(f"lam{7 + i}", TAUS[-1], l) for i, l in enumerate(LIFTS)]
    return out


def lifter(lattices, level):
    """``render_document(lift=…)``: raise the drawn node to an ancestor ≥ ``level`` steps above the value.

    The chain of a value is [value, parent, …, ⊤], so the node ℓ steps up is chain[ℓ], and a chain shorter
    than ℓ ends at ⊤ — which is why ℓ = "top" is simply the last element.  A node already coarser than ℓ is
    left alone: the raise is a floor, not a target, or λ8 would be *finer* than λ7 for some entities.
    """
    def lift(fam, value, node):
        lat = lattices[fam]
        chain = lat.ancestors(value, inclusive=True)
        if level == "top":
            return chain[-1]
        if node not in chain:
            return node
        return chain[min(max(chain.index(node), level), len(chain) - 1)]
    return lift


def doc_hash(rendered: str) -> str:
    return hashlib.blake2b(rendered.encode("utf-8"), digest_size=12).hexdigest()


def build_queue(out_dir, points, rho, omega):
    """hash → {"text": …, "lams": [...]}, one entry per distinct rendered document across Λ."""
    queue: dict = {}
    for name, _t, _l in points:
        path = out_dir / f"edits.{name}.beta{rho}.omega{omega}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            h = doc_hash(r["rendered"])
            e = queue.setdefault(h, {"doc_id": r["doc_id"], "lams": []})
            e["lams"].append(name)
    return queue


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rho", "--beta", dest="rho", default="0.5", help="one ρ; Λ is the axis here, ρ is held fixed")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--docs", default=None,
                    help="comma separated doc_ids: render only these (checking Λ's nesting on the "
                         "documents that broke it is much cheaper than re-rendering all 400)")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--root-phrase", dest="root_as_mark", action="store_false",
                    help="release the root as the family's phrase, not the mark '[...]' (the pre-2026-11-16 "
                         "render, for comparison only)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cpu", help="where the NLI model runs; 'cuda' must be asked for")
    ap.add_argument("--fallback-url", default=None)
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    ap.add_argument("--gate-unit", default="entity", choices=["entity", "mention"])
    ap.add_argument("--kernel-from", default=None, help="a render directory holding a --sweep (gate-aware LP)")
    ap.add_argument("--points", default=None, help="comma separated subset, e.g. lam6,lam9")
    ap.add_argument("--out-dir", default=None,
                    help="write here instead of runs/rtg/render/<instance>/lambda, so a trial render of a "
                         "changed gate cannot overwrite the renders every reported number rests on")
    args = ap.parse_args()
    args.sweep = False                       # render_pass does not use it, but targets_for's caller might

    rho = float(args.rho)
    out_dir = Path(args.out_dir) if args.out_dir else RUNS / args.instance / "lambda"
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = {f: load(p) for f, p in families(args.instance).items()}
    lattices = {f: lat for f, (lat, _r, _p) in loaded.items()}
    tops = {f: lat.top for f, lat in lattices.items()}
    points = lam_points()
    if args.points:
        want = set(args.points.split(","))
        points = [p for p in points if p[0] in want]

    if args.report_only:
        lines = [f"# Λ — {args.instance}, ρ = {rho} (rebuilt from the edit files)", ""]
        for name, t, l in points:
            path = out_dir / f"edits.{name}.beta{rho}.omega{args.omega}.jsonl"
            if not path.exists():
                print(f"[lambda] no {path.name}, skipping", flush=True)
                continue
            rows = [json.loads(x)["edits"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
            body, tot = table(tally(rows, tops), {}, gated=True)
            lines += [f"## {name} (τ = {t:.3f}" + (f", lift ≥ {l})" if l else ")"), "",
                      f"{len(rows)} documents, {tot['edits']:,} edits in target families, "
                      f"{tot['claims']:,} claiming something", ""] + body + ["", f"→ `{path.name}`", ""]
        queue = build_queue(out_dir, points, rho, args.omega)
        (out_dir / "queue.json").write_text(json.dumps(queue, indent=1), encoding="utf-8")
        lines += [f"Attack queue: {len(queue):,} distinct rendered documents over "
                  f"{sum(len(v['lams']) for v in queue.values()):,} (λ, document) pairs.", ""]
        text = "\n".join(lines)
        (out_dir / "report.md").write_text(text, encoding="utf-8")
        print("\n" + text)
        return

    from rtg.text.candidates import NORM_ROOT
    from rtg.text.lister import instance_docs

    norm = NORM_ROOT / args.instance / "normalized.jsonl"
    docs = [json.loads(l) for l in norm.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.docs:
        want = {d.strip() for d in args.docs.split(",") if d.strip()}
        docs = [d for d in docs if d["doc_id"] in want]
        if len(docs) != len(want):
            sys.exit(f"[lambda] asked for {len(want)} documents, found {len(docs)} in {norm}")
    if args.limit:
        docs = docs[:args.limit]
    texts = dict(instance_docs(args.instance, args.tab))

    gate = fallback = None
    if not args.no_gate:
        from rtg.text.gate import NliGate

        # the same cache as the ρ sweep on purpose: Λ re-renders the same sentences at other thresholds, and
        # a pair already scored there must not be paid for twice
        gate = NliGate(threshold=args.threshold, cache=RUNS / args.instance / "nli_cache.jsonl",
                       device=args.device)
        print(f"[lambda] NLI on {args.device}", flush=True)
    if args.fallback_url:
        from rtg.text.gate import PhraseFallback

        fallback = PhraseFallback(args.fallback_url, cache=RUNS / args.instance / "phrase_cache.jsonl")

    kernels = None
    if args.kernel_from:
        from rtg.text.channel import backoff_kernel, sweep_entities

        ents = sweep_entities(args.kernel_from, lattices)
        if not ents:
            sys.exit(f"[lambda] no sweep under {args.kernel_from}: run render_run.py --sweep there first")
        kernels = backoff_kernel(ents, identity=True, value=True)
        print(f"[lambda] gate kernel from {args.kernel_from} ({len(ents):,} forced entities)", flush=True)

    tg = targets_for(args.instance, 0.0, rhos=rho, kernels=kernels)
    targets = {f: t for f, (t, _b, _m) in tg.items()}
    lines = [f"# Λ — {args.instance}, ρ = {rho}, ω = {args.omega} ({len(docs)} documents)", "",
             "τ filters the items; the lift raises the node after the draw, so Λ stays nested.", ""]
    floors: dict = {}                    # (doc_id, family, value) -> the node the previous λ released
    for name, tau, level in points:
        kept = [{**d, "items": [it for it in d["items"] if it.get("conf", 1.0) >= tau - 1e-9]} for d in docs]
        n_items = sum(len(d["items"]) for d in kept)
        args.lift = lifter(lattices, level) if level is not None else None
        args.node_floor = (lambda d, f, v: floors.get((d, f, v))) if floors else None
        path = out_dir / f"edits.{name}.beta{rho}.omega{args.omega}.jsonl"
        stat, rows, n_new = render_pass_lift(kept, texts, targets, args, gate, fallback, path)
        update_floors(floors, kept, rows, lattices)
        body, tot = table(tally(rows, tops), {f: b for f, (_t, b, _m) in tg.items()}, gated=gate is not None)
        lines += [f"## {name} (τ = {tau:.3f}" + (f", lift ≥ {level})" if level is not None else ")"), "",
                  f"{n_items:,} items kept, {stat['edits']:,} edits, {tot['edits']:,} in target families, "
                  f"{tot['claims']:,} claiming something, {stat['backoffs']:,} back-offs", ""] + body + \
                 ["", f"→ `{path.name}`", ""]
        print(f"[lambda] {name}: τ={tau:.3f} lift={level} → {tot['edits']:,} target edits, "
              f"{n_new if n_new is not None else 0} new sentence pairs", flush=True)

    queue = build_queue(out_dir, points, rho, args.omega)
    (out_dir / "queue.json").write_text(json.dumps(queue, indent=1), encoding="utf-8")
    pairs = sum(len(v["lams"]) for v in queue.values())
    lines += [f"Attack queue: **{len(queue):,} distinct rendered documents** over {pairs:,} (λ, document) "
              f"pairs — the attacker answers {len(queue) / max(pairs, 1):.0%} of what a naive loop would ask.", ""]
    if gate is not None:
        lines += [f"NLI: {gate.model_name} ≥ {args.threshold}; {gate.calls:,} pairs scored this run.", ""]
    text = "\n".join(lines)
    (out_dir / "report.md").write_text(text, encoding="utf-8")
    print("\n" + text)


def update_floors(floors: dict, docs, rows, lattices) -> int:
    """Set each entity's floor to what **this** λ released — the bound the next λ may not go below.

    Two different "finest" are at work and conflating them is a bug that shipped once (2026-11-10, found by
    the 400-document render: 16 entities still released a finer node at a higher λ).  *Within* one λ the
    floor is the finest node any mention shows, because that is what the attacker reads
    (``rtg.text.channel.entities`` releases the entity there).  *Across* λ the floor must be overwritten,
    never minimised: it has to track the previous λ's release, which only ever coarsens.  Keeping the finest
    node ever seen instead let an entity that the gate had pushed to ⊤ at λ3 come back to its sampled node
    at λ6, because the floor still held λ1's finer release.

    Overwriting is sound precisely because the floor was already applied while this λ rendered, so this
    λ's release is at or above the previous floor; the two rules together make Λ nested by induction.  An
    entity absent from this λ keeps the floor it had, which is the right bound when it reappears later.
    Redacted spans and nodes the lattice does not know carry no release and are skipped.
    """
    seen: dict = {}
    for d, doc_rows in zip(docs, rows):              # render_pass_lift writes one row list per document
        for e in doc_rows:
            fam, value, node = e.get("family"), e.get("value"), e.get("node")
            lat = lattices.get(fam)
            if lat is None or value is None or node not in lat.nodes:
                continue
            k = (d["doc_id"], fam, value)
            cur = seen.get(k)
            if cur is None or lat.level(node) < lat.level(cur):
                seen[k] = node                       # within this λ: the finest mention, what is read
    floors.update(seen)                              # across λ: overwrite, so the floor only coarsens
    return len(seen)


def render_pass_lift(docs, texts, targets, args, gate, fallback, path):
    """``render_run.render_pass`` with the λ lift threaded through both of its passes."""
    import collections as _c

    from rtg.text.render import render_document, rendered_text

    lift = getattr(args, "lift", None)
    floor = getattr(args, "node_floor", None)
    n_new = None
    if gate is not None:
        from rtg.text.gate import collect_pairs

        dry = [(render_document(d, texts[d["doc_id"]], targets, args.omega, phrase_fallback=fallback,
                                gate_unit=args.gate_unit, lift=lift, node_floor=floor,
                                root_as_mark=getattr(args, "root_as_mark", False)), targets)
               for d in docs]
        n_new = gate.warm(collect_pairs(dry))
    stat, rows = _c.Counter(), []
    with open(path, "w", encoding="utf-8") as fh:
        for d in docs:
            log = render_document(d, texts[d["doc_id"]], targets, args.omega, gate=gate,
                                  phrase_fallback=fallback, gate_unit=args.gate_unit, lift=lift,
                                  node_floor=floor, root_as_mark=getattr(args, "root_as_mark", False))
            stat["docs"] += 1
            stat["edits"] += len(log.edits)
            stat["backoffs"] += log.gate_backoffs
            rows.append([vars(e) for e in log.edits])
            fh.write(json.dumps({"doc_id": log.doc_id, "rendered": rendered_text(log),
                                 "edits": rows[-1]}, ensure_ascii=False) + "\n")
    return stat, rows, n_new


if __name__ == "__main__":
    main()
