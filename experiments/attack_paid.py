"""The Tier 1 paid attack: build every P request, price it, and send it only once that price is agreed.

The plan is the trimmed design of §4.8 v0.6, which brings Tier 1 down from 77k requests to ~37k:

* across the whole Λ grid, only **A2** — the strongest level, so the certificate is calibrated against the
  adversary it claims to bound;
* at **λ6 only**, also **A0** and **A1**, which is what makes the A3−A0 gap of Table 2 readable without
  paying for the ladder at every λ;
* baselines get **A0 + A1** (not wired here yet — their outputs are the sealed runs of a separate study; see `--plan`).

One request is one (document, λ, level): the judgment has to be in the prompt for the attack to be fair,
so asking slot by slot would re-send it per slot.  §4.6's note puts that at about $0.70 against $15 on 40
documents alone.

Everything a request costs is decided before anything is sent:

    python experiments/attack_paid.py --instance r1-build --dry-run     # prices it, sends nothing
    python experiments/attack_paid.py --instance r1-build               # asks the guard, then sends

``--dry-run`` prints the breakdown and stops.  Without it, ``paid_guard.arm`` prints the estimate against
the group's cap and refuses outright if the instance is pool data and the prereg is not frozen.

Output: runs/rtg/attack/<instance>/ — the answer store, and plan.md.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from a3plus import lattices_of, render_kernels  # noqa: E402
from render_run import RUNS, rhos_used  # noqa: E402
from rtg.text.adversaries import (ANSWER_SCHEMA, example_block, policy_block,  # noqa: E402
                                  prompt_for, slots_of, split_docs, l_slots_of)
from rtg.text.openai_batch import BatchStore, estimate_usd, request_key, run  # noqa: E402

OUT = ROOT / "runs" / "rtg" / "attack"
#: §4.8 v0.6: A2 everywhere on the grid, the other two only at the foot of the lift family.
LADDER_AT = 6
LEVELS_ON_GRID = ("A2",)
LEVELS_AT_LADDER = ("A0", "A1", "A2")


def edits_of(path: Path):
    """doc_id → edits, as the renderer wrote them (objects, so Slot construction reads .node)."""
    from types import SimpleNamespace

    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out[rec["doc_id"]] = ([SimpleNamespace(**e) for e in rec["edits"]], rec.get("rendered", ""))
    return out


def mechanisms(instance: str, rho: str, edits_path: Path):
    """family → (lattice, prior, q*, render), the policy A1 hands the adversary.

    The render map travels with the rest: A1 must name *phrases*, not the lattice's internal ids, or the
    extra information steers the model to answer in the wrong vocabulary — which is how A1 first came out
    weaker than A0.  See ``adversaries.policy_block``.
    """
    from rtg.lattices_text import load
    from rtg.rtg import solve_rtg
    from render_run import families

    lat_all, priors = lattices_of(instance)
    renders = {fam: load(path)[1] for fam, path in families(instance).items()}
    kernels = render_kernels(edits_path)
    # ρ travels as a *string* because the edit filenames spell it literally ("edits.lam6.beta0.5…"), and
    # "0.50" would not name any file; the solver needs the number.
    rhos = rhos_used(instance, float(rho))
    q = {}
    for fam, lat in lat_all.items():
        m = solve_rtg(lat, priors[fam], rhos[fam], kernel=kernels.get(fam))
        q[fam] = m.q if m.status == "ok" else {}
    return lat_all, priors, q, renders


def build(instance: str, rho: float, omega: int, k: int, points, holdout: float, seed: int,
          examples_k: int, sampler: str = "bakeoff", limit: int = 0, levels_fixed=None):
    """Every request of the plan, keyed by content so a rerun pays only for what is missing.

    ``sampler`` picks the questions.  ``"bakeoff"`` is ``slots_of``, which decided the questions P, D, S
    and H1 were compared on and must not change.  ``"lmatrix"`` is ``l_slots_of``: one slot per entity over
    the certified families, which is what a row of §4.7's L matrix has to be scored over — see that
    function and ``runs/rtg/render/r1-build/slot_bias.md`` for why the bake-off's sampler cannot serve as
    one.  The two write to different directories, so neither clobbers the other's index.
    """
    lam_dir = RUNS / instance / "lambda"
    bodies, index, counts = {}, {}, Counter()
    lat_all = priors = q = renders = None
    pair_pool = []
    weights: dict = {}

    # The A2 example pool used to be filled from whichever λ was iterated first, so passing a subset of
    # --points silently changed every A2 prompt and its content key.  That is how a --dry-run with
    # --points 6,7,8,9 came to report 303 of 979 answers cached when the full plan had 1,471 of 1,761.
    # For the L-matrix sampler it is pinned to the ladder point instead; the bake-off path keeps the old
    # behaviour so its purchases stay reproducible.
    pool_lam = LADDER_AT if sampler == "lmatrix" else None

    for lam in points:
        path = lam_dir / f"edits.lam{lam}.beta{rho}.omega{omega}.jsonl"
        if not path.exists():
            counts[f"missing λ{lam}"] += 1
            continue
        docs = edits_of(path)
        _fit, scored = split_docs(docs, holdout, seed)
        if lat_all is None:                       # the policy is the same at every λ: solve it once
            lat_all, priors, q, renders = mechanisms(instance, rho, path)
        if not pair_pool and (pool_lam is None or lam == pool_lam):
            for d, (edits, _t) in docs.items():   # the A2 example pool, over all documents
                for e in edits:
                    if getattr(e, "surface", "") and getattr(e, "original", ""):
                        pair_pool.append((d, e.surface, e.original))
        # ``levels_fixed`` pins one ladder level at every λ, which is what a *single* member's L row
        # needs: §4.7 reads A2 on P and **A1 on S**, and a row must be the same level at every point of Λ
        # or the max is over different adversaries.  Unset, the paid plan's shape applies — the whole
        # ladder at λ6, A2 across the grid.
        levels = tuple(levels_fixed) if levels_fixed else (
            LEVELS_AT_LADDER if lam == LADDER_AT else LEVELS_ON_GRID)
        for doc_id in (scored[:limit] if limit else scored):
            edits, text = docs[doc_id]
            if sampler == "lmatrix":
                slots, w = l_slots_of(edits, lat_all, k=k, seed=seed, doc_id=doc_id)
                weights.setdefault(doc_id, {})[f"lam{lam}"] = w
            else:
                slots = slots_of(edits, k=k, seed=seed, doc_id=doc_id)
            if not slots:
                continue
            for level in levels:
                pol = (policy_block(slots, q.get, lat_all.get, priors.get, renders.get)
                       if level in ("A1", "A2") else "")
                exs = (example_block(pair_pool, exclude_doc=doc_id, k=examples_k, seed=seed)
                       if level == "A2" else "")
                prompt = prompt_for(text, slots, policy=pol, examples=exs)
                body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0,
                        "response_format": {"type": "json_schema",
                                            "json_schema": {"name": "guesses", "strict": True,
                                                            "schema": ANSWER_SCHEMA}}}
                key = request_key(body)
                bodies[key] = body
                # A key may serve several cells: the λ renders repeat — at τ = 6/6 and τ = 5/6 most
                # documents come out identical (see run_text.py's queue.json) — so the same prompt is the
                # λ1 and the λ2 question for that document, and buying it once answers both.  This used to
                # be ``index[key] = {...}``, which kept only the last cell and silently dropped 76 of
                # 1,837 (λ, level) cells, including 23 of λ6's A2 documents: the answers were bought and
                # then not counted, which shrank the λ6 ladder's paired set from 167 documents to 144.
                index.setdefault(key, []).append({"doc_id": doc_id, "lambda": lam, "level": level,
                                                  "slots": [s.i for s in slots]})
                counts[f"λ{lam} {level}"] += 1
    return bodies, index, counts, weights


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rho", "--beta", dest="rho", default="0.5",
                    help="as spelled in the edit filenames, e.g. 0.5 — not 0.50")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--model", default="gpt-4o-mini-2024-07-18",
                    help="P, pinned in the prereg (§4.6b)")
    ap.add_argument("--k", type=int, default=8, help="slots asked per document")
    ap.add_argument("--examples-k", type=int, default=8, help="A2's released/original pairs")
    ap.add_argument("--points", default="1,2,3,4,5,6,7,8,9")
    ap.add_argument("--holdout", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--group", default=None, help="budget group; default by instance")
    ap.add_argument("--out-tokens", type=int, default=200,
                    help="assumed output tokens per request.  8 slots x a JSON line each (~15 tokens: "
                         "{\"slot\": 1, \"value\": \"the Ankara Criminal Court\"}) plus the wrapper is "
                         "about 140, so 200 leaves headroom: the cap is enforced on *real* usage, so a "
                         "low guess cannot overspend, but it would mislead whoever agrees to the run")
    ap.add_argument("--sampler", default="bakeoff", choices=["bakeoff", "lmatrix"],
                    help="bakeoff: slots_of, the questions P/D/S/H1 were chosen on, k = 8 by default.  "
                         "lmatrix: l_slots_of, one slot per entity over the certified families, which is "
                         "what a row of the L matrix must be scored over (k = 64 covers 99.4%% of build's "
                         "documents).  Writes to <instance>-L so neither clobbers the other.")
    ap.add_argument("--limit", type=int, default=0,
                    help="first N scored documents only — for a pilot that prices and answers a question "
                         "before the whole plan is bought")
    ap.add_argument("--levels", default="",
                    help="pin ONE ladder level at every lambda, e.g. --levels A0.  Without it the plan "
                         "is the built-in one: A0/A1/A2 at the ladder point and A2 elsewhere.  A single "
                         "member's L row is scored at one level across Lambda, so comparing two levels "
                         "in L means buying the second one across Lambda as well")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    points = [int(x) for x in args.points.split(",")]
    bodies, index, counts, weights = build(args.instance, args.rho, args.omega, args.k, points,
                                           args.holdout, args.seed, args.examples_k, args.sampler,
                                           args.limit,
                                           levels_fixed=(tuple(x.strip()
                                                               for x in args.levels.split(","))
                                                         if args.levels else None))
    # The L-matrix run has its own directory: its questions are different, so mixing the two indexes would
    # make either one unreadable, and the bake-off's artifacts are what the §4.6b choice of P rests on.
    out_dir = OUT / (args.instance if args.sampler == "bakeoff" else f"{args.instance}-L")
    store = BatchStore(out_dir / "store")
    todo = store.pending(bodies)
    est = estimate_usd(args.model, todo.values(), out_tokens=args.out_tokens)

    # Not rtg-bakeoff: that group closed on 2026-10-30 having spent $0.4074 of its $2 choosing P, and
    # charging a different purpose to a closed group misattributes the ledger.  A P run on build is the
    # bridge step §4.8 names — does the free local attacker D rank configurations the way P does — so it
    # belongs to rtg-bridge.  The pool run is the one rtg-final exists for.
    group = args.group or ("rtg-final" if args.instance.endswith("-pool") else "rtg-bridge")
    lines = [f"# Tier 1 paid attack plan — {args.instance}, ρ = {args.rho}, model {args.model}", "",
             f"- distinct requests to buy: **{len(bodies):,}**  (the table below counts "
         f"{sum(counts.values()):,} (λ, level) cells; {sum(counts.values()) - len(bodies):,} of them "
         f"share a request with another λ, because the λ renders repeat, and are answered by it)",
             f"- already answered in the store: **{len(bodies) - len(todo):,}**",
             f"- to send: **{len(todo):,}**",
             f"- estimate at the Batch API's half price: **${est:.2f}**  "
             f"(input counted exactly, {args.out_tokens} output tokens assumed per request)",
             f"- budget group: `{group}`", "",
             "| condition | requests |", "|---|---|"]
    for kk in sorted(counts):
        lines.append(f"| {kk} | {counts[kk]:,} |")
    lines += ["", "One request is one (document, λ, level); slots are asked together because the judgment "
                  "has to be in the prompt either way."]
    text = "\n".join(lines)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plan.md").write_text(text + "\n", encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    # MERGE, never overwrite.  The answer store is content-addressed and accumulates across plans, so
    # the index must too: a run with --levels A0 rebuilt the plan for A0 alone and the written index
    # then described only A0, silently dropping the lambda6 A1/A2 and lambda7-9 A2 rows that an earlier
    # purchase had put there.  The answers survived -- they are in the store -- but nothing could be
    # scored at A2 from this directory any more, and no error said so.
    idx_path = out_dir / "index.json"
    merged = {}
    if idx_path.exists():
        try:
            merged = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception as e:                      # a corrupt index must not silently become an empty one
            raise SystemExit(f"[attack_paid] {idx_path} exists but will not parse ({e}).  Refusing to "
                             f"replace it: move it aside by hand if it is really to be discarded.")
    before = sum(len(v) if isinstance(v, list) else 1 for v in merged.values())
    for key, cells in index.items():
        cells = cells if isinstance(cells, list) else [cells]
        have = merged.setdefault(key, [])
        if not isinstance(have, list):
            have = merged[key] = [have]
        seen = {json.dumps(c, sort_keys=True) for c in have}
        for c in cells:
            if json.dumps(c, sort_keys=True) not in seen:
                have.append(c)
    after = sum(len(v) if isinstance(v, list) else 1 for v in merged.values())
    idx_path.write_text(json.dumps(merged, indent=0), encoding="utf-8")
    print(f"[attack_paid] index: {before} cells on disk + this plan -> {after}", flush=True)
    if weights:
        # family → (entities asked, entities in the document).  With no overflow the two agree; where a
        # document has more entities than k, this is what lets the row still be read per family.
        (out_dir / "weights.json").write_text(json.dumps(weights, indent=0), encoding="utf-8")
    print(text)

    if args.dry_run:
        print("\n[attack_paid] --dry-run: nothing was sent.")
        return
    from openai import OpenAI

    client = OpenAI()
    answers = run(client, store, bodies, args.model, group, args.instance,
                  what=f"{len(todo):,} P requests, {args.instance}", out_tokens=args.out_tokens)
    print(f"[attack_paid] {len(answers):,} answers in the store")


if __name__ == "__main__":
    main()
