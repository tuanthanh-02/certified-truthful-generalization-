"""S, the second certifying adversary, on a local model — the same questions P was asked, for free.

§4.7 reads `L = max{A2 on P, A1 on S, A3+, Bayes}`.  P is bought through the Batch API; **S has never been
run**, so the certificate stands on three of four members and understates the adversary by whatever S would
add.  S needs no money — it is a local vLLM server — and the only thing that makes its row usable is that
it must be asked **exactly** what P was asked.  So this does not build its own prompts: it calls
``attack_paid.build`` with the same sampler, k, seed and λ points, and sends the resulting bodies to a local
endpoint instead of the batch queue.  Byte-identical questions are what makes `max` over the two rows mean
anything; the first attempt at an L row failed precisely because the questions differed
(``runs/rtg/render/r1-build/slot_bias.md``).

Level: **A1** at every λ — the policy, without A2's worked examples — because that is the level §4.6b
assigns to S, and a member's row has to be one level at every point of Λ.

No budget guard here, on purpose: ``paid_guard`` exists to keep spending inside a cap and there is nothing
to spend.  The answers go to their own content-addressed store, so an interrupted run resumes.

    # serve the model first (your cards, your port — nothing here picks them):
    #   GPUS=0,1 PORT=8003 bash experiments/gpu/attack_s.sh gemma4-26b
    python experiments/attack_local.py --instance r1-build --base-url http://localhost:8003/v1 \\
        --model gemma4-26b --points 6,7,8,9 --sampler lmatrix --k 64
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from attack_paid import OUT, build  # noqa: E402
from rtg.text.openai_batch import BatchStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rho", "--beta", dest="rho", default="0.5")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--base-url", required=True, help="the local vLLM endpoint, e.g. http://localhost:8003/v1")
    ap.add_argument("--model", required=True, help="the served name, e.g. gemma4-26b")
    ap.add_argument("--member", default="S", help="which ensemble member this run is (S, H1, …)")
    ap.add_argument("--level", default="A1", choices=["A0", "A1", "A2"],
                    help="§4.6b assigns A1 to S; a member's row must be one level at every λ")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--examples-k", type=int, default=8)
    ap.add_argument("--points", default="6,7,8,9")
    ap.add_argument("--holdout", type=float, default=0.5)
    ap.add_argument("--reverse", action="store_true",
                    help="ask in reverse order, so a second client can share a loaded server with the "
                         "first without both starting at the same end")
    ap.add_argument("--workers", type=int, default=1,
                    help="requests in flight at once. 1 keeps the order a frozen run asked in; the "
                         "server is mostly idle at 1 because each turn prefills a whole document.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampler", default="lmatrix", choices=["bakeoff", "lmatrix"])
    ap.add_argument("--limit", type=int, default=0, help="first N scored documents (a smoke run)")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--plan", action="store_true", help="count the requests and stop")
    args = ap.parse_args()

    points = [int(x) for x in args.points.split(",")]
    bodies, index, counts, weights = build(args.instance, args.rho, args.omega, args.k, points,
                                           args.holdout, args.seed, args.examples_k, args.sampler,
                                           args.limit, levels_fixed=(args.level,))
    out_dir = OUT / f"{args.instance}-L-{args.member}"
    out_dir.mkdir(parents=True, exist_ok=True)
    store = BatchStore(out_dir / "store")
    todo = store.pending(bodies)

    print(f"[local] {args.member} = {args.level} on {args.model} via {args.base_url}")
    print(f"[local] {len(bodies):,} requests ({', '.join(f'{k} {v}' for k, v in sorted(counts.items()))}); "
          f"{len(bodies) - len(todo):,} already answered, {len(todo):,} to ask", flush=True)
    (out_dir / "index.json").write_text(json.dumps(index, indent=0), encoding="utf-8")
    if weights:
        (out_dir / "weights.json").write_text(json.dumps(weights, indent=0), encoding="utf-8")
    if args.plan:
        print("[local] --plan: nothing was asked.")
        return

    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=args.timeout, max_retries=3)
    done = fail = 0
    t0 = time.time()

    def ask(item):
        key, body = item
        try:
            resp = client.chat.completions.create(model=args.model, **body)
            return key, (resp.choices[0].message.content or ""), None
        except Exception as e:                                  # one bad answer must not lose the run
            return key, "", str(e)[:300]

    # One request at a time leaves the card idle between documents: each turn prefills a whole judgment
    # and then decodes a short answer, so the server reports Running: 1 and a few requests a minute.
    # --workers sends several at once, which is what attr_attack's local path already does; the default
    # is 1 so a rerun of a frozen measurement asks in exactly the order it asked before.
    from concurrent.futures import ThreadPoolExecutor

    # --reverse lets a second client share a server that is already loaded: one works forwards, the
    # other backwards, and they meet in the middle.  The store is content-addressed and appends one
    # short line per answer, so both may write to it; what they must not do is ask the same question
    # twice, which is what the opposite order avoids until they cross. Stop both when `--plan` reports
    # nothing left to ask.
    items = sorted(todo.items(), reverse=args.reverse)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for n, (key, text, err) in enumerate(ex.map(ask, items), 1):
            store.record({"batch": f"local:{args.model}", "key": key,
                          "status": "failed" if err else "succeeded", "model": args.model,
                          "text": text, **({"error": err} if err else {})})
            done += err is None
            fail += err is not None
            if n % 25 == 0 or n == len(items):
                rate = n / max(time.time() - t0, 1e-9)
                print(f"[local] {n}/{len(items)} ({done} ok, {fail} failed), {rate * 60:.1f} req/min",
                      flush=True)
    print(f"[local] {len(store.answers):,} answers in {out_dir / 'store'}")
    if fail:
        print(f"[local] {fail} requests failed and are recorded as such; rerun to retry only those.")


if __name__ == "__main__":
    main()
