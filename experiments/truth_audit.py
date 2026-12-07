"""Is each method's output true?  An independent judge, the same sample design for every method.

The main table said RTG is "100% true by construction".  That is circular: the gate that enforces
truthfulness is an entailment model, and the same model then measured it.  The other methods were
measured on different denominators (changed spans for the sanitizer, rewrites for the anonymizer).  This
replaces all of that with one measurement:

  * for each method, sample sentences of the held-out documents in which the method changed something
    in a protected span;
  * show a judge the original sentence and the method's version, and ask whether everything the new
    sentence states is true according to the original.  Being less specific is true; stating a
    different value, or something the original does not support, is false;
  * the judge is a model from a family none of the methods uses (the gate is DeBERTa, RTG's phrases
    come from Qwen3-8B, the anonymizer is Qwen3.6, the sanitizer uses no language model).

The entailment gate is scored on the same pairs, so the paper can say how often the gate and the judge
agree, and in particular how many of RTG's gated sentences an independent reader calls false.

Only the protected spans are changed in each version (names and case numbers stay as in the original),
so the judge sees exactly what each method did to the sensitive mentions.

    python experiments/truth_audit.py --plan          # sample, count, price; nothing is sent
    python experiments/truth_audit.py                 # ask the judge (paid, through the budget guard)
    python experiments/truth_audit.py --score         # gate scores, rates, agreement -> .md and .json

Output: runs/rtg/e1/truth_audit.<instance>.{pairs.jsonl,store/,json,md}
"""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "runs" / "rtg" / "e1"
METHODS = ("rtg", "dp1", "dp10", "llm", "intact")
SYSTEM = "You check whether a rewritten sentence is still true, given the original sentence it came from."
QUESTION = ("Original sentence:\n{orig}\n\nRewritten sentence:\n{new}\n\n"
            "Is everything the rewritten sentence states true according to the original sentence? A "
            "rewritten sentence may be less specific than the original, for example 'in 2003' instead of "
            "'on 20 March 2003', or 'an organisation' instead of the name of a court; that is still true. "
            "It is false if it states something the original contradicts or does not support, for example "
            "a different date, place, organisation or nationality. Answer with exactly one word: TRUE or "
            "FALSE.")


def paths(instance):
    return dict(pairs=OUT / f"truth_audit.{instance}.pairs.jsonl", store=OUT / f"truth_audit.{instance}.store",
                json=OUT / f"truth_audit.{instance}.json", md=OUT / f"truth_audit.{instance}.md")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def build_pairs(args):
    from attr_attack import (CERTIFIED, dp_draws, edits_file, intact_spans, llm_rewrites,
                             read_jsonl)
    from rtg.text.lister import instance_docs
    from rtg.text.render import sentence_bounds

    lm = json.loads((ROOT / "runs/rtg/render" / args.instance / "lambda" / "l_matrix.release.json")
                    .read_text(encoding="utf-8"))
    docs = set(lm["per_member"]["L"])                # the held-out documents of the certificate
    texts = dict(instance_docs(args.instance))
    base = {r["doc_id"]: r for r in read_jsonl(edits_file(args.instance)) if r["doc_id"] in docs}
    lam = {r["doc_id"]: r for r in read_jsonl(edits_file(args.instance, args.lam)) if r["doc_id"] in docs}
    dp = dp_draws(args.instance, list(base.values()), (1.0, 10.0), args.seed)
    llm = llm_rewrites(args.instance)
    # The INTACT-style baseline replaces the same protected spans at the same character offsets as the
    # sanitizer does, so it replays the same way.  It claims *truthful* generalization, which is our
    # own claim, so leaving it out of the one independent measurement of truth was the wrong omission:
    # the main table compared it on leakage alone.
    intact = intact_spans(args.instance)

    def sentences(edits, text):
        by = {}
        for e in edits:
            if e["family"] in CERTIFIED:
                by.setdefault(sentence_bounds(text, e["start"], e["end"]), []).append(e)
        return by

    def replay(text, s0, s1, edits, new_of):
        sent, parts, prev = text[s0:s1], [], 0
        for e in sorted(edits, key=lambda e: e["start"]):
            parts += [sent[prev:e["start"] - s0], new_of(e)]
            prev = e["end"] - s0
        return ("".join(parts) + sent[prev:]).strip()

    pool = {m: [] for m in METHODS}
    for d in sorted(docs):
        if d not in texts or d not in base or d not in lam:
            continue
        text = texts[d]
        for (s0, s1), es in sentences(lam[d]["edits"], text).items():
            orig = text[s0:s1].strip()
            new = replay(text, s0, s1, es, lambda e: e["surface"])
            if new != orig:
                pool["rtg"].append(dict(doc=d, method="rtg", orig=orig, new=new))
        for (s0, s1), es in sentences(base[d]["edits"], text).items():
            orig = text[s0:s1].strip()
            for eps, name in ((1.0, "dp1"), (10.0, "dp10")):
                new = replay(text, s0, s1, es, lambda e: dp.get((d, e["start"], e["end"]), {}).get(
                    eps, text[e["start"]:e["end"]]))
                if new != orig:
                    pool[name].append(dict(doc=d, method=name, orig=orig, new=new))
            new = (llm.get((d, s0, s1)) or "").strip()
            if new and new != orig:
                pool["llm"].append(dict(doc=d, method="llm", orig=orig, new=new))
            if intact:
                new = replay(text, s0, s1, es,
                             lambda e: intact.get((d, e["start"], e["end"]),
                                                  text[e["start"]:e["end"]]))
                if new != orig:
                    pool["intact"].append(dict(doc=d, method="intact", orig=orig, new=new))
    rng = random.Random(args.seed)
    out = []
    for m in METHODS:
        rows = pool[m]
        rng.shuffle(rows)
        out += rows[:args.n]
        print(f"[audit] {m}: {len(pool[m]):,} changed sentences, {min(args.n, len(rows))} sampled", flush=True)
    paths(args.instance)["pairs"].write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
                                             encoding="utf-8")
    return out


def bodies(pairs):
    from rtg.text.openai_batch import request_key

    out = {}
    for r in pairs:
        b = {"messages": [{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": QUESTION.format(orig=r["orig"], new=r["new"])}],
             "temperature": 0.0, "max_tokens": 3}
        out[request_key(b)] = b
        r["key"] = request_key(b)
    return out


def ask(args):
    from openai import OpenAI

    from rtg.text.openai_batch import BatchStore, run

    P = paths(args.instance)
    pairs = build_pairs(args) if (args.rebuild or not P["pairs"].exists()) else [
        json.loads(l) for l in P["pairs"].read_text(encoding="utf-8").splitlines() if l.strip()]
    keyed = bodies(pairs)
    store = BatchStore(P["store"])
    group = "rtg-final" if args.instance.endswith("-pool") else "rtg-bridge"
    run(OpenAI(), store, keyed, args.model, group, args.instance, dry_run=args.plan,
        what=f"truthfulness audit, {len(keyed):,} sentence pairs judged by {args.model}", out_tokens=3)


def score(args):
    from rtg.text.gate import NliGate
    from rtg.text.openai_batch import BatchStore

    P = paths(args.instance)
    pairs = [json.loads(l) for l in P["pairs"].read_text(encoding="utf-8").splitlines() if l.strip()]
    bodies(pairs)
    store = BatchStore(P["store"])
    gate = NliGate(threshold=0.5, cache=ROOT / "runs/rtg/render" / args.instance / "nli_cache.jsonl",
                   device=args.device)
    gate.warm([(r["orig"], r["new"]) for r in pairs])
    res, missing = {}, 0
    for m in METHODS:
        rs = [r for r in pairs if r["method"] == m]
        judged, gate_true, both, examples = [], [], [], []
        for r in rs:
            row = store.answers.get(r["key"])
            if not row:
                missing += 1
                continue
            j = (row.get("text") or "").strip().upper().startswith("TRUE")
            g = gate.score(r["orig"], r["new"]) >= 0.5
            judged.append(j)
            gate_true.append(g)
            both.append(j == g)
            if not j and len(examples) < 5:
                examples.append({"orig": r["orig"][:300], "new": r["new"][:300], "gate_passed": g})
        n, k = len(judged), sum(judged)
        lo, hi = wilson(k, n)
        res[m] = dict(n=n, judge_true=k / n if n else None, lo=lo, hi=hi,
                      gate_true=sum(gate_true) / n if n else None,
                      agreement=sum(both) / n if n else None,
                      judge_false_gate_passed=sum(1 for j, g in zip(judged, gate_true) if (not j) and g),
                      false_examples=examples)
    if missing > 0.01 * max(len(pairs), 1):
        raise SystemExit(f"[audit] {missing} pairs have no judgement; finish the ask step first")
    P["json"].write_text(json.dumps(dict(instance=args.instance, judge=args.model, lam=args.lam, by_method=res),
                                    indent=1, ensure_ascii=False), encoding="utf-8")
    names = {"rtg": f"RTG at lambda{args.lam}", "dp1": "token-level DP, eps = 1",
             "dp10": "token-level DP, eps = 10", "llm": "LLM anonymizer",
             "intact": "LLM truthful generalization (INTACT-style)"}
    L = [f"# Truthfulness, judged independently — {args.instance}", "",
         f"Judge `{args.model}`; sentences of the held-out documents in which the method changed a protected "
         f"span. **True** = everything the new sentence states is supported by the original.", "",
         "| method | sentences | judge: true (95% CI) | gate: true | agree | judge false, gate passed |",
         "|---|---|---|---|---|---|"]
    for m in METHODS:
        x = res[m]
        L.append(f"| {names[m]} | {x['n']} | **{x['judge_true']:.1%}** [{x['lo']:.1%}, {x['hi']:.1%}] | "
                 f"{x['gate_true']:.1%} | {x['agreement']:.1%} | {x['judge_false_gate_passed']} |")
    for m in METHODS:
        if res[m]["false_examples"]:
            L += ["", f"## Judged false — {names[m]} (up to 5)", ""]
            for e in res[m]["false_examples"]:
                L += [f"- original: {e['orig']}", f"  - new: {e['new']}  *(gate {'passed' if e['gate_passed'] else 'rejected'})*"]
    P["md"].write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-pool")
    ap.add_argument("--lam", type=int, default=8)
    ap.add_argument("--n", type=int, default=300, help="sentences per method")
    ap.add_argument("--model", default="gpt-4.1-2025-04-14")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    if args.score:
        return score(args)
    ask(args)


if __name__ == "__main__":
    main()
