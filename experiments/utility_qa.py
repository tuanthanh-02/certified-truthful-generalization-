"""What does a reader still learn from each released document?  Question answering against the original.

The paper measured what an attacker recovers and whether the output is true, but not what the document
is still good for.  This asks a benign reader questions whose answers come from the original judgment:

  * substance (5 per document): what the applicant complained about, the procedure, what the domestic
    authorities decided, the outcome -- questions that do not depend on any protected detail, so they
    measure the collateral damage a method does to the rest of the document;
  * coarse facts (2 per document): a protected detail at a coarse level, such as the year or decade of
    an event or the country where it happened -- the information a truthful generalization is meant to
    keep and a redaction removes.

Each answer is graded against the original's gold answer as correct, wrong (the reader stated something
the original contradicts) or unknown (the reader said the document does not say).  "Wrong" is what a
replacement method risks: a fluent false value that a reader believes.

Questions are generated once, from the original; the same questions are put to every version of the
document.  The versions are those of experiments/attr_attack.py (all-root, RTG, DP at two epsilons, the
LLM anonymizer) plus the original itself, which bounds what any version could achieve.

    python experiments/utility_qa.py --plan           # price the question-generation stage
    python experiments/utility_qa.py                  # generate, answer, grade (paid, behind the guard)
    python experiments/utility_qa.py --score          # rates and intervals -> .md and .json

Output: runs/rtg/e1/utility_qa.<instance>.{store/,json,md}
"""
import argparse
import json
import os
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "runs" / "rtg" / "e1"
VARIANTS = ("orig", "top", "rtg", "dp1", "dp10", "llm")
N_SUB, N_COARSE = 5, 2
GEN_MODEL, READ_MODEL, GRADE_MODEL = "gpt-4.1-mini-2025-04-14", "gpt-4o-mini-2024-07-18", "gpt-4.1-mini-2025-04-14"

GEN_PROMPT = f"""Below is a court judgment. Write questions a reader could answer from it, each with a short
gold answer taken from the text.

Write exactly {N_SUB} SUBSTANCE questions about the legal substance: what the applicant complained about,
what procedure was followed, what the domestic courts or authorities decided, and what the outcome was.
These questions must NOT ask about, or depend on, any name, exact date, place, organisation, nationality,
occupation, health condition, political or ethnic affiliation, or identifying number.

Write exactly {N_COARSE} COARSE questions whose answer is a coarse version of one such detail: the year or
decade of a key event, or the country where something happened. Ask for the coarse level explicitly
("In which decade ...", "In which country ...").

Judgment:
{{text}}"""

READ_PROMPT = """Answer each question using only the document below. If the document does not contain the
answer, answer exactly "unknown". Keep each answer short.

Questions:
{questions}

Document:
{text}"""

GRADE_PROMPT = """For each question, compare the reader's answer with the gold answer from the original
document. Label it "correct" if it agrees with the gold answer (for coarse questions, at the level the
question asks for), "unknown" if the reader said unknown or gave no usable answer, and "wrong" if it
states something the gold answer contradicts.

{items}"""


def paths(instance):
    return dict(store=OUT / f"utility_qa.{instance}.store", json=OUT / f"utility_qa.{instance}.json",
                md=OUT / f"utility_qa.{instance}.md")


def schema(name, item_props, n):
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": ["items"],
        # OpenAI's strict mode rejects minItems/maxItems, so the count n is checked when parsing instead.
        "properties": {"items": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": list(item_props),
            "properties": {k: {"type": "string", **v} for k, v in item_props.items()}}}}}}}


def documents(args):
    from attr_attack import read_jsonl
    from rtg.text.lister import instance_docs

    rows = read_jsonl(OUT / f"attr_attack.{args.instance}.variants.jsonl")
    texts = dict(instance_docs(args.instance))
    out = []
    for r in rows:
        if r["doc_id"] in texts:
            v = dict(r["texts"])
            v["orig"] = texts[r["doc_id"]]
            out.append({"doc_id": r["doc_id"], "texts": {k: v[k][:args.max_chars] for k in VARIANTS}})
    return out[:args.limit] if args.limit else out


def gen_bodies(docs):
    from rtg.text.openai_batch import request_key

    out = {}
    for d in docs:
        b = {"messages": [{"role": "user", "content": GEN_PROMPT.format(text=d["texts"]["orig"])}],
             "temperature": 0.0, "max_tokens": 900,
             "response_format": schema("qa", {"kind": {"enum": ["substance", "coarse"]},
                                              "question": {}, "answer": {}}, N_SUB + N_COARSE)}
        d["gen_key"] = request_key(b)
        out[d["gen_key"]] = b
    return out


def questions_of(store, d):
    row = store.answers.get(d.get("gen_key"))
    if not row:
        return None
    try:
        items = json.loads(row["text"])["items"]
    except Exception:
        return None
    sub = [x for x in items if x["kind"] == "substance"][:N_SUB]
    coa = [x for x in items if x["kind"] == "coarse"][:N_COARSE]
    return sub + coa if len(sub) == N_SUB and len(coa) == N_COARSE else None


def read_bodies(docs, store):
    from rtg.text.openai_batch import request_key

    out = {}
    for d in docs:
        qs = questions_of(store, d)
        if qs is None:
            continue
        qtext = "\n".join(f"{i + 1}. {q['question']}" for i, q in enumerate(qs))
        d["read_keys"] = {}
        for v in VARIANTS:
            b = {"messages": [{"role": "user", "content": READ_PROMPT.format(questions=qtext, text=d["texts"][v])}],
                 "temperature": 0.0, "max_tokens": 400,
                 "response_format": schema("answers", {"answer": {}}, len(qs))}
            k = request_key(b)
            d["read_keys"][v] = k
            out[k] = b
    return out


def grade_bodies(docs, store):
    from rtg.text.openai_batch import request_key

    out = {}
    for d in docs:
        qs = questions_of(store, d)
        if qs is None or "read_keys" not in d:
            continue
        d["grade_keys"] = {}
        for v in VARIANTS:
            row = store.answers.get(d["read_keys"][v])
            if not row:
                continue
            try:
                ans = [a["answer"] for a in json.loads(row["text"])["items"]]
            except Exception:
                continue
            if len(ans) != len(qs):             # a reading that skipped a question cannot be graded
                continue
            items = "\n\n".join(f"{i + 1}. Question: {q['question']}\n   Gold answer: {q['answer']}\n   "
                                f"Reader's answer: {a}" for i, (q, a) in enumerate(zip(qs, ans)))
            b = {"messages": [{"role": "user", "content": GRADE_PROMPT.format(items=items)}],
                 "temperature": 0.0, "max_tokens": 200,
                 "response_format": schema("grades", {"label": {"enum": ["correct", "wrong", "unknown"]}},
                                           len(qs))}
            k = request_key(b)
            d["grade_keys"][v] = k
            out[k] = b
    return out


def stage(args, store, keyed, model, what, out_tokens):
    from openai import OpenAI

    from rtg.text.openai_batch import run

    group = "rtg-final" if args.instance.endswith("-pool") else "rtg-bridge"
    return run(OpenAI(), store, keyed, model, group, args.instance, dry_run=args.plan, what=what,
               out_tokens=out_tokens)


def ask(args):
    from rtg.text.openai_batch import BatchStore

    docs = documents(args)
    store = BatchStore(paths(args.instance)["store"])
    g = gen_bodies(docs)
    stage(args, store, g, GEN_MODEL, f"utility QA: questions for {len(docs)} documents", 600)
    if args.plan:
        print("[utility] --plan stops after pricing question generation; the reading and grading stages "
              "are priced when their inputs exist")
        return
    r = read_bodies(docs, store)
    stage(args, store, r, READ_MODEL, f"utility QA: {len(r):,} readings ({len(VARIANTS)} versions)", 250)
    gr = grade_bodies(docs, store)
    stage(args, store, gr, GRADE_MODEL, f"utility QA: grading {len(gr):,} readings", 120)


def boot(xs, B=10000, seed=0):
    rng = random.Random(seed)
    n = len(xs)
    ms = sorted(statistics.fmean(xs[rng.randrange(n)] for _ in range(n)) for _ in range(B))
    return statistics.fmean(xs), ms[int(0.025 * B)], ms[int(0.975 * B) - 1]


def score(args):
    from rtg.text.openai_batch import BatchStore

    docs = documents(args)
    store = BatchStore(paths(args.instance)["store"])
    gen_bodies(docs)
    read_bodies(docs, store)
    grade_bodies(docs, store)
    per = {v: {"substance": [], "coarse": [], "coarse_wrong": [], "substance_wrong": []} for v in VARIANTS}
    used = 0
    for d in docs:
        if "grade_keys" not in d or len(d["grade_keys"]) != len(VARIANTS):
            continue
        labels = {}
        for v in VARIANTS:
            row = store.answers.get(d["grade_keys"][v])
            try:
                labels[v] = [x["label"] for x in json.loads(row["text"])["items"]]
            except Exception:
                labels = None
                break
            if len(labels[v]) != N_SUB + N_COARSE:
                labels = None
                break
        if not labels:
            continue
        used += 1
        for v in VARIANTS:
            s, c = labels[v][:N_SUB], labels[v][N_SUB:]
            per[v]["substance"].append(sum(x == "correct" for x in s) / len(s))
            per[v]["substance_wrong"].append(sum(x == "wrong" for x in s) / len(s))
            per[v]["coarse"].append(sum(x == "correct" for x in c) / len(c))
            per[v]["coarse_wrong"].append(sum(x == "wrong" for x in c) / len(c))
    if used < 0.95 * len(docs):
        raise SystemExit(f"[utility] only {used} of {len(docs)} documents are fully graded; finish the ask step")
    res = {v: {k: dict(zip(("mean", "lo", "hi"), boot(xs))) for k, xs in per[v].items()} for v in VARIANTS}
    P = paths(args.instance)
    P["json"].write_text(json.dumps(dict(instance=args.instance, documents=used, n_substance=N_SUB,
                                         n_coarse=N_COARSE, models=dict(gen=GEN_MODEL, read=READ_MODEL,
                                                                        grade=GRADE_MODEL),
                                         by_variant=res), indent=1), encoding="utf-8")
    names = {"orig": "original (upper bound)", "top": "everything as the root", "rtg": "RTG",
             "dp1": "token-level DP, eps = 1", "dp10": "token-level DP, eps = 10", "llm": "LLM anonymizer"}
    f = lambda x: f"{x['mean']:.1%} [{x['lo']:.1%}, {x['hi']:.1%}]"  # noqa: E731
    L = [f"# What a reader still learns — {args.instance}", "",
         f"{used} held-out documents, {N_SUB} substance and {N_COARSE} coarse questions each, generated from "
         f"the original by `{GEN_MODEL}`, answered by `{READ_MODEL}` from each version, graded by "
         f"`{GRADE_MODEL}` against the original's answer.", "",
         "| version | substance correct | coarse correct | coarse wrong (misled) | substance wrong |",
         "|---|---|---|---|---|"]
    for v in VARIANTS:
        x = res[v]
        L.append(f"| {names[v]} | {f(x['substance'])} | {f(x['coarse'])} | {f(x['coarse_wrong'])} | "
                 f"{f(x['substance_wrong'])} |")
    P["md"].write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-pool")
    ap.add_argument("--max-chars", type=int, default=24000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    if args.score:
        return score(args)
    ask(args)


if __name__ == "__main__":
    main()
