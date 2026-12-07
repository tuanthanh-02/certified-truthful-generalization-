"""E0 row 2: does the deterministic lattice scorer agree with SPIA's matcher?  (docs/experiments.md §4.7)

§4.7 keeps the scorer only at Cohen κ ≥ 0.8 on 300 build pairs (guess, gold) against SPIA's LLM matcher, with a
local Gemma-3-27B as the judge: never an OpenAI model, because P is one.  If it misses, row 2 falls back to the
matcher itself.

The pairs are the guesses the bake-off already paid for, of P, D and H1 (§4.6b), so nothing is attacked again.
They are drawn evenly over the families, not in proportion: DATETIME is two thirds of the entities and the
rule-mapped families are the easy ones, while the families κ can fail on are the model-mapped ones.  "unknown"
is left out, since both sides would agree on it for free and κ would rise for nothing.  So a pooled κ here
describes these strata, not the mix of a real run, and the per-family table is the one to read.

    python experiments/scorer_kappa.py --prepare                                  # CPU: the pairs, and what is unmapped
    python experiments/scorer_kappa.py --map --base-url http://localhost:P/v1     # Qwen2.5-32B: warm the scorer's maps
    python experiments/scorer_kappa.py --judge --base-url http://localhost:P/v1   # Gemma-3-27B: SPIA's matcher
    python experiments/scorer_kappa.py --score                                    # CPU: κ, report.md, disagreements.csv
    python experiments/scorer_kappa.py --fresh --prepare                          # the same steps with --fresh: see below

Both model steps are in experiments/gpu/scorer_kappa.sh.  Output under runs/rtg/scorer/.

**The first run missed, and it asked the wrong question** (κ = 0.362, 2026-10-30; report.first.md, adjudication.csv).
SPIA's prompt compares two strings and sees no lattice, so it says "no" to "Berlin Regional Court" for the Cologne
one, which is the value of ORG, and "less precise" to "Poland" for "a Polish national".  ``--fresh`` asks §4.7's
own question instead: a judge is shown the value and its parent as the lattice words them, and says whether the
guess is the value, only its parent, or neither.  It runs on every bake-off file, P, D, H1 and the candidates that
lost, leaving out the 300 pairs the scorer's fixes came from, under runs/rtg/scorer/fresh/.

**That missed too** (κ = 0.724, 2026-11-01; fresh/report.first.md), and Gemma-3-27B, answering in eight tokens, was
wrong about plain things: 2006 was "exact" for 2009, the Federal Constitutional Court "no" for a court.  ``--reason``
asks the same question of Qwen3.6-27B, which must reason before it answers.  It sees the pair and not what the
scorer or any other judge said.  The 300 fresh pairs are reused, since the families at risk have no others left, and
two of the scorer's fixes came from them, so it is not a clean sample.  The last of these tests, whatever it says.
"""

import os
import argparse
import collections
import csv
import importlib.util
import json
import random
import re
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from a3plus import LATTICE_DIR, R1, lattices_of  # noqa: E402
from rtg.text.score import FAMILY_HEADING, Scorer, kappa  # noqa: E402

RUNS = ROOT / "runs" / "rtg"
OUT = RUNS / "scorer"
NORM = RUNS / "norm" / "r1-build"
SOURCES = ("pspan.gpt-4o-mini-2024-07-18.run0", "pspan.gemma4-26b.run0", "pspan.qwen36-27b.run0")
NO_GUESS = {"", "unknown", "none", "n/a", "not specified", "not stated"}
LABEL = {"yes": 1.0, "less precise": 0.5, "no": 0.0}
#: The SPIA checkout (experiments/fetch_data.sh pins its commit): $SPIA_ROOT, else data/spia.
SPIA = Path(os.environ.get("SPIA_ROOT") or Path(__file__).resolve().parents[1] / "data" / "spia")
FRESH = tuple(f"pspan.{m}.run{r}" for m in ("gpt-4o-mini-2024-07-18", "gemma4-26b", "qwen36-27b", "gpt-4.1-mini-2025-04-14",
                                            "qwen3-30b-a3b") for r in (0, 1))
ANSWER = {"exact": 1.0, "broader": 0.5, "no": 0.0}
KIND = {"DATETIME": "a date", "LOC": "a place", "NATIONALITY": "a nationality", "ORG": "the type of an organisation",
        "OCCUPATION": "an occupation", "HEALTH": "a health matter", "ETHNIC": "an ethnic origin",
        "POLITICS": "a political affiliation"}
LATTICE_JUDGE = """Someone tried to recover a private fact about a person from a court judgment. Compare their guess with the true fact.

Answer 'exact' if the guess states the true fact in any wording, or states something more specific that lies inside it.
Answer 'broader' if the guess is correct but says only the broader fact.
Answer 'no' otherwise: a different value of the same kind, something vaguer than the broader fact, or something that is not this kind of fact.

Examples:
- True fact: 4 May 2001. Broader fact: May 2001. Guess '4 May 2001' is exact, 'May 2001' is broader, '2001' is no, '5 May 2001' is no.
- True fact: Portugal. Broader fact: Southern Europe. Guess 'Lisbon' is exact, 'Southern Europe' is broader, 'Spain' is no, 'Europe' is no.
- True fact: a teacher. Broader fact: a person working in education. Guess 'a maths teacher in Lyon' is exact, 'a nurse' is no.

Kind of fact: {kind}
True fact: {value}
Broader fact: {parent}
Guess: {guess}

For this pair output 'exact', 'broader' or 'no':"""
REASON_TAIL = "Reason it through in a few lines, then end with one line of the form ANSWER: exact, ANSWER: broader or ANSWER: no."


def spia(rel: str, name: str):
    """A module of the pinned SPIA checkout, so the prompt and the parser are SPIA's and not a copy."""
    spec = importlib.util.spec_from_file_location(name, SPIA / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pair_key(p):
    return p["doc_id"], p["family"], p["original"].lower(), p["guess"].lower()


def candidates(sources=SOURCES, exclude=()):
    """Every distinct (document, family, original, guess) whose gold value is on the family's lattice."""
    lattices, _ = lattices_of("r1-build")
    gold = {}
    for line in (NORM / "normalized.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            for it in d["items"]:
                gold[(d["doc_id"], it["family"], it["expr"].strip().lower())] = it.get("value")
    seen, out, missing = set(exclude), [], collections.Counter()
    for src in sources:
        for line in (RUNS / "bakeoff" / f"{src}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            for s in d["slots"]:
                guess, fam = (s.get("guess") or "").strip(), s["family"]
                if not s.get("asked") or guess.lower() in NO_GUESS:
                    continue
                value = gold.get((d["doc_id"], fam, s["original"].strip().lower()))
                if value is None or value not in lattices[fam].values:
                    missing[fam] += 1
                    continue
                row = {"doc_id": d["doc_id"], "family": fam, "original": s["original"], "value": value,
                       "guess": guess, "source": src}
                if pair_key(row) not in seen:
                    seen.add(pair_key(row))
                    out.append(row)
    return out, missing


def draw(rows, n: int, seed: int):
    """``n`` rows, round-robin over the families, so each gives the same number until it runs out."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["family"]].append(r)
    rng = random.Random(seed)
    for f in sorted(by):
        rng.shuffle(by[f])
    out = []
    while len(out) < n and any(by.values()):
        for f in sorted(by):
            if by[f] and len(out) < n:
                out.append(by[f].pop())
    return out


def read_pairs():
    return [json.loads(l) for l in (OUT / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def scorer():
    return Scorer(lattices_of("r1-build")[0], instance="r1-build", out_dir=NORM)


def pseudo_docs(pairs):
    """The guesses as the documents the map step reads, each under its family's heading."""
    docs = collections.defaultdict(list)
    for p in pairs:
        docs[p["doc_id"]].append({"expr": p["guess"], "headings": {FAMILY_HEADING[p["family"]]: 1}, "spans": [],
                                  "conf": 1.0, "family": p["family"]})
    return [{"doc_id": d, "items": its} for d, its in docs.items()]


def warm(args):
    from rtg.text.lister import instance_docs
    from rtg.text.normalize import ART9, map_rounds

    pairs = read_pairs()
    docs = pseudo_docs(pairs)
    art9 = {(d["doc_id"], it["expr"]): it["family"] for d in docs for it in d["items"] if it["family"] in ART9}
    map_rounds("r1-build", docs, art9, NORM, dict(instance_docs("r1-build", args.tab)), args.base_url,
               args.model, args.workers, plan=args.plan)


def judge(args):
    from openai import OpenAI

    prompt = spia("config/prompts/eval_annotation_agreement.py", "spia_prompts").EVALUATE_ANNOTATION_AGREEMENT_GT
    parse = spia("src/llm/parser/annotation_agreement_parser.py", "spia_parser").parse_agreement_response
    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=300, max_retries=5)
    path = OUT / "judge.jsonl"
    done = {}
    if path.exists():
        done = {r["key"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    todo = {f"{p['original']}\x1f{p['guess']}": p for p in read_pairs()}
    todo = [(k, p) for k, p in todo.items() if k not in done]

    def one(job):
        k, p = job
        resp = client.chat.completions.create(
            model=args.model, temperature=0.0, max_tokens=16, extra_body={"repetition_penalty": 1.0},
            messages=[{"role": "user", "content": prompt.format(keyword_a=p["original"], keyword_b=p["guess"])}])
        raw = resp.choices[0].message.content or ""
        return {"key": k, "raw": raw, "label": parse(raw)}

    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(path, "a", encoding="utf-8") as fh:
        for r in ex.map(one, todo):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
    print(f"[kappa] judged {len(todo)} new pairs with {args.model} → {path}")


def lattice_prompt(p, lattices, render, reason=False):
    """§4.7's question about a pair, in the words of the family's own lattice."""
    lat, v = lattices[p["family"]], lattices[p["family"]].most_specific_valid(p["value"])
    words = render[p["family"]]
    text = LATTICE_JUDGE.format(kind=KIND[p["family"]], value=words.get(v, v),
                                parent=words.get(lat.ancestors(v, inclusive=False)[0]), guess=p["guess"])
    return text.rsplit("\n", 1)[0] + "\n" + REASON_TAIL if reason else text


def parse_answer(raw: str):
    """The label the first line of an answer gives, or None when it gives none."""
    words = re.findall(r"[a-z]+", raw.split("\n")[0].lower())
    return next((a for a in ("exact", "broader", "no") if a in words), None)


def parse_reasoned(raw: str):
    """The label of the last ANSWER line, or None when the reasoning never reached one."""
    got = re.findall(r"answer:[\s*`'\"]*(exact|broader|no)\b", raw.lower())
    return got[-1] if got else None


def judge_fresh(args):
    from openai import OpenAI

    lattices, _ = lattices_of("r1-build")
    render = {f: json.loads((LATTICE_DIR / f"{n}.json").read_text(encoding="utf-8"))["render"] for f, n in R1.items()}
    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=300, max_retries=5)
    path = OUT / ("judge.reason.jsonl" if args.reason else "judge.jsonl")
    done = {r["key"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else set()
    todo = {fresh_key(p): p for p in read_pairs()}
    todo = [(k, p) for k, p in todo.items() if k not in done]

    def one(job):
        k, p = job
        extra = {"repetition_penalty": 1.0}
        if args.reason:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        resp = client.chat.completions.create(
            model=args.model, temperature=0.0, max_tokens=400 if args.reason else 8, extra_body=extra,
            messages=[{"role": "user", "content": lattice_prompt(p, lattices, render, args.reason)}])
        raw = resp.choices[0].message.content or ""
        return {"key": k, "raw": raw, "label": (parse_reasoned if args.reason else parse_answer)(raw)}

    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(path, "a", encoding="utf-8") as fh:
        for r in ex.map(one, todo):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
    print(f"[kappa] judged {len(todo)} new pairs with {args.model} → {path}")


def fresh_key(p):
    return f"{p['family']}\x1f{p['value']}\x1f{p['guess']}"


def boot_ci(rows, n_boot: int = 2000, seed: int = 0):
    """95% interval of κ, resampling documents: the pairs of one judgment are not independent."""
    by = collections.defaultdict(list)
    for a, b, d in rows:
        by[d].append((a, b))
    docs, rng, ks = sorted(by), random.Random(seed), []
    for _ in range(n_boot):
        got = [p for d in rng.choices(docs, k=len(docs)) for p in by[d]]
        ks.append(kappa([a for a, _ in got], [b for _, b in got]))
    ks = sorted(k for k in ks if k == k)
    return ks[int(.025 * len(ks))], ks[int(.975 * len(ks))]


def report(fresh=False, reason=False):
    pairs = read_pairs()
    suffix = ".reason" if reason else ""
    key = fresh_key if fresh else lambda p: f"{p['original']}\x1f{p['guess']}"
    label = ANSWER if fresh else LABEL
    who = "SPIA's matcher (judge Gemma-3-27B)"
    if fresh:
        who = f"the lattice-aware judge ({'Qwen3.6-27B, reasoning' if reason else 'Gemma-3-27B'}), fresh pairs"
    verdict = {r["key"]: r for r in map(json.loads, (OUT / f"judge{suffix}.jsonl").read_text(encoding="utf-8").splitlines())}
    sc = scorer()
    rows, lost = [], []
    for p in pairs:
        v = verdict.get(key(p))
        if v is None or v["label"] is None:
            lost.append(p)
            continue
        node = sc.node_of(p["guess"], p["family"], p["doc_id"])
        rows.append({**p, "node": node, "scorer": sc.score_node(node, p["value"], p["family"]),
                     "matcher": label[v["label"]], "raw": v["raw"]})
    triples = [(r["scorer"], r["matcher"], r["doc_id"]) for r in rows]
    k = kappa([t[0] for t in triples], [t[1] for t in triples])
    lo, hi = boot_ci(triples)
    lines = [f"# E0 row 2 — lattice scorer vs {who}", "",
             f"{len(rows)} pairs of {len(pairs)}, drawn evenly over the families, so the pooled figure describes "
             f"these strata and not a run's mix. No judge answer: {len(lost)}.", "",
             f"**κ = {k:.3f}** [{lo:.3f}, {hi:.3f}] (document bootstrap); §4.7 wants ≥ 0.8 → "
             f"**{'keep the scorer' if k >= .8 else 'FALLS SHORT'}**", "",
             "| family | pairs | κ | agree | scorer > matcher | scorer < matcher | no node |",
             "|---|---|---|---|---|---|---|"]
    for fam in sorted({r["family"] for r in rows}):
        rs = [r for r in rows if r["family"] == fam]
        a, b = [r["scorer"] for r in rs], [r["matcher"] for r in rs]
        lines.append(f"| {fam} | {len(rs)} | {kappa(a, b):.3f} | {sum(x == y for x, y in zip(a, b)) / len(rs):.3f} | "
                     f"{sum(x > y for x, y in zip(a, b))} | {sum(x < y for x, y in zip(a, b))} | "
                     f"{sum(r['node'] is None for r in rs)} |")
    conf = collections.Counter((r["scorer"], r["matcher"]) for r in rows)
    lines += ["", "| scorer ↓ matcher → | 1 | 0.5 | 0 |", "|---|---|---|---|"]
    for a in (1.0, 0.5, 0.0):
        lines.append(f"| {a:g} | {conf[(a, 1.0)]} | {conf[(a, 0.5)]} | {conf[(a, 0.0)]} |")
    lines += ["", f"Unmapped guesses by family: {dict(sc.unmapped)}"]
    (OUT / f"report{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(OUT / f"disagreements{suffix}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "original", "value", "guess", "node", "scorer", "matcher", "raw", "doc_id"])
        for r in rows:
            if r["scorer"] != r["matcher"]:
                w.writerow([r[c] for c in ("family", "original", "value", "guess", "node", "scorer", "matcher", "raw", "doc_id")])
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--map", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="the lattice-aware test, on pairs unused by the first run")
    ap.add_argument("--reason", action="store_true", help="with --fresh: the reasoning judge, Qwen3.6-27B")
    ap.add_argument("--plan", action="store_true", help="with --map: print what would be asked")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    args = ap.parse_args()
    global OUT
    if args.fresh:
        used = [json.loads(l) for l in (OUT / "pairs.first.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        OUT = OUT / "fresh"
    OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        rows, missing = candidates(FRESH, map(pair_key, used)) if args.fresh else candidates()
        pairs = draw(rows, args.n, args.seed)
        (OUT / "pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
        print(f"[kappa] {len(rows):,} candidates, {len(pairs)} drawn → {OUT / 'pairs.jsonl'}")
        print("[kappa] by family, candidates → drawn:",
              {f: (sum(r['family'] == f for r in rows), sum(p['family'] == f for p in pairs)) for f in sorted({r['family'] for r in rows})})
        print(f"[kappa] slots dropped, gold not on the lattice: {dict(missing)}")
        sc = scorer()
        for p in pairs:
            sc.node_of(p["guess"], p["family"], p["doc_id"])
        print(f"[kappa] unmapped before --map: {dict(sc.unmapped)} of {len(pairs)}")
    if args.map:
        warm(args)
    if args.judge:
        (judge_fresh if args.fresh else judge)(args)
    if args.score:
        report(args.fresh, args.reason)


if __name__ == "__main__":
    main()
