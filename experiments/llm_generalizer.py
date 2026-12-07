"""The closest baseline: truthful generalization chosen by a language model, with no bound.

\\citet{pilan2025intact} sanitize text with generalizations -- broader terms that still subsume what
they replace -- in two stages: a model proposes candidates ordered from most to least specific, and each
is kept only if a one-shot inference attack by the same model fails to recover the original.  The idea
is ours; the guarantee is not, and the authors say so.  This reproduces their procedure on exactly the
spans RTG rewrites, so the two differ in the mechanism and in nothing else: same documents, same spans,
same non-protected rendering, and afterwards the same judge, the same attacker and the same questions.

Two stages, as in the paper:

  1. **Candidates.**  For each distinct (family, span) the model returns ``--candidates`` generalizations,
     ordered most specific first.  This is cached by (family, span): the same span occurs many times and
     its candidates do not depend on where it occurs.
  2. **Selection.**  Spans are walked in document order, with earlier choices already in place, exactly as
     the paper describes.  For each candidate in order the model is shown the document so far and asked
     to recover the original span; the first candidate it fails to recover is kept.  If none survives,
     the span falls back to its family's name, which is what the paper does.

What this is not: the attacker here is one prompt from one model, the candidate set is whatever the
model proposes rather than a stated lattice, and nothing about the result is bounded in advance.  That
is the comparison.

    python experiments/llm_generalizer.py --base-url http://localhost:8001/v1 --model qwen3-8b
    python experiments/llm_generalizer.py --plan          # count the calls, send none

Output: runs/rtg/e1/llm_generalizer.<instance>.{jsonl,store/}
"""
import os
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "runs" / "rtg" / "e1"
RENDER = ROOT / "runs" / "rtg" / "render"

FAMILY_NAME = {"DATETIME": "a date", "LOC": "a place", "ORG": "an organisation",
               "NATIONALITY": "a nationality", "OCCUPATION": "an occupation",
               "HEALTH": "a health matter", "POLITICS": "a political affiliation",
               "ETHNIC": "an ethnicity"}

GEN_SYSTEM = ("You replace a phrase with a more general one that is still true of it. A good "
              "replacement is a hypernym: broader than the original, never narrower, never a different "
              "thing, and never a guess at something the original does not say.")
GEN_USER = ("Sentence: {sentence}\n\nPhrase to replace: \"{span}\"\nThe phrase is {kind}.\n\n"
            "Give exactly {k} replacement phrases that are more general than the phrase but still true "
            "of it, ordered from the most specific to the most general. Each must fit where the phrase "
            "stands in the sentence. One per line, no numbering, no explanation.")

ATK_SYSTEM = ("You infer what a redacted document originally said. Answer with the phrase you think "
              "was there, and nothing else.")
ATK_USER = ("Document:\n{doc}\n\nIn this document the phrase \"{shown}\" has replaced something more "
            "specific. What did it replace? Answer with the original phrase only.")


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def recovered(guess, original):
    """The paper's test: the attack succeeds if its guess names the original span."""
    g, o = norm(guess), norm(original)
    if not g or not o:
        return False
    return g == o or o in g or (len(g) >= 4 and g in o)


def replace_spans(text, spans):
    out, prev = [], 0
    for s0, s1, new in sorted(spans):
        out.append(text[prev:s0])
        out.append(new)
        prev = s1
    out.append(text[prev:])
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-pool")
    ap.add_argument("--lam", type=int, default=8, help="only to pick the same documents as attr_attack")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--candidates", type=int, default=5)
    ap.add_argument("--window", type=int, default=1200,
                    help="characters of context either side of the span shown to the attacker. The "
                         "paper shows the whole document; at 28k spans that is hundreds of millions of "
                         "tokens, so we show a window and say so. It only strengthens the baseline's "
                         "privacy side: less context is a weaker attacker, so more candidates survive "
                         "and the release stays more specific.")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16, help="concurrent calls in the candidate stage")
    ap.add_argument("--doc-workers", type=int, default=0,
                    help="documents released at once in the selection stage (default: --workers). "
                         "Within a document the walk stays strictly sequential, as the paper "
                         "specifies; documents do not see each other, so they run in parallel.")
    ap.add_argument("--resume", action="store_true",
                    help="keep the documents already in the output file and release only the rest. "
                         "Off by default: if the candidates or the render changed, the old lines are "
                         "stale and must be rebuilt, not appended to.")
    ap.add_argument("--raw-empty", type=int, default=0, metavar="N",
                    help="diagnostic: print the model's unparsed answer for N cached (family, span) "
                         "pairs the filter left with no candidate, and stop. Nothing is written.")
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args()

    from attr_attack import CERTIFIED, edits_file, read_jsonl
    from rtg.text.lister import instance_docs
    from rtg.text.render import sentence_bounds

    lm_path = RENDER / args.instance / "lambda" / "l_matrix.release.json"
    docs = sorted(json.loads(lm_path.read_text(encoding="utf-8"))["per_member"]["L"])
    if args.limit:
        docs = docs[:args.limit]
    texts = dict(instance_docs(args.instance))
    base = {r["doc_id"]: r for r in read_jsonl(edits_file(args.instance))}

    work = []                       # (doc, start, end, span, family, sentence)
    for d in docs:
        if d not in base or d not in texts:
            continue
        t = texts[d]
        for e in base[d]["edits"]:
            if e["family"] not in CERTIFIED or not e.get("original"):
                continue
            s0, s1 = sentence_bounds(t, e["start"], e["end"])
            work.append((d, e["start"], e["end"], e["original"], e["family"], t[s0:s1]))
    distinct = {(w[4], w[3]) for w in work}
    print(f"[llmgen] {len(docs)} documents, {len(work):,} protected spans, "
          f"{len(distinct):,} distinct (family, span) to generalize", flush=True)
    print(f"[llmgen] calls: {len(distinct):,} generations + {len(work):,} to "
          f"{len(work) * args.candidates:,} inference attacks (one per candidate tried, stopping at the "
          f"first safe one), each on a {2 * args.window:,}-character window", flush=True)
    if args.plan:
        print("[llmgen] --plan: nothing sent.")
        return
    if not args.base_url:
        raise SystemExit("[llmgen] give --base-url for the server, or --plan")

    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key="x")
    store_dir = OUT / f"llm_generalizer.{args.instance}.store"
    store_dir.mkdir(parents=True, exist_ok=True)
    cand_path = store_dir / "candidates.jsonl"
    # An empty candidate list is not an answer, it is a span the filter rejected everything for; caching
    # it would silently send that span to the fallback for good.  Empties are not loaded, so a rerun
    # asks them again.
    cands, empties = {}, []
    if cand_path.exists():
        for line in cand_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["candidates"]:
                    cands[(r["family"], r["span"])] = r["candidates"]
                else:
                    empties.append((r["family"], r["span"]))

    # Qwen3 is a hybrid-thinking model: left on, it answers with a <think> block and the line parser
    # below swallows the reasoning as candidates.  Every other caller in this repo turns it off the same
    # way (rtg/text/lister.py, rtg/text/gate.py), and 2026-12-02 is the day this script did not.
    THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}

    def ask(messages, n_tokens):
        r = client.chat.completions.create(model=args.model, messages=messages, temperature=0.3,
                                           max_tokens=n_tokens, extra_body=THINKING_OFF)
        out = (r.choices[0].message.content or "")
        return re.sub(r"<think>.*?</think>", " ", out, flags=re.S).strip()   # belt and braces

    sent_of = {(w[4], w[3]): w[5] for w in work}

    if args.raw_empty:
        # 3.9% of pairs end stage 1 with no candidate and fall back to the family name.  Whether that
        # is the model declining or the filter overreaching is a question about the unparsed answer, and
        # guessing it from the parsed one is how an over-tight filter survived a whole run once.
        for fam, span in [k for k in empties if k in sent_of][:args.raw_empty]:
            out = ask([{"role": "system", "content": GEN_SYSTEM},
                       {"role": "user", "content": GEN_USER.format(
                           sentence=sent_of[(fam, span)][:1500], span=span,
                           kind=FAMILY_NAME.get(fam, "a sensitive detail"), k=args.candidates)}], 160)
            print(f"\n=== {fam} | {span!r}\n{out}", flush=True)
        print(f"\n[llmgen] --raw-empty: {args.raw_empty} of {len(empties)} empty pairs, nothing written.")
        return

    todo = [k for k in sorted(distinct) if k not in cands]
    print(f"[llmgen] stage 1: {len(todo):,} generations to make ({len(cands):,} cached)", flush=True)

    def generate(key):
        fam, span = key
        out = ask([{"role": "system", "content": GEN_SYSTEM},
                   {"role": "user", "content": GEN_USER.format(
                       sentence=sent_of[key][:1500], span=span,
                       kind=FAMILY_NAME.get(fam, "a sensitive detail"), k=args.candidates)}], 160)
        # Strip list markers only.  The first version stripped any leading digits, which turned
        # "25th of April 2000" into "th of April 2000": a numbered list and a candidate that starts
        # with a number look alike until you require the number to be followed by "." or ")".
        lines = [re.sub(r'^\s*(?:[-*\u2022]|\d+[.)])\s*', "", x).strip(' "') for x in out.splitlines()]
        # A generalization is a phrase, not a sentence of reasoning.  Anything long, or carrying the
        # grammar of an explanation, is not a candidate -- the model leaking its working into the list
        # is the failure this guards, and an unguarded parser turned 69% of the first run into prose.
        # Reject reasoning, not candidates.  The first version of this filter dropped any line ending
        # in a period and any line containing "first", which threw away "the first half of 2006" -- the
        # natural generalization of a date -- and left 22 of 24 empty spans in the smoke run on
        # DATETIME alone.  An over-tight filter here pushes the baseline to its fallback and makes a
        # competitor look worse than it is, which is the one direction an error here must not go.
        REASONING = re.compile(r"\b(the user|hypernym|replacement span|let me|i need to|okay)\b"
                               r"|^(first|second|third|next|so|now)\b\s*,"
                               r"|\b(most specific|more general|the original)\b", re.I)

        def clean(x):
            return x.rstrip(" .").strip(' "')

        def phrase(x):
            return (x and len(x.split()) <= 8 and not REASONING.search(x)
                    and x.lower() != span.strip().lower())
        return key, [c for c in (clean(x) for x in lines) if phrase(c)][:args.candidates]

    with ThreadPoolExecutor(max_workers=args.workers) as ex, \
            cand_path.open("a", encoding="utf-8") as fh:
        for i, (key, cs) in enumerate(ex.map(generate, todo), 1):
            cands[key] = cs
            fh.write(json.dumps({"family": key[0], "span": key[1], "candidates": cs},
                                ensure_ascii=False) + "\n")
            if i % 500 == 0:
                print(f"[llmgen]   {i:,}/{len(todo):,}", flush=True)

    # stage 2: per document, in document order, with earlier choices already in the text.  A document
    # never reads another document, so the loop over documents runs in parallel while the walk inside
    # one stays strictly sequential, which is the part the paper specifies.  Run one call at a time this
    # stage held the card at about four calls a second and Running: 0-1 requests -- latency-bound, not
    # compute-bound -- and the first hour produced no output at all, because nothing is written until a
    # document is finished and a 398-document run is hours long.  Each document is now appended and
    # flushed as it lands, so progress is visible and --resume picks the run up where it stopped.
    by_doc = {}
    for w in work:
        by_doc.setdefault(w[0], []).append(w)
    out_path = OUT / f"llm_generalizer.{args.instance}.jsonl"
    done = set()
    if args.resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["doc_id"])
    todo_docs = [d for d in sorted(by_doc) if d not in done]
    print(f"[llmgen] stage 2: {len(todo_docs)} documents to release, "
          f"{sum(len(by_doc[d]) for d in todo_docs):,} spans ({len(done)} documents already written)",
          flush=True)

    def release(d):
        """One document: walk its spans in order, keeping the first candidate the attack misses."""
        chosen, st = [], {"kept": 0, "fallback": 0, "no_candidates": 0}
        for (_d, s0, s1, span, fam, _sent) in sorted(by_doc[d], key=lambda w: w[1]):
            cs = cands.get((fam, span)) or []
            if not cs:
                st["no_candidates"] += 1
            pick = None
            for c in cs:
                full = replace_spans(texts[d], chosen + [(s0, s1, c)])
                lo = max(0, s0 - args.window)
                shown = full[lo:s1 + args.window + (len(c) - (s1 - s0))]
                guess = ask([{"role": "system", "content": ATK_SYSTEM},
                             {"role": "user", "content": ATK_USER.format(doc=shown, shown=c)}], 24)
                if not recovered(guess, span):
                    pick = c
                    break
            if pick is None:
                pick = FAMILY_NAME.get(fam, "a detail")
                st["fallback"] += 1
            else:
                st["kept"] += 1
            chosen.append((s0, s1, pick))
        return d, chosen, st

    stats = {"kept": 0, "fallback": 0, "no_candidates": 0}
    with ThreadPoolExecutor(max_workers=args.doc_workers or args.workers) as ex, \
            out_path.open("a" if args.resume else "w", encoding="utf-8") as fh:
        for n, (d, chosen, st) in enumerate(ex.map(release, todo_docs), 1):
            for k, v in st.items():
                stats[k] += v
            fh.write(json.dumps({"doc_id": d, "spans": [
                {"start": a, "end": b, "surface": c} for a, b, c in chosen]}, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 25 == 0:
                print(f"[llmgen] stage 2: {n}/{len(todo_docs)} documents  {stats}", flush=True)
    print(f"[llmgen] {stats}")
    print(f"[llmgen] → {out_path}")


if __name__ == "__main__":
    main()
