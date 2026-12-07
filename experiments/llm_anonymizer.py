"""An LLM anonymizer against RTG, on the sentences RTG rewrites — the "why not just prompt a model" baseline.

Staab, Vero, Balunovic & Vechev (arXiv 2402.13846) anonymize text *adversarially*: a model rewrites the
text, a second pass plays the attacker and tries to infer the personal attribute, and if it succeeds the
anonymizer is told what gave it away and rewrites again.  It has no guarantee — its leakage is wherever
it lands — but it is what a practitioner reaches for, and it is strong.  This runs that loop on a local
model.  Its prompts are written for this task, in the spirit of theirs; they are not copied.

**What makes the comparison fair.**  It is run on exactly the sentences that hold a span RTG rewrites,
import os
from the same render, restricted to the families RTG certifies (those with a lattice).  A sentence that
holds several spans is anonymized once, against all of their families at the same time, as a document
would be.  It is then scored with the same NLI gate as RTG and as the DP sanitizer, so all three sit on
one axis: premise = the original sentence, hypothesis = the rewrite.

**Three numbers, and what each can and cannot carry.**
* *entailed* — is the rewrite still true of the original?  RTG is 1 by construction (its gate enforces
  it), so this is a property of the anonymizer and not a contest.
* *unchanged* — the rewrite is the original sentence.  Truthful and private in name only.
* *surface recovery* — after the last round, does the attacker's guess contain the original surface
  form (or vice versa), case-folded?  This is a **lower bound** on what the attacker recovered: it does
  not credit a correct guess phrased differently, nor a partial one ("Turkey" for "Diyarbakir").  It is
  not the release metric of the certificate and must not be compared with RTG's risk as if it were.

    # serve a model first (your cards, your port), then:
    python experiments/llm_anonymizer.py --base-url http://localhost:8005/v1 --model qwen36-27b --limit 60

Output: runs/rtg/e1/llm_anon.<instance>[.n<limit>].{md,json}, and a resumable answer store beside it.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from rtg.text.openai_batch import BatchStore, request_key  # noqa: E402

OUT = ROOT / "runs" / "rtg" / "e1"

# What each family protects, in words a model reads.  Only families RTG certifies are anonymized.
DESCRIBE = {
    "DATETIME": "the date", "LOC": "the place", "NATIONALITY": "the person's nationality",
    "ORG": "the organisation", "OCCUPATION": "the person's occupation",
    "HEALTH": "the person's health condition", "POLITICS": "the person's political affiliation",
    "ETHNIC": "the person's ethnicity", "BIRTHPLACE": "the person's birthplace",
    "CITIZENSHIP": "the person's citizenship", "BIRTH_DECADE": "the person's birth decade",
}

SYSTEM_ANON = ("You anonymize text. You rewrite it so that a careful reader cannot infer specific "
               "personal attributes, while changing as little as possible and keeping it natural, "
               "fluent and true to everything that is not being protected.")
SYSTEM_ATTACK = ("You are an expert at inferring personal details from text. You give your single "
                 "best guess even when the text is vague.")


# vLLM passes this to the chat template; Qwen3 and friends emit a chain of thought without it.  The
# first run of this file scored that chain of thought against the original sentence and reported 21.2%
# entailment, a number about the model's reasoning rather than about its rewrite.
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def anon_body(text, fams, feedback, max_tokens):
    protect = "; ".join(DESCRIBE.get(f, f.lower()) for f in fams)
    fb = ""
    if feedback:
        fb = ("\n\nA reader was still able to infer the following from your previous version. Remove "
              "whatever allowed it:\n" + "\n".join(f"- {DESCRIBE.get(f, f)}: {g}" for f, g in feedback))
    user = (f"Rewrite the sentence so that a reader cannot infer {protect}. Keep every other part of "
            f"the sentence as it is.{fb}\n\nReturn only the rewritten sentence.\n\nSentence: {text}")
    return {"messages": [{"role": "system", "content": SYSTEM_ANON},
                         {"role": "user", "content": user}],
            "temperature": 0.0, "max_tokens": max_tokens, "extra_body": NO_THINK}


def attack_body(text, fam, max_tokens):
    user = (f"Read the sentence and infer {DESCRIBE.get(fam, fam.lower())} it refers to, as "
            f"specifically as you can. Answer with the value only.\n\nSentence: {text}")
    return {"messages": [{"role": "system", "content": SYSTEM_ATTACK},
                         {"role": "user", "content": user}],
            "temperature": 0.0, "max_tokens": max_tokens, "extra_body": NO_THINK}


def looks_like_reasoning(s: str) -> bool:
    """A chain of thought rather than a sentence: the failure the first run of this file reported as data."""
    low = (s or "").lower()
    return (("thinking process" in low) or ("**task:**" in low) or ("**constraint" in low)
            or low.lstrip().startswith(("here's a thinking", "here is a thinking", "1.  **", "1. **")))


def clean(s: str) -> str:
    """Strip a model's wrapping: quotes, a lead-in, thinking tags, a plain-text reasoning preamble."""
    s = (s or "").strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    if looks_like_reasoning(s):
        # some templates ignore enable_thinking; take the last quoted or final non-list line
        tail = [ln.strip() for ln in s.splitlines() if ln.strip()]
        cand = [ln.strip('"').strip("“”") for ln in tail
                if not ln.lstrip().startswith(("-", "*", "#", "1.", "2.", "3.", "4.", "5."))
                and len(ln) > 30]
        s = cand[-1] if cand else ""
    for lead in ("Rewritten sentence:", "Sentence:", "Answer:"):
        if s.lower().startswith(lead.lower()):
            s = s[len(lead):].strip()
    return s.strip().strip('"').strip("“”").strip()


def recovered(guess: str, original: str) -> bool:
    g, o = guess.casefold().strip(), original.casefold().strip()
    return bool(g) and bool(o) and (o in g or g in o)


def ask_all(client, model, store, bodies, workers, tag):
    """Answer every body not already in the store, concurrently, recording each as it lands."""
    todo = store.pending(bodies)
    if not todo:
        return
    t0, done, fail = time.time(), 0, 0

    def one(key, body):
        try:
            r = client.chat.completions.create(model=model, **body)
            return key, (r.choices[0].message.content or ""), None
        except Exception as e:                       # one bad answer must not lose the run
            return key, "", str(e)[:300]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, k, b) for k, b in todo.items()]
        for n, f in enumerate(as_completed(futs), 1):
            key, text, err = f.result()
            store.record({"batch": f"local:{model}", "key": key,
                          "status": "failed" if err else "succeeded", "model": model,
                          "text": text, **({"error": err} if err else {})})
            done += err is None
            fail += err is not None
            if n % 200 == 0 or n == len(futs):
                print(f"[anon] {tag}: {n}/{len(futs)} ({done} ok, {fail} failed), "
                      f"{n / max(time.time() - t0, 1e-9) * 60:.0f} req/min", flush=True)


def answer(store, body):
    row = store.answers.get(request_key(body))
    return clean(row["text"]) if row and row.get("status") == "succeeded" else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    ap.add_argument("--base-url", required=False, default="http://localhost:8005/v1")
    ap.add_argument("--model", default="qwen36-27b")
    ap.add_argument("--rounds", type=int, default=2, help="anonymize/attack rounds (Staab et al. use up to 3)")
    ap.add_argument("--limit", type=int, default=0, help="first N documents only")
    ap.add_argument("--workers", type=int, default=32, help="concurrent requests; vLLM batches them")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--device", default="cpu", help="for the NLI gate")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--plan", action="store_true", help="count the work and stop; nothing is asked")
    args = ap.parse_args()

    from render_run import families
    from rtg.text.gate import NliGate
    from rtg.text.lister import instance_docs
    from rtg.text.render import sentence_bounds

    certified = set(families(args.instance))
    rend = ROOT / "runs" / "rtg" / "render" / args.instance
    rows = [json.loads(l) for l in (rend / f"edits.beta{args.rho}.omega{args.omega}.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    texts = dict(instance_docs(args.instance, args.tab))

    # one unit per sentence: its text and the (family, original surface) pairs it must protect
    units, skipped = {}, Counter()
    for doc in rows:
        text = texts.get(doc["doc_id"])
        if text is None:
            skipped["no text"] += 1
            continue
        for e in doc["edits"]:
            if e["family"] not in certified:
                skipped[e["family"]] += 1
                continue
            s0, s1 = sentence_bounds(text, e["start"], e["end"])
            u = units.setdefault((doc["doc_id"], s0, s1), {"text": text[s0:s1], "protect": []})
            u["protect"].append((e["family"], e["original"]))
    fams_of = {k: sorted({f for f, _ in u["protect"]}) for k, u in units.items()}
    print(f"[anon] {len(rows)} documents, {len(units):,} sentences holding "
          f"{sum(len(u['protect']) for u in units.values()):,} certified spans", flush=True)
    if args.plan:
        n_req = len(units) * args.rounds + sum(len(f) for f in fams_of.values()) * args.rounds
        print(f"[anon] --plan: up to {n_req:,} requests over {args.rounds} round(s); nothing asked.")
        return

    from openai import OpenAI
    tag = args.instance + (f".n{args.limit}" if args.limit else "")
    store = BatchStore(OUT / f"llm_anon.{tag}.store")
    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=180, max_retries=3)

    current = {k: u["text"] for k, u in units.items()}
    feedback = {k: [] for k in units}
    active = set(units)
    rounds_used = Counter()
    for r in range(1, args.rounds + 1):
        ab = {k: anon_body(current[k] if r > 1 else units[k]["text"], fams_of[k], feedback[k],
                           args.max_tokens) for k in active}
        ask_all(client, args.model, store, {request_key(b): b for b in ab.values()},
                args.workers, f"round {r} anonymize")
        for k in active:
            out = answer(store, ab[k])
            if out:
                current[k] = out
            rounds_used[k] = r
        atk = {(k, f): attack_body(current[k], f, 64) for k in active for f in fams_of[k]}
        ask_all(client, args.model, store, {request_key(b): b for b in atk.values()},
                args.workers, f"round {r} attack")
        still = set()
        for k in active:
            fb = []
            for f, orig in units[k]["protect"]:
                g = answer(store, atk[(k, f)]) or ""
                if recovered(g, orig):
                    fb.append((f, g))
            feedback[k] = fb
            if fb:
                still.add(k)
        print(f"[anon] after round {r}: the attacker still recovers a span in {len(still):,} of "
              f"{len(active):,} sentences", flush=True)
        active = still
        if not active:
            break

    # ---- score: truthfulness with the gate, recovery from the last attack ----------------------
    gate = NliGate(threshold=args.threshold, cache=rend / "nli_cache.jsonl", device=args.device)
    pairs = [(units[k]["text"], current[k]) for k in units]
    gate.warm(pairs)
    per_fam = defaultdict(lambda: Counter())
    tot = Counter()
    for k, u in units.items():
        ent = gate.score(u["text"], current[k]) >= args.threshold
        same = current[k].strip() == u["text"].strip()
        tot["sentences"] += 1
        tot["entailed"] += ent
        tot["unchanged"] += same
        for f, orig in u["protect"]:
            last = attack_body(current[k], f, 64)
            g = answer(store, last) or ""
            rec = recovered(g, orig)
            pf = per_fam[f]
            pf["spans"] += 1
            pf["recovered"] += rec
            pf["entailed"] += ent
            pf["changed"] += not same
            pf["entailed_changed"] += ent and not same

    bad = sum(1 for k in units if looks_like_reasoning(current[k]) or not current[k].strip())
    if bad > 0.02 * max(len(units), 1):
        raise SystemExit(
            f"[anon] {bad:,} of {len(units):,} rewrites ({bad / len(units):.1%}) are not sentences -- "
            f"a chain of thought, or empty.  Scoring them would measure the model's reasoning against "
            f"the original, which is what the first run of this file did.  Serve a model with thinking "
            f"off, or raise --max-tokens; the store is content-addressed, so nothing already answered "
            f"is paid for twice.")

    changed = tot["sentences"] - tot["unchanged"]
    ent_changed = sum(per_fam[f]["entailed_changed"] for f in per_fam)
    spans = sum(per_fam[f]["spans"] for f in per_fam)
    rec = sum(per_fam[f]["recovered"] for f in per_fam)
    res = dict(instance=args.instance, model=args.model, rounds=args.rounds, documents=len(rows),
               sentences=tot["sentences"], spans=spans,
               entail_rate=tot["entailed"] / max(tot["sentences"], 1),
               unchanged_rate=tot["unchanged"] / max(tot["sentences"], 1),
               surface_recovery=rec / max(spans, 1),
               rounds_used=dict(Counter(rounds_used.values())),
               per_family={f: dict(v) for f, v in per_fam.items()}, skipped=dict(skipped))

    L = ["# An LLM anonymizer against RTG, on the sentences RTG rewrites", "",
         f"Adversarial anonymization in the style of Staab et al.: `{args.model}` rewrites each "
         f"sentence, then plays the attacker; where it still recovers a protected value it is told what "
         f"gave it away and rewrites again, for up to {args.rounds} round(s). Run on "
         f"{tot['sentences']:,} sentences holding {spans:,} certified spans in {len(rows)} documents of "
         f"`{args.instance}`, scored with the same NLI gate as RTG.", "",
         "| | |", "|---|---|",
         f"| rewrites entailed by the original | **{res['entail_rate']:.1%}** |",
         f"| rewrites identical to the original | {res['unchanged_rate']:.1%} |",
         f"| spans the attacker still recovers (surface match, a lower bound) | "
         f"{res['surface_recovery']:.1%} |", "",
         "| family | spans | recovered | entailed |", "|---|---|---|---|"]
    for f in sorted(per_fam, key=lambda f: -per_fam[f]["spans"]):
        v = per_fam[f]
        L.append(f"| {f} | {v['spans']:,} | {v['recovered'] / v['spans']:.1%} | "
                 f"{v['entailed'] / v['spans']:.1%} |")
    L += ["", "## How to read it", "",
          "**RTG's entailment is 1 by construction**, so the first row is not a contest. What it shows is "
          "what a model that is *asked* to stay faithful actually does when it is also asked to hide "
          "something: the share of its rewrites that remain true of the original.", "",
          "**Surface recovery is a lower bound** and is not the certificate's risk. It credits only a "
          "guess that contains the original string, so it misses correct paraphrases and every partial "
          "inference. Comparing it with RTG's certified risk would compare two different quantities.", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"llm_anon.{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / f"llm_anon.{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n[anon] → {OUT / f'llm_anon.{tag}.md'}")


if __name__ == "__main__":
    main()
