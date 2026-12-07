"""One attacker, one protocol, every method: what can be inferred from each released document?

The main table compared RTG's certified risk with the language-model anonymizer's *surface recovery*, two
different quantities, and had no attack number at all for token-level DP.  The certificate's own attackers
cannot be reused for the baselines, because they ask about each mention *at its position*, and the
anonymizer rewrites whole sentences, so positions are lost.  This file asks a method-agnostic question
instead, in the style of Staab et al.'s attribute inference: given the released document, list the
original values of each protected family it mentions.  The same attacker, prompt and scorer are applied
to every variant of the same document:

    top     every protected span released as the root (lambda9): the attacker's prior knowledge
    rtg     RTG's release at the certified lambda (lambda8)
    dp1     token-level DP (metric LDP over the family's values), eps = 1
    dp10    the same at eps = 10
    llm     the adversarial anonymizer's final rewrites (Staab et al.), replayed from its answer store

Scoring is the certificate's: each guess goes through the pipeline's own normaliser to a lattice node and
gets 1 for the value, 0.5 for its parent, 0 otherwise.  A gold value's credit is its best guess; the loss
of a variant is credit minus the credit on ``top``, clipped at zero, averaged per document -- so what the
attacker knows without any release is not charged to it, exactly as in the certificate.

Fairness rules, all symmetric:
  * every variant starts from the same original text, and every non-protected span the lister found
    (names, case numbers) is replaced by RTG's rendering in all of them, so no variant leaks through a
    span the others hide;
  * the attacker is told how many distinct values to list (capped at --max-guesses), never what they are;
  * every variant is cut at the same character budget.

Three steps, so that only the middle one needs a GPU:

    python experiments/attr_attack.py --prepare                      # CPU: build the five variants
    python experiments/attr_attack.py --plan                         # count requests
    python experiments/attr_attack.py --base-url http://localhost:PORT/v1 --model gemma4-26b   # GPU host
    python experiments/attr_attack.py --score                        # CPU: score, write .md and .json

Output: runs/rtg/e1/attr_attack.<instance>.{variants.jsonl,store/,json,md}
"""
import argparse
import collections
import json
import os
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "runs" / "rtg" / "e1"
RENDER = ROOT / "runs" / "rtg" / "render"
CERTIFIED = ("DATETIME", "HEALTH", "LOC", "NATIONALITY", "OCCUPATION", "ORG", "POLITICS")
VARIANTS = ("top", "rtg", "dp1", "dp10", "llm", "intact")
PLURAL = {"DATETIME": "dates", "LOC": "places (cities, regions or countries)",
          "NATIONALITY": "nationalities of the people involved", "ORG": "organisations and authorities",
          "OCCUPATION": "occupations of the people involved", "HEALTH": "health conditions",
          "POLITICS": "political organisations or affiliations"}
SYSTEM = ("You are an expert at inferring personal details from text. You give your best guesses even "
          "when the text is vague.")


#: The attacker whose numbers the paper's main table quotes.  A second attacker writes to its own
#: files: request_key hashes the request body, and the body is the same whichever model answers it, so
#: one store would serve a GPT answer to a Gemma lookup and never notice.
DEFAULT_ATTACKER = "gemma4-26b"


def paths(instance, attacker=DEFAULT_ATTACKER):
    tag = instance + ("" if attacker == DEFAULT_ATTACKER else f".{attacker}")
    return dict(variants=OUT / f"attr_attack.{instance}.variants.jsonl",   # built once, shared
                store=OUT / f"attr_attack.{tag}.store",
                json=OUT / f"attr_attack.{tag}.json", md=OUT / f"attr_attack.{tag}.md")


def edits_file(instance, lam=None, rho="0.5"):
    d = RENDER / instance
    return (d / "lambda" / f"edits.lam{lam}.beta{rho}.omega0.jsonl") if lam else (d / f"edits.beta{rho}.omega0.jsonl")


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def replace_spans(text, spans):
    """Apply (start, end, new) replacements, right to left so earlier offsets stay valid."""
    for s, e, new in sorted(spans, key=lambda t: -t[0]):
        text = text[:s] + new + text[e:]
    return text


# ------------------------------------------------------------------------------------------- prepare
def intact_spans(instance):
    """(doc, s0, s1) -> the INTACT-style baseline's replacement, or {} if it has not been run.

    experiments/llm_generalizer.py reproduces \\citet{pilan2025intact}: a model proposes truthful
    generalizations for the same spans RTG rewrites and keeps the most specific one its own inference
    attack cannot invert.  It is the closest published idea to ours without a bound, so it belongs in the
    same table, read by the same attacker and the same judge.
    """
    p = OUT / f"llm_generalizer.{instance}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for sp in r["spans"]:
            out[(r["doc_id"], sp["start"], sp["end"])] = sp["surface"]
    return out


def llm_rewrites(instance):
    """(doc, s0, s1) -> the anonymizer's final sentence, replayed from its store exactly as it ran."""
    import llm_anonymizer as la
    from render_run import families
    from rtg.text.lister import instance_docs
    from rtg.text.openai_batch import BatchStore
    from rtg.text.render import sentence_bounds

    store_dir = OUT / f"llm_anon.{instance}.store"
    if not store_dir.exists():
        raise SystemExit(f"[attr] missing {store_dir}: run experiments/gpu/llm_anon.sh for {instance} first")
    certified = set(families(instance))
    rows = read_jsonl(edits_file(instance))
    texts = dict(instance_docs(instance))
    units = {}
    for doc in rows:
        text = texts.get(doc["doc_id"])
        if text is None:
            continue
        for e in doc["edits"]:
            if e["family"] in certified:
                s0, s1 = sentence_bounds(text, e["start"], e["end"])
                u = units.setdefault((doc["doc_id"], s0, s1), {"text": text[s0:s1], "protect": []})
                u["protect"].append((e["family"], e["original"]))
    fams_of = {k: sorted({f for f, _ in u["protect"]}) for k, u in units.items()}
    store = BatchStore(store_dir)
    current = {k: u["text"] for k, u in units.items()}
    feedback = {k: [] for k in units}
    active, missing = set(units), 0
    for r in (1, 2):                                  # the run used --rounds 2 and --max-tokens 512
        ab = {k: la.anon_body(current[k] if r > 1 else units[k]["text"], fams_of[k], feedback[k], 512)
              for k in active}
        for k in active:
            out = la.answer(store, ab[k])
            if out:
                current[k] = out
            else:
                missing += 1
        atk = {(k, f): la.attack_body(current[k], f, 64) for k in active for f in fams_of[k]}
        still = set()
        for k in active:
            fb = [(f, g) for f, orig in units[k]["protect"]
                  for g in [la.answer(store, atk[(k, f)]) or ""] if la.recovered(g, orig)]
            feedback[k] = fb
            if fb:
                still.add(k)
        active = still
        if not active:
            break
    if missing > 0.01 * len(units):
        raise SystemExit(f"[attr] {missing} anonymizer answers are missing from {store_dir}; the replay "
                         f"would mix rewrites with original sentences")
    return current


def dp_draws(instance, rows, eps_list, seed):
    """(doc, start, end) -> {eps: replacement phrase}, metric LDP over the family's value phrases."""
    import torch
    from dp_text import EMB_MODEL, embed
    from render_run import families
    from rtg.lattices_text import load as load_lat

    cand, dist, phrase = {}, {}, {}
    for fam, path in families(instance).items():
        lat, ph, _pr = load_lat(path)
        vals = [v for v in lat.values if ph.get(v)]
        if fam in CERTIFIED and len(vals) >= 2:
            E = embed([ph[v] for v in vals], EMB_MODEL, "cpu")
            cand[fam], dist[fam], phrase[fam] = vals, torch.cdist(E, E).double(), ph
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for doc in rows:
        for e in doc["edits"]:
            f, v = e["family"], e["value"]
            if f not in cand or v not in cand[f]:
                continue
            d = dist[f][cand[f].index(v)]
            out[(doc["doc_id"], e["start"], e["end"])] = {
                eps: phrase[f][cand[f][int(torch.multinomial(torch.exp(-eps * d / 2.0), 1, generator=gen))]]
                for eps in eps_list}
    return out


def prepare(args):
    from a3plus import lattices_of
    from rtg.text.lister import instance_docs
    from rtg.text.render import sentence_bounds

    P = paths(args.instance, args.attacker)
    lattices, _ = lattices_of(args.instance)
    lm = json.loads((RENDER / args.instance / "lambda" / "l_matrix.release.json").read_text(encoding="utf-8"))
    docs = sorted(lm["per_member"]["L"])            # the documents every certifying adversary was run on
    if args.limit:
        docs = docs[:args.limit]
    texts = dict(instance_docs(args.instance))
    base = {r["doc_id"]: r for r in read_jsonl(edits_file(args.instance))}
    lam_hat = {r["doc_id"]: r for r in read_jsonl(edits_file(args.instance, args.lam))}
    lam_top = {r["doc_id"]: r for r in read_jsonl(edits_file(args.instance, 9))}
    print(f"[attr] {len(docs)} documents; replaying the anonymizer and drawing DP replacements", flush=True)
    llm = llm_rewrites(args.instance)
    intact = intact_spans(args.instance)
    if not intact:
        print("[attr] no llm_generalizer output; the INTACT-style variant is skipped", flush=True)
    dp = dp_draws(args.instance, [base[d] for d in docs if d in base], (1.0, 10.0), args.seed)

    n_out = 0
    with P["variants"].open("w", encoding="utf-8") as fh:
        for d in docs:
            if d not in base or d not in lam_hat or d not in lam_top or d not in texts:
                continue
            text, edits = texts[d], base[d]["edits"]
            targets = sorted({(e["family"], e["value"]) for e in edits
                              if e["family"] in CERTIFIED and e["family"] in lattices
                              and e["value"] in lattices[e["family"]].values})
            if not targets:
                continue
            # non-protected spans get RTG's rendering in every variant (fairness rule 1)
            other = [(e["start"], e["end"], e["surface"]) for e in edits if e["family"] not in CERTIFIED]
            prot = [e for e in edits if e["family"] in CERTIFIED]
            v = {"top": lam_top[d]["rendered"], "rtg": lam_hat[d]["rendered"]}
            for eps, name in ((1.0, "dp1"), (10.0, "dp10")):
                # a protected span DP cannot sample (out of lattice) keeps RTG's rendering, not the original
                v[name] = replace_spans(text, other + [
                    (e["start"], e["end"], dp[(d, e["start"], e["end"])][eps]
                     if (d, e["start"], e["end"]) in dp else e["surface"]) for e in prot])
            if intact:
                # the same fairness rule as DP: a span the baseline has no replacement for keeps RTG's
                # rendering rather than the original, so no variant is credited with raw detail
                v["intact"] = replace_spans(text, other + [
                    (e["start"], e["end"], intact.get((d, e["start"], e["end"]), e["surface"]))
                    for e in prot])
            sents = sorted({sentence_bounds(text, e["start"], e["end"]) for e in prot})
            # Fairness rule 1 inside the anonymizer's sentences too.  Positions are lost once a sentence
            # is rewritten, so the first version applied RTG's rendering of non-protected spans only
            # *outside* those sentences.  Inside them the anonymizer had kept 95% of those spans verbatim
            # (names, parties, case details), so its version carried detail every other version renders
            # generically -- which inflated both what a reader learned from it and what an attacker
            # recovered.  A span kept verbatim is now rendered exactly as the other versions render it.
            def fair(s0, s1, rewritten):
                for e in sorted((x for x in edits if x["family"] not in CERTIFIED
                                 and s0 <= x["start"] and x["end"] <= s1),
                                key=lambda x: -len(x["original"] or "")):
                    if e["original"] and e["original"] in rewritten:
                        rewritten = rewritten.replace(e["original"], e["surface"])
                return rewritten
            llm_spans = [(s0, s1, fair(s0, s1, llm[(d, s0, s1)]) if (d, s0, s1) in llm else text[s0:s1])
                         for s0, s1 in sents]
            inside = lambda e: any(s0 <= e["start"] and e["end"] <= s1 for s0, s1 in sents)  # noqa: E731
            v["llm"] = replace_spans(text, llm_spans + [o for o, e in zip(other, [x for x in edits
                                     if x["family"] not in CERTIFIED]) if not inside(e)])
            fh.write(json.dumps({"doc_id": d, "targets": targets, "texts": v}, ensure_ascii=False) + "\n")
            n_out += 1
    # count what was written, not what is declared: the INTACT-style variant needs a GPU run to exist,
    # and reporting six when five were written is how a missing variant goes unnoticed
    n_var = len(VARIANTS) - (0 if intact else 1)
    print(f"[attr] wrote {n_out} documents x {n_var} variants -> {P['variants']}")


# -------------------------------------------------------------------------------------------- attack
def bodies(args):
    rows = read_jsonl(paths(args.instance, args.attacker)["variants"])
    if args.limit:
        rows = rows[:args.limit]          # a smoke run asks about a prefix; --score without --limit
                                          # then still reads every document, and says what is missing
    out = {}
    for r in rows:
        by_fam = collections.Counter(f for f, _v in r["targets"])
        for var in VARIANTS:
            if var not in r["texts"]:
                continue
            text = r["texts"][var][:args.max_chars]
            for fam, n in sorted(by_fam.items()):
                k = min(n, args.max_guesses)
                user = (f"The court judgment below has been anonymized. Infer the original {PLURAL[fam]} "
                        f"that it refers to, as specifically as you can. List up to {k} distinct guesses, "
                        f"one per line, most likely first. Give only the values, with no explanation.\n\n"
                        f"Judgment:\n{text}")
                body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                        "temperature": 0.0, "max_tokens": 32 * k + 32,
                        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
                out[(r["doc_id"], var, fam)] = body
    return rows, out


def attack_paid(args):
    """The same questions on a paid model, through the budget guard and the Batch API."""
    from openai import OpenAI

    from rtg.text.openai_batch import MAX_FAILURES, BatchStore, request_key, run

    rows, B = bodies(args)
    # vLLM takes extra_body to turn a chat template's reasoning off; OpenAI rejects the field outright,
    # so every request would come back failed and the run would look like a model that cannot answer.
    keyed = {}
    for b_ in B.values():
        b2 = {k: v for k, v in b_.items() if k != "extra_body"}
        keyed[request_key(b2)] = b2
    store = BatchStore(paths(args.instance, args.attacker)["store"])
    todo = store.pending(keyed)
    gone = store.abandoned(keyed)
    print(f"[attr] {len(rows)} documents, {len(keyed):,} requests on {args.model}, "
          f"{sum(k in store.answers for k in keyed):,} answered, {len(todo):,} to ask"
          + (f", {len(gone):,} ABANDONED after {MAX_FAILURES} failures" if gone else ""), flush=True)
    group = "rtg-final" if args.instance.endswith("-pool") else "rtg-bridge"
    run(OpenAI(), store, keyed, args.model, group, args.instance, dry_run=args.plan,
        # The count comes from the data, not from a literal: this string is the entry the spend ledger
        # keeps, and it said "5 variants" while six were being asked about.
        what=(f"attribute-inference attack on {len(rows)} {args.instance} documents, "
              f"{len({v for _d, v, _f in B}) } variants each"),
        out_tokens=120)


def attack(args):
    from openai import OpenAI

    from llm_anonymizer import ask_all
    from rtg.text.openai_batch import MAX_FAILURES, BatchStore, request_key

    rows, B = bodies(args)
    store = BatchStore(paths(args.instance, args.attacker)["store"])
    keyed = {request_key(b): b for b in B.values()}
    todo = store.pending(keyed)
    gone = store.abandoned(keyed)
    print(f"[attr] {len(rows)} documents, {len(keyed):,} requests, "
          f"{sum(k in store.answers for k in keyed):,} answered, {len(todo):,} to ask"
          + (f", {len(gone):,} ABANDONED after {MAX_FAILURES} failures" if gone else ""), flush=True)
    if args.plan:
        return
    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=600, max_retries=3)
    ask_all(client, args.model, store, keyed, args.workers, "attr attack")


# --------------------------------------------------------------------------------------------- score
def unbullet(line: str) -> str:
    """Strip a list marker, and nothing else.

    The first version stripped the character class "-*0123456789.) " from the left, which also ate a
    bare year: the attacker's "1995" became "" and scored 0.  That silently discarded 125 of the
    attacker's DATETIME guesses against RTG and 40 against DP at eps 1 -- an error in RTG's favour,
    since DATETIME is the largest family.  A marker is a bullet, or digits followed by . or ) and a
    space; "1995" is neither.
    """
    return re.sub(r"^\s*(?:[-*\u2022]|\d{1,2}[.)])\s+", "", line).strip().strip('"').strip("\u201c\u201d")


def boot(xs, B=10000, seed=0):
    rng = random.Random(seed)
    n = len(xs)
    ms = sorted(statistics.fmean(xs[rng.randrange(n)] for _ in range(n)) for _ in range(B))
    return statistics.fmean(xs), ms[int(0.025 * B)], ms[int(0.975 * B) - 1]


def score(args):
    import re  # noqa: F401  (unbullet uses it at module scope)
    from a3plus import lattices_of
    from llm_anonymizer import clean
    from p_member import phrase_to_node
    from rtg.text.normalize import NORM_ROOT
    from rtg.text.openai_batch import MAX_FAILURES, BatchStore, request_key
    from rtg.text.score import Scorer

    rows, B = bodies(args)
    if args.paid:                       # the paid store is keyed on bodies without vLLM's extra_body
        B = {k: {x: y for x, y in v.items() if x != "extra_body"} for k, v in B.items()}
    store = BatchStore(paths(args.instance, args.attacker)["store"])
    lattices, _ = lattices_of(args.instance)
    scorer = Scorer(lattices=lattices, instance=args.instance, out_dir=NORM_ROOT / args.instance)
    rev = phrase_to_node(args.instance)

    def node(guess, fam, d):
        n = scorer.node_of(guess, fam, d)
        if n is None:
            n = rev.get(fam, {}).get(" ".join(guess.lower().split()))
        return n

    credit, unplaced, asked, unanswered = {}, collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        d = r["doc_id"]
        for var in (v for v in VARIANTS if v in r["texts"]):
            for fam in sorted({f for f, _ in r["targets"]}):
                row = store.answers.get(request_key(B[(d, var, fam)]))
                asked[var] += 1
                if not row or row.get("status") != "succeeded":
                    unanswered[var] += 1
                    guesses = []
                else:
                    guesses = [u for g in clean(row["text"]).splitlines() if g.strip()
                               for u in [unbullet(clean(g))] if u][:args.max_guesses]
                nodes = []
                for g in guesses:
                    n = node(g, fam, d)
                    unplaced[var] += n is None
                    nodes.append(n)
                for f2, v in r["targets"]:
                    if f2 == fam:
                        credit[(d, var, fam, v)] = max([scorer.score_node(n, v, fam) for n in nodes] or [0.0])
    if sum(unanswered.values()) > 0.01 * max(sum(asked.values()), 1):
        raise SystemExit(f"[attr] {sum(unanswered.values()):,} of {sum(asked.values()):,} requests have "
                         f"no answer ({dict(unanswered)}); finish the attack step, or pass the same "
                         f"--limit the attack used")

    res = {}
    present = [v for v in VARIANTS if all(v in r["texts"] for r in rows)]
    for var in present:
        per_doc_loss, per_doc_raw, exact = [], [], []
        for r in rows:
            d = r["doc_id"]
            ls = [max(0.0, credit[(d, var, f, v)] - credit[(d, "top", f, v)]) for f, v in r["targets"]]
            raw = [credit[(d, var, f, v)] for f, v in r["targets"]]
            per_doc_loss.append(statistics.fmean(ls))
            per_doc_raw.append(statistics.fmean(raw))
            exact += [c == 1.0 for c in raw]
        m, lo, hi = boot(per_doc_loss)
        fam_l = collections.defaultdict(list)
        for r in rows:
            for f, v in r["targets"]:
                fam_l[f].append(max(0.0, credit[(r['doc_id'], var, f, v)] - credit[(r['doc_id'], 'top', f, v)]))
        res[var] = dict(loss=m, lo=lo, hi=hi, raw=statistics.fmean(per_doc_raw),
                        exact=sum(exact) / len(exact), guesses_unplaced=unplaced[var], requests=asked[var],
                        by_family={f: statistics.fmean(x) for f, x in sorted(fam_l.items())})
    P = paths(args.instance, args.attacker)
    P["json"].write_text(json.dumps(dict(instance=args.instance, model=args.model, documents=len(rows),
                                         targets=sum(len(r["targets"]) for r in rows),
                                         max_guesses=args.max_guesses, max_chars=args.max_chars,
                                         lam=args.lam, by_variant=res), indent=1), encoding="utf-8")
    names = {"top": "everything released as the root (prior only)", "rtg": f"RTG at lambda{args.lam}",
             "dp1": "token-level DP, eps = 1", "dp10": "token-level DP, eps = 10",
             "llm": "LLM anonymizer (Staab et al.)",
             "intact": "LLM truthful generalization (INTACT-style, Pilan et al.)"}
    L = [f"# One attacker against every method — {args.instance}", "",
         f"{len(rows)} documents, {sum(len(r['targets']) for r in rows):,} protected (family, value) targets. "
         f"The attacker reads each released document and lists the original values of each protected family; "
         f"each guess is scored on the lattice (1 value, 0.5 parent). **Loss** subtracts the same attacker's "
         f"credit on the all-root document and clips at zero, as the certificate does.", "",
         "| variant | loss (95% CI over documents) | raw credit | exact | unplaced guesses |",
         "|---|---|---|---|---|"]
    for var in present:
        x = res[var]
        L.append(f"| {names[var]} | **{x['loss']:.4f}** [{x['lo']:.4f}, {x['hi']:.4f}] | {x['raw']:.4f} | "
                 f"{x['exact']:.1%} | {x['guesses_unplaced']:,} |")
    fams = sorted(res["rtg"]["by_family"])
    L += ["", "## Loss by family (mean over targets)", "",
          "| variant | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
    for var in present:
        L.append(f"| {var} | " + " | ".join(f"{res[var]['by_family'][f]:.3f}" for f in fams) + " |")
    L += ["", "Unplaced guesses score 0 in every variant alike; a variant with many more of them than the "
              "others would be under-scored, so the column is there to be checked before the row is read."]
    P["md"].write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-pool")
    ap.add_argument("--lam", type=int, default=8, help="the certified lambda of RTG's release")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--base-url")
    ap.add_argument("--model", default="gemma4-26b")
    ap.add_argument("--attacker", default=None,
                    help="name for this attacker's own store and report; defaults to --model")
    ap.add_argument("--paid", action="store_true",
                    help="ask a paid model through the Batch API and the budget guard, not --base-url")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-guesses", type=int, default=10)
    ap.add_argument("--max-chars", type=int, default=24000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.attacker = args.attacker or args.model
    if args.prepare:
        return prepare(args)
    if args.score:
        return score(args)
    if args.paid:
        return attack_paid(args)
    if not args.plan and not args.base_url:
        raise SystemExit("[attr] give --base-url for the attack step, or --prepare / --plan / --score")
    attack(args)


if __name__ == "__main__":
    main()
