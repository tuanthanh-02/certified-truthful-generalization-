"""Token-level DP text sanitization against RTG, on the one axis the two disagree about: truthfulness.

The SanText / CusText / CluSanT line (the last is NAACL 2025 main, doi 10.18653/v1/2025.naacl-long.187)
sanitizes text by **replacing** a token with another token, sampled under metric local differential
privacy: for a token w with candidate set S_w and an embedding metric d,

    P(w -> w')  proportional to  exp(-eps * d(w, w') / 2),      w' in S_w.

That is a real privacy guarantee and it is not what RTG does.  RTG moves a value *up its lattice* to a
node that is still **true** of the original; a replacement is a different value, so "Diyarbakir" becomes
"Ankara" and the sentence now asserts something false.  The paper's central object is a truthful
generalization, so this is the comparison that shows what the object buys, and it is measured with
machinery the project already has: the same NLI gate of 4.4, premise = the original sentence,
hypothesis = the sanitized one.

**What makes the comparison fair.**  The sanitizer is run on *exactly* the spans RTG rewrites -- the
same documents, the same entity mentions, read from the same render -- so the only difference is what
replaces the span.  Its candidate set is the same family's value set, which is the sanitizer's best
case: a smaller, semantically closer vocabulary than the open vocabulary SanText samples from.

**What the result is not.**  RTG's entailment rate is 1.0 *by construction*: its gate refuses a node that
is not entailed and walks up to the parent, so quoting "RTG 100% vs theirs X%" alone would be circular.
The finding is the shape of their curve: there is no eps at which the sanitizer is both private and
truthful, because the two ends are the identity map (truthful, no privacy) and a near-uniform draw
(private, mostly false).  The identity rate is reported at every eps so that end is visible.

    python experiments/dp_text.py --limit 40            # a pilot on 40 documents, CPU
    python experiments/dp_text.py --device cuda:0       # the full build split on a GPU

Output: runs/rtg/e1/dp_text.md and .json
"""
import os
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "runs" / "rtg" / "e1"
EMB_MODEL = "BAAI/bge-base-en-v1.5"


def embed(phrases, model_name, device, batch=64):
    """Unit-normalised sentence embeddings, so Euclidean distance is a monotone function of cosine."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModel.from_pretrained(model_name).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(phrases), batch):
            enc = tok(phrases[i:i + batch], padding=True, truncation=True, max_length=64,
                      return_tensors="pt").to(device)
            h = mod(**enc).last_hidden_state[:, 0]          # bge uses the CLS token
            out.append(torch.nn.functional.normalize(h, dim=-1).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rho", default="0.5")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    ap.add_argument("--eps", default="0.5,1,2,5,10,20,50")
    ap.add_argument("--topk", type=int, default=0,
                    help="CusText-style: restrict the candidate set to the K nearest values "
                         "(0 = the whole family, which is SanText's reading)")
    ap.add_argument("--limit", type=int, default=0, help="first N documents only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--examples", type=int, default=0,
                    help="also write dp_text.<tag>.examples.json: this many real (span, "
                         "replacement, premise, hypothesis, P(entail)) rows per eps, for the "
                         "worked example in the paper. Use --limit so the documents are a "
                         "prefix of the full run and the draws are the same ones.")
    args = ap.parse_args()

    import torch

    from render_run import families
    from rtg.lattices_text import load as load_lat
    from rtg.text.gate import NliGate
    from rtg.text.lister import instance_docs
    from rtg.text.render import sentence_bounds

    rend_dir = ROOT / "runs" / "rtg" / "render" / args.instance
    edits_path = rend_dir / f"edits.beta{args.rho}.omega{args.omega}.jsonl"
    if not edits_path.exists():
        raise SystemExit(f"[dp_text] missing {edits_path}; run experiments/gpu/render.sh first.")

    lat, phrase, prior = {}, {}, {}
    for fam, path in families(args.instance).items():
        lat[fam], phrase[fam], prior[fam] = load_lat(path)

    texts = dict(instance_docs(args.instance, args.tab))
    rows = [json.loads(l) for l in edits_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[:args.limit]

    # ---- the candidate sets and their distances, per family ------------------------------------
    print(f"[dp_text] embedding value phrases with {EMB_MODEL} on {args.device}", flush=True)
    cand, dist = {}, {}
    for fam in sorted(lat):
        vals = [v for v in lat[fam].values if phrase[fam].get(v)]
        if len(vals) < 2:
            continue
        E = embed([phrase[fam][v] for v in vals], EMB_MODEL, args.device)
        D = torch.cdist(E, E)                      # unit vectors, so this is the chord distance
        cand[fam] = vals
        dist[fam] = D
    print(f"[dp_text] {len(cand)} families, "
          f"{sum(len(v) for v in cand.values())} value phrases", flush=True)

    epss = [float(x) for x in args.eps.split(",")]
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    gate = NliGate(threshold=args.threshold, cache=rend_dir / "nli_cache.jsonl", device=args.device)

    # ---- sample a replacement for every edit, at every eps -------------------------------------
    plan = defaultdict(list)                       # eps -> [(premise, hypothesis, fam, identical)]
    prov = defaultdict(list)                       # eps -> [(doc, original, rtg surface, replacement)]
    skipped, covered = Counter(), Counter()
    for doc in rows:
        text = texts.get(doc["doc_id"])
        if text is None:
            skipped["no text"] += 1
            continue
        for e in doc["edits"]:
            fam, v = e["family"], e["value"]
            if fam not in cand or v not in cand[fam]:
                skipped[fam] += 1
                continue
            covered[fam] += 1
            i = cand[fam].index(v)
            d = dist[fam][i].double().cpu()
            order = torch.argsort(d, stable=True)
            keep = order[:args.topk] if args.topk else order
            s0, s1 = sentence_bounds(text, e["start"], e["end"])
            premise = text[s0:s1]
            for eps in epss:
                w = torch.exp(-eps * d[keep] / 2.0)
                j = int(keep[torch.multinomial(w, 1, generator=gen).item()])
                repl = phrase[fam][cand[fam][j]]
                hyp = premise[:e["start"] - s0] + repl + premise[e["end"] - s0:]
                plan[eps].append((premise, hyp, fam, cand[fam][j] == v))
                if args.examples:
                    prov[eps].append((doc["doc_id"], e["original"], e["surface"], repl,
                                      e["node"]))
    n_edits = len(plan[epss[0]]) if epss else 0
    print(f"[dp_text] {n_edits} spans x {len(epss)} eps = "
          f"{n_edits * len(epss)} NLI pairs", flush=True)
    no_lattice = sorted(f for f in skipped if f not in cand)
    oov = sorted(f for f in skipped if f in cand)
    if skipped:
        print(f"[dp_text] skipped {sum(skipped.values())} spans: "
              f"{sum(skipped[f] for f in no_lattice)} in families with no lattice "
              f"({', '.join(no_lattice)}), {sum(skipped[f] for f in oov)} OOV in families that have "
              f"one", flush=True)

    # ---- score ---------------------------------------------------------------------------------
    res, all_scores = {}, {}
    for eps in epss:
        items = plan[eps]
        gate.warm([(p, h) for p, h, _f, _i in items])          # cache-aware; a re-run is free
        scores = [gate.score(p, h) for p, h, _f, _i in items]
        all_scores[eps] = scores
        ent = [s >= args.threshold for s in scores]
        ident = [i for _p, _h, _f, i in items]
        changed = [(s, i) for s, i in zip(ent, ident) if not i]
        res[eps] = dict(
            spans=len(items),
            entailed=sum(ent), entail_rate=sum(ent) / max(len(ent), 1),
            identity=sum(ident), identity_rate=sum(ident) / max(len(ident), 1),
            changed=len(changed),
            entail_rate_when_changed=(sum(s for s, _ in changed) / len(changed)) if changed else None,
            mean_p_entail=sum(scores) / max(len(scores), 1))
        r = res[eps]
        print(f"[dp_text] eps={eps:<5g} entailed {r['entail_rate']:.1%}  "
              f"identity {r['identity_rate']:.1%}  "
              f"entailed|changed {r['entail_rate_when_changed'] if r['entail_rate_when_changed'] is None else format(r['entail_rate_when_changed'], '.1%')}",
              flush=True)

    # ---- report --------------------------------------------------------------------------------
    L = ["# Token-level DP sanitization against RTG, on truthfulness", "",
         f"The SanText / CusText / CluSanT mechanism — replace a span with another value sampled "
         f"`∝ exp(−ε·d/2)` under an embedding metric — run on **exactly the spans RTG rewrites** "
         f"({n_edits} spans over {len(rows)} documents of `{args.instance}` at ρ = {args.rho}), with "
         f"each family's own value set as the candidate vocabulary. Truthfulness is measured with §4.4's "
         f"NLI gate: premise = the original sentence, hypothesis = the sanitized one, entailed at "
         f"P ≥ {args.threshold}.", "",
         "| ε | entailed | identity (no change) | spans it changed | entailed **of those** | "
         "mean P(entail) |", "|---|---|---|---|---|---|"]
    for eps in epss:
        r = res[eps]
        ec = r["entail_rate_when_changed"]
        small = r["changed"] < 30
        L.append(f"| {eps:g} | {r['entail_rate']:.1%} | {r['identity_rate']:.1%} | "
                 f"{r['changed']:,}{' *(too few to read)*' if small else ''} | "
                 f"{'—' if ec is None else format(ec, '.1%')} | {r['mean_p_entail']:.3f} |")
    L += ["", "## Which spans this is measured over", "",
          f"The sanitizer needs a candidate set, so it runs only where the family **has a lattice**. "
          f"Of {sum(skipped.values()) + n_edits} spans in the render, {n_edits} qualify and "
          f"{sum(skipped.values())} do not:", "",
          "| family | spans measured | skipped | why |", "|---|---|---|---|"]
    for f in sorted(set(covered) | set(skipped), key=lambda f: -(covered[f] + skipped[f])):
        why = ("**no lattice — not a certified family**, so neither mechanism has a truthful "
               "generalization for it" if f not in cand else
               ("value outside the frozen lattice (OOV)" if skipped[f] else "—"))
        L.append(f"| {f} | {covered[f]:,} | {skipped[f]:,} | {why} |")
    L += ["", f"**{sum(skipped[f] for f in no_lattice) / max(sum(skipped.values()), 1):.0%} of the "
              f"skipped spans are in families with no lattice** ({', '.join(no_lattice)}), which the "
              f"certificate does not cover either. The remainder is the OOV tail inside families that "
              f"do have one. So the comparison is over the certified families, which is the set the "
              f"paper's claims are about — not a subset chosen to flatter either side.", ""]
    L += ["", f"**Reproducibility.** Draws come from a CPU generator seeded with {args.seed}, on "
              f"float64 probabilities, so the same seed on the same device gives the same draws. "
              f"Embeddings computed on a GPU and on a CPU can differ in the sixth digit, which can "
              f"occasionally flip a draw, so reproduce on the device named here: `{args.device}`.", ""]
    L += ["", "## How to read it", "",
          "**The last two columns are the result, not the first.** At a large ε the mechanism returns "
          "the original value and is trivially truthful while offering no privacy — the identity "
          "column makes that visible. The column that matters is *entailed when it changed*: of the "
          "spans the sanitizer actually moved, how many still yield a true sentence.", "",
          "**RTG's entailment rate is 1.0 by construction** and must not be quoted as a win on its own: "
          "its gate refuses a node that is not entailed and walks up to the parent. The comparison is "
          "about what each mechanism *can* do — RTG has a truthful release available at every ρ it "
          "certifies, and a replacement mechanism has none at any ε that changes anything.", ""]
    # Name the artifact after the configuration.  The first version wrote a bare dp_text.json, so a
    # pool run and a build run started in parallel silently overwrote one another and whichever
    # finished last became "the result".
    tag = args.instance + (f".top{args.topk}" if args.topk else "") + (
        f".n{args.limit}" if args.limit else "")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"dp_text.{tag}.json").write_text(json.dumps(
        dict(instance=args.instance, rho=args.rho, documents=len(rows), spans=n_edits,
             topk=args.topk, threshold=args.threshold, embedding=EMB_MODEL,
             skipped=dict(skipped), by_eps={str(k): v for k, v in res.items()}), indent=1),
        encoding="utf-8")
    (out / f"dp_text.{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if args.examples:
        ex = {}
        for eps in epss:
            rowsx = []
            for (p_, h_, fam, ident), (dc, origv, surf, repl, node), sc in zip(
                    plan[eps], prov[eps], all_scores[eps]):
                rowsx.append(dict(doc=dc, family=fam, original=origv, rtg_surface=surf,
                                  rtg_node=node, dp_replacement=repl, identity=ident,
                                  premise=p_, hypothesis=h_, p_entail=sc,
                                  entailed=sc >= args.threshold))
                if len(rowsx) >= args.examples:
                    break
            ex[str(eps)] = rowsx
        (out / f"dp_text.{tag}.examples.json").write_text(json.dumps(
            dict(instance=args.instance, rho=args.rho, seed=args.seed, limit=args.limit,
                 threshold=args.threshold, by_eps=ex), indent=1, ensure_ascii=False),
            encoding="utf-8")
        print(f"[dp_text] examples → {out / f'dp_text.{tag}.examples.json'}")
    print("\n".join(L))
    print(f"\n[dp_text] → {out / f'dp_text.{tag}.md'}")


if __name__ == "__main__":
    main()
