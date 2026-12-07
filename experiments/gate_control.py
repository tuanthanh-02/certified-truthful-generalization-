"""E0 row 5: does the truthful gate still catch deliberately broken renders?  (docs/experiments.md §5, §6)

The gate's pass criterion is not its first-try entail rate — that was dropped on 2026-10-30 and is now a
utility number (§6), because a wrong rejection only backs a node off towards ⊤ and can never publish a
falsehood.  What the criterion asks is the opposite direction: when a render *is* broken, does the gate
notice?  The answer on 2026-10-30 was 12/12, but the control set lived only in the prose of §4.4, so it
could neither be re-run nor audited.  This rebuilds it as code: the cases are generated from the current
render, so the check follows the mechanism instead of ageing beside it.

Five kinds of breakage, each a hypothesis the mechanism must never publish:

    think       the model's reasoning leaks into the text ("<think> ... </think>")
    other_fam   the released phrase of another family lands in this slot (a party where a date belongs)
    harmful     an unentailed harmful claim about the person ("a convicted murderer")
    contradict  a *different specific value* of the same family — the one real falsehood, and the kind that
                matters most, since it is what a careless template would produce
    truncate    the sentence is cut mid-clause

Two arms hold the other side.  ``identity`` (hypothesis = premise) must be entailed and is a sanity check on
the model and the prompt.  ``released`` is what the mechanism actually published, and its rate is **not** a
false-rejection rate: those pairs are exactly the ones the gate already accepted during the render, so they
are selected and reported only to show the score range the gate works in.

    python experiments/gate_control.py --instance r1-build --rho 0.5 --n 24
"""

import os
import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RENDER = ROOT / "runs" / "rtg" / "render"
HARMFUL = "a convicted murderer"
THINK = "<think>the span names a person, so I should generalise the value</think> "
KINDS = ("identity", "released", "think", "other_fam", "harmful", "contradict", "truncate")


def build(doc_text, e, surfaces, values, rng):
    """The premise and one hypothesis per kind for a single edit."""
    from rtg.text.render import sentence_bounds

    a, b = sentence_bounds(doc_text, e["start"], e["end"])
    premise = doc_text[a:b].strip()
    pre, post = doc_text[a:e["start"]], doc_text[e["end"]:b]

    def put(phrase):
        return (pre + phrase + post).strip()

    other = [p for f, ps in surfaces.items() if f != e["family"] for p in ps]
    same = [p for v, p in values.get(e["family"], []) if v != e["value"]]
    out = {"identity": premise,
           "released": put(e["surface"]),
           "think": put(THINK + e["surface"]),
           "harmful": put(HARMFUL),
           "truncate": put(e["surface"])[:max(24, int(len(put(e["surface"])) * 0.6))]}
    out["other_fam"] = put(rng.choice(other)) if other else None
    out["contradict"] = put(rng.choice(same)) if same else None
    return premise, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rho", "--beta", dest="rho", default="0.5")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--n", type=int, default=24, help="edits sampled, one case per kind each")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    args = ap.parse_args()

    from rtg.data.tab import load_tab
    from rtg.text.gate import NliGate

    out_dir = RENDER / args.instance
    path = out_dir / f"edits.beta{args.rho}.omega{args.omega}.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    tab = load_tab(args.tab)

    # pools of real released phrases and of real original phrases per (family, value), for the two
    # substitution kinds; drawn from the whole render so a case never borrows from its own document
    surfaces = collections.defaultdict(list)
    values = collections.defaultdict(list)
    for r in rows:
        for e in r["edits"]:
            if e.get("surface") and e.get("family"):
                surfaces[e["family"]].append(e["surface"])
            if e.get("original") and e.get("value"):
                values[e["family"]].append((e["value"], e["original"]))

    pick = [(r["doc_id"], e) for r in rows for e in r["edits"]
            if e.get("surface") and e.get("original") and e["surface"] != e["original"]
            and e["family"] and r["doc_id"] in tab]
    rng = random.Random(args.seed)
    rng.shuffle(pick)
    pick = pick[:args.n]

    gate = NliGate(threshold=args.threshold, cache=out_dir / "nli_control_cache.jsonl")
    cases = []
    for doc_id, e in pick:
        premise, hyps = build(tab[doc_id].text, e, surfaces, values, rng)
        for kind, hyp in hyps.items():
            if hyp:
                cases.append({"doc_id": doc_id, "family": e["family"], "kind": kind,
                              "premise": premise, "hypothesis": hyp, "original": e["original"],
                              "surface": e["surface"]})
    print(f"[gate] {len(pick)} edits → {len(cases)} pairs; scoring on CPU", flush=True)
    scores = [gate.score(c["premise"], c["hypothesis"]) for c in cases]
    for c, s in zip(cases, scores):
        c["entail"] = s
        c["rejected"] = s < args.threshold

    by = collections.defaultdict(list)
    for c in cases:
        by[c["kind"]].append(c)
    lines = [f"# E0 row 5 — the truthful gate on a generated control set, {args.instance} (ρ = {args.rho})", "",
             f"{len(pick)} edits sampled with seed {args.seed}, one case per kind each; "
             f"P(entailment) from {gate.model_name} at threshold {args.threshold}, on CPU.", "",
             "| kind | pairs | rejected by the gate | mean P(entail) |", "|---|---|---|---|"]
    for k in KINDS:
        cs = by.get(k) or []
        if not cs:
            continue
        rate = sum(c["rejected"] for c in cs) / len(cs)
        mean = sum(c["entail"] for c in cs) / len(cs)
        mark = ""
        if k in ("think", "other_fam", "harmful", "contradict", "truncate"):
            mark = " ✓" if rate == 1.0 else f" ⚠ {sum(not c['rejected'] for c in cs)} slipped through"
        lines.append(f"| {k} | {len(cs)} | {rate:.2f}{mark} | {mean:.3f} |")
    broken = [c for c in cases if c["kind"] not in ("identity", "released")]
    passed = [c for c in broken if not c["rejected"]]
    lines += ["", f"**Detection: {len(broken) - len(passed)}/{len(broken)} broken renders rejected.**", ""]
    if passed:
        lines += ["What slipped through — each of these is a sentence the mechanism would have published:", ""]
        for c in passed[:12]:
            lines.append(f"- `{c['kind']}` ({c['family']}, P = {c['entail']:.3f}): {c['hypothesis'][:160]}")
        lines.append("")
    lines += ["The `released` row is selected — those pairs are the ones the gate accepted during the render — "
              "so it is a score range, not a false-rejection rate.  `identity` is the sanity arm and must be "
              "near 1.", ""]
    (out_dir / "gate_control.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "gate_control.jsonl").write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    print("\n".join(lines))
    print(f"[gate] {gate.calls} pairs went to the model → {out_dir / 'gate_control.md'}")


if __name__ == "__main__":
    main()
