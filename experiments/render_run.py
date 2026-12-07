"""Render an instance at one or more ρ and report the truthful gate (docs/experiments.md §4.4, E0 row 5).

For each ρ: solve q* per target family, draw r by common random numbers, render every document, and pass each
rendered sentence through the NLI gate.  A node that is not entailed backs off to its parent and finally to ⊤.

Two columns, not one.  A node that arrives at ⊤ never reaches the gate — ⊤ holds by construction — and nor
does a span redacted for not being a noun phrase, and both would otherwise be counted as having passed.
"entailed" is therefore reported over the spans that claim something (first_node ≠ ⊤), and "no back-off"
keeps the older reading for comparison.

The column is "⊤ at gate", not "sampled ⊤", and the distinction is not cosmetic.  ``first_node`` is the node
*handed to the gate*, which is the draw only when neither of §4.5's two interventions is active: the λ7…λ9
lift and the Λ floor both coarsen the node after ``sample_node`` and before the gate.  So in a λ run the two
differ a lot — on the 326-doc build the share reads 0.084 at λ1 and 0.498 at λ2 — and reading it as the draw
invites the conclusion that the floor destroyed half the utility.  It did not: at the *entity* level, which
is the unit of analysis, the floor costs nothing (informative entities rose 2–4% at every λ).  The draw
itself is now kept in ``Edit.drawn`` and reported next to it, and the per-edit share is not the entity-level
one — an entity with many mentions weights this column by its mention count.  The difference is large and it moves with ρ: on the 2026-10-30 build the two were
0.845 / 0.786 at ρ = 0.2 and 0.761 / 0.736 at ρ = 0.8, because at a low ρ most spans sit at ⊤ and assert
nothing.  E0 row 5 reports the first column by family, as a utility figure.

The gate is run in two passes on purpose.  Pass one renders with the gate off and collects the first-attempt
(premise, hypothesis) pairs, which are scored in batches — one pair at a time would leave the GPU idle.  Pass
two renders for real against the warm cache, so only the back-off pairs reach the model singly.

    # GPU host (NLI, and the phrase fallback if a qwen3-8b server is up)
    python experiments/render_run.py --instance r1-build --rhos 0.2,0.5,0.8 --device cuda
    # CPU only, no model: sampling and the rules, to see the shape of the output
    python experiments/render_run.py --instance r1-build --rhos 0.5 --no-gate
    # rebuild report.md from the edit files of an earlier run, scoring nothing
    python experiments/render_run.py --instance r1-build --report-only
    # force every entity through every level of its chain: the gate's kernel, for --kernel-from
    python experiments/render_run.py --instance r1-build --sweep --device cuda

Output under runs/rtg/render/<instance>/: edits.beta<b>.omega<w>.jsonl (one line per document) and
report.md.  The NLI scores are cached in nli_cache.jsonl across ρ, so a rerun is cheap.
"""

import os
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtg.lattices_text import OUT as LATTICE_DIR, load  # noqa: E402
from rtg.rtg import feasible_thresholds, solve_rtg  # noqa: E402
from rtg.text.render import (REDACTED, Target, render_document,  # noqa: E402
                             rendered_text)

RUNS = Path(__file__).resolve().parents[1] / "runs" / "rtg" / "render"
# the lattice files of each instance's target families
R1 = {"HEALTH": "r1_health", "ORG": "r1_org", "OCCUPATION": "r1_occupation", "LOC": "r1_location",
      "NATIONALITY": "r1_nationality", "DATETIME": "r1_date", "ETHNIC": "r1_ethnic",
      "POLITICS": "r1_politics"}
R2 = {"OCCUPATION": "r2_occupation", "CITIZENSHIP": "r2_citizenship", "BIRTHPLACE": "r2_birthplace",
      "BIRTH_DECADE": "r2_birth_decade", "SEX": "r2_sex"}


def families(instance: str):
    """family → lattice path, for the families this instance targets that have a lattice built."""
    fams = R2 if instance.startswith("r2-") else R1
    return {f: LATTICE_DIR / f"{n}.json" for f, n in fams.items() if (LATTICE_DIR / f"{n}.json").exists()}


def targets_for(instance: str, rho_offset: float, rhos=None, kernels=None):
    """family → (Target, ρ actually used).  ρ is ρ_min + offset per family, clipped to 1.

    ``kernels`` (family → gate back-off kernel) solves the gate-aware LP, whose bound is on the released
    node rather than the sampled one (``rtg.rtg.build_lp_gated``)."""
    out = {}
    for fam, path in families(instance).items():
        lat, render, prior = load(path)
        bmin = feasible_thresholds(prior)["beta_min"]
        rho = min(1.0, bmin + rho_offset) if rhos is None else max(rhos, bmin)
        m = solve_rtg(lat, prior, rho, kernel=(kernels or {}).get(fam))
        out[fam] = (Target(fam, lat, render, m.q), rho, m)
    return out


def rhos_used(instance: str, rho: float):
    """family → the ρ the solver would be given, without solving: ρ clipped up to the family's ρ_min."""
    out = {}
    for fam, path in families(instance).items():
        out[fam] = max(rho, feasible_thresholds(load(path)[2])["beta_min"])
    return out


def tally(docs, tops):
    """family → counts over one ρ's edits.  ``docs`` is an iterable of edit lists."""
    per = collections.defaultdict(collections.Counter)
    for edits in docs:
        for e in edits:
            fam = e["family"]
            if fam not in tops:
                continue
            c = per[fam]
            c["edits"] += 1
            if e["node"] == REDACTED:
                c["redacted"] += 1
                continue
            c["gen"] += 1
            c["no_backoff"] += e["gate_tries"] <= 1
            # the draw, where the run recorded it; older edit files have no such field
            drawn = e.get("drawn") or ""
            if drawn:
                c["drawn_known"] += 1
                c["drawn_top"] += drawn == tops[fam]
            if e["first_node"] == tops[fam]:
                c["gate_top"] += 1
            else:
                c["claims"] += 1
                c["entailed"] += e["gate_tries"] == 1
    return per


def table(per, rho_fam, gated: bool):
    """The per-family block of the report."""
    def rate(num, den):
        return f"{num / den:.3f}" if den else "—"

    lines = ["| family | ρ | edits | redacted | ⊤ at gate | drawn ⊤ | claims | entailed 1st try | "
             "no back-off |", "|---|---|---|---|---|---|---|---|---|"]
    tot = collections.Counter()
    for fam in sorted(per, key=lambda f: -per[f]["edits"]):
        c = per[fam]
        tot.update(c)
        lines.append(f"| {fam} | {rho_fam.get(fam, float('nan')):.3f} | {c['edits']:,} | "
                     f"{c['redacted']:,} | {rate(c['gate_top'], c['gen'])} | "
                     f"{rate(c['drawn_top'], c['drawn_known'])} | {c['claims']:,} | "
                     f"{rate(c['entailed'], c['claims']) if gated else '—'} | "
                     f"{rate(c['no_backoff'], c['gen']) if gated else '—'} |")
    lines.append(f"| **all** | — | {tot['edits']:,} | {tot['redacted']:,} | "
                 f"{rate(tot['gate_top'], tot['gen'])} | "
                 f"{rate(tot['drawn_top'], tot['drawn_known'])} | {tot['claims']:,} | "
                 f"**{rate(tot['entailed'], tot['claims']) if gated else '—'}** | "
                 f"{rate(tot['no_backoff'], tot['gen']) if gated else '—'} |")
    return lines, tot


def render_pass(docs, texts, targets, args, gate, fallback, path):
    """Render every document to ``path`` and return (counts, edit rows).  Pass one and pass two of the module
    docstring; the print is the caller's, since a sweep and a ρ report different things."""
    n_new = None
    if gate is not None:                           # pass one: collect the first-attempt pairs and batch them
        from rtg.text.gate import collect_pairs

        # the fallback runs here too, or pass one would warm pairs for the rule's phrase while pass two
        # asks about the fallback's — the batch would miss exactly the spans that needed help
        dry = [(render_document(d, texts[d["doc_id"]], targets, args.omega,
                                phrase_fallback=fallback, gate_unit=args.gate_unit), targets) for d in docs]
        n_new = gate.warm(collect_pairs(dry))
    stat = collections.Counter()
    rows = []
    with open(path, "w", encoding="utf-8") as fh:
        for d in docs:
            log = render_document(d, texts[d["doc_id"]], targets, args.omega, gate=gate,
                                  phrase_fallback=fallback, gate_unit=args.gate_unit)
            stat["docs"] += 1
            stat["edits"] += len(log.edits)
            stat["oov"] += log.oov
            stat["no_value"] += log.no_value
            stat["entered_above"] += log.entered_above
            stat["redacted"] += log.redacted
            stat["backoffs"] += log.gate_backoffs
            rows.append([vars(e) for e in log.edits])
            fh.write(json.dumps({"doc_id": log.doc_id, "rendered": rendered_text(log),
                                 "edits": rows[-1]}, ensure_ascii=False) + "\n")
    return stat, rows, n_new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--rhos", "--betas", dest="rhos", default="0.2,0.5,0.8", help="absolute ρ per family, clipped up to ρ_min")
    ap.add_argument("--omega", type=int, default=0, help="the draw index of the common random numbers")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-gate", action="store_true", help="skip the NLI model (CPU only)")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild report.md from the edit files already written, running no model")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cpu", help="where the NLI model runs; 'cuda' must be asked for")
    ap.add_argument("--fallback-url", default=None, help="OpenAI-compatible endpoint of a qwen3-8b server")
    ap.add_argument("--tab", default=None, help="TAB checkout (default: $TAB_ROOT, else data/tab)")
    ap.add_argument("--gate-unit", default="entity", choices=["entity", "mention"],
                    help="decide the gate once per entity (default) or per mention (the old behaviour)")
    ap.add_argument("--sweep", action="store_true",
                    help="force every entity to each level of its chain (sweep/edits.k<k>.jsonl) and stop")
    ap.add_argument("--kernel-from", default=None,
                    help="a render directory holding a --sweep: take the gate's kernel from it and solve the "
                         "gate-aware LP.  A render's own edits are not accepted, see rtg/text/channel.py")
    args = ap.parse_args()

    out_dir = RUNS / args.instance
    rhos = [float(b) for b in args.rhos.split(",")]
    tops = {f: load(p)[0].top for f, p in families(args.instance).items()}

    if args.report_only:
        lines = [f"# Render — {args.instance} (rebuilt from the edit files, nothing scored)", ""]
        for rho in rhos:
            path = out_dir / f"edits.beta{rho}.omega{args.omega}.jsonl"
            if not path.exists():
                print(f"[render] no {path.name}, skipping", flush=True)
                continue
            rows = [json.loads(l)["edits"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            per = tally(rows, tops)
            body, tot = table(per, rhos_used(args.instance, rho), gated=True)
            lines += [f"## ρ = {rho}", "", f"{len(rows)} documents, {tot['edits']:,} edits in target "
                      f"families, {tot['redacted']:,} redacted, {tot['claims']:,} claiming something", ""]
            lines += body + ["", f"→ `{path.name}`", ""]
            print(f"[render] ρ={rho}: {tot['claims']:,} claims, entailed "
                  f"{tot['entailed'] / max(tot['claims'], 1):.3f}", flush=True)
        text = "\n".join(lines)
        (out_dir / "report.md").write_text(text)
        print("\n" + text)
        return

    from rtg.text.candidates import NORM_ROOT
    from rtg.text.lister import instance_docs

    norm = NORM_ROOT / args.instance / "normalized.jsonl"
    docs = [json.loads(l) for l in norm.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        docs = docs[:args.limit]
    texts = dict(instance_docs(args.instance, args.tab))
    out_dir.mkdir(parents=True, exist_ok=True)

    gate = fallback = None
    if not args.no_gate:
        from rtg.text.gate import NliGate

        gate = NliGate(threshold=args.threshold, cache=out_dir / "nli_cache.jsonl", device=args.device)
        print(f"[render] NLI on {args.device}", flush=True)
    if args.fallback_url:
        from rtg.text.gate import PhraseFallback

        fallback = PhraseFallback(args.fallback_url, cache=out_dir / "phrase_cache.jsonl")

    if args.sweep:
        from rtg.text.channel import sweep_levels, sweep_q

        loaded = {f: load(p) for f, p in families(args.instance).items()}
        levels = sweep_levels({f: lat for f, (lat, _r, _p) in loaded.items()})
        (out_dir / "sweep").mkdir(exist_ok=True)
        for k in range(levels):
            targets = {f: Target(f, lat, render, sweep_q(lat, k)) for f, (lat, render, _p) in loaded.items()}
            path = out_dir / "sweep" / f"edits.k{k}.jsonl"
            stat, _rows, n_new = render_pass(docs, texts, targets, args, gate, fallback, path)
            print(f"[render] sweep {k + 1}/{levels}: {stat['edits']:,} edits, {stat['backoffs']:,} back-offs, "
                  f"{n_new} new sentence pairs → {path}", flush=True)
        return

    kernels = None
    if args.kernel_from:
        from rtg.text.channel import backoff_kernel, kernel_to_json, sweep_entities

        lats = {f: load(p)[0] for f, p in families(args.instance).items()}
        ents = sweep_entities(args.kernel_from, lats)
        if not ents:
            sys.exit(f"[render] no sweep under {args.kernel_from}: run --sweep there first")
        kernels = backoff_kernel(ents, identity=True, value=True)
        print(f"[render] gate kernel from the sweep of {args.kernel_from} ({len(ents):,} forced entities)", flush=True)

    lines = [f"# Render — {args.instance} ({len(docs)} documents, ω = {args.omega})", ""]
    for rho in rhos:
        if kernels is not None:
            (out_dir / f"kernel.beta{rho}.json").write_text(json.dumps(kernel_to_json(kernels), indent=0))
        tg = targets_for(args.instance, 0.0, rhos=rho, kernels=kernels)
        targets = {f: t for f, (t, _b, _m) in tg.items()}
        path = out_dir / f"edits.beta{rho}.omega{args.omega}.jsonl"
        stat, rows, n_new = render_pass(docs, texts, targets, args, gate, fallback, path)
        if gate is not None:
            print(f"[render] ρ={rho}: scored {n_new} new sentence pairs", flush=True)
        per = tally(rows, tops)
        body, tot = table(per, {f: b for f, (_t, b, _m) in tg.items()}, gated=gate is not None)
        lines += [f"## ρ = {rho}", "",
                  f"{stat['docs']} documents, {stat['edits']:,} edits, {tot['edits']:,} in target families, "
                  f"{tot['redacted']:,} redacted (not a noun phrase), {stat['oov']:,} OOV → ⊤ "
                  f"(of them {stat['no_value']:,} carry no value at all), "
                  f"{stat['entered_above']:,} entered above the leaf, {stat['backoffs']:,} back-offs", ""]
        lines += body + ["", f"→ `{path.name}`", ""]
        if gate is not None:
            print(f"[render] ρ={rho}: {tot['claims']:,} claims, entailed "
                  f"{tot['entailed'] / max(tot['claims'], 1):.3f}, no back-off "
                  f"{tot['no_backoff'] / max(tot['gen'], 1):.3f}", flush=True)

    if gate is not None:
        lines += [f"NLI: {gate.model_name}, P(entailment) ≥ {args.threshold}; "
                  f"{gate.calls:,} pairs scored this run, {len(gate.cache.data):,} in the cache.", ""]
    if fallback is not None:
        lines += [f"Phrase fallback: {fallback.model}, {fallback.calls:,} calls this run.", ""]
    text = "\n".join(lines)
    (out_dir / "report.md").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
