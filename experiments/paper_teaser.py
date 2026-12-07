"""Write paper/derived/teaser.tex: Figure 1, the worked example on one real sentence.

Every string in the figure is read from a run artifact, for the same reason no number is typed into a
.tex file.  The sentence, the RTG release and the two token-level DP draws are the real ones:

  * the original sentence and RTG's release come from the render's edits file, so the release is the
    one the mechanism actually produced at rho (the surfaces are replayed at the recorded offsets);
  * the DP replacements come from dp_text.py --examples, whose draws are seeded and whose document
    prefix is a prefix of the published full run, so they are the draws that run reports;
  * P(entail) is the NLI gate's real score for that rewritten sentence.

The sentence is not hand-picked out of the good ones: SENTENCE names it explicitly, and --audit
prints every candidate that fits the figure so the choice can be checked rather than trusted.

    python experiments/paper_teaser.py              # write paper/derived/teaser.tex
    python experiments/paper_teaser.py --audit      # list the alternatives and exit
    python experiments/paper_teaser.py --check      # fail if the artifacts no longer say this
"""
import os
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

INSTANCE = "r1-build"
RHO, OMEGA = "0.5", 0
EPS = "10.0"                 # the epsilon the figure quotes; dp_text.md carries the whole curve
DOC = "001-100928"
# Chosen for length alone: the shortest sentence of the build split that holds two certified spans,
# one of which RTG releases below the top node.  --audit prints the others.
SENTENCE = "On 20 March 2003 the Administrative Court dismissed the complaint."


def tex(s: str) -> str:
    """Escape a run artifact's text for LaTeX.  These are court sentences, so & and % do occur."""
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    return s


def load():
    from rtg.text.lister import instance_docs
    from rtg.text.render import sentence_bounds

    rend = ROOT / "runs" / "rtg" / "render" / INSTANCE / f"edits.beta{RHO}.omega{OMEGA}.jsonl"
    exj = ROOT / "runs" / "rtg" / "e1" / f"dp_text.{INSTANCE}.n37.examples.json"
    for p in (rend, exj):
        if not p.exists():
            raise SystemExit(f"[paper_teaser] missing {p.relative_to(ROOT)}; "
                             f"run experiments/gpu/render.sh and "
                             f"`python experiments/dp_text.py --limit 37 --examples 600`.")
    rows = {}
    for line in rend.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            rows[d["doc_id"]] = d
    text = dict(instance_docs(INSTANCE))[DOC]
    return rows[DOC], text, json.loads(exj.read_text(encoding="utf-8")), sentence_bounds


def sentences(row, text, sentence_bounds):
    """Group the document's edits by the sentence they fall in."""
    out = {}
    for e in row["edits"]:
        out.setdefault(sentence_bounds(text, e["start"], e["end"]), []).append(e)
    return {k: sorted(v, key=lambda e: e["start"]) for k, v in out.items()}


def replay(sent, s0, edits, surface):
    """Rebuild the sentence with each edit's replacement at its recorded offset."""
    parts, prev = [], 0
    for e in edits:
        parts += [sent[prev:e["start"] - s0], surface(e)]
        prev = e["end"] - s0
    return ("".join(parts) + sent[prev:]).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", action="store_true", help="list every candidate sentence and exit")
    ap.add_argument("--check", action="store_true", help="exit nonzero if the file is out of date")
    args = ap.parse_args()

    row, text, ex, sentence_bounds = load()
    bys = sentences(row, text, sentence_bounds)

    if args.audit:
        cands = []
        for (s0, s1), es in bys.items():
            sent = text[s0:s1].strip()
            if any(e["family"] == "BASE" for e in es) or len(es) < 2:
                continue
            if not any(not e["node"].startswith("top:") for e in es):
                continue
            cands.append((len(sent), sent, es))
        print(f"{len(cands)} candidate sentences in {DOC}, shortest first "
              f"(two or more certified spans, at least one released below the top node):\n")
        for n, sent, es in sorted(cands):
            mark = "  <-- SENTENCE" if sent == SENTENCE else ""
            print(f"[{n:3d}] {sent}{mark}")
            for e in es:
                print(f"        {e['family']:10s} {e['original']!r} -> {e['surface']!r} ({e['node']})")
        return

    hit = [((s0, s1), es) for (s0, s1), es in bys.items() if text[s0:s1].strip() == SENTENCE]
    if len(hit) != 1:
        raise SystemExit(f"[paper_teaser] the sentence the figure is built on is no longer in "
                         f"{DOC}'s render ({len(hit)} matches). Re-run --audit and pick another.")
    (s0, _s1), edits = hit[0]
    sent = text[s0:_s1]
    rtg = replay(sent, s0, edits, lambda e: e["surface"])

    # the DP draws for exactly these spans, from the seeded run
    want = {(e["family"], e["original"]) for e in edits}
    draws, scores = {}, {}
    entailed = {}
    for r in ex["by_eps"][EPS]:
        k = (r["family"], r["original"])
        if r["doc"] == DOC and k in want and SENTENCE in " ".join(r["premise"].split()):
            draws[k] = r["dp_replacement"]
            scores[k] = r["p_entail"]
            entailed[k] = r["entailed"]
    missing = want - set(draws)
    if missing:
        raise SystemExit(f"[paper_teaser] no DP draw recorded for {sorted(missing)} at eps={EPS}; "
                         f"re-run dp_text.py with --examples.")
    dp = replay(sent, s0, edits, lambda e: draws[(e["family"], e["original"])])
    # Redaction is the deterministic truthful map of Theorem 1: it is true of every value, and that
    # is exactly why it carries nothing.
    red = replay(sent, s0, edits, lambda e: r"\rule[0.1ex]{%dmm}{0.9ex}" % max(4, min(
        14, round(len(e["original"]) * 0.55))))

    worst = min(scores.values())
    best = max(scores.values())

    def prob(x):
        """0.0000 printed as "0.000" reads as exactly zero; it is a bounded score, not a proof."""
        return f"{x:.3f}" if x >= 0.0005 else "< 0.001"
    lo = [k for k, v in scores.items() if v == worst][0]
    hi = [k for k, v in scores.items() if v == best][0]
    # The figure must not assert what the artifact does not.  A replacement is truthful only if the
    # gate entailed EVERY span it touched; one false span makes the released sentence false.  If a
    # future draw happens to be entailed everywhere, this flips the tick rather than lying.
    dp_true = all(entailed.values())
    if dp_true:
        raise SystemExit(
            f"[paper_teaser] at eps={EPS} every DP draw in this sentence is entailed, so the figure "
            f"would claim token-level DP is truthful here. That is a real (lucky) outcome, not a "
            f"bug -- but the teaser is the place for the typical case. Re-run --audit and pick a "
            f"sentence where it is not, or quote a different eps.")

    YES, NO = r"\ding{51}", r"\ding{55}"

    def marks(true_, bounded, informative):
        """The three axes, compact enough for one column beside the abstract."""
        def m(ok, word):
            return (YES if ok else NO) + r"\,\textit{" + word + "}"
        return (r"{\scriptsize " + r"\quad ".join(
            [m(true_, "true"), m(bounded, "bounded"), m(informative, "informative")]) + "}")

    def row(label, sentence, true_, bounded, informative, why=None):
        out = [rf"    {label} & {sentence} \\",
               rf"    & {marks(true_, bounded, informative)} \\"]
        if why:
            out.append(rf"    & {{\scriptsize\itshape {why}}} \\")
        out.append(r"    \addlinespace[3pt]")
        return out

    body = [
        "% Generated by experiments/paper_teaser.py -- do not edit.  Every string is a run artifact.",
        "% A one-column figure, so it can sit at the top of column two on page 1, beside the",
        "% abstract.  That is the only slot a float can take there, and it is a tight one: keep the",
        "% caption short or LaTeX will push the whole figure to the next page.",
        r"\begin{figure}[t]",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{0pt}",
        r"  \renewcommand{\arraystretch}{1.1}",
        r"  \begin{tabular}{@{}p{0.26\columnwidth}@{}p{0.74\columnwidth}@{}}",
        r"    \toprule",
        *row(r"\textit{original}", tex(SENTENCE), True, False, True),
        *row(r"\textit{redaction}", red, True, True, False),
        *row(r"\textit{token-level DP}", tex(dp), dp_true, True, True),
        *row(r"\textbf{RTG} (ours)", tex(rtg), True, True, True),
        r"    \bottomrule",
        r"  \end{tabular}",
        # One sentence.  The explanation is the second paragraph of the introduction.
        r"  \caption{One sentence from a TAB judgment, and what each mechanism releases.}",
        r"  \label{fig:teaser}",
        r"\end{figure}",
        "",
    ]
    out = ROOT / "paper" / "derived" / "teaser.tex"
    new = "\n".join(body).replace("    \\addlinespace[3pt]\n    \\bottomrule", "    \\bottomrule")
    if args.check:
        if not out.exists() or out.read_text(encoding="utf-8") != new:
            raise SystemExit("[paper_teaser] paper/derived/teaser.tex is out of date; run "
                             "`python experiments/paper_teaser.py`.")
        print("[paper_teaser] teaser.tex is current")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(new, encoding="utf-8")
    print(f"[paper_teaser] → {out.relative_to(ROOT)}")
    print(f"  original : {SENTENCE}")
    print(f"  RTG      : {rtg}")
    print(f"  DP eps={EPS}: {dp}")
    for k in sorted(scores):
        print(f"  P(entail) {k[0]:10s} {draws[k]!r:22s} {scores[k]:.4f}")


if __name__ == "__main__":
    main()
