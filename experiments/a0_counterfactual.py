"""Is A2 the strongest prompt for P, and does the certificate's choice of lambda-hat depend on it?

The pre-registration fixed the commercial member as *P at A2*, the detailed prompt, after a pilot in
which it beat the plain prompt A0.  On the ensemble's own sampler and metric that ordering does not
hold at every point of Lambda, so the published L understates the adversary where A0 is stronger.  This
reports both rows and what including A0 does to L and to lambda-hat.

Until 2026-11-17 the artifact this writes was built by hand, which meant the numbers in the paper's
"a stronger adversary than the one we registered" paragraph could not be reproduced from the runs.  It
is computed here from the member loss files instead, so it moves when they do:

    runs/rtg/render/<instance>/p_losses.json         P at A2   (experiments/p_member.py --member P)
    runs/rtg/render/<instance>/p_losses.P_A0.json    P at A0   (--member P_A0 --level A0)
    runs/rtg/render/<instance>/p_losses.{S,CPA}.json the other bought members
    runs/rtg/render/<instance>/lambda/l_matrix.release.json   L as published, per document

L is a max over members per document, then a mean over documents, so L with A0 is recomputed per
document rather than by taking a maximum of the two means.

    python experiments/a0_counterfactual.py                      # r1-build, the calibration split
    python experiments/a0_counterfactual.py --instance r1-pool

Output: runs/rtg/render/<instance>/lambda/a0_counterfactual.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RENDER = ROOT / "runs" / "rtg" / "render"


def member_losses(path):
    """{lambda (int) -> {doc -> loss}} from a p_member loss file."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(k): v for k, v in d["losses"].items()}, d.get("member", "?"), d.get("level", "?")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--points", default="6,7,8,9")
    ap.add_argument("--alphas", default="0.05,0.1,0.15", help="the frozen grid; lambda-hat per alpha")
    args = ap.parse_args()

    pts = [int(p) for p in args.points.split(",")]
    base = RENDER / args.instance
    a2, _, lvl2 = member_losses(base / "p_losses.json")
    a0, _, lvl0 = member_losses(base / "p_losses.P_A0.json")
    lm = json.loads((base / "lambda" / "l_matrix.release.json").read_text(encoding="utf-8"))
    if lm["points"] != pts:
        raise SystemExit(f"[a0cf] l_matrix holds {lm['points']}, not {pts}")
    docs = sorted(set(lm["rows"]) & set(a0[pts[0]]) & set(a2[pts[0]]))
    if not docs:
        raise SystemExit("[a0cf] no document is scored in all three files")

    mean = lambda xs: sum(xs) / len(xs)                                       # noqa: E731
    # L as published, per document and point, and the same with A0 folded into the max
    L_cur, L_a0, p_a2, p_a0 = [], [], [], []
    for i, lam in enumerate(pts):
        cur = [lm["rows"][d][i] for d in docs]
        with0 = [max(lm["rows"][d][i], a0[lam].get(d, 0.0)) for d in docs]
        L_cur.append(mean(cur))
        L_a0.append(mean(with0))
        p_a2.append(mean([a2[lam].get(d, 0.0) for d in docs]))
        p_a0.append(mean([a0[lam].get(d, 0.0) for d in docs]))

    # lambda-hat is the smallest point whose risk is at or under alpha, read off each curve
    def lamhat(curve):
        for lam, r in zip(pts, curve):
            if r <= 0:
                return lam
        return None

    def lamhat_at(curve, alpha):
        ok = [lam for lam, r in zip(pts, curve) if r <= alpha]
        return min(ok) if ok else None

    alphas = [float(a) for a in args.alphas.split(",")]
    sel = {f"{a}": {"current": lamhat_at(L_cur, a), "with_A0": lamhat_at(L_a0, a)} for a in alphas}
    moved = [a for a, v in sel.items() if v["current"] != v["with_A0"]]
    stronger = [lam for lam, x, y in zip(pts, p_a0, p_a2) if x > y]

    out = {
        "question": "Is the pre-registered ensemble's P-at-A2 the strongest prompt for P, and does "
                    "using A0 instead move the certificate?",
        "answer": ("A0 is stronger at " + ", ".join(f"lambda {lam}" for lam in stronger)
                   if stronger else "A2 is at least as strong at every point")
                  + "; lambda-hat " + ("moves at alpha " + ", ".join(moved) if moved
                                       else "does not move at any alpha of the frozen grid") + ".",
        "instance": args.instance,
        "documents": len(docs),
        "points": pts,
        "levels": {"A2": lvl2, "A0": lvl0},
        "alphas": alphas,
        "lambda_hat": sel,
        "L_current": L_cur,
        "L_with_A0": L_a0,
        "P_at_A2_release": p_a2,
        "P_at_A0_release": p_a0,
        "sources": ["p_losses.json", "p_losses.P_A0.json", "lambda/l_matrix.release.json"],
    }
    p = base / "lambda" / "a0_counterfactual.json"
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    print(f"# P at A0 against P at A2 — {args.instance}, {len(docs)} documents\n")
    print("| lambda | P at A2 | P at A0 | L as published | L with A0 |")
    print("|---|---|---|---|---|")
    for i, lam in enumerate(pts):
        print(f"| {lam} | {p_a2[i]:.4f} | {p_a0[i]:.4f} | {L_cur[i]:.4f} | {L_a0[i]:.4f} |")
    print(f"\n{out['answer']}")
    print(f"\n[a0cf] → {p}")


if __name__ == "__main__":
    main()
