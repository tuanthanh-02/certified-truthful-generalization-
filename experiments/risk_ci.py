"""Bootstrap intervals for the certificate's empirical risk, resampling documents.

The paper quotes the risk at the selected lambda as a single number on each split.  A reader cannot tell
from "0.0771 against a budget of 0.1" whether 398 documents pin that down or whether the budget sits
inside the noise.  This gives the percentile interval, resampling **documents** -- the unit the loss is
defined on and the unit conformal risk control treats as exchangeable.  Entities inside a document share
its release, so resampling them would understate the width.

What the interval is, and is not.  It is the sampling uncertainty of the empirical mean of L at the
selected lambda on a given split.  It is not the CRC guarantee, which is a statement about the
expectation over calibration sets and needs no interval; and lambda-hat is held fixed, because out of
sample it is not re-chosen.

    python experiments/risk_ci.py

Output: runs/rtg/render/<build>/lambda/risk_ci.{md,json}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RENDER = ROOT / "runs" / "rtg" / "render"


def monotone_L(instance):
    """{doc: suffix-max of L along Lambda}, and the lambda points -- as certify_text.py reads it."""
    d = json.loads((RENDER / instance / "lambda" / "l_matrix.release.json").read_text(encoding="utf-8"))
    rows = {}
    for doc, vals in d["per_member"]["L"].items():
        v = list(vals)
        for i in range(len(v) - 2, -1, -1):
            v[i] = max(v[i], v[i + 1])
        rows[doc] = v
    return rows, d["points"]


def interval(x, B, seed, level=0.95):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(x.mean()), float(lo), float(hi), float(np.quantile(means, level))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default="r1-build")
    ap.add_argument("--pool", default="r1-pool")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    crc = json.loads((RENDER / args.build / "lambda" / "crc.release.json").read_text(encoding="utf-8"))
    out = {"B": args.B, "seed": args.seed, "level": 0.95, "by_alpha": {}}
    L = ["# How well do the documents pin the certificate's risk down?", "",
         f"Percentile bootstrap over **documents**, B = {args.B:,}, seed {args.seed}. λ̂ is the one "
         f"selected on `{args.build}` and is held fixed; the interval is the sampling uncertainty of the "
         f"empirical risk at it, not the CRC guarantee.", "",
         "| α | λ̂ | split | documents | risk | 95% interval | one-sided 95% upper | under α? |",
         "|---|---|---|---|---|---|---|---|"]
    for a, sel in sorted(crc["selected"].items(), key=lambda kv: float(kv[0])):
        if sel["lambda"] is None:
            continue
        lam = int(sel["lambda"])
        out["by_alpha"][a] = {"lambda": lam}
        for inst in (args.build, args.pool):
            rows, pts = monotone_L(inst)
            x = [v[pts.index(lam)] for v in rows.values()]
            mean, lo, hi, up = interval(x, args.B, args.seed)
            out["by_alpha"][a][inst] = dict(documents=len(x), risk=mean, lo=lo, hi=hi, upper=up,
                                            upper_under_alpha=bool(up <= float(a)))
            L.append(f"| {a} | λ{lam} | {inst} | {len(x)} | {mean:.4f} | [{lo:.4f}, {hi:.4f}] | "
                     f"{up:.4f} | {'**yes**' if up <= float(a) else '**no**'} |")
    L += ["", "The last column is the strict reading: is even the upper end of what the documents allow "
              "under the budget?  Where λ̂ = ⊤ the loss is identically zero and the interval is degenerate, "
              "which is the certificate saying nothing rather than something precise.", ""]
    dst = RENDER / args.build / "lambda"
    (dst / "risk_ci.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (dst / "risk_ci.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
