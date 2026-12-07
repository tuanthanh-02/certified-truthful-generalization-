"""Score the hand review of normalisation (docs/experiments.md §4.2, E0 row 4: ≥ .90 correct).  CPU only.

Input: runs/rtg/norm/<instance>/review_sample.csv from experiments/normalize_eval.py, with the last column
"correct (y/n)" filled in by the reviewer.  A row is correct (y) when
  HEALTH       the expression is about a person's health here and the ICD category (block, chapter or "a health
               matter") certainly contains it;
  ORG          it names an organisation and the type is right;
  OCCUPATION   it names an occupation or position and the ISCO-08 sub-major group contains it;
  LOC          it is a place and the place / country shown is where it is;
  NATIONALITY  it is a nationality (or a country) and the country is right;
  UNFIT        it is indeed not a place, nationality, occupation or organisation (rightly kept BASE).
Rows left blank are not counted.  Output: accuracy per family and over the five value families, with a 95%
Wilson interval.

    python experiments/normalize_review_score.py --instance r1-build
"""

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtg.text.candidates import NORM_ROOT  # noqa: E402

VALUE_FAMILIES = ("HEALTH", "ORG", "OCCUPATION", "LOC", "NATIONALITY")


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--file", default=None, help="the filled CSV (default: the instance's review_sample.csv)")
    args = ap.parse_args()
    path = Path(args.file) if args.file else NORM_ROOT / args.instance / "review_sample.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    marks = {}
    for r in rows:
        v = (r.get("correct (y/n)") or "").strip().lower()
        if v in ("y", "n"):
            marks.setdefault(r["family"], []).append(v == "y")
    lines = ["| family | reviewed | correct | 95% interval |", "|---|---|---|---|"]
    total = []
    for f in VALUE_FAMILIES + ("UNFIT",):
        m = marks.get(f, [])
        if f in VALUE_FAMILIES:
            total += m
        lo, hi = wilson(sum(m), len(m))
        lines.append(f"| {f} | {len(m)} | {sum(m) / len(m) if m else 0:.2f} | [{lo:.2f}, {hi:.2f}] |")
    lo, hi = wilson(sum(total), len(total))
    lines.append(f"| **five value families** | {len(total)} | {sum(total) / len(total) if total else 0:.2f} | "
                 f"[{lo:.2f}, {hi:.2f}] |")
    blank = sum(1 for r in rows if (r.get("correct (y/n)") or "").strip().lower() not in ("y", "n"))
    text = "\n".join(lines) + f"\n\nNot yet reviewed: {blank} of {len(rows)} rows. E0 row 4 asks ≥ 0.90.\n"
    (path.parent / "review_score.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
