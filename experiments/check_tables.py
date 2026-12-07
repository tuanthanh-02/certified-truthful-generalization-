"""Every markdown table this project generates, checked for shape.

Two kinds of break, and the second is the one that got through twice.  A **row** with the wrong number of
cells shows up as a ragged table.  A **separator** with the wrong number of groups is worse: markdown
renderers fall back to treating the block as text or silently drop columns, and a reader sees a plausible
table with a column missing.  A checker that skips separator rows — as the first version of this one did —
cannot see it.

    python experiments/check_tables.py            # every generated .md under runs/rtg
    python experiments/check_tables.py --fix-list # just the paths, for a shell loop
"""
import argparse
import glob
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATTERNS = ["runs/rtg/paper/*.md", "runs/rtg/norm/*.md", "runs/rtg/e1/*.md", "runs/rtg/*.md",
            "runs/rtg/render/*/*.md", "runs/rtg/render/*/lambda/*.md", "runs/rtg/attack/*/*.md",
            "runs/rtg/bakeoff/*.md", "runs/rtg/lister/*.md", "runs/rtg/scorer/*/*.md"]


def is_sep(cells):
    return all(set(c.strip()) <= set("-: ") and "-" in c for c in cells) if cells else False


def check(path: pathlib.Path):
    out = []
    ncol = None
    for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if not line.lstrip().startswith("|"):
            ncol = None
            continue
        cells = line.replace("\\|", "@").strip().strip("|").split("|")
        n = len(cells)
        if is_sep(cells):
            if ncol is not None and n != ncol:
                out.append((i, f"separator has {n} groups, header has {ncol}"))
            continue
        if ncol is None:
            ncol = n
        elif n != ncol:
            out.append((i, f"row has {n} cells, header has {ncol}"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fix-list", action="store_true")
    args = ap.parse_args()
    files = sorted({p for pat in PATTERNS for p in glob.glob(str(ROOT / pat))})
    bad = 0
    for f in files:
        probs = check(pathlib.Path(f))
        if probs:
            bad += len(probs)
            rel = pathlib.Path(f).relative_to(ROOT)
            if args.fix_list:
                print(rel)
            else:
                for i, why in probs:
                    print(f"{rel}:{i}: {why}")
    print(f"[check_tables] {len(files)} files, {bad} problem(s)", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
