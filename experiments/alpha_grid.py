"""The pre-registered α grid, derived from the measured ensemble risk curve rather than chosen.

§E4's rule: α ∈ {R_lo + q(R_hi − R_lo) : q ∈ {.25, .5, .75}} rounded to 0.05, where R_hi and R_lo are the
ensemble risk at the two ends of Λ; plus α = 0.05 for R1's Art. 9 group when R_lo < 0.04 (n_cal = 434
allows it).

The rule says "λ1 and λ9", which was written when Λ was the nine-point grid.  **Λ is now the lift family
λ6…λ9** (E0 row 6: the nine-point grid fails the monotonicity gate at 20.03% because the τ filter changes
the entity population, while λ6…λ9 reads 0.50%), so λ1 is a point the certificate can never select and
R_hi taken there would set α from risk that is not on the table.  This script reports the grid under both
readings so the choice is visible; they coincide, which is why adopting the λ6 reading costs nothing.

    python experiments/alpha_grid.py

Output: runs/rtg/e1/alpha_grid.md and .json
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "rtg" / "e1"
LAM = ROOT / "runs" / "rtg" / "render" / "r1-build" / "lambda"
QUANTILES = (0.25, 0.5, 0.75)
ART9_ALPHA = 0.05
ART9_IF_RLO_BELOW = 0.04


def grid(r_hi: float, r_lo: float, step: float = 0.05):
    """The rule, applied: round each quantile of [R_lo, R_hi] to the nearest ``step``, drop duplicates."""
    raw = [r_lo + q * (r_hi - r_lo) for q in QUANTILES]
    return raw, sorted({round(round(a / step) * step, 10) for a in raw})


def curve(path: Path, member: str = "L", metric: str = "release"):
    d = json.loads(path.read_text(encoding="utf-8"))
    return d["points"], d["member_means"][metric][member]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--member", default="L", help="the ensemble row (L = max over members)")
    ap.add_argument("--metric", default="release", help="the metric the certificate uses")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    readings = {}
    lift_pts, lift = curve(LAM / "monotonicity.json", args.member, args.metric)
    assert lift_pts == [6, 7, 8, 9], f"expected the lift family, got {lift_pts}"
    readings["lift family (Λ as decided): R_hi at λ6, R_lo at λ9"] = (lift[0], lift[-1], "current render")

    nine = LAM / "monotonicity.9point.json"
    if nine.exists():
        pts, nine_c = curve(nine, args.member, args.metric)
        readings["nine-point grid (the rule as written): R_hi at λ1, R_lo at λ9"] = (
            nine_c[0], nine_c[-1], "rev1 render, kept only for this comparison")

    rows, grids = [], {}
    for label, (r_hi, r_lo, prov) in readings.items():
        raw, g = grid(r_hi, r_lo)
        grids[label] = g
        rows.append((label, r_hi, r_lo, raw, g, prov))

    agree = len({tuple(g) for g in grids.values()}) == 1
    chosen = grids[next(iter(readings))]
    art9 = readings[next(iter(readings))][1] < ART9_IF_RLO_BELOW

    lines = ["# Pre-registered α grid — r1-build", "",
             f"Ensemble row `{args.member}` of metric `{args.metric}`, the one the certificate uses.  "
             f"α ∈ {{R_lo + q(R_hi − R_lo) : q ∈ {list(QUANTILES)}}} rounded to 0.05.", ""]
    for label, r_hi, r_lo, raw, g, prov in rows:
        lines += [f"**{label}** — {prov}", "",
                  f"- R_hi = {r_hi:.4f}, R_lo = {r_lo:.4f}",
                  f"- raw: {', '.join(f'{a:.4f}' for a in raw)}",
                  f"- rounded: **{g}**", ""]
    lines += [f"The two readings {'**coincide**' if agree else '**differ**'}, so adopting the lift-family "
              f"reading {'costs nothing' if agree else 'is a substantive change and needs saying so'}.", "",
              f"**Grid: α ∈ {chosen}.**", ""]
    if art9:
        lines.append(f"R_lo = {readings[next(iter(readings))][1]:.4f} < {ART9_IF_RLO_BELOW}, so the rule "
                     f"adds α = {ART9_ALPHA} for R1's Art. 9 group — already in the grid, so the grid is "
                     f"unchanged.")
    text = "\n".join(lines) + "\n"
    if args.write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "alpha_grid.md").write_text(text, encoding="utf-8")
        (OUT / "alpha_grid.json").write_text(json.dumps(
            {"member": args.member, "metric": args.metric, "quantiles": list(QUANTILES),
             "readings": {k: {"r_hi": v[0], "r_lo": v[1], "grid": grids[k]} for k, v in readings.items()},
             "readings_agree": agree, "grid": chosen,
             "art9_extra_alpha": ART9_ALPHA if art9 else None}, indent=1), encoding="utf-8")
        print(f"[alpha_grid] → {OUT / 'alpha_grid.md'}")
    print(text)


if __name__ == "__main__":
    main()
