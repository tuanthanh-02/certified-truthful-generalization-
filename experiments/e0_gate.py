"""E0 rows 6 and 10, derived from the artifacts instead of a file somebody keeps up by hand.

`runs/rtg/e0_validity.md` is maintained by hand, and on 2026-11-13 it still said row 6 was
"chua chay duoc: chua co render tren luoi Lambda" -- three days after Lambda had been rendered and
measured on both splits -- and that row 10 needed a purchase that had already been made.  A gate that
reports a stale blocker is worse than no gate: it hides work that is done and it hides work that has
failed.  So the two rows that can be computed are computed here.

Row 6 -- monotonicity along Lambda, <= 5% out-of-order pairs.  Read from each split's
`lambda/monotonicity.md`, which lambda_mono.py writes, for every member and for L.

Row 10 -- at lambda 6, the share of documents on which max(A0, A1) beats A2, <= 10%.  Computed by
attack_score.py from the per-document ladder and stored as `e0_row10` in `attack/<instance>/score.json`.

    python experiments/e0_gate.py

Output: runs/rtg/e0_gate.md and .json
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "rtg"


def row6(instance):
    """Out-of-order rates from lambda/monotonicity.md: {member: rate}, or None if not run."""
    p = RUNS / "render" / instance / "lambda" / "monotonicity.md"
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8")
    block = text.split("Out-of-order pairs")
    if len(block) < 2:
        return None
    rates = {}
    for line in block[1].splitlines():
        m = re.match(r"\|\s*(\w[\w+]*)\s*\|\s*every entity at that λ\s*\|.*?\|\s*\*\*([\d.]+)%\*\*\s*\|",
                     line)
        if m:
            rates.setdefault(m.group(1), float(m.group(2)) / 100.0)
    return rates or None


def row10(instance):
    p = RUNS / "attack" / instance / "score.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get("e0_row10")


def ladder(instance):
    """The paired aggregate of the A0/A1/A2 ladder at lambda 6, or None: the counterpart of row10,
    which is per document.  The two can disagree, and did on 2026-11-17."""
    p = RUNS / "attack" / instance / "score.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get("gap_at_lam6_paired")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", default="r1-build,r1-pool")
    ap.add_argument("--out", default=str(RUNS))
    args = ap.parse_args()
    insts = [i.strip() for i in args.instances.split(",")]

    six = {i: row6(i) for i in insts}
    ten = {i: row10(i) for i in insts}
    lad = {i: ladder(i) for i in insts}
    six_run = {i: r for i, r in six.items() if r}
    ten_run = {i: r for i, r in ten.items() if r}

    six_pass = all(max(r.values()) <= 0.05 + 1e-12 for r in six_run.values()) if six_run else None
    ten_pass = all(r["passes"] for r in ten_run.values()) if ten_run else None

    L = ["# E0 rows 6 and 10 — computed, not remembered", "",
         "`runs/rtg/e0_validity.md` is kept by hand and had both of these as *not yet runnable* after "
         "they had become runnable. These two are derived from the artifacts each time.", "",
         "## Row 6 — monotonicity along Λ (gate: ≤ 5% out-of-order pairs)", ""]
    if six_run:
        L += ["| split | " + " | ".join(sorted(next(iter(six_run.values())))) + " | worst | verdict |",
              "|---" * (len(next(iter(six_run.values()))) + 3) + "|"]
        for i, r in six_run.items():
            w = max(r.values())
            L.append(f"| {i} | " + " | ".join(f"{r[m]:.2%}" for m in sorted(r)) + f" | **{w:.2%}** | "
                     + ("**passes**" if w <= 0.05 + 1e-12 else "**FAILS**") + " |")
        L += ["", f"**Row 6 {'passes' if six_pass else 'FAILS'}** on "
                  f"{', '.join(six_run)}.  The suffix-max of §4.7 repairs the rest, and this is the "
                  f"rate it repairs.", ""]
    else:
        L += ["Not run: no `lambda/monotonicity.md` on any split.", ""]

    L += ["## Row 10 — a weaker prompt beating A2 at λ6 (gate: ≤ 10% of documents)", ""]
    if ten_run:
        L += ["| split | documents | beaten | rate | verdict |", "|---|---|---|---|---|"]
        for i, r in ten_run.items():
            L.append(f"| {i} | {r['documents']} | {r['beaten']} | **{r['rate']:.1%}** | "
                     + ("**passes**" if r["passes"] else "**FAILS**") + " |")
        L += [""]
        if not ten_pass:
            # Whether the *aggregate* ladder is inverted too is a fact about the data, not a fixed
            # sentence: on 2026-11-16 it was (A0 above A2), and after the gate fix and a fresh purchase
            # of the ladder's answers on 2026-11-17 it was not (A0 25.6%, A1 26.9%, A2 27.4%).  A
            # hardcoded verdict here claimed the inversion for a run that no longer showed it.
            agg = {i: (lad[i] or {}).get("value") for i in ten_run if (lad.get(i) or {}).get("value")}
            inv = {i: v for i, v in agg.items() if v.get("A0", 0) > v.get("A2", 0)}
            if inv:
                L += ["**Row 10 FAILS, and the reason is not granularity.** The aggregate ladder is "
                      "inverted in the same direction on "
                      + ", ".join(f"`{i}` (A0 {100 * v['A0']:.1f}% against A2 {100 * v['A2']:.1f}%)"
                                  for i, v in inv.items())
                      + ": paired over the same documents, the plainest prompt recovers *more* than "
                        "A2. So the gate is not detecting noise at the document level, it is "
                        "detecting that A2 is not the strongest prompt on this metric at all.", ""]
            else:
                L += ["**Row 10 FAILS, but the aggregate ladder does not.** "
                      + "; ".join(f"`{i}`: A0 {100 * v['A0']:.1f}%, A1 {100 * v['A1']:.1f}%, "
                                  f"A2 {100 * v['A2']:.1f}%" for i, v in agg.items())
                      + " --- more information given to the model helps it, slightly and in order. "
                        "What fails is the per-document comparison: with a handful of slots per "
                        "document a weaker prompt wins on many of them by chance, so this row as "
                        "registered measures variance between prompts rather than their ranking.", ""]
            L += [
                  "**What this does and does not license.** It licenses no sentence anywhere in the "
                  "paper that calls A2 the strongest adversary prompt. It does **not** by itself "
                  "show the certificate is optimistic: this ladder is measured with the bake-off "
                  "sampler (`slots_of`, echo-guarded) on the `value` metric, while L is built with "
                  "`l_slots_of` on the `release` metric. The question it raises — whether P scored "
                  "at A0 would exceed P's A2 row in L — is answerable only by buying A0 answers on "
                  "the L sampler, and until that is bought the honest statement is that the prompt "
                  "ordering is unverified for the ensemble.", ""]
    else:
        L += ["Not run: no `e0_row10` in any `attack/<instance>/score.json`. Run "
              "`experiments/attack_score.py --instance <i>` on a split whose A0/A1/A2 ladder at λ6 "
              "has been bought.", ""]

    blocked = [n for n, ok in (("6", six_pass), ("10", ten_pass)) if ok is not True]
    L += ["## What this means for G0", "",
          (f"Of the two rows this file covers, **{', '.join(blocked)} still block**."
           if blocked else "**Neither of the two rows this file covers blocks G0 any more.**"),
          " Row 4 (normalizer, self-graded at the threshold) is not computed here because it needs "
          "human labels, not an artifact.", ""]

    out = Path(args.out)
    (out / "e0_gate.json").write_text(json.dumps(
        dict(row6={i: r for i, r in six.items()}, row6_passes=six_pass,
             row10={i: r for i, r in ten.items()}, row10_passes=ten_pass,
             blocked=blocked), indent=1), encoding="utf-8")
    (out / "e0_gate.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n[e0_gate] → {out / 'e0_gate.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
