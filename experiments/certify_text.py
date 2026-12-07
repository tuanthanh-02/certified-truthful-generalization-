"""The CRC certificate over Λ on the text pipeline — the piece §6 promises and nothing ran.

``rtg/crc.py`` has been implemented and checked since October, and ``runs/rtg/e1/crc.csv`` certifies 80
cells of Adult with it.  What never existed is a run of it over the **text** pipeline's Λ: the loss matrix
lived only inside ``lambda_mono.py``, which persisted its column means and threw the rows away, and CRC
calibrates on rows.  ``lambda_mono.py --dump-l`` now writes them, and this reads them.

Three things this says that the column means cannot:

* **λ̂ per α** — which point of Λ the certificate selects, and so how much generalisation the guarantee
  costs.  A mean curve says the risk at each λ; only the rule says which λ you may ship.
* **The monotonisation's bill.** CRC requires the loss to be non-increasing in λ, and §4.7 gets there by
  suffix-max. That is not free: it raises the loss at the λ it repairs, so it is reported as the number of
  entries it moved and by how much, not left as a footnote.
* **Which members are in L.** §4.7 defines `L = max{A2 on P, A1 on S, A3+, Bayes}`; a two-member L
  certifies a weaker adversary than the paper claims, so the member list is printed with every figure and
  the run refuses to be read as more than it is.

    python experiments/certify_text.py --instance r1-build
    python experiments/certify_text.py --instance r1-build --alphas 0.05,0.1,0.15
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from render_run import RUNS as RENDER  # noqa: E402
from rtg.crc import crc_select  # noqa: E402
from rtg.nesting import is_nonincreasing, monotonize_nonincreasing  # noqa: E402

SPEC = ("DATETIME", "HEALTH", "LOC", "NATIONALITY", "OCCUPATION", "ORG", "POLITICS")


def frozen_alphas():
    """The pre-registered grid, read from the freeze rather than typed."""
    p = ROOT / "runs" / "rtg" / "prereg.json"
    if not p.exists():
        raise SystemExit(f"[certify] missing {p}: the α grid is pre-registered and may not be chosen here.")
    d = json.loads(p.read_text(encoding="utf-8"))
    g = (d.get("alpha_grid") or {})
    for key in ("grid", "alphas", "values"):
        if isinstance(g, dict) and key in g:
            return list(g[key]), "runs/rtg/prereg.json"
    if isinstance(g, list):
        return list(g), "runs/rtg/prereg.json"
    raise SystemExit(f"[certify] {p} has no readable alpha grid: {g!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="r1-build")
    ap.add_argument("--metric", default="release")
    ap.add_argument("--alphas", default=None, help="override the pre-registered grid (say so if you do)")
    ap.add_argument("--b", type=float, default=1.0, help="the loss bound B; the release metric is in [0,1]")
    ap.add_argument("--validate-on", default=None,
                    help="another instance (e.g. r1-pool): take the λ̂ selected here and report that "
                         "instance's empirical risk at it.  This is the out-of-sample test of the "
                         "certificate — not a second calibration, which would defeat the purpose.")
    args = ap.parse_args()

    lam_dir = RENDER / args.instance / "lambda"
    path = lam_dir / f"l_matrix.{args.metric}.json"
    if not path.exists():
        raise SystemExit(f"[certify] missing {path}.  Run:\n  python experiments/lambda_mono.py "
                         f"--instance {args.instance} --points 6,7,8,9 --dump-l "
                         f"[--p-losses runs/rtg/render/{args.instance}/p_losses.json]")
    d = json.loads(path.read_text(encoding="utf-8"))
    pts = d["points"]
    members = d.get("members", [])
    docs = sorted(d["rows"])
    L_raw = np.array([d["rows"][doc] for doc in docs], dtype=float)

    if args.alphas:
        alphas, a_src = [float(x) for x in args.alphas.split(",")], "the --alphas flag (NOT the freeze)"
    else:
        alphas, a_src = frozen_alphas()

    # CRC needs the loss non-increasing in λ.  §4.7 gets there by suffix-max, and this is its bill.
    L = monotonize_nonincreasing(L_raw)
    moved = int(np.sum(L > L_raw + 1e-12))
    lift = float(np.sum(L - L_raw))
    was_mono = bool(is_nonincreasing(L_raw))

    out = {"instance": args.instance, "metric": args.metric, "points": pts, "members": members,
           "documents": len(docs), "alpha_grid": alphas, "alpha_grid_source": a_src,
           "already_monotone": was_mono, "entries_raised_by_suffix_max": moved,
           "total_loss_added": lift, "selected": {}}

    L_full = ["# CRC over Λ on the text pipeline — "
              f"{args.instance}, metric `{args.metric}`", "",
              f"n = **{len(docs)}** documents (one calibration row each), Λ = "
              + ", ".join(f"λ{p}" for p in pts) + f", B = {args.b:g}.", "",
              f"Ensemble members in L: **{', '.join(members) or 'unknown'}**."
              + ("" if len(members) >= 4 else
                 "  §4.7 defines four — `A2 on P`, `A1 on S`, `A3+`, `Bayes`. This L has "
                 f"{len([m for m in members if m != 'L'])} of them, so it certifies a **weaker adversary "
                 "than the paper defines**, and every figure below inherits that."),
              "",
              f"α grid **{alphas}**, from {a_src}.", ""]

    L_full += ["## What the monotonisation cost", "",
               f"- the raw matrix was {'already' if was_mono else '**not**'} non-increasing in λ",
               f"- suffix-max raised **{moved}** of {L_raw.size} entries "
               f"({moved / L_raw.size:.1%}), adding {lift:.4f} of total loss "
               f"({lift / L_raw.size:.5f} per entry)",
               "", "CRC's guarantee is about the monotonised loss, so this is part of what is certified, "
               "not a preprocessing detail.", ""]

    risk = L.mean(axis=0)
    L_full += ["## The risk curve the rule reads", "",
               "| λ | mean loss (monotonised) | raw |", "|---|---|---|"]
    for j, pt in enumerate(pts):
        L_full.append(f"| λ{pt} | {risk[j]:.4f} | {L_raw[:, j].mean():.4f} |")

    L_full += ["", "## λ̂ per α", "",
               "λ̂ is the smallest λ whose bound `(n/(n+1))·R̂ + B/(n+1) ≤ α` holds — the least "
               "generalisation the certificate allows at that α.", "",
               "| α | λ̂ | empirical risk R̂ | bound | note |", "|---|---|---|---|---|"]
    for a in alphas:
        r = crc_select(L, pts, a, B=args.b)
        out["selected"][str(a)] = {"lambda": r.lam, "index": r.index,
                                   "empirical_risk": r.empirical_risk, "bound": r.bound_value,
                                   "n": r.n, "note": r.note}
        if r.lam is None:
            L_full.append(f"| {a} | — | — | — | **{r.note}** |")
        else:
            L_full.append(f"| {a} | **λ{int(r.lam)}** | {r.empirical_risk:.4f} | {r.bound_value:.4f} | |")

    # What the α rule would give *now*, and why it is not what is claimed.  The grid is pre-registered as
    # a value; recomputing it from a later measurement is the thing a pre-registration exists to stop, and
    # here it would move in the direction that flatters the method.  Reported so a reader can see the
    # branch was not taken.
    from alpha_grid import grid as alpha_rule

    r_hi_raw, r_hi_mono = None, float(risk[0])
    mono_path = lam_dir / "monotonicity.json"
    if mono_path.exists():
        mm = json.loads(mono_path.read_text(encoding="utf-8")).get("member_means", {}).get(args.metric, {})
        if "L" in mm:
            r_hi_raw = float(mm["L"][0])
    now_raw = alpha_rule(r_hi_raw, 0.0)[1] if r_hi_raw is not None else None
    now_mono = alpha_rule(r_hi_mono, 0.0)[1]
    out["alpha_rule_now"] = {"r_hi_raw": r_hi_raw, "grid_from_raw": now_raw,
                             "r_hi_monotonised": r_hi_mono, "grid_from_monotonised": now_mono}
    extra = sorted(set((now_raw or []) + now_mono) - set(alphas))
    if extra:
        L_full += ["", "## What the α rule would give now — reported, not claimed", "",
                   f"The grid above is the pre-registered one. Recomputed from this run the rule gives "
                   f"**{now_mono}** (R_hi = {r_hi_mono:.6f} on the curve CRC reads"
                   + (f", {now_raw} from the raw {r_hi_raw:.6f}" if r_hi_raw is not None else "") + ").",
                   "",
                   "| α | λ̂ | empirical risk R̂ | bound |", "|---|---|---|---|"]
        for a in extra:
            r = crc_select(L, pts, a, B=args.b)
            out["selected_rule_now"] = out.get("selected_rule_now", {})
            out["selected_rule_now"][str(a)] = {"lambda": r.lam, "empirical_risk": r.empirical_risk,
                                                "bound": r.bound_value, "note": r.note}
            L_full.append(f"| {a} | {('**λ%d**' % int(r.lam)) if r.lam else '—'} "
                          f"| {r.empirical_risk:.4f} | {r.bound_value:.4f} |"
                          if r.lam else f"| {a} | — | — | — |")
        # How far the rule has moved, and how to describe it, both read off the data.  This paragraph
        # asserted "the margin is noise" while the ensemble had two members and R_hi sat 0.005 over the
        # rounding boundary; with four members it sits 0.044 over and the claim would have been false.
        moved_pts = [(a, b) for a, b in zip(alphas, now_mono) if abs(a - b) > 1e-12]
        thr = 0.175 / 0.75                              # where the third point crosses 0.15 → 0.20
        margin = r_hi_mono - thr
        scale = r_hi_mono * 0.05                        # 5% of R_hi: a generous read of run-to-run noise
        how = ("inside what run-to-run variation could explain" if abs(margin) <= scale
               else "far outside what run-to-run variation could explain")
        L_full += ["", f"**Why the frozen grid is kept.** The rule now gives {now_mono} against the frozen "
                       f"{alphas}: "
                   + (", ".join(f"α {a} → {b}" for a, b in moved_pts) if moved_pts else "no point moves")
                   + f".  R_hi reads {r_hi_mono:.6f} against the {thr:.6f} where the third point crosses, "
                     f"a margin of {margin:+.6f} — **{how}** (5% of R_hi is {scale:.6f}).",
                   "",
                   f"The margin is not the reason to keep the grid, and it is **larger** now than when "
                   f"this was first written, so the reason has to stand without it: the pre-registration "
                   f"fixes the grid as a **value**, every point the rule moves it to is **looser**, and a "
                   f"looser α buys a finer λ̂ — so recomputing it would move the claim in the direction "
                   f"that flatters the method, on a curve that rises every time a stronger adversary "
                   f"joins the ensemble.  A result certified at the stricter α holds at the looser one, "
                   f"so keeping the frozen grid costs only the finer λ̂ it declines to claim.",
                   "",
                   f"One mismatch to record: the pre-registered grid was derived from the **raw** mean "
                   f"curve, while CRC calibrates on the **monotonised** one"
                   + (f" — and they now disagree: raw gives {now_raw}, monotonised {now_mono}"
                      if now_raw is not None and now_raw != now_mono else
                      ", and both give the same grid here")
                   + ".  The α rule and the certificate should read the same curve.", ""]

    if args.validate_on:
        vpath = RENDER / args.validate_on / "lambda" / f"l_matrix.{args.metric}.json"
        if not vpath.exists():
            raise SystemExit(f"[certify] missing {vpath}: run lambda_mono.py --dump-l on "
                             f"{args.validate_on} first.")
        vd = json.loads(vpath.read_text(encoding="utf-8"))
        if vd["points"] != pts:
            raise SystemExit(f"[certify] {args.validate_on} has Λ = {vd['points']} against {pts}: the "
                             f"λ̂ selected here has no counterpart there.")
        vdocs = sorted(vd["rows"])
        VL = monotonize_nonincreasing(np.array([vd["rows"][x] for x in vdocs], dtype=float))
        vrisk = VL.mean(axis=0)
        vmem = [m for m in vd.get("members", []) if m != "L"]
        here = [m for m in members if m != "L"]
        L_full += ["", f"## Out of sample: the λ̂ chosen here, measured on `{args.validate_on}`", "",
                   f"{len(vdocs)} held-out documents. **This is a validation, not a calibration**: the λ̂ "
                   f"comes from the {len(docs)} documents above and is not re-chosen here, because a "
                   f"certificate re-fitted on its own test set says nothing.", ""]
        if sorted(vmem) != sorted(here):
            L_full += [f"**The two ensembles differ, and the difference is unsafe.** L here is a max over "
                       f"**{', '.join(here)}**; on `{args.validate_on}` it is over "
                       f"**{', '.join(vmem)}**"
                       + (f", missing {', '.join(sorted(set(here) - set(vmem)))}"
                          if set(here) - set(vmem) else "")
                       + ".  A max over fewer members is **smaller**, so the held-out risk below is an "
                         "**underestimate** of what the ensemble this certificate is about would give "
                         "there.  It may be read as a necessary condition and nothing more.", ""]
        L_full += ["| α | λ̂ (from above) | risk here | risk on "
                   f"`{args.validate_on}` | ≤ α there? |", "|---|---|---|---|---|"]
        vout = {}
        for a in alphas:
            sel = out["selected"][str(a)]
            if sel["lambda"] is None:
                continue
            j = pts.index(int(sel["lambda"]))
            held = float(vrisk[j])
            vout[str(a)] = {"lambda": sel["lambda"], "risk_here": sel["empirical_risk"],
                            "risk_held_out": held, "holds": bool(held <= a)}
            L_full.append(f"| {a} | λ{int(sel['lambda'])} | {sel['empirical_risk']:.4f} | "
                          f"**{held:.4f}** | {'**yes**' if held <= a else '**NO**'} |")
        out["validation"] = {"instance": args.validate_on, "documents": len(vdocs),
                             "members_here": here, "members_there": vmem, "per_alpha": vout}
        bad = [a for a, v in vout.items() if not v["holds"]]
        L_full += ["", (f"**The guarantee fails out of sample at α ∈ {bad}.**  Report that, not the α "
                        f"where it holds." if bad else
                        "The empirical risk at the selected λ̂ is under α on held-out data at every α of "
                        "the grid — which is what the certificate claims, measured where it was not "
                        "calibrated."), ""]

    none_ok = [a for a in alphas if out["selected"][str(a)]["lambda"] is None]
    if none_ok:
        L_full += ["", f"**No λ satisfies the rule at α ∈ {none_ok}.** The finite-sample term alone is "
                       f"B/(n+1) = {args.b / (len(docs) + 1):.4f}, so any α below that is unreachable at "
                       f"this n whatever the mechanism does — state that rather than reporting a gap."]
    L_full += ["", "Source: `" + str(path.relative_to(ROOT)) + "`.", ""]

    text = "\n".join(L_full) + "\n"
    (lam_dir / f"crc.{args.metric}.md").write_text(text, encoding="utf-8")
    (lam_dir / f"crc.{args.metric}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(text)
    print(f"[certify] → {lam_dir / f'crc.{args.metric}.md'}")


if __name__ == "__main__":
    main()
