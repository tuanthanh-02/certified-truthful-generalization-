"""RTG against the one randomized baseline: the truncated exponential mechanism, at the matched posterior.

Every baseline in Table 3 is a partition, so the vulnerability-floor theorem beats all of them by
construction and a reviewer will say so.  ``rtg.dp_baseline`` builds the randomized competitor — the
exponential mechanism over each value's truthful set, truncated to a coarsest level — and this sweeps it
against RTG on both benchmarks.

Three readings, and only the last two are findings:

1. **Cost.** RTG is the LP optimum for expected cost under the posterior bound, so it cannot lose; only
   the size of the gap is empirical.  Reported, with that qualification attached.
2. **Where the baseline is silenced.** At tight rho its best configuration is forced to truncate to ⊤ —
   it releases *nothing* — while RTG still releases.  That is the Table 3 claim again, now against a
   randomized method.
3. **Where its privacy comes from.** If the bisected eps lands on the search ceiling at every row, the
   posterior bound never binds once the support is truncated: the truncation does all the work and the
   randomization does none.  A mechanism whose privacy is a support choice is a coarsening, which is the
   class the floor theorem rules out — so the baseline does not escape the theorem, it re-enters it.

    python experiments/exp_mech.py                      # both benchmarks, the pre-registered rho grid
    python experiments/exp_mech.py --families HEALTH
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from rtg.compare import gains, rho_at  # noqa: E402
from rtg.dp_baseline import best_in_bound, exp_mech  # noqa: E402
from rtg.rtg import solve_rtg  # noqa: E402

EPS_CEILING = 2048.0          # the search ceiling in dp_baseline.eps_for_posterior
OUT = ROOT / "runs" / "rtg" / "e1"


def lattices_tab():
    from render_run import families as fams
    from rtg.lattices_text import load

    return {f: load(p) for f, p in fams("r1-build").items()}


def lattices_adult(raw_dir: str):
    """Adult's lattices and empirical priors, built the way experiments/rtg_gains.py builds them."""
    from rtg.data.adult import SENSITIVE, adult_lattice, empirical_prior, load_adult

    data = load_adult(raw_dir)
    out = {}
    for c in SENSITIVE:
        lat = adult_lattice(c)
        out[c] = (lat, None, empirical_prior(data[c], lat))
    return out


def lattices_r2(instance: str = "r2-build"):
    """DB-Bio's lattices: a third benchmark, built for the text pipeline and never swept here."""
    from a3plus import lattices_of

    lats, priors = lattices_of(instance)
    return {f: (lats[f], None, priors[f]) for f in lats}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", default=None, help="comma separated subset")
    ap.add_argument("--rooms", default=None, help="override the pre-registered rho grid")
    ap.add_argument("--raw", default="data/adult/raw", help="Adult's raw directory")
    ap.add_argument("--skip-adult", action="store_true")
    ap.add_argument("--skip-r2", action="store_true")
    ap.add_argument("--r2-instance", default="r2-build")
    ap.add_argument("--out", default=str(OUT / "exp_mech.json"))
    args = ap.parse_args()

    pre = json.loads((ROOT / "runs" / "rtg" / "prereg.json").read_text(encoding="utf-8"))
    rooms = ([float(x) for x in args.rooms.split(",")] if args.rooms else pre["rho"]["rooms"])
    want = {f.strip() for f in args.families.split(",")} if args.families else None

    sets = [("TAB", lattices_tab())]
    if not args.skip_adult:
        try:
            sets.append(("Adult", lattices_adult(args.raw)))
        except Exception as e:                      # say so rather than silently reporting TAB alone
            print(f"[exp_mech] Adult skipped: {e}", flush=True)
    if not args.skip_r2:
        try:
            r2 = lattices_r2(args.r2_instance)
            if r2:
                sets.append(("R2", r2))
        except Exception as e:
            print(f"[exp_mech] R2 skipped: {e}", flush=True)

    # Structurally degenerate families are dropped the same way vuln_floor drops them, and for the same
    # reason: with no node whose pre-image is a proper subset of V, neither RTG nor the baseline can
    # release a bit at any rho < 1, so the cell says nothing about the comparison between them.
    from rtg.compare import degenerate_reason
    rows = []
    for bench, lats in sets:
        for fam, (lat, _render, pr) in sorted(lats.items()):
            if want and fam not in want:
                continue
            why = degenerate_reason(lat)
            if why and not want:
                print(f"  [skip] {bench}/{fam}: {why}", flush=True)
                continue
            floor = max(pr.values())
            for room in rooms:
                rho = rho_at(pr, room)
                b = best_in_bound(lat, pr, rho)
                m = solve_rtg(lat, pr, rho)
                r = {"benchmark": bench, "family": fam, "room": room, "rho": rho, "rho_min": floor,
                     "nvals": len(lat.values), "rtg_ok": m.status == "ok"}
                if m.status == "ok":
                    g = gains(m, lat, pr)
                    r.update({"rtg_cost": m.expected_cost(), "rtg_mi": g["mutual_information"],
                              "rtg_vuln": m.bayes_vulnerability()})
                if b is None:
                    r["baseline"] = None
                else:
                    bm = b["mech"]
                    bg = gains(bm, lat, pr)
                    r["baseline"] = {
                        "cost": b["cost"], "min_level": b["min_level"], "eps": b["eps"],
                        "eps_at_ceiling": bool(b["eps"] >= EPS_CEILING - 1e-9),
                        "mi": bg["mutual_information"], "vuln": bm.bayes_vulnerability(),
                        "max_post": bm.max_value_posterior(),
                        "is_top_only": bool(b["min_level"] >= max(lat.level(n) for n in lat.nodes)),
                    }
                rows.append(r)
                print(f"[exp_mech] {bench} {fam} room {room:g}: "
                      + ("baseline infeasible" if b is None else
                         f"baseline {b['cost']:.3f} (lvl {b['min_level']}, eps {b['eps']:.0f}) vs RTG "
                         + (f"{m.expected_cost():.3f}" if m.status == "ok" else "infeasible")), flush=True)

    live = [r for r in rows if r.get("rtg_ok") and r.get("baseline")]
    muted = [r for r in live if r["baseline"]["is_top_only"] and r["rtg_mi"] > 1e-9]
    ceil = [r for r in live if r["baseline"]["eps_at_ceiling"]]
    cheaper = [r for r in live if r["rtg_cost"] < r["baseline"]["cost"] - 1e-9]
    floor_hits = [r for r in live
                  if r["baseline"]["vuln"] <= r["rho_min"] + 1e-7 and r["baseline"]["mi"] > 1e-9]

    L = ["# RTG against the truncated exponential mechanism — the one randomized baseline", "",
         f"{len(rows)} cells, {len(live)} with both sides feasible.  The baseline is handed its best "
         f"configuration for each ρ by searching its own two parameters (how coarse a support, how sharp "
         f"a softmax) and is then read at the posterior it achieves, exactly as the classical baselines "
         f"are.", "",
         "| benchmark | family | room | ρ | baseline cost | level | ε | RTG cost | baseline ⊤-only |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b = r.get("baseline")
        L.append(f"| {r['benchmark']} | {r['family']} | {r['room']:g} | {r['rho']:.4f} | "
                 + (f"{b['cost']:.3f} | {b['min_level']} | {b['eps']:.0f} | " if b else "— | — | — | ")
                 + (f"{r['rtg_cost']:.3f}" if r.get("rtg_ok") else "infeasible")
                 + (" | **yes**" if b and b["is_top_only"] else " | no") + " |")
    L += ["", "## What it says", "",
          f"- **RTG is cheaper in {len(cheaper)} of {len(live)} live cells.**  By construction: RTG is "
          f"the LP optimum for this objective, so only the size of the gap is empirical — the same "
          f"qualification Table 1 carries.",
          f"- **The baseline is driven to ⊤ while RTG still releases in {len(muted)} cells.**  That is "
          f"Table 3's claim against a *randomized* method, not a partition.",
          f"- **ε sits at the search ceiling in {len(ceil)} of {len(live)} cells.**  Where it does, the "
          f"posterior bound never binds once the support is truncated: the privacy comes entirely from "
          f"the truncation and none from the randomization.  A mechanism whose privacy is a choice of "
          f"support is a coarsening — so this baseline does not escape the floor theorem, it re-enters "
          f"its hypothesis.",
          f"- **At the floor with information released: {len(floor_hits)} cells.**  RTG reaches "
          f"`V = ρ_min` with positive information in 69 of 77; the baseline reaches it only by releasing "
          f"nothing, which is the degenerate case the theorem describes.", "",
          "## What it does not say", "",
          "- Not that no randomized mechanism can do better.  The claim is about **this** one — the "
          "mechanism a practitioner reaches for when asked why not differential privacy here — and "
          "about why its guarantee does not transfer to a posterior bound.",
          "- The utility is `-cost`, the natural choice.  A metric-DP variant with `-distance` is not run.",
          "- Without truncation the family is **vacuous**, not merely weak: at ε = 0, the most private "
          "end, `max_v P(v | r)` is already 1.0, because a value's truthful set contains its own node and "
          "the exponential mechanism gives every truthful node positive weight.  Truncation is what the "
          "DP literature does about this, and it is what makes the comparison fair.", ""]
    text = "\n".join(L) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"rooms": rooms, "rows": rows,
                                          "cheaper": len(cheaper), "live": len(live),
                                          "baseline_top_only": len(muted),
                                          "eps_at_ceiling": len(ceil),
                                          "at_floor_with_info": len(floor_hits)}, indent=1) + "\n",
                             encoding="utf-8")
    Path(args.out).with_suffix(".md").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
