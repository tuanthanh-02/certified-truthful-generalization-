"""Every number the paper may quote, assembled from the measurement artifacts — never typed by hand.

This exists because of what went wrong without it.  Headline figures were typed into docs/experiments.md
and then survived two lattice revisions unchanged: the vulnerability-floor count stayed at 49 when it had
become 47 and then 46, and "41 of 47 strictly better on both axes" kept a cost half that was solver slack.
A number that lives in prose drifts silently; one derived from the artifact that measured it cannot.

So: no arithmetic here that is not a re-read, every table carries the file it came from, and every table
carries the **caveat that must travel with it** — the paper should not be able to lift a figure and leave
its condition behind.  A missing or unreadable source is a hard failure, not a gap in the output, because
a partial table is the thing most likely to be quoted as if it were whole.

    python experiments/paper_tables.py            # print
    python experiments/paper_tables.py --write     # → runs/rtg/paper/tables.md and claims.md

Output: runs/rtg/paper/tables.md, claims.md, figures.json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

E1 = ROOT / "runs" / "rtg" / "e1"
OUT = ROOT / "runs" / "rtg" / "paper"
EPS = 1e-9
TOL = 1e-9


def load(name: str):
    p = E1 / f"{name}.json"
    if not p.exists():
        raise SystemExit(f"[paper_tables] missing {p}.  A partial table is worse than none: it gets "
                         f"quoted as if it were whole.  Run the experiment that writes it first.")
    return json.loads(p.read_text(encoding="utf-8")), f"runs/rtg/e1/{name}.json"


def load_pool_shift():
    """The out-of-sample numbers, read from the artifact that derives them.

    Claim 3 below used to carry its own copy of these figures, which is the failure this whole file exists
    to prevent: ``experiments/pool_shift.py`` computes the bound from the renders and writes it here, so a
    re-render moves the claim instead of silently contradicting it.
    """
    p = ROOT / "runs" / "rtg" / "norm" / "pool_shift.json"
    if not p.exists():
        raise SystemExit(f"[paper_tables] missing {p}.  Run experiments/pool_shift.py first: claim 3 is "
                         f"about the pool and may not be written from memory.")
    return json.loads(p.read_text(encoding="utf-8")), "runs/rtg/norm/pool_shift.json"


def tally(rows, axis, lower):
    w = t = l = 0
    for r in rows:
        d, g = r["det"][axis], r["rtg"][axis]
        diff = (d - g) if lower else (g - d)
        if diff > TOL:
            w += 1
        elif diff < -TOL:
            l += 1
        else:
            t += 1
    return w, t, l


def build_tables(room: float = 0.35):
    """The four tables, as markdown blocks plus the counts the claims are written from.

    Separated from ``main`` so another caller can embed the very same blocks instead of
    holding a second copy of them.  The outline used to only *point* at tables.md, which is no use to a
    reader and is one regeneration away from disagreeing with it.  ``blocks`` is keyed by section so a
    document can place one table at a time; ``lines`` is all of them in order.
    """
    gt, src_gt = load("rtg_gains")
    ga, src_ga = load("rtg_gains_adult")
    ft, src_ft = load("rtg_frontier")
    fa, src_fa = load("rtg_frontier_adult")
    # Every table below iterates this list.  It used to be two hardcoded benchmarks, which is how the
    # sweep and the classical table stayed at TAB + Adult while the floor table grew a third row.
    BENCH = [("TAB", "tab", gt, ft, None), ("Adult", "adult", ga, fa, None)]
    if all((E1 / f"{n_}_r2.json").exists() for n_ in ("rtg_gains", "rtg_frontier", "tier_a")):
        gr, src_gr = load("rtg_gains_r2")
        fr_, src_fr = load("rtg_frontier_r2")
        BENCH.append(("R2", "r2", gr, fr_, None))
    vt, src_vt = load("vuln_floor")
    va, src_va = load("vuln_floor_adult")
    at, src_at = load("tier_a")
    aa, src_aa = load("tier_a_adult")

    L = ["# Paper tables — assembled, not typed", "",
         "Every figure below is re-read from the artifact named under it.  Nothing here is retyped from "
         "prose, because retyped figures in this project survived two lattice revisions unchanged.", ""]

    # ---------------------------------------------------------------- Table 1: the per-attribute headline
    L += ["## Table 1 — RTG against the best deterministic mechanism, at the matched posterior", "",
          f"Headline rows at `room = {room}`.  Both rows of every comparison sit at the posterior "
          "Det-OPT achieves, never at a shared ρ: a deterministic truthful baseline is a feasible point "
          "of the MILP only at its *own* posterior.  Det-OPT is certified optimal for its class.", "",
          "| benchmark | attribute | \\|V\\| | ρ_min | E[cost] det → RTG | suppressed det → RTG | "
          "MI det → RTG | **V at cost ≤ det** |", "|---|---|---|---|---|---|---|---|"]
    front = {(lab, (r["family"], r["room"])): r for lab, _k, _g, fro, _ in BENCH for r in fro}
    for label, rows in ((lab, g) for lab, _k, g, _f, _ in BENCH):
        for r in sorted(rows, key=lambda r: r["family"]):
            if abs(r["room"] - room) > 1e-12:
                continue
            fr = front.get((label, (r["family"], r["room"])))
            veq = "—" if not fr or fr["v_eq"] is None else f"**{fr['v_eq']:.3f}**"
            L.append(f"| {label} | {r['family']} | {r['nvals']} | {r['beta_min']:.4f} | "
                     f"{r['det']['cost']:.3f} → **{r['rtg']['cost']:.3f}** | "
                     f"{r['det']['suppressed']:.1%} → **{r['rtg']['suppressed']:.1%}** | "
                     f"{r['det']['mutual_information']:.3f} → {r['rtg']['mutual_information']:.3f} | "
                     f"{veq} |")
    L += ["", "Source: the `rtg_gains*` and `rtg_frontier*` artifacts of "
              + ", ".join(lab for lab, *_ in BENCH) + " under `runs/rtg/e1/`.", "",
          "> **Travels with this table.** The cost column is an **integrality gap**: RTG is the LP and "
          "Det-OPT is the same LP with binary variables, so `cost(RTG) ≤ cost(Det-OPT)` holds by "
          "construction and only its *size* is empirical. Say so in the text rather than letting a "
          "reviewer find it.", ""]

    # ------------------------------------------------------------------------ the sweep, axis by axis
    axes = [("cost", True), ("suppressed", True), ("mutual_information", False),
            ("bayes_vulnerability", True)]
    L += ["## Table 2 — the whole sweep, axis by axis (win / tie / loss for RTG)", "",
          ", ".join(f"{len(g)} {lab} cells" for lab, _k, g, _f, _ in BENCH)
          + ", every ρ in the grid.", "",
          "| axis | " + " | ".join(lab for lab, *_ in BENCH) + " | total |",
          "|---" * (len(BENCH) + 2) + "|"]
    f = lambda x: "/".join(map(str, x))
    def total(ax, lo):
        return tuple(sum(t) for t in zip(*(tally(g, ax, lo) for _l, _k, g, _f, _ in BENCH)))
    for ax, lo in axes:
        L.append(f"| `{ax}` | " + " | ".join(f(tally(g, ax, lo)) for _l, _k, g, _f, _ in BENCH)
                 + f" | **{f(total(ax, lo))}** |")
    sup = total("suppressed", True)
    # Where the losses are, derived — an earlier version said "both HEALTH", which went stale the moment
    # a third loss appeared.  Prose about data belongs in the generator only if the generator reads it.
    lost = [(r["family"], r["room"]) for _l, _k, g, _f, _ in BENCH for r in g
            if r["rtg"]["suppressed"] > r["det"]["suppressed"] + TOL]
    where = ", ".join(sorted({f for f, _ in lost})) or "none"
    L += ["", "Source: the `rtg_gains*` artifacts under `runs/rtg/e1/`.", "",
          "> **Travels with this table.** `cost` is the only axis with no losses. `suppressed` has "
          f"{sup[2]} ({where}, at tight ρ: "
          + ", ".join(f"room {rm:g}" for _f, rm in sorted(lost, key=lambda x: x[1]))
          + "), and the reason belongs in the text: `suppressed` counts "
          "values **uniformly** while `cost` and MI weight them by prior mass, so a mechanism can send "
          "rare values to ⊤ to release heavy ones precisely — losing the count axis and winning both "
          "mass-weighted ones. They encode two different notions of fairness.", ""]

    # --------------------------------------------------------------- Table 3: the floor, the real claim
    def floor(rows):
        at_f = [r for r in rows if r["honoured"]]
        inf = [r for r in at_f if (r["mi"] or 0) > EPS]
        return len(at_f), len(inf), len(rows)
    # The benchmark rows are built from whatever floor artifacts exist, not from two hardcoded lines:
    # adding DB-Bio (R2) to the grid then needs no edit here, and cannot be forgotten here while the
    # count moves in the prose.
    floors = [("TAB", vt, src_vt), ("Adult", va, src_va)]
    if (E1 / "vuln_floor_r2.json").exists():
        _vr, _src_vr = load("vuln_floor_r2")
        floors.append(("R2 (DB-Bio)", _vr, _src_vr))
    stats = [(b, floor(rs), src) for b, rs, src in floors]
    tot = [sum(st[i] for _b, st, _s in stats) for i in range(3)]
    L += ["## Table 3 — RTG at the vulnerability floor `V = ρ_min` (the qualitative separation)", "",
          "| benchmark | cells at the floor | of them, releasing information |", "|---|---|---|"]
    L += [f"| {b} | **{st[0]} / {st[2]}** | **{st[1]}** |" for b, st, _s in stats]
    L += [f"| **total** | **{tot[0]} / {tot[2]}** | **{tot[1]}** |", "",
          "Source: " + ", ".join(f"`{src}`" for _b, _st, src in stats) + ".", "",
          "> **Travels with this table, and this is the claim to lead on.** Every mechanism obeys "
          "`V ≥ π(v*) = ρ_min`. For a deterministic `g`, `V = Σ_r max_{v ∈ g⁻¹(r)} π(v)`, which exceeds "
          "`ρ_min` strictly once two groups are non-empty — so *deterministic and at the floor* forces "
          "`g ≡ ⊤`, i.e. zero bits. Each informative cell above is therefore a point the whole "
          "deterministic class cannot reach. Unlike the cost gap this is **not** a relaxation artifact. "
          "The cap is set to ρ_min exactly, so a cell is feasible or not — no tolerance to argue over.", ""]
    # The cells that are at the floor but release nothing are the first thing a reader counts, so the
    # threshold that predicts them travels with the table rather than waiting for the theory section.
    fi_p = E1 / "floor_informative.json"
    if fi_p.exists():
        fi = json.loads(fi_p.read_text(encoding="utf-8"))
        dark = {(r["benchmark"], r["family"]) for r in fi["rows"] if not r["informative"]}
        who = ", ".join(f"**{t['benchmark']}/{t['family']}** (`n*` = {t['n_star']})"
                        for t in fi["families"] if (t["benchmark"], t["family"]) in dark)
        L += [f"> **And the {fi['silent']} cells that release nothing are predicted.** Informative "
              f"release at the floor is possible **iff ρ ≥ 1/n\\***, where `n*` is the number of values "
              f"under the widest non-⊤ node truthful for every prior mode. The rule calls "
              f"**{fi['agree']} of {fi['cells']}** cells correctly, {fi['mispredicted']} mispredicted; "
              f"the silent ones are {who} — a prior mode with almost nothing to hide behind. So this "
              f"column's shortfall is a property of the hierarchy, readable before any LP is solved. "
              f"Source `runs/rtg/e1/floor_informative.json`.", ""]

    # ----------------------------------------------------------------------------- Table 4: Tier A
    def tierA(rows):
        ok = [r for r in rows if r.get("rtg_cost") is not None and r["certified"]]
        live = [r for r in ok if not r["vacuous"]]
        return (len(ok), len(live), sum(1 for r in live if r["saved"] > TOL),
                sum(1 for r in live if abs(r["saved"]) <= TOL),
                sum(1 for r in live if r["saved"] < -TOL),
                sum(1 for r in live if r["base_is_top"] and not r["rtg_is_top"]))
    TA = {"tab": tierA(at), "adult": tierA(aa)}
    if any(k == "r2" for _l, k, *_ in BENCH):
        TA["r2"] = tierA(load("tier_a_r2")[0])
    cols = [TA[k] for _l, k, *_ in BENCH]
    T = tuple(sum(c[i] for c in cols) for i in range(6))
    A = T                                       # the totals, for the claims below
    B = (0,) * 6
    row = lambda i, bold=False: " | ".join((f"**{c[i]}**" if bold else str(c[i])) for c in cols)
    L += ["## Table 4 — RTG against the classical models, each read at the posterior it achieves", "",
          "| | " + " | ".join(lab for lab, *_ in BENCH) + " | total |",
          "|---" * (len(BENCH) + 2) + "|",
          f"| cells certified optimal for their class | {row(0)} | **{T[0]}** |",
          "| excluded (baseline reaches posterior 1) | "
          + " | ".join(str(c[0] - c[1]) for c in cols) + f" | {T[0] - T[1]} |",
          f"| RTG strictly cheaper | {row(2)} | **{T[2]} / {T[1]}** |",
          f"| tie | {row(3)} | {T[3]} |",
          f"| RTG loses | {row(4)} | **{T[4]}** |",
          f"| baseline driven to ⊤ while RTG still releases | {row(5, True)} | **{T[5]}** |", "",
          "Source: the `tier_a*` artifacts under `runs/rtg/e1/`.", "",
          "> **Travels with this table.** The last row, not the cost gap, is the comparison worth making. "
          "Each baseline is the *cheapest* deterministic generalization satisfying its own model, by MILP, "
          "checked against exhaustive enumeration on a small lattice — none is a straw man. Every "
          "baseline is read at **its own** posterior: none of the three bounds `max P(v|r)`, so at a "
          "shared ρ a classical partition can be cheaper than Det-OPT *and* leakier. t-closeness is the "
          "variational-distance definition, under which the constraint on a partition is exactly "
          "`class mass ≥ 1 − t`; the EMD definition does not reduce that way. β-likeness's β is "
          "**multiplicative** and is not this project's ρ.", ""]

    blocks, cur = {}, None
    for line in L:
        if line.startswith("## Table "):
            cur = line.split("—")[0].strip().replace("## ", "").lower().replace(" ", "")
            blocks[cur] = []
        if cur is not None:
            blocks[cur].append(line)
    ctx = {"floor_stats": stats, "floor_total": tot, "A": A, "B": B, "axes": axes, "gt": gt, "ga": ga,
           "TA": TA, "bench": [(lab, k, g) for lab, k, g, _f, _ in BENCH],
           "sources": [src_gt, src_ga, src_ft, src_fa, src_vt, src_va, src_at, src_aa],
           "blocks": blocks}
    return L, ctx


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--room", type=float, default=0.35, help="the ρ of the headline rows")
    args = ap.parse_args()

    L, ctx = build_tables(args.room)
    stats, tot, A, B = ctx["floor_stats"], ctx["floor_total"], ctx["A"], ctx["B"]
    axes, gt, ga = ctx["axes"], ctx["gt"], ctx["ga"]
    src_gt, src_ga, src_ft, src_fa, src_vt, src_va, src_at, src_aa = ctx["sources"]

    text = "\n".join(L) + "\n"

    PS, ps_src = load_pool_shift()
    # The mechanism-aware gap and its explanation, read from their artifacts.  Both figures in this claim
    # were retyped prose until 2026-11-12; one of them matched no measurement on disk.
    sc_path = ROOT / "runs" / "rtg" / "attack" / "r1-build" / "score.json"
    cr_path = ROOT / "runs" / "rtg" / "attack" / "r1-build" / "copy_rate.json"
    for q in (sc_path, cr_path):
        if not q.exists():
            raise SystemExit(f"[paper_tables] missing {q}.  Claim 2 quotes it; run "
                             f"experiments/attack_score.py and experiments/attack_copy_rate.py.")
    SC = json.loads(sc_path.read_text(encoding="utf-8"))
    CR = json.loads(cr_path.read_text(encoding="utf-8"))
    PG = SC.get("gap_at_lam6_paired")
    if PG is None:
        raise SystemExit("[paper_tables] score.json has no paired ladder; an unpaired gap may not be "
                         "claimed.  Re-run experiments/attack_score.py.")
    # The certificate covers seven families; a quarter of the slots bought are outside them, BASE most of
    # all, and BASE is the one family where the policy *helps* the attacker (+11.0 pt).  So the all-family
    # average understates the gap and is not a statement about the certified mechanism.
    CF = SC.get("ladder_certified_lam6")
    LF = SC.get("ladder_by_family_lam6")
    if CF is None or LF is None:
        raise SystemExit("[paper_tables] score.json has no per-family ladder; re-run attack_score.py.  "
                         "The gap may not be claimed as one number: its sign changes by family.")
    fam_gap = {f: LF["A2"][f]["value"] / LF["A2"][f]["slots"] - LF["A0"][f]["value"] / LF["A0"][f]["slots"]
               for f in LF["A2"] if LF["A2"][f]["slots"] and LF["A0"][f]["slots"]}
    pos = sorted((f for f, g in fam_gap.items() if g > 0), key=lambda f: -fam_gap[f])
    neg = sorted((f for f, g in fam_gap.items() if g < 0), key=lambda f: fam_gap[f])
    pg_src, cr_src = "runs/rtg/attack/r1-build/score.json", "runs/rtg/attack/r1-build/copy_rate.json"
    claims = ["# What may and may not be claimed", "",
              "Derived from what the measurements support, not from what would read best.", "",
              "## May be claimed", "",
              f"1. **A qualitative separation.** RTG reaches `V = ρ_min` in {tot[0]} of "
              f"{tot[2]} cells and still releases information in {tot[1]} of them, where any "
              "deterministic mechanism at that V must publish nothing. Not an integrality gap.",
              f"2. **The classical class is silenced where RTG is not**, in {A[5] + B[5]} cells, each "
              "baseline optimal for its own model and read at its own posterior.",
              f"3. **Cost: {A[4] + B[4]} losses** against the classical models and none against Det-OPT on "
              "the cost axis — with the integrality-gap qualification stated.", "",
              "## May not be claimed", "",
              "1. **Not** that the cost gap is evidence of anything beyond its size: `cost(RTG) ≤ "
              "cost(Det-OPT)` is true by construction.",
              f"2. **Not** that telling the adversary the mechanism makes it weaker, and **not** that a "
              f"gap of ≤ 0 shows publishing the policy is safe. On build the paid attacker given the "
              f"policy scored *below* the text-only level **on average**: paired on the "
              f"{PG['documents']} documents answered at all three levels, A2 − A0 = "
              f"{PG['value']['A2_minus_A0'] * 100:+.1f} points on the value arm over all families and "
              f"{(CF['A2']['value'] - CF['A0']['value']) * 100:+.1f} points over the seven the "
              f"certificate covers ({pg_src}). **But the sign is not uniform and the average may not be "
              f"quoted alone**: it is positive for "
              + ", ".join(f"{f} {fam_gap[f] * 100:+.1f} ({LF['A2'][f]['slots']:,} slots)" for f in pos)
              + " and negative for "
              + ", ".join(f"{f} {fam_gap[f] * 100:+.1f} ({LF['A2'][f]['slots']:,} slots)" for f in neg)
              + ", so on the small lattices publishing the mechanism **does** help the attacker, and the "
              f"negative average comes from the large ones. The measured "
              f"cause, with A0 as the control that was never shown the policy: the policy raises the rate "
              f"at which P names the posterior mode from "
              f"{CR['paired']['copy_rate']['A0'] * 100:.1f}% to "
              f"{CR['paired']['copy_rate']['A1'] * 100:.1f}% (A1) and "
              f"{CR['paired']['copy_rate']['A2'] * 100:.1f}% (A2), and that mode is the wrong value "
              f"{CR['mode_wrong_rate'] * 100:.1f}% of the time ({cr_src}). That is a measured limit of "
              f"LLM elicitation, so the measured gap is a **lower bound**. Kerckhoffs robustness is "
              f"carried by `BayesRealised`, which is optimal against the realised channel by "
              f"construction.",
              f"3. **Not** that any figure in *this* file is out of sample. The lattice and π are built "
              f"on the build set, so every figure here is a necessary condition. The pool has been "
              f"normalised and rendered ({ps_src}, {PS['documents']['r1-pool']} documents, the gate "
              f"kernel taken from build's sweep so nothing about the pool fits the mechanism), and what "
              f"it shows is that the **mechanism** transfers — `Δ mech ⊤` within "
              f"{PS['delta_mech_bound_over_comparable']:.3f} at every ρ for "
              + ", ".join(PS["comparable"]) +
              f" (largest {PS['delta_mech_bound_at']['family']} at ρ = {PS['delta_mech_bound_at']['rho']}) "
              f"— while **lattice value coverage** does not, in the order of how each value space was "
              f"built: "
              + "; ".join(f"{f} ({PS['lattice_source'].get(f, '?')}) {v['build']:.3f} → {v['pool']:.3f}"
                          for f, v in sorted(PS["oov_share"].items(), key=lambda kv: kv[1]["pool"] - kv[1]["build"]))
              + f". **No column of " + " or ".join(PS["not_comparable"]) + " is comparable across the "
              f"splits**: their OOV share moved by more than {PS['oov_move_threshold']:.2f}, so `mech ⊤` "
              f"there is computed over a selected remainder, not over build's population. "
              f"{PS['entered_above_total']:,} pool entities entered the lattice above their leaf and are "
              f"protected at that ancestor's granularity, not their own. None of this is yet a risk "
              f"figure: no adversary has read the pool releases, which is E2/E3.",
              "4. **Not** that the text pipeline's improvement is the method working: HEALTH's "
              "informative releases rose 5× because a degenerate lattice node, four untruthful phrases "
              "and a normalizer filing 31.5% of entities where no phrase could be truthful were found and "
              "fixed. Those are defects repaired, and the paper should present them as such.", ""]
    claims_text = "\n".join(claims)

    if args.write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "tables.md").write_text(text, encoding="utf-8")
        (OUT / "claims.md").write_text(claims_text, encoding="utf-8")
        (OUT / "figures.json").write_text(json.dumps({
            "floor": {b.split()[0].lower(): list(st) for b, st, _s in stats} | {"total": list(tot)},
            "tier_a": {k: list(v) for k, v in ctx["TA"].items()},
            "tallies": {ax: {k: tally(g, ax, lo) for _lab, k, g in ctx["bench"]} for ax, lo in axes},
            "sources": [src_gt, src_ga, src_ft, src_fa, src_vt, src_va, src_at, src_aa],
        }, indent=1), encoding="utf-8")
        print(f"[paper_tables] → {OUT / 'tables.md'}, claims.md, figures.json")
    print(text)
    print(claims_text)


if __name__ == "__main__":
    main()
