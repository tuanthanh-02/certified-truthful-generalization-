"""Every number the paper quotes, as a LaTeX macro read from the artifact that produced it.

This file exists because of what happened six times while the outline was being written: a figure was
typed into prose, the data moved under it, and the sentence did not notice.  "69 of 77" survived into a
section heading after the grid had become 105 cells; "the eight silent cells" survived until there were
twelve; "both benchmarks" survived a third benchmark.  Each was caught by reading, which is not a method.

So no number is typed into the .tex.  ``\\FloorCells`` is written here from ``vuln_floor*.json`` and the
paper says ``\\FloorCells``; if the grid grows, ``make macros`` moves the paper.  A macro that no longer
has a source is a build error, not a stale sentence.

    python experiments/paper_macros.py              # -> paper/derived/numbers.tex
    python experiments/paper_macros.py --check      # non-zero if the file on disk is out of date

Naming: \\RtgXxx for a count, \\RtgXxxPct for a percentage already formatted, no trailing units.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "rtg"
OUT = ROOT / "paper" / "derived" / "numbers.tex"


# Display names for the tables.  Run artifacts keep the internal code (R2) so macro names stay
# stable; a reader sees the dataset's published name.
SHOW = {"R2": "DB-Bio"}

_DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
           "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def texname(s: str) -> str:
    """A LaTeX control sequence name: letters only.

    TeX stops a control sequence at the first non-letter, so ``\\RtgNstarR2Occupation`` is read as
    ``\\RtgNstarR`` followed by the text ``2Occupation`` -- which failed the build with "Missing
    \\begin{document}" pointing at a line that looked fine.  Digits become words and everything else
    is dropped, and ``add`` asserts the result, so a macro name cannot be wrong again.
    """
    out = []
    for ch in s:
        if ch.isalpha():
            out.append(ch)
        elif ch in _DIGITS:
            out.append(_DIGITS[ch])
    return "".join(out)


def load(rel, required=True):
    p = RUNS / rel
    if not p.exists():
        if required:
            raise SystemExit(f"[paper_macros] missing {p}.  The paper may not quote a number whose "
                             f"artifact is absent; run the experiment that writes it first.")
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def macros():
    m, src = {}, []

    def add(name, value, source):
        if not name.isalpha():
            raise SystemExit(f"[paper_macros] macro name {name!r} is not letters-only; TeX would "
                             f"stop the control sequence at the first digit. Use texname().")
        if name in m:
            raise SystemExit(f"[paper_macros] duplicate macro {name}")
        m[name] = value
        if source not in src:
            src.append(source)

    # ---------------------------------------------------------------- the floor (claim 1)
    floors = [("Tab", "e1/vuln_floor.json"), ("Adult", "e1/vuln_floor_adult.json"),
              ("RTwo", "e1/vuln_floor_r2.json")]
    tot_at = tot_inf = tot_all = 0
    n_bench = 0
    for tag, rel in floors:
        rows = load(rel, required=(tag != "RTwo"))
        if rows is None:
            continue
        n_bench += 1
        at = [r for r in rows if r["honoured"]]
        inf = [r for r in at if (r["mi"] or 0) > 1e-9]
        add(f"RtgFloor{tag}Cells", len(rows), rel)
        add(f"RtgFloor{tag}At", len(at), rel)
        add(f"RtgFloor{tag}Info", len(inf), rel)
        tot_at += len(at); tot_inf += len(inf); tot_all += len(rows)
    add("RtgFloorCells", tot_all, "e1/vuln_floor*.json")
    add("RtgFloorAt", tot_at, "e1/vuln_floor*.json")
    add("RtgFloorInfo", tot_inf, "e1/vuln_floor*.json")
    add("RtgFloorSilent", tot_at - tot_inf, "e1/vuln_floor*.json")
    add("RtgBenchmarks", n_bench, "e1/vuln_floor*.json")

    # ---------------------------------------------------------------- the threshold (theorem 2)
    fi = load("e1/floor_informative.json", required=False)
    if fi:
        add("RtgThreshCells", fi["cells"], "e1/floor_informative.json")
        add("RtgThreshAgree", fi["agree"], "e1/floor_informative.json")
        add("RtgThreshMiss", fi["mispredicted"], "e1/floor_informative.json")
        add("RtgThreshSilent", fi["silent"], "e1/floor_informative.json")
        dark = {(r["benchmark"], r["family"]) for r in fi["rows"] if not r["informative"]}
        for t in fi["families"]:
            if (t["benchmark"], t["family"]) in dark:
                key = texname("".join(w.capitalize()
                                      for w in t["family"].replace("-", " ").replace("_", " ").split()))
                add(f"RtgNstar{texname(t['benchmark'])}{key}", t["n_star"],
                    "e1/floor_informative.json")

    # ---------------------------------------------------------------- the DP baseline (claim 2)
    xm = load("e1/exp_mech.json", required=False)
    if xm:
        add("RtgDpCells", xm["live"], "e1/exp_mech.json")
        add("RtgDpTopOnly", xm["baseline_top_only"], "e1/exp_mech.json")
        add("RtgDpEpsCeiling", xm["eps_at_ceiling"], "e1/exp_mech.json")
        add("RtgDpAtFloorInfo", xm["at_floor_with_info"], "e1/exp_mech.json")
        add("RtgDpCheaper", xm["cheaper"], "e1/exp_mech.json")
    dg = load("e1/dp_degeneracy.json", required=False)
    if dg:
        add("RtgDegSlack", dg["slack"], "e1/dp_degeneracy.json")
        add("RtgDegPointMass", dg["point_mass"], "e1/dp_degeneracy.json")
        add("RtgDegSameAsLevelMap", dg["identical_to_level_map"], "e1/dp_degeneracy.json")
        add("RtgDegBinds", dg["binds"], "e1/dp_degeneracy.json")
        add("RtgDegCells", dg["feasible"], "e1/dp_degeneracy.json")

    # ---------------------------------------------------------------- the certificate (claim 4)
    crc = load("render/r1-build/lambda/crc.release.json", required=False)
    if crc:
        add("RtgCrcDocs", crc["documents"], "render/r1-build/lambda/crc.release.json")
        picks = {a: (int(v["lambda"]) if v["lambda"] is not None else None)
                 for a, v in crc["selected"].items()}
        top = max(crc["points"])
        rel = sorted((a for a, v in picks.items() if v not in (None, top)), key=float)
        val = crc.get("validation") or {}
        if rel and val:
            a = rel[0]
            add("RtgCrcAlpha", a, "render/r1-build/lambda/crc.release.json")
            add("RtgCrcLambda", picks[a], "render/r1-build/lambda/crc.release.json")
            add("RtgCrcRiskIn", f"{val['per_alpha'][a]['risk_here']:.4f}", "crc.release.json")
            add("RtgCrcRiskOut", f"{val['per_alpha'][a]['risk_held_out']:.4f}", "crc.release.json")
            add("RtgCrcHeldOutDocs", val["documents"], "crc.release.json")
            add("RtgCrcMembersHere", len(val.get("members_here") or []), "crc.release.json")
            add("RtgCrcMembersThere", len(val.get("members_there") or []), "crc.release.json")
        add("RtgCrcTightAlpha", min(picks, key=float), "crc.release.json")
        ci = load("render/r1-build/lambda/risk_ci.json", required=False)
        if ci and rel and rel[0] in ci["by_alpha"]:
            src_ci = "render/r1-build/lambda/risk_ci.json"
            c = ci["by_alpha"][rel[0]]
            # refuse an interval computed for a different risk than the one quoted beside it
            if abs(c["r1-pool"]["risk"] - val["per_alpha"][rel[0]]["risk_held_out"]) > 5e-5:
                raise SystemExit("[paper_macros] risk_ci.json is stale: its held-out risk differs from "
                                 "crc.release.json.  Run experiments/risk_ci.py.")
            add("RtgCrcRiskOutLo", f"{c['r1-pool']['lo']:.3f}", src_ci)
            add("RtgCrcRiskOutHi", f"{c['r1-pool']['hi']:.3f}", src_ci)
            add("RtgCrcRiskInLo", f"{c['r1-build']['lo']:.3f}", src_ci)
            add("RtgCrcRiskInHi", f"{c['r1-build']['hi']:.3f}", src_ci)

    # ------------------------------------------------- the robustness check (claim 5)
    cf = load("render/r1-build/lambda/a0_counterfactual.json", required=False)
    if cf:
        src_cf = "render/r1-build/lambda/a0_counterfactual.json"
        for i, lam in enumerate(cf["points"]):
            w = texname(f"Lam{lam}")
            add(f"RtgAzero{w}", f"{cf['P_at_A0_release'][i]:.4f}", src_cf)
            add(f"RtgAtwo{w}", f"{cf['P_at_A2_release'][i]:.4f}", src_cf)
            add(f"RtgLbefore{w}", f"{cf['L_current'][i]:.4f}", src_cf)
            add(f"RtgLafter{w}", f"{cf['L_with_A0'][i]:.4f}", src_cf)

    # ---------------------------------------------------------------- the phase diagram (figure 1)
    ph = load("e1/phase_diagram.json", required=False)
    if ph:
        add("RtgPhaseCells", ph["cells"], "e1/phase_diagram.json")
        add("RtgPhasePositive", ph["positive"], "e1/phase_diagram.json")
        add("RtgPhasePeakPct", f"{ph['peak_mean']:.1f}", "e1/phase_diagram.json")
        add("RtgPhaseBestPct", f"{100 * ph['peak_cell']['saved_rel']:.1f}", "e1/phase_diagram.json")
        add("RtgPhaseLooseMult", f"{max(ph['mults']):g}", "e1/phase_diagram.json")

    # ---------------------------------------------------------------- runtime (appendix)
    rt = load("e1/runtime.json", required=False)
    if rt:
        big = max(rt["rows"], key=lambda r: r["n_pairs"])
        add("RtgBigValues", f"{big['n_values']:,}", "e1/runtime.json")
        add("RtgBigVars", f"{big['n_pairs']:,}", "e1/runtime.json")
        add("RtgBigSeconds", f"{big['t_lp']:.1f}", "e1/runtime.json")
        add("RtgBigDenseGiB", f"{big['dense_gib']:.1f}", "e1/runtime.json")
        add("RtgBigSparseNnz", f"{big['sparse_nnz']:,}", "e1/runtime.json")
        add("RtgBigFamily", big["family"], "e1/runtime.json")   # a value, not a name: digits are fine

    # ---------------------------------------------------------------- Tier A and the sweep tallies
    fig = load("paper/figures.json", required=False)
    if fig:
        src_f = "paper/figures.json"
        ta = [sum(col) for col in zip(*fig["tier_a"].values())]
        # tierA() in paper_tables.py: (certified, live, cheaper, tie, loses, muted)
        add("RtgTierACertified", ta[0], src_f)
        add("RtgTierALive", ta[1], src_f)
        add("RtgTierACheaper", ta[2], src_f)
        add("RtgTierATie", ta[3], src_f)
        add("RtgTierALoses", ta[4], src_f)
        add("RtgTierAMuted", ta[5], src_f)
        bv = fig["tallies"]["bayes_vulnerability"]
        add("RtgBayesLoss", sum(v[2] for v in bv.values()), src_f)
        add("RtgBayesCells", sum(sum(v) for v in bv.values()), src_f)
        cost = fig["tallies"]["cost"]
        add("RtgSweepCells", sum(sum(v) for v in cost.values()), src_f)

    # ---------------------------------------------------------------- token-level DP (the text baseline)
    # Prefer the configuration-named artifact; the bare name is what the first version wrote.
    dpt = load("e1/dp_text.r1-build.json", required=False)
    if dpt:
        src_d = "e1/dp_text.r1-build.json"
        add("RtgDpTextSpans", f"{dpt['spans']:,}", src_d)
        add("RtgDpTextDocs", dpt["documents"], src_d)
        rows = []
        for e, v in dpt["by_eps"].items():
            changed = v.get("changed", v["spans"] - v["identity"])
            if changed >= 30 and v["entail_rate_when_changed"] is not None:
                rows.append((float(e), v["entail_rate_when_changed"], v["identity_rate"]))
        rows.sort()
        lo = min(r[1] for r in rows); hi = max(r[1] for r in rows)
        add("RtgDpTextChangedLo", f"{100 * lo:.1f}", src_d)
        add("RtgDpTextChangedHi", f"{100 * hi:.1f}", src_d)
        add("RtgDpTextEpsLo", f"{rows[0][0]:g}", src_d)
        add("RtgDpTextEpsHi", f"{rows[-1][0]:g}", src_d)
        # the identity rate at the largest eps that still changed enough spans to read
        add("RtgDpTextIdentityHi", f"{100 * rows[-1][2]:.1f}", src_d)

    # Out of sample: the same sanitizer on the held-out split.
    dpp = load("e1/dp_text.r1-pool.json", required=False)
    if dpp:
        src_p = "e1/dp_text.r1-pool.json"
        okp = [v["entail_rate_when_changed"] for v in dpp["by_eps"].values()
               if v.get("changed", v["spans"] - v["identity"]) >= 30
               and v["entail_rate_when_changed"] is not None]
        add("RtgDpTextPoolDocs", dpp["documents"], src_p)
        add("RtgDpTextPoolSpans", f"{dpp['spans']:,}", src_p)
        add("RtgDpTextPoolChangedHi", f"{100 * max(okp):.1f}", src_p)

    # The CusText reading: candidates restricted to the K nearest values.  Quoted as a MAXIMUM over eps,
    # not a min-max range: the range mixes the private regime (small eps) with the near-identity one
    # (large eps, a few hundred spans changed), and the claim the paper makes is about the best case.
    for k in (5, 20):
        dk = load(f"e1/dp_text.r1-build.top{k}.json", required=False)
        if not dk:
            continue
        src_k = f"e1/dp_text.r1-build.top{k}.json"
        ok = [(float(e), v["entail_rate_when_changed"]) for e, v in dk["by_eps"].items()
              if v.get("changed", v["spans"] - v["identity"]) >= 30
              and v["entail_rate_when_changed"] is not None]
        # texname() spells digits one at a time, so Top20 became TopTwoZero and the paper's
        # \RtgDpTextTopTwentyChangedHi was undefined -- a build failure, not a typo in the prose.
        w = "Top" + {5: "Five", 10: "Ten", 20: "Twenty", 50: "Fifty"}.get(k, texname(str(k)))
        add(f"RtgDpText{w}ChangedHi", f"{100 * max(r for _e, r in ok):.1f}", src_k)
        add(f"RtgDpText{w}FalseLo", f"{100 * (1 - max(r for _e, r in ok)):.0f}", src_k)
        # K itself, read from the run rather than from the file name, so the "K closest values" the
        # paper quotes is the K the sanitizer actually used.
        if dk.get("topk") != k:
            raise SystemExit(f"[paper_macros] {src_k} says topk={dk.get('topk')!r}, not {k}")
        add(f"RtgDpText{w}K", dk["topk"], src_k)

    # ---------------------------------------------------------------- what transfers (pool shift)
    ps = load("norm/pool_shift.json", required=False)
    if ps:
        src_s = "norm/pool_shift.json"
        add("RtgShiftComparable", len(ps["comparable"]), src_s)
        add("RtgShiftDeltaBound", f"{ps['delta_mech_bound_over_comparable']:.3f}", src_s)
        add("RtgShiftBoundFamily", ps["delta_mech_bound_at"]["family"], src_s)
        add("RtgShiftOovThreshold", f"{ps['oov_move_threshold']:.2f}", src_s)
        add("RtgShiftEnteredAbove", f"{ps['entered_above_total']:,}", src_s)
        add("RtgShiftNotComparable", ", ".join(ps["not_comparable"]), src_s)

    # ---------------------------------------------------------------- the LLM anonymizer
    # One set of macro names whichever artifact exists, so the paper's text does not have to change
    # when the pilot is replaced by the full run; \RtgAnonScope says which it is.
    for tag, scope in (("r1-build", "all of the development split"),
                       ("r1-build.n60", "a 60-document pilot")):
        an = load(f"e1/llm_anon.{tag}.json", required=False)
        if not an:
            continue
        src_a = f"e1/llm_anon.{tag}.json"
        add("RtgAnonScope", scope, src_a)
        add("RtgAnonEntail", f"{100 * an['entail_rate']:.1f}", src_a)
        add("RtgAnonFalse", f"{100 * (1 - an['entail_rate']):.1f}", src_a)
        add("RtgAnonUnchanged", f"{100 * an['unchanged_rate']:.1f}", src_a)
        add("RtgAnonRecovery", f"{100 * an['surface_recovery']:.1f}", src_a)
        add("RtgAnonSentences", f"{an['sentences']:,}", src_a)
        add("RtgAnonSpans", f"{an['spans']:,}", src_a)
        add("RtgAnonDocs", an["documents"], src_a)
        worst = max(an["per_family"].items(), key=lambda kv: kv[1]["recovered"] / max(kv[1]["spans"], 1))
        add("RtgAnonWorstFamily", worst[0], src_a)
        add("RtgAnonWorstRecovery", f"{100 * worst[1]['recovered'] / worst[1]['spans']:.1f}", src_a)
        break                                   # the full run wins over the pilot when both exist

    # the same anonymizer on the held-out split, so the main table can compare held-out with held-out
    anp = load("e1/llm_anon.r1-pool.json", required=False)
    if anp:
        src_ap = "e1/llm_anon.r1-pool.json"
        add("RtgAnonPoolEntail", f"{100 * anp['entail_rate']:.1f}", src_ap)
        add("RtgAnonPoolRecovery", f"{100 * anp['surface_recovery']:.1f}", src_ap)
        add("RtgAnonPoolSentences", f"{anp['sentences']:,}", src_ap)
        add("RtgAnonPoolSpans", f"{anp['spans']:,}", src_ap)
        add("RtgAnonPoolDocs", anp["documents"], src_ap)
        w_ = max(anp["per_family"].items(), key=lambda kv: kv[1]["recovered"] / max(kv[1]["spans"], 1))
        add("RtgAnonPoolWorstFamily", w_[0], src_ap)
        add("RtgAnonPoolWorstRecovery", f"{100 * w_[1]['recovered'] / w_[1]['spans']:.1f}", src_ap)

    # ------------------------------------------------- the independent truth judge (experiments/truth_audit.py)
    # One judge, one sampling scheme, every method: the "output true" column of Table 1b used to mix a
    # gate rate for RTG with an entailment rate for the anonymizer, and claimed 100% for RTG "by design",
    # which an audit disproved on 2026-11-16.  These are measured, with a binomial interval.
    ta = load("e1/truth_audit.r1-pool.json", required=False)
    if ta:
        src_t = "e1/truth_audit.r1-pool.json"
        add("RtgTruthJudge", ta["judge"], src_t)
        add("RtgTruthLam", ta["lam"], src_t)
        for _k, _name in (("rtg", "Rtg"), ("dp1", "DpOne"), ("dp10", "DpTen"), ("llm", "Llm"),
                          ("intact", "Intact")):
            _tm = ta["by_method"].get(_k)
            if not _tm:
                continue
            add(f"RtgTruth{_name}", f"{100 * _tm['judge_true']:.1f}", src_t)
            add(f"RtgTruth{_name}Lo", f"{100 * _tm['lo']:.1f}", src_t)
            add(f"RtgTruth{_name}Hi", f"{100 * _tm['hi']:.1f}", src_t)
            add(f"RtgTruth{_name}N", f"{_tm['n']:,}", src_t)
        _tr = ta["by_method"].get("rtg")
        if _tr:
            add("RtgTruthGate", f"{100 * _tr['gate_true']:.1f}", src_t)
            add("RtgTruthAgree", f"{100 * _tr['agreement']:.1f}", src_t)
            add("RtgTruthGatePassedFalse", f"{_tr['judge_false_gate_passed']:,}", src_t)

    # ------------------------------------------- what a reader still learns (experiments/utility_qa.py)
    # The limitation "we did not measure downstream utility" was true until 2026-11-17.  The number that
    # matters is not how much a reader still answers -- redaction keeps that too -- but how often a reader
    # is *misled*, which is where a true generalization differs from a replacement.
    uq = load("e1/utility_qa.r1-pool.json", required=False)
    if uq:
        src_u = "e1/utility_qa.r1-pool.json"
        add("RtgUtilDocs", f"{uq['documents']:,}", src_u)
        add("RtgUtilSubstanceQ", uq["n_substance"], src_u)
        add("RtgUtilCoarseQ", uq["n_coarse"], src_u)
        add("RtgUtilReader", uq["models"]["read"], src_u)
        for _k, _name in (("orig", "Orig"), ("top", "Top"), ("rtg", "Rtg"),
                          ("dp1", "DpOne"), ("dp10", "DpTen"), ("llm", "Llm")):
            _uv = uq["by_variant"].get(_k)
            if not _uv:
                continue
            for _field, _suffix in (("substance", "Sub"), ("coarse", "Coarse"),
                                    ("coarse_wrong", "Misled")):
                add(f"RtgUtil{_suffix}{_name}", f"{100 * _uv[_field]['mean']:.1f}", src_u)
                add(f"RtgUtil{_suffix}{_name}Lo", f"{100 * _uv[_field]['lo']:.1f}", src_u)
                add(f"RtgUtil{_suffix}{_name}Hi", f"{100 * _uv[_field]['hi']:.1f}", src_u)

    # ------------------------------------ cost against information at the floor (experiments/max_info.py)
    # The LP minimises cost, and the paper says so; this is how much information that costs.  The search
    # is a heuristic lower bound on the maximum, so the share flatters RTG -- see the script's docstring.
    mi = load("e1/max_info.json", required=False)
    if mi and mi["rows"]:
        src_mi = "e1/max_info.json"
        add("RtgMaxInfoCells", mi["cells"], src_mi)
        add("RtgMaxInfoTied", mi["tied"], src_mi)
        add("RtgMaxInfoBeaten", mi["beaten"], src_mi)
        add("RtgMaxInfoStarts", f"{mi['samples']:,}", src_mi)
        _mb = [r for r in mi["rows"] if r["mi_best"] > r["mi_rtg"] + 1e-9]
        if _mb:
            _w = min(_mb, key=lambda r: r["share"])
            add("RtgMaxInfoWorstShare", f"{100 * _w['share']:.1f}", src_mi)
            add("RtgMaxInfoWorstFamily", _w["family"], src_mi)
            add("RtgMaxInfoWorstBench", _w["benchmark"], src_mi)
            add("RtgMaxInfoWorstMiRtg", f"{_w['mi_rtg']:.3f}", src_mi)
            add("RtgMaxInfoWorstMiBest", f"{_w['mi_best']:.3f}", src_mi)
            add("RtgMaxInfoWorstCostRtg", f"{_w['cost_rtg']:.2f}", src_mi)
            add("RtgMaxInfoWorstCostBest", f"{_w['cost_best']:.2f}", src_mi)
            add("RtgMaxInfoWorstPostRtg", f"{_w['post_rtg']:.2f}", src_mi)
            add("RtgMaxInfoWorstPostBest", f"{_w['post_best']:.2f}", src_mi)
            _med = sorted(r["cost_best"] / r["cost_rtg"] for r in _mb)[len(_mb) // 2]
            add("RtgMaxInfoCostMedian", f"{100 * (_med - 1):.1f}", src_mi)
            add("RtgMaxInfoAllCostlier", "every" if all(
                r["cost_best"] > r["cost_rtg"] - 1e-9 for r in _mb) else "not every", src_mi)
        add("RtgMaxInfoSkipped", ", ".join(f for _b, f, _w2 in mi["skipped"]) or "none", src_mi)

    # --------------------------------------- the prior moves out of sample (experiments/prior_shift.py)
    # rho_min is the mass of the prior's mode, so a prior counted on new documents moves the floor every
    # lattice-level number is defined against.  This is the evidence for relying on a prior-free
    # certificate on text, and it belongs beside that sentence rather than in a footnote.
    ps = load("e1/prior_shift.json", required=False)
    if ps and ps.get("rows"):
        src_ps = "e1/prior_shift.json"
        _live = [r for r in ps["rows"] if "skipped" not in r]
        add("RtgShiftFamilies", len(_live), src_ps)
        add("RtgShiftFeasible", ps["feasible_on_pool"], src_ps)
        add("RtgShiftHeld", ps["bound_held"], src_ps)
        add("RtgShiftInfeasibleN", len(ps["infeasible"]), src_ps)
        add("RtgShiftInfeasible", ", ".join(ps["infeasible"]) or "none", src_ps)
        add("RtgShiftRho", f"{ps['rho']:g}", src_ps)
        _w = max(_live, key=lambda r: r["rho_min_pool"] / max(r["rho_min_build"], 1e-12))
        add("RtgShiftWorstFamily", _w["family"], src_ps)
        add("RtgShiftWorstFactor", f"{_w['rho_min_pool'] / _w['rho_min_build']:.1f}", src_ps)
        add("RtgShiftWorstFrom", f"{_w['rho_min_build']:.2f}", src_ps)
        add("RtgShiftWorstTo", f"{_w['rho_min_pool']:.2f}", src_ps)

    # ---------------------------------------------------------------- the conformal attacker
    cpa = load("e1/conformal_attacker.json", required=False)
    if cpa:
        src_c = "e1/conformal_attacker.json"
        add("RtgCpaAlpha", f"{cpa['alpha']:g}", src_c)
        add("RtgCpaTarget", f"{100 * (1 - cpa['alpha']):.0f}", src_c)
        held = [r for r in cpa["rows"] if r["split"] == cpa["pool"]]
        dev = [r for r in cpa["rows"] if r["split"] == cpa["build"]]
        add("RtgCpaCoverLo", f"{min(r['coverage'] for r in cpa['rows']):.3f}", src_c)
        add("RtgCpaCoverHeldLo", f"{min(r['coverage'] for r in held):.3f}", src_c)
        add("RtgCpaCoverHeldHi", f"{max(r['coverage'] for r in held):.3f}", src_c)
        add("RtgCpaHeldEntities", f"{max(r['entities'] for r in held):,}", src_c)
        by_lam = {r["lam"]: r for r in held}
        for lam, w in ((6, "LamSix"), (8, "LamEight")):
            if lam in by_lam:
                add(f"RtgCpaSet{w}", f"{by_lam[lam]['mean_set']:.0f}", src_c)
                add(f"RtgCpaRelease{w}", f"{by_lam[lam]['release']:.4f}", src_c)

    # ---------------------------------------------------------------- the review of 2026-11-15
    # Results that existed as artifacts but were not in the paper.  Each reads its own artifact; the
    # markdown-only ones are parsed with a pattern that fails loudly if the report's wording changes.
    import re as _re

    def _md(rel, pattern, what):
        p_ = RUNS / rel
        if not p_.exists():
            return None
        mt = _re.search(pattern, p_.read_text(encoding="utf-8"))
        if not mt:
            raise SystemExit(f"[paper_macros] {rel}: could not find {what}; the report's wording changed")
        return mt

    # the four axes of the sweep, win / tie / loss for RTG against Det-OPT at its own posterior
    if fig:
        for axis, w in (("cost", "Cost"), ("suppressed", "Supp"), ("mutual_information", "Mi"),
                        ("bayes_vulnerability", "Bayes")):
            t = [sum(v[i] for v in fig["tallies"][axis].values()) for i in range(3)]
            add(f"RtgSweep{w}Win", t[0], src_f)
            add(f"RtgSweep{w}Tie", t[1], src_f)
            add(f"RtgSweep{w}Loss", t[2], src_f)

    # the bound on the released channel, per (node, value) pair, at the text pipeline's rho
    vr = load("e1/verify_rho.json", required=False)
    if vr:
        src_v = "e1/verify_rho.json"
        at = [r for r in vr["rows"] if abs(r["rho"] - 0.5) < 1e-9]
        for split, w in (("r1-build", "Build"), ("r1-pool", "Pool")):
            rs = [r for r in at if r["render"] == split]
            add(f"RtgVerify{w}Pairs", f"{sum(r['pairs'] for r in rs):,}", src_v)
            add(f"RtgVerify{w}Sig", sum(r["significant"] for r in rs), src_v)
        add("RtgVerifyBuildSigAll", sum(r["significant"] for r in vr["rows"] if r["render"] == "r1-build"),
            src_v)
        bad = sorted({r["family"] for r in at if r["render"] == "r1-pool" and r["significant"]})
        add("RtgVerifyPoolFamilies", ", ".join(bad) if bad else "none", src_v)

    # exact nesting of the release family, per entity
    nest = {sp: load(f"render/{sp}/lambda/monotonicity.json", required=False) for sp in ("r1-build", "r1-pool")}
    if all(nest.values()):
        src_n = "render/*/lambda/monotonicity.json"
        add("RtgNestBuild", f"{nest['r1-build']['nesting_checked']:,}", src_n)
        add("RtgNestPool", f"{nest['r1-pool']['nesting_checked']:,}", src_n)
        add("RtgNestViolations", sum(d["nesting_violations"] for d in nest.values()), src_n)

    # the certificate's bookkeeping: suffix-max repairs, and the alpha rule recomputed
    crc = load("render/r1-build/lambda/crc.release.json", required=False)
    if crc:
        src_r = "render/r1-build/lambda/crc.release.json"
        add("RtgSuffixRaised", crc["entries_raised_by_suffix_max"], src_r)
        add("RtgSuffixEntries", f"{crc['documents'] * len(crc['points']):,}", src_r)
        add("RtgAlphaRuleNow", ", ".join(f"{a:g}" for a in crc["alpha_rule_now"]["grid_from_monotonised"]),
            src_r)
        lams = {int(v["lambda"]) for v in crc["selected_rule_now"].values()}
        if len(lams) != 1:
            raise SystemExit("[paper_macros] the recomputed alpha grid selects different lambdas; "
                             "the sentence that quotes one lambda for all of them is no longer true")
        add("RtgAlphaRuleLambda", lams.pop(), src_r)
    e0 = load("e0_gate.json", required=False)
    if e0:
        worst = max(v for sp in e0["row6"].values() for k, v in sp.items() if k != "L")
        add("RtgOutOfOrderMax", f"{100 * worst:.2f}", "e0_gate.json")

    # the adversaries: who is strong, and what knowing the mechanism does to a language model
    pm, ps_ = load("render/r1-build/p_member.json", required=False), load("render/r1-build/p_member.S.json",
                                                                            required=False)
    if pm and ps_:
        src_p = "render/r1-build/p_member*.json"
        r6p = next(r for r in pm["rows"] if r["lam"] == 6)
        r6s = next(r for r in ps_["rows"] if r["lam"] == 6)
        add("RtgSLamSix", f"{r6s['P_release']:.4f}", src_p)
        # the certified point too: at lambda 8 the open model is the member that sets L, and by a wider
        # margin than at lambda 6, where it and the commercial model at the plain prompt are level
        _r8s = next((r for r in ps_["rows"] if r["lam"] == 8), None)
        if _r8s:
            add("RtgSLamEight", f"{_r8s['P_release']:.4f}", src_p)
        add("RtgPSlotsK", pm["k"], src_p)
        add("RtgPEntities", f"{r6p['entities']:,}", src_p)
    sb = load("render/r1-build/slot_bias.json", required=False)
    if sb:
        add("RtgAllEntitiesLamSix", f"{next(r for r in sb['rows'] if r['lam'] == 6)['entities_all']:,}",
            "render/r1-build/slot_bias.json")
    sc = load("attack/r1-build/score.json", required=False)
    cr = load("attack/r1-build/copy_rate.json", required=False)
    if sc and cr:
        g = sc["gap_at_lam6_paired"]
        add("RtgLadderDocs", g["documents"], "attack/r1-build/score.json")
        for lv, w in (("A0", "Azero"), ("A1", "Aone"), ("A2", "Atwo")):
            add(f"RtgLadder{w}", f"{100 * g['value'][lv]:.1f}", "attack/r1-build/score.json")
            add(f"RtgMode{w}", f"{100 * cr['copy_rate'][lv]:.1f}", "attack/r1-build/copy_rate.json")
        add("RtgModeWrong", f"{100 * cr['mode_wrong_rate']:.1f}", "attack/r1-build/copy_rate.json")
    opt = load("render/r1-build/optimality.json", required=False)
    if opt:
        add("RtgOptCells", opt["cells"], "render/r1-build/optimality.json")
        add("RtgOptDiff", opt["different"], "render/r1-build/optimality.json")

    # the pipeline: scorer, lister, normalizer, gate
    mt = _md("scorer/fresh/report.reason.md", r"κ = ([0-9.]+)\*\* \[([0-9.]+), ([0-9.]+)\]", "kappa")
    if mt:
        add("RtgScorerKappa", mt.group(1), "scorer/fresh/report.reason.md")
        add("RtgScorerKappaLo", mt.group(2), "scorer/fresh/report.reason.md")
        add("RtgScorerKappaHi", mt.group(3), "scorer/fresh/report.reason.md")
    rec = load("lister/r1-build/recall.json", required=False)
    if rec:
        r16 = rec["conf ≥ 1/6"]
        target = ("DATETIME", "LOC", "ORG", "HEALTH", "DEM", "POLITICS", "ETHNIC")
        rates = {f: r16[f][0] / r16[f][1] for f in target}
        lo = min(rates, key=rates.get)
        add("RtgRecallMin", f"{rates[lo]:.2f}", "lister/r1-build/recall.json")
        add("RtgRecallMinFamily", lo, "lister/r1-build/recall.json")
        add("RtgRecallMax", f"{max(rates.values()):.2f}", "lister/r1-build/recall.json")
        for f in target:
            add(f"RtgRecall{texname(f.title())}", f"{rates[f]:.2f}", "lister/r1-build/recall.json")
    mt = _md("norm/r1-build/review_score_pooled.md",
             r"\*\*five value families\*\* \| (\d+) \| ([0-9.]+) \| \[([0-9.]+), ([0-9.]+)\]", "pooled accuracy")
    if mt:
        for k_, i in (("RtgNormTabItems", 1), ("RtgNormTab", 2), ("RtgNormTabLo", 3), ("RtgNormTabHi", 4)):
            add(k_, mt.group(i), "norm/r1-build/review_score_pooled.md")
    for pat, name in ((r"OCCUPATION class = gold DBpedia l3 \| \d+ \| ([0-9.]+)", "RtgNormDbOcc"),
                      (r"CITIZENSHIP candidate = gold citizenship \| \d+ \| ([0-9.]+)", "RtgNormDbCit"),
                      (r"BIRTHPLACE candidate in the gold birthplace's country \| \d+ \| ([0-9.]+)", "RtgNormDbBirth")):
        mt = _md("norm/r2-build/normalize_eval.md", pat, name)
        if mt:
            add(name, mt.group(1), "norm/r2-build/normalize_eval.md")
    gc_p = RUNS / "render/r1-build/gate_control.jsonl"
    if gc_p.exists():
        cases = [json.loads(l_) for l_ in gc_p.read_text(encoding="utf-8").splitlines() if l_.strip()]
        by = {}
        for c in cases:
            by.setdefault(c["kind"], []).append(c["rejected"])
        mech = [x for k_ in ("other_fam", "harmful", "contradict") for x in by.get(k_, [])]
        src_g = "render/r1-build/gate_control.jsonl"
        add("RtgGateMechCaught", sum(mech), src_g)
        add("RtgGateMechTotal", len(mech), src_g)
        add("RtgGateHarmful", f"{100 * sum(by['harmful']) / len(by['harmful']):.0f}", src_g)
        add("RtgGateTruncSlipped", sum(not x for x in by["truncate"]), src_g)
        add("RtgGateTruncTotal", len(by["truncate"]), src_g)
        add("RtgGateFalseReject", f"{100 * sum(by['released']) / len(by['released']):.0f}", src_g)
        add("RtgGateKindN", len(by["harmful"]), src_g)

    # the band of rho where every deterministic mechanism is silent and RTG is not
    dz = []
    for tag, lab in (("", "TAB"), ("_adult", "Adult"), ("_r2", "DB-Bio")):
        d_ = load(f"e1/determinism_collapse{tag}.json", required=False)
        if d_:
            # a family where neither class is ever informative (DB-Bio SEX) is excluded by the same
            # structural test as everywhere else in the paper, not counted as a band of width zero
            dz += [(lab, r) for r in d_ if r["room_rtg"] is not None]
    if dz:
        src_d = "e1/determinism_collapse*.json"
        rtg0 = [x for x in dz if x[1]["room_rtg"] == 0.0]
        wid = [x for x in dz if x[1]["width_room"] is not None and x[1]["width_room"] > 0]
        add("RtgDeadFamilies", len(dz), src_d)
        add("RtgDeadRtgAtFloor", len(rtg0), src_d)
        add("RtgDeadPositive", len(wid), src_d)
        if wid:
            big_ = max(wid, key=lambda x: x[1]["width_room"])
            add("RtgDeadMaxWidth", f"{big_[1]['width_room']:.3f}", src_d)
            add("RtgDeadMaxFamily", f"{big_[1]['family'].lower()} on {big_[0]}", src_d)

    # one attacker, one protocol, every method (experiments/attr_attack.py)
    aa = load("e1/attr_attack.r1-pool.json", required=False)
    if aa:
        src_aa = "e1/attr_attack.r1-pool.json"
        add("RtgAttrDocs", aa["documents"], src_aa)
        add("RtgAttrTargets", f"{aa['targets']:,}", src_aa)
        add("RtgAttrLam", aa["lam"], src_aa)
        # intact joined this attacker's row on 2026-12-03, once the multi-GPU server could be made to
        # run at all; before that it was scored by the paid attacker only.  Keyed off the artifact, so
        # neither a missing nor a present row needs an edit here.
        names = {"top": "Top", "rtg": "Rtg", "dp1": "DpOne", "dp10": "DpTen", "llm": "Llm",
                 "intact": "Intact"}
        names = {k: v for k, v in names.items() if k in aa["by_variant"]}
        for var, w in names.items():
            v = aa["by_variant"][var]
            add(f"RtgAttr{w}", f"{v['loss']:.4f}", src_aa)
            add(f"RtgAttr{w}Lo", f"{v['lo']:.4f}", src_aa)
            add(f"RtgAttr{w}Hi", f"{v['hi']:.4f}", src_aa)
            add(f"RtgAttr{w}Unplaced", f"{v['guesses_unplaced']:,}", src_aa)
        add("RtgAttrTopExact", f"{100 * aa['by_variant']['top']['exact']:.1f}", src_aa)
        # the ranking the paper states, derived rather than typed: a reordering must change the sentence
        _base1 = [v for v in ("dp1", "dp10", "llm", "intact") if v in aa["by_variant"]]
        order = sorted(["rtg"] + _base1, key=lambda v: aa["by_variant"][v]["loss"])
        add("RtgAttrBest", {"rtg": "RTG", "dp1": "token-level DP at $\\varepsilon=1$",
                            "dp10": "token-level DP at $\\varepsilon=10$",
                            "llm": "the language-model anonymizer",
                            "intact": "LLM-chosen truthful generalization"}[order[0]], src_aa)
        # whether RTG's interval is below each baseline's, so the text cannot claim more than it shows
        r = aa["by_variant"]["rtg"]
        sep = [v for v in _base1 if r["hi"] < aa["by_variant"][v]["lo"]]
        add("RtgAttrSeparated", len(sep), src_aa)
        add("RtgAttrBaselines", len(_base1), src_aa)
        if "intact" in aa["by_variant"]:
            add("RtgAttrIntactRatio",
                f"{aa['by_variant']['intact']['loss'] / r['loss']:.1f}", src_aa)
            add("RtgAttrIntactExact",
                f"{100 * aa['by_variant']['intact']['exact']:.1f}", src_aa)
        # does the worst baseline agree between the attackers?  The text names it, so it must be derived.
        _w1 = max(_base1, key=lambda v: aa["by_variant"][v]["loss"])
        add("RtgAttrWorst", {"dp1": "token-level DP at $\\varepsilon=1$",
                             "dp10": "token-level DP at $\\varepsilon=10$",
                             "llm": "the language-model anonymizer",
                             "intact": "LLM-chosen truthful generalization"}[_w1], src_aa)

    # the second attacker, a different model family, asked exactly the same questions
    aa2 = load("e1/attr_attack.r1-pool.gpt-4o-mini-2024-07-18.json", required=False)
    if aa2:
        src_a2 = "e1/attr_attack.r1-pool.gpt-4o-mini-2024-07-18.json"
        # The INTACT-style baseline was scored by this attacker alone until 2026-12-03, because the
        # open-weight server would not run on more than one card
        # (runs/rtg/e1/WHY_THE_LOCAL_ATTACKER_WAS_MISSING_ITS_INTACT_ROW.md).  Both cover it now, but
        # the row is still taken from the artifact rather than assumed, and the count of variants each
        # attacker scored is itself a macro, so the text can never imply a coverage it does not have.
        pairs2 = [("rtg", "Rtg"), ("dp1", "DpOne"), ("dp10", "DpTen"), ("llm", "Llm")]
        if "intact" in aa2["by_variant"]:
            pairs2.append(("intact", "Intact"))
        for var, w in pairs2:
            v = aa2["by_variant"][var]
            add(f"RtgAttrTwo{w}", f"{v['loss']:.4f}", src_a2)
            add(f"RtgAttrTwo{w}Lo", f"{v['lo']:.4f}", src_a2)
            add(f"RtgAttrTwo{w}Hi", f"{v['hi']:.4f}", src_a2)
            add(f"RtgAttrTwo{w}Unplaced", f"{v['guesses_unplaced']:,}", src_a2)
            add(f"RtgAttrTwo{w}Exact", f"{100 * v['exact']:.1f}", src_a2)
        add("RtgAttrTwoVariants", len(aa2["by_variant"]), src_a2)
        add("RtgAttrOneVariants", len(aa["by_variant"]) if aa else 0, src_a2)
        base2 = [v for _v, _w in pairs2 for v in (_v,) if v != "rtg"]
        r2 = aa2["by_variant"]["rtg"]
        sep2 = [v for v in base2 if r2["hi"] < aa2["by_variant"][v]["lo"]]
        add("RtgAttrTwoSeparated", len(sep2), src_a2)
        add("RtgAttrTwoBaselines", len(base2), src_a2)
        # The worst baseline by name, derived: if a reordering ever makes the anonymizer worse than the
        # INTACT-style one, the sentence that names it changes with the data instead of going stale.
        worst = max(base2, key=lambda v: aa2["by_variant"][v]["loss"])
        add("RtgAttrTwoWorst", {"dp1": "token-level DP at $\\varepsilon=1$",
                                "dp10": "token-level DP at $\\varepsilon=10$",
                                "llm": "the language-model anonymizer",
                                "intact": "LLM-chosen truthful generalization"}[worst], src_a2)
        if "intact" in aa2["by_variant"]:
            i2 = aa2["by_variant"]["intact"]
            add("RtgAttrTwoIntactRatio", f"{i2['loss'] / r2['loss']:.1f}", src_a2)
        # whether the two attackers agree on the ordering, so the paper cannot claim they do if they do not
        # Only the variants both attackers scored can be compared for agreement.
        shared = [v for v in ("rtg", "dp1", "dp10", "llm") if aa and v in aa["by_variant"]]
        order = lambda d: sorted(shared, key=lambda v: d["by_variant"][v]["loss"])
        add("RtgAttrAgree", "yes" if order(aa) == order(aa2) else "no", src_a2)
        # How far apart the two attackers are on each baseline.  The appendix once said the commercial
        # attacker recovers "less from the sanitizer at both epsilon"; at 780 documents that held at
        # eps=1 and reversed by 0.0006 at eps=10, so the sentence is now written from these.
        if aa:
            _gap = {v: aa2["by_variant"][v]["loss"] - aa["by_variant"][v]["loss"]
                    for v in ("rtg", "dp1", "dp10", "llm", "intact")
                    if v in aa["by_variant"] and v in aa2["by_variant"]}
            _san = [abs(_gap[v]) for v in ("dp1", "dp10") if v in _gap]
            if _san:
                add("RtgAttrSanGapMax", f"{max(_san):.4f}", src_a2)
            _rw = [_gap[v] for v in ("llm", "intact") if v in _gap]
            if _rw:
                add("RtgAttrRewriteGapMin", f"{min(_rw):.4f}", src_a2)
        add("RtgAttrTwoLowest", {"rtg": "RTG", "dp1": "token-level DP", "dp10": "token-level DP",
                                 "llm": "the anonymizer"}[order(aa2)[0]], src_a2)

    # do the versions the shared attacker reads hide the same non-protected detail?
    # (experiments/variant_fairness.py).  The appendix used to assert they do; these macros are the
    # measurement behind the weaker claim it makes now.
    vf = load("e1/variant_fairness.r1-pool.json", required=False)
    if vf:
        src_vf = "e1/variant_fairness.r1-pool.json"
        add("RtgFairSpans", f"{vf['spans']['roles']:,}", src_vf)
        # count and share for every version, so the appendix table is macros throughout and the text
        # can say the residual is small in absolute terms and not only relative to RTG's
        for var, w in (("top", "Top"), ("rtg", "Rtg"), ("dp1", "DpOne"), ("dp10", "DpTen"),
                       ("llm", "Llm"), ("intact", "Intact")):
            if var in vf["by_variant"]["roles"]:
                n = vf["by_variant"]["roles"][var]
                add(f"RtgFair{w}", f"{n:,}", src_vf)
                add(f"RtgFair{w}Pct", f"{100 * n / vf['spans']['roles']:.1f}", src_vf)
        add("RtgFairRatio", f"{vf['ratio_llm_over_rtg']['roles']:.2f}", src_vf)

    # what truthfulness costs, against an untruthful witness (experiments/truthfulness_price.py)
    tpj = load("e1/truthfulness_price.json", required=False)
    if tpj:
        src_tp = "e1/truthfulness_price.json"
        add("RtgPriceCells", tpj["n_cells"], src_tp)
        add("RtgPriceKrrFree", tpj["n_krr_zero_cost"], src_tp)
        add("RtgPriceKrrMoreInfo", tpj["n_krr_more_info"], src_tp)
        add("RtgPriceRtgMoreInfo", tpj["n_cells"] - tpj["n_krr_more_info"], src_tp)
        import statistics as _st
        rat = [r["rtg_mi"] / r["krr_mi"] for r in tpj["rows"]
               if r.get("krr_mi") and r["krr_mi"] > 1e-6 and r.get("rtg_mi") is not None]
        add("RtgPriceInfoRatio", f"{_st.median(rat):.2f}" if rat else "--", src_tp)
        add("RtgPriceKrrInfeasible", sum(1 for r in tpj["rows"] if r.get("krr_mi") is None), src_tp)

    # corpora, splits and coverage (experiments/corpus_stats.py).  The first question anyone asked of
    # this paper was whether the text results cover all of the held-out split; they do not, and the
    # parts are macros so the answer cannot drift out of the prose.
    cp = load("e1/corpus_stats.json", required=False)
    if cp:
        src_cp = "e1/corpus_stats.json"
        add("RtgPoolRendered", f"{cp['pool_rendered']:,}", src_cp)
        add("RtgPoolScored", f"{cp['pool_scored']:,}", src_cp)
        add("RtgPoolUnscored", f"{cp['pool_unscored']:,}", src_cp)
        add("RtgPoolDropped", cp["pool_dropped_incomplete"], src_cp)
        add("RtgAdultRows", f"{cp['adult_rows']:,}", src_cp)
        add("RtgAdultFamilies", cp["adult_families"], src_cp)
        add("RtgTabFamilies", cp["tab_families"], src_cp)
        tv = cp["tab_family_values"]
        big = max(tv, key=lambda k: tv[k])
        small = min(tv, key=lambda k: tv[k])
        add("RtgTabBiggestFamily", big, src_cp)
        add("RtgTabBiggestValues", f"{tv[big]:,}", src_cp)
        add("RtgTabSmallestFamily", small, src_cp)
        add("RtgTabSmallestValues", f"{tv[small]:,}", src_cp)
        av = cp["adult_family_values"]
        abig = max(av, key=lambda k: av[k])
        add("RtgAdultBiggestFamily", abig, src_cp)
        add("RtgAdultBiggestValues", f"{av[abig]:,}", src_cp)

    # what the INTACT-style baseline left in the text (experiments/intact_specificity.py)
    sp = load("e1/intact_specificity.json", required=False)
    if sp:
        src_sp = "e1/intact_specificity.json"
        add("RtgIntactSpans", f"{sp['spans']:,}", src_sp)
        add("RtgIntactFallback", f"{sp['pct_fallback']:.1f}", src_sp)
        add("RtgIntactKeepsId", f"{sp['pct_identifying']:.1f}", src_sp)
        add("RtgIntactKeepsAny", f"{sp['pct_loose']:.1f}", src_sp)
        add("RtgIntactNoOp", f"{sp['pct_no_op']:.1f}", src_sp)
        worst = max(sp["per_family"].items(),
                    key=lambda kv: (kv[1].get("identifying", 0) / kv[1]["generalized"]
                                    if kv[1].get("generalized") else 0))
        add("RtgIntactWorstFamily", worst[0], src_sp)
        add("RtgIntactWorstPct",
            f"{100 * worst[1]['identifying'] / worst[1]['generalized']:.1f}", src_sp)

    # C-sanitized, the one published formal model for our objects (experiments/csanitized.py)
    cs = load("e1/csanitized.json", required=False)
    if cs:
        src_cs = "e1/csanitized.json"
        add("RtgCsanSettings", f"{cs['n_sweep']:,}", src_cs)
        add("RtgCsanAbovePrior", f"{cs['n_above_prior']:,}", src_cs)
        add("RtgCsanCells", cs["n_matched"], src_cs)
        add("RtgCsanRtgCheaper", cs["n_rtg_cheaper"], src_cs)
        add("RtgCsanRatio", f"{cs['median_cost_ratio']:.2f}", src_cs)
        add("RtgCsanFloorCells", cs["n_at_floor"], src_cs)
        add("RtgCsanFloorOnlyTop", cs["n_floor_only_top"], src_cs)
        # The single worst certified setting, derived rather than named, so the text cannot go stale if
        # the sweep reorders.  "Worst" is the largest *gap* between the certified posterior and the
        # prior's mode, not the largest posterior: a family whose prior mode is already 0.91 reaching
        # 1.00 says little, while one at 0.09 reaching 1.00 is the whole point.  Ties go to the
        # tightest threshold, which is the least favourable reading for us.
        _live = [r for r in cs["sweep"]
                 if r["posterior_above_prior"] and not r["releases_only_top"]]
        if _live:
            _w = min(_live, key=lambda r: (-(r["posterior"] - r["rho_min"]), r["alpha"]))
            add("RtgCsanWorstBench", _w["benchmark"], src_cs)
            add("RtgCsanWorstFamily", _w["family"].lower(), src_cs)
            add("RtgCsanWorstAlpha", f"{_w['alpha']:.2f}", src_cs)
            add("RtgCsanWorstPost", f"{_w['posterior']:.2f}", src_cs)
            add("RtgCsanWorstPrior", f"{_w['rho_min']:.2f}", src_cs)
            # and the tightest threshold at which that family is already above its prior mode, which
            # shows the failure is not an artefact of a loose bound
            _same = [r for r in _live if r["benchmark"] == _w["benchmark"]
                     and r["family"] == _w["family"]]
            _t = min(_same, key=lambda r: r["alpha"])
            add("RtgCsanTightAlpha", f"{_t['alpha']:.2f}", src_cs)
            add("RtgCsanTightPost", f"{_t['posterior']:.2f}", src_cs)
        # at the floor, how often RTG is strictly cheaper than a mechanism that can only say the root
        fl = [m for m in cs["matched"] if abs(m["rho"] - m["rho_min"]) < 1e-12
              and m["csan_cost"] is not None and m["rtg_floor_cost"] is not None]
        add("RtgCsanFloorRtgCheaper", sum(1 for m in fl
                                          if m["rtg_floor_cost"] < m["csan_cost"] - 1e-9), src_cs)

    # the privacy-utility frontier: information released as the vulnerability cap loosens
    fv = load("e1/frontier_v.json", required=False)
    if fv:
        src_fv = "e1/frontier_v.json"
        for b, w in (("TAB", "Tab"), ("Adult", "Adult"), ("DB-Bio", "RTwo")):
            sb = fv["summary"].get(b)
            if not sb:
                continue
            at0 = sb["0.0"]
            add(f"RtgFrontFloor{w}", f"{100 * at0['rtg']:.0f}", src_fv)
            add(f"RtgFrontFams{w}", at0["families"], src_fv)
            # the floor separation must be exact, or the sentence that says "the others release nothing" lies
            if at0["det"] > 1e-6 or at0["em"] > 1e-6:
                raise SystemExit(f"[paper_macros] {b}: a baseline releases information at the floor in "
                                 f"frontier_v.json, contradicting Theorem 1 / Corollary 1; check the sweep")
        allb = [fv["summary"][b]["0.0"]["rtg"] for b in ("TAB", "Adult", "DB-Bio") if b in fv["summary"]]
        add("RtgFrontFloorLo", f"{100 * min(allb):.0f}", src_fv)
        add("RtgFrontFloorHi", f"{100 * max(allb):.0f}", src_fv)
        # RTG never below Det-OPT on the averaged curves, checked rather than asserted in prose
        worse = [(b, t) for b, sb in fv["summary"].items() for t, v in sb.items() if v["rtg"] < v["det"] - 1e-9]
        add("RtgFrontRtgBelowDet", len(worse), src_fv)
        gaps = [100 * (v["det"] - v["rtg"]) for sb in fv["summary"].values() for v in sb.values()]
        add("RtgFrontMaxGap", f"{max(0.0, max(gaps)):.1f}", src_fv)
        lo_t = min((float(t) for b_, t in worse), default=None)
        add("RtgFrontWorstFrom", "none" if lo_t is None else f"{lo_t:g}", src_fv)
        add("RtgFrontSkipped", ", ".join(f"{f}" for _b, f, _w in fv["dropped"]), src_fv)

    # ---------------------------------------------------------------- the main comparison table
    # Per-benchmark counts for every baseline, so the main table can put the methods side by side.
    em = load("e1/exp_mech.json", required=False)
    if em:
        for bench, w in (("TAB", "Tab"), ("Adult", "Adult"), ("R2", "RTwo")):
            rs = [r for r in em["rows"] if r["benchmark"] == bench]
            silent = sum(1 for r in rs if r["baseline"]["is_top_only"] and r["rtg_ok"] and r["rtg_mi"] > 1e-6)
            add(f"RtgEmSilent{w}", silent, "e1/exp_mech.json")
            add(f"RtgEmCells{w}", len(rs), "e1/exp_mech.json")
    if fig:
        for bench, w in (("tab", "Tab"), ("adult", "Adult"), ("r2", "RTwo")):
            t = fig["tier_a"][bench]          # (certified, live, cheaper, tie, loses, muted)
            add(f"RtgClassicalLive{w}", t[1], src_f)
            add(f"RtgClassicalSilent{w}", t[5], src_f)

    # information released, baseline -> RTG under the same bound, paired cell by cell.  Mutual
    # information is not what the LP optimizes, so unlike cost this comparison is not won by design.
    import statistics as _st
    benches = (("TAB", "", "Tab", "TAB"), ("Adult", "_adult", "Adult", "Adult"), ("DB-Bio", "_r2", "RTwo", "R2"))
    for _lab, suf, w, emkey in benches:
        g_ = load(f"e1/rtg_gains{suf}.json", required=False)
        t_ = load(f"e1/tier_a{suf}.json", required=False)
        pairs = {}
        if g_:
            pairs["Det"] = ([(r["det"]["mutual_information"], r["rtg"]["mutual_information"]) for r in g_],
                            [(r["det"]["suppressed"], r["rtg"]["suppressed"]) for r in g_], f"e1/rtg_gains{suf}.json")
        if t_:
            live_ = [r for r in t_ if r.get("certified") and not r.get("vacuous") and r.get("posterior", 1) < 1]
            pairs["Class"] = ([(r["base_mi"], r["rtg_mi"]) for r in live_],
                              [(r["base_suppressed"], r["rtg_suppressed"]) for r in live_], f"e1/tier_a{suf}.json")
        if em:
            rs_ = [r for r in em["rows"] if r["benchmark"] == emkey]
            pairs["Em"] = ([(r["baseline"]["mi"], r["rtg_mi"]) for r in rs_], None, "e1/exp_mech.json")
        for meth, (mi, sup, src_) in pairs.items():
            add(f"RtgMi{meth}{w}", f"{_st.mean(a for a, _b in mi):.2f}", src_)
            add(f"RtgMi{meth}Rtg{w}", f"{_st.mean(b for _a, b in mi):.2f}", src_)
            add(f"RtgMi{meth}More{w}", sum(b > a + 1e-9 for a, b in mi), src_)
            add(f"RtgMi{meth}Less{w}", sum(b < a - 1e-9 for a, b in mi), src_)
            add(f"RtgMi{meth}Cells{w}", len(mi), src_)
            if sup:
                add(f"RtgTop{meth}{w}", f"{100 * _st.mean(a for a, _b in sup):.1f}", src_)
                add(f"RtgTop{meth}Rtg{w}", f"{100 * _st.mean(b for _a, b in sup):.1f}", src_)

    # ---------------------------------------------------------------- the split
    pre = load("prereg.json")
    add("RtgBuildDocs", pre["splits"]["build_n"], "prereg.json")
    add("RtgPoolDocs", pre["splits"]["pool_n"], "prereg.json")
    return m, src


def _tex(x) -> str:
    """Escape a value for LaTeX body text: family and node names carry underscores and colons."""
    x = str(x)
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"),
                 ("#", r"\#"), ("$", r"\$")):
        x = x.replace(a, b)
    return x


def _two_up(header_cells, rows, colspec):
    """One tall table as two tabulars side by side.

    A 42-row table does not fit a float in a two-column layout: as a single column it ran off the page
    and left the pages around it two-thirds empty.  Split down the middle it fits one float.
    """
    half = (len(rows) + 1) // 2
    left, right = rows[:half], rows[half:]
    blank = " & ".join([""] * len(header_cells))
    while len(right) < len(left):
        right.append(blank)
    head = " & ".join(header_cells)
    out = [r"\begin{tabular}{@{}" + colspec + r"@{\qquad}" + colspec + r"@{}}", r"\toprule",
           head + " & " + head + r" \\", r"\midrule"]
    for a, b in zip(left, right):
        out.append(a + " & " + b + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def write_tables(out_dir: Path) -> list:
    """Appendix tables as .tex, generated from the artifacts like every number in the paper."""
    written = []

    rt = load("e1/runtime.json", required=False)
    if rt:
        rows = sorted(rt["rows"], key=lambda r: -r["n_pairs"])
        L = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"benchmark & family & $|\mathcal{V}|$ & LP variables & RTG (LP) & Det-OPT (MILP) \\",
             r"\midrule"]
        for r in rows:
            det = r"\emph{skipped}" if r["t_det"] is None else f"{r['t_det']:.2f}\\,s"
            L.append(f"{_tex(SHOW.get(r['benchmark'], r['benchmark']))} & {_tex(r['family'])} & {r['n_values']:,} & "
                     f"{r['n_pairs']:,} & {r['t_lp']:.2f}\\,s & {det} \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (out_dir / "tab_runtime.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        written.append("tab_runtime.tex")

    fi = load("e1/floor_informative.json", required=False)
    if fi:
        L = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"benchmark & family & $|\mathcal{V}|$ & $n^\ast$ & $1/n^\ast$ & informative \\",
             r"\midrule"]
        for t in fi["families"]:
            mine = [r for r in fi["rows"] if r["benchmark"] == t["benchmark"]
                    and r["family"] == t["family"]]
            got = sum(r["informative"] for r in mine)
            L.append(f"{_tex(SHOW.get(t['benchmark'], t['benchmark']))} & {_tex(t['family'])} & {t['n_values']:,} & "
                     f"{t['n_star']} & {t['rho_star']:.4f} & {got}/{len(mine)} \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (out_dir / "tab_threshold.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        written.append("tab_threshold.tex")

    ps = load("norm/pool_shift.json", required=False)
    if ps:
        fams = sorted(ps["oov_share"], key=lambda f: ps["oov_share"][f]["pool"])
        L = [r"\begin{tabular}{llrr}", r"\toprule",
             r"family & value space built from & OOV, development & OOV, held out \\",
             r"\midrule"]
        for f in fams:
            o = ps["oov_share"][f]
            L.append(f"{_tex(f)} & {_tex(ps['lattice_source'].get(f, ''))} & "
                     f"{o['build']:.3f} & {o['pool']:.3f} \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (out_dir / "tab_shift.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        written.append("tab_shift.tex")

    # RTG against Det-OPT per family, at one placement of rho, on all three axes a reader can interpret.
    bench = [("TAB", "e1/rtg_gains.json"), ("Adult", "e1/rtg_gains_adult.json"), ("DB-Bio", "e1/rtg_gains_r2.json")]
    got = [(lab, load(rel, required=False)) for lab, rel in bench]
    if all(g for _l, g in got):
        room = 0.35
        L = [r"\begin{tabular}{llrrcc}", r"\toprule",
             r"benchmark & family & $|\mathcal{V}|$ & cost & released as $\topnode$ & mutual information \\",
             r"\midrule"]
        for lab, rows in got:
            for r in sorted(rows, key=lambda r: r["family"]):
                if abs(r["room"] - room) > 1e-12:
                    continue
                d, g = r["det"], r["rtg"]
                L.append(f"{_tex(lab)} & {_tex(r['family'].lower())} & {r['nvals']:,} & "
                         f"{d['cost']:.2f} $\\to$ {g['cost']:.2f} & "
                         f"{100 * d['suppressed']:.1f}\\% $\\to$ {100 * g['suppressed']:.1f}\\% & "
                         f"{d['mutual_information']:.2f} $\\to$ {g['mutual_information']:.2f} \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (out_dir / "tab_perfamily.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        written.append("tab_perfamily.tex")

    fig = load("paper/figures.json", required=False)
    if fig:
        names = {"cost": "expected cost (lower)", "suppressed": r"share released as $\topnode$ (lower)",
                 "mutual_information": "mutual information (higher)",
                 "bayes_vulnerability": "Bayes vulnerability (lower)"}
        benches = [("tab", "TAB"), ("adult", "Adult"), ("r2", "DB-Bio")]
        L = [r"\begin{tabular}{lcccc}", r"\toprule",
             "axis & " + " & ".join(b for _k, b in benches) + r" & total \\", r"\midrule"]
        for axis, nm in names.items():
            t = fig["tallies"][axis]
            cells = [t[k] for k, _b in benches]
            tot = [sum(c[i] for c in cells) for i in range(3)]
            L.append(nm + " & " + " & ".join("/".join(map(str, c)) for c in cells)
                     + " & " + "/".join(map(str, tot)) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (out_dir / "tab_sweep.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        written.append("tab_sweep.tex")

    # --- appendix tables, one per artifact ----------------------------------------------------
    # Each of these exists because a summary in the body quotes one number from it.  A reader who
    # wants to check that number needs the cells, not the summary.
    aa2 = load("e1/attr_attack.r1-pool.gpt-4o-mini-2024-07-18.json", required=False)
    if aa2:
        names = [("rtg", "RTG"), ("dp1", r"DP $\varepsilon{=}1$"), ("dp10", r"DP $\varepsilon{=}10$"),
                 ("llm", "anonymizer"), ("intact", "INTACT-style")]
        have = [(k, t) for k, t in names if k in aa2["by_variant"]]
        fams = sorted({f for k, _ in have for f in aa2["by_variant"][k].get("by_family", {})})
        L = [r"\begin{tabular}{l" + "r" * len(have) + "}", r"\toprule",
             "family & " + " & ".join(t for _k, t in have) + r" \\", r"\midrule"]
        for f in fams:
            row = [f"{aa2['by_variant'][k]['by_family'].get(f, float('nan')):.3f}" for k, _ in have]
            L.append(f"{f.lower()} & " + " & ".join(row) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (out_dir / "tab_attrfamily.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        written.append("tab_attrfamily.tex")

    # What survives verbatim in the anonymizer's version and not in RTG's.  A reviewer checking the
    # fairness residual of app:fair wants to see the strings, not only the count: most of them are
    # generic legal vocabulary, and the claim that they are rests on being able to read them.
    vfz = load("e1/variant_fairness.r1-pool.json", required=False)
    if vfz and vfz.get("top_survivors"):
        esc = lambda s: s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
        rows = [f"\\emph{{{esc(x['text'][:34])}}} & {x['documents']}"
                for x in vfz["top_survivors"][:24]]
        L = _two_up(["detail", "docs"], rows, "lr")
        (out_dir / "tab_fairsurvivors.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        written.append("tab_fairsurvivors.tex")

    cs = load("e1/csanitized.json", required=False)
    if cs:
        # -log2(1.0) comes back as -0.0 and printed as "-0.00", which reads as a negative number of
        # bits; it is zero.
        g = lambda x, d=2: "--" if x is None else f"{(x + 0.0) if abs(x) > 5e-3 else 0.0:.{d}f}"
        rows = [f"{m['family'].lower()[:6]} & {m['rho']:.2f} & {g(m['csan_alpha'])} & "
                f"{g(m['csan_cost'])} & {g(m['rtg_cost'])} & {g(m['rtg_floor_cost'])}"
                for m in cs["matched"]]
        L = _two_up(["family", r"$\rho$", r"$\alpha$", "C-san", "RTG", "floor"], rows, "lrrrrr")
        (out_dir / "tab_csan.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        written.append("tab_csan.tex")

    tp = load("e1/truthfulness_price.json", required=False)
    if tp:
        g = lambda x, d=2: "--" if x is None else f"{x:.{d}f}"
        rows = [f"{m['family'].lower()[:6]} & {m['rho']:.2f} & {g(m['rtg_cost'])} & {g(m['rtg_mi'])} & "
                f"{g(m['krr_cost'])} & {g(m['krr_mi'])}" for m in tp["rows"]]
        L = _two_up(["family", r"$\rho$", "RTG", r"RTG $I$", "k-RR", r"k-RR $I$"], rows, "lrrrrr")
        (out_dir / "tab_price.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        written.append("tab_price.tex")

    sp = load("e1/intact_specificity.json", required=False)
    if sp:
        L = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"family & spans & fallback & rare token kept & no-op \\", r"\midrule"]
        for f, c in sorted(sp["per_family"].items(), key=lambda kv: -kv[1]["spans"]):
            g = c.get("generalized") or 1
            L.append(f"{f.lower()} & {c['spans']:,} & {100 * c['fallback'] / c['spans']:.1f}\\% & "
                     f"{100 * c['identifying'] / g:.1f}\\% & {100 * c['no_op'] / g:.1f}\\% \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (out_dir / "tab_intactspec.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
        written.append("tab_intactspec.tex")

    return written


def render(m, src):
    L = ["% Generated by experiments/paper_macros.py -- DO NOT EDIT.",
         "% Every number the paper quotes is defined here from the artifact that produced it, because a",
         "% number typed into prose survives the data moving under it.  Run `make macros` to refresh.",
         "%",
         "% Sources:"]
    L += [f"%   runs/rtg/{s}" for s in src]
    L += [""]
    for k in sorted(m):
        L.append(f"\\newcommand{{\\{k}}}{{{m[k]}}}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if the file on disk differs from what the artifacts give")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    m, src = macros()
    text = render(m, src)
    out = Path(args.out)
    if args.check:
        # Every \Rtg... the paper uses must be one we define.  LaTeX would catch it too, but only after
        # a full build, and only by stopping at the first one.
        import re
        used = set()
        for tex in (ROOT / "paper").rglob("*.tex"):
            if "derived" in tex.parts:
                continue
            used |= set(re.findall(r"\\(Rtg[A-Za-z]+)", tex.read_text(encoding="utf-8")))
        missing = sorted(u for u in used if u not in m)
        if missing:
            print(f"[paper_macros] the paper uses {len(missing)} undefined macro(s): "
                  + ", ".join("\\" + x for x in missing))
            sys.exit(1)
        cur = out.read_text(encoding="utf-8") if out.exists() else ""
        if cur != text:
            print(f"[paper_macros] {out} is OUT OF DATE; run: python experiments/paper_macros.py")
            sys.exit(1)
        print(f"[paper_macros] {out} is current ({len(m)} macros)")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    for t in write_tables(out.parent):
        print(f"[paper_macros] wrote table {out.parent / t}")
    print(f"[paper_macros] wrote {len(m)} macros -> {out}")
    for k in sorted(m):
        print(f"  \\{k} = {m[k]}")


if __name__ == "__main__":
    main()
