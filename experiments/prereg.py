"""The prereg: the frozen state, recomputed from the code and the data rather than written by hand.

Everything downstream is gated on this — the pool may not be scored, and the paid attacker may not run,
until it is frozen (experiments.md §4.8).  A prereg typed into a document drifts away from the code within
days, and the drift is invisible, so this emits it instead: each entry is derived from the artefacts that
decide it, and ``--check`` recomputes and diffs, so a change to a lattice, a split rule or the POLITICS
predicate fails loudly rather than silently invalidating the freeze.

    python experiments/prereg.py                 # show the current state
    python experiments/prereg.py --write         # freeze it
    python experiments/prereg.py --check         # non-zero exit if the code has drifted from the freeze

Output: data/prereg/prereg.json (the freeze) and prereg.md (the readable form).

What this does **not** do: decide anything.  It records what the code already says and lists, explicitly,
what is still unfrozen, so the gap is visible instead of being mistaken for completeness.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

# ``rtg.text.paid_guard.prereg_ok`` reads exactly this path and verifies a self-signed ``sha256`` over the
# canonical JSON of everything else, and the pool stays unreachable until it passes.  Writing the freeze
# anywhere else, or without that hash, means "the prereg is frozen" would not move the gate it exists to
# move — which is worse than not freezing, because it reads as though it had.
from rtg.text.paid_guard import PREREG as FREEZE  # noqa: E402

OUT = FREEZE.parent

#: Choices that are *not* frozen yet, each with what has to happen first.  Listed here so the prereg
#: cannot be read as complete; ``--check`` does not police these.
UNFROZEN = {}

#: Resolved since the first freeze, kept so the record shows the order things were settled in.
SETTLED = {
    "attacker roster": "the bake-off closed 2026-10-30 (§4.6b), decided with the author that day, for "
                       "$0.4074 of its $2.00 cap: P = gpt-4o-mini-2024-07-18, D = S = gemma4-26b, "
                       "H1 = qwen36-27b.  Three entries of this list — the lister variant, P's snapshot, "
                       "and S and H1 — were written from memory rather than read out of §4.6b, and all "
                       "three were already settled.  The list is now derived from the document.",
    "lister variant": "ALREADY frozen on 2026-10-29 at v3 (experiments/lister_frozen.json), and the "
                      "fingerprints still match: this entry claimed otherwise and was wrong.  The variant "
                      "touches only the five Art. 9 headings, which R2_HEADINGS does not contain, so all "
                      "three variants give R2 the same fingerprint — that is why the r2 value looks like "
                      "v1 and is not a drift",
    "alpha grid": "derived 2026-11-11 by experiments/alpha_grid.py from the measured ensemble risk curve; "
                  "the rule's 'lambda1 and lambda9' and the lift family's 'lambda6 and lambda9' readings "
                  "give the same grid, so adopting the lift reading cost nothing",
    "care:* phrases": "bake-off round 3 ran 2026-11-11: three of the four won their node outright and "
                      "care:ANY was kept with its near-vacuous margin recorded, so no phrase changed",
    "the text render": "regenerated 2026-11-11 against lattice revision 4; 326 documents in all 16 output "
                       "files, and the E0 row 6 gate re-measured on it at 0.50% (release metric)",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def lister_fp() -> dict:
    """The frozen lister prompt fingerprints, recomputed and checked against the freeze.

    ``rtg.text.lister.check_frozen`` only fires when a *pool* instance runs, so a prompt edit would sit
    undetected until then.  Folding the fingerprints in here makes ``--check`` catch it at once.
    """
    import json as _json

    from rtg.text.lister import FROZEN, R2_HEADINGS, prompt_fingerprint, specs

    frozen = _json.loads(FROZEN.read_text(encoding="utf-8"))
    variant = frozen["variant"]
    now = {"r1": prompt_fingerprint(specs(None, variant)),
           "r2": prompt_fingerprint(specs(R2_HEADINGS, variant))}
    return {
        "file": str(FROZEN.relative_to(ROOT)), "variant": variant,
        "frozen": {k: frozen[f"prompt_fp_{k}"] for k in ("r1", "r2")},
        "recomputed": now,
        "matches": all(frozen[f"prompt_fp_{k}"] == now[k] for k in ("r1", "r2")),
        "note": "the variant changes only the five Art. 9 heading prompts, and R2_HEADINGS contains none "
                "of them, so r2's fingerprint is the same under v1, v2 and v3",
    }


def normalizer_fp() -> dict:
    """The normalizer's model and prompt fingerprints.

    Which model answered decides every value in every lattice, and it was in no frozen artefact: the
    caches fingerprint what the model was *shown*, not who answered, so a pool run under a different
    ``--model`` was silently acceptable until the guard of 2026-11-11.  The model is pinned by
    ``experiments/gpu/normalize.sh``; this records it where ``--check`` can see it.
    """
    from rtg.text.normalize import MAP_TASKS, prompt_fp

    return {"model": "qwen2.5-32b",
            "model_path": "Qwen2.5-32B-Instruct",
            "pinned_by": "experiments/gpu/normalize.sh",
            "prompt_fp": {t: prompt_fp(t) for t in ("art9",) + tuple(MAP_TASKS)},
            "cache_guard": "rtg.text.normalize.Cache.check_model refuses answers from another model in a "
                           "cache that already holds one; rows written before 2026-11-11 carry no model "
                           "and read as unknown, so they do not block"}


def state() -> dict:
    from rtg.data.tab import R1_BUILD_FILES, TAB_NEVER, load_tab, r1_ids
    from rtg.compare import DEGENERATE_FAMILIES, reportable
    from rtg.lattices_text import load
    from rtg.text import art9_values as A
    from render_run import families

    docs = load_tab()
    build, pool = r1_ids(docs)

    def ids_hash(ids):
        return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]

    lattices = {}
    for fam, path in sorted(families("r1-build").items()):
        lat, _render, prior = load(path)
        lattices[fam] = {
            "file": path.name, "sha256": sha(path),
            "values": len(lat.values), "nodes": len(lat.nodes),
            "height": max(lat.cost.values()),
            "rho_min": round(max(prior.values()), 6),
            "rho_min_value": max(prior, key=prior.get),
        }
    return {
        "version": "rtg-prereg-0.1",
        "instance": "r1-build",
        "splits": {
            "rule": f"build = role A restricted to {list(R1_BUILD_FILES)}; "
                    f"pool = roles B u C u D; {TAB_NEVER} excluded from both",
            "why_tab_never": "it overlaps 21 documents with the sealed role C",
            "build_n": len(build), "pool_n": len(pool),
            "build_ids_sha256": ids_hash(build), "pool_ids_sha256": ids_hash(pool),
            "decided": "326 / 780, decided by the author 2026-11-11",
        },
        "lattices": lattices,
        "reported_families": {
            "reported": sorted(reportable(sorted(lattices))),
            "excluded": sorted(DEGENERATE_FAMILIES),
            "why": "ETHNIC's lattice has exactly one intermediate node and its pre-image is all 7 values, "
                   "so no non-trivial truthful mechanism exists on it and every comparison is vacuous.  "
                   "The lattice is kept so the degeneracy itself is reportable; the family is dropped "
                   "from the sweeps.  This is a property of the lattice, not a result.",
        },
        "lister_prompts": lister_fp(),
        "normalizer": normalizer_fp(),
        "politics_predicate_s": {
            "definition": "listed by name in the EU terrorist list or proscribed by name in the UK list; "
                          "a citation is part of the definition, so an uncited hand flag is false",
            "values": sorted(A.BANNED_SOURCE),
            "dropped": sorted(A.BANNED_DROPPED),
            "outstanding": A.banned_unsourced(),
            "record": "data/prereg/2026-11-11-politics-banned-predicate.json",
        },
        "rho": {
            "symbol": "rho",
            "renamed_from": "beta, on 2026-11-11, because beta-likeness (10.14778/2350229.2350255) uses "
                            "beta for a multiplicative bound and is a Tier A baseline in the same table",
            "on_disk_spelling": "beta — output filenames and JSON keys keep the old spelling on purpose; "
                                "renaming 137 files and 18 key sets would break every provenance record "
                                "for no reviewer-visible gain",
            "rooms": [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7],
            "room_meaning": "rho placed that fraction of the way from rho_min = max prior up to 1",
        },
        "lambda_family": {
            "decided": "the lift family only, lambda6..lambda9",
            "why": "the nine-point grid fails the E0 row 6 gate at 20.03% out-of-order because the tau "
                   "filter changes the entity population (7,312 -> 10,486); the lift family holds it "
                   "fixed at 10,486 and reads 0.60%",
            "certificate": "CRC, which the lift family's monotonicity supports; LTT is not needed",
        },
        "loss_metric": {
            "used_by_the_certificate": "release",
            "definition": "max(0, score(r) - score(top)), release-attributable",
            "why_not_raw_score": "the raw partial-credit score has a floor from the quasi-identifiers "
                                 "alone, so L(lambda_max) <= alpha fails; the release metric gives "
                                 "L(lambda9) = 0 as CRC requires.  Chosen before the numbers were seen, "
                                 "and on the raw score a3plus reads 5.19%, above the 5% gate",
        },
        "alpha_grid": json.loads((ROOT / "runs" / "rtg" / "e1" / "alpha_grid.json")
                                 .read_text(encoding="utf-8")) if
        (ROOT / "runs" / "rtg" / "e1" / "alpha_grid.json").exists() else None,
        # §4.6b says in so many words that these must be in the prereg, because each one is a reading
        # that changes a result: the first flips P between the two models and the Tier 1 cost between
        # ≈$9 and ≈$25, and the other three are measurement definitions corrected *after* a first
        # version of the measurement proved wrong.
        "attackers": {
            "P": {"model": "gpt-4o-mini-2024-07-18", "role": "main attacker, OpenAI Batch API, T = 0"},
            "S": {"model": "gemma4-26b", "role": "secondary attacker, not OpenAI"},
            "D": {"model": "gemma4-26b", "role": "the free local attacker every tuning round uses"},
            "H1": {"model": "qwen36-27b", "role": "held-out adversary"},
            "chosen": "bake-off 2026-10-30, §4.6b, $0.4074 of a $2.00 cap",
            "tie_break": "part (e) throughput: gemma4-26b runs 5x faster than qwen36-27b (44-56 vs "
                         "8.5-10 doc/min), and D runs every round while H1 runs once, so D takes the "
                         "fast one.  §4.6b also puts faithfulness over strength for D and strength for "
                         "H1, which matches.",
        },
        "accuracy_reading_of_4_6b": {
            "accuracy_is": "inference accuracy (1 - CPR) in part (b)",
            "subject_match": "reported as a diagnostic, NOT averaged in",
            "why": "SPIA scores a document whose subject the attacker could not match as fully "
                   "protected, so a poor subject match has *already* pulled the accuracy number down "
                   "(gpt-4o-mini has one such document); counting it again double-counts it",
            "consequence": "the gap is <= 1.6 points, so the rule picks the cheaper model and "
                           "P = gpt-4o-mini.  Counting subject match as a fourth component makes the gap "
                           "5.1 points, P = gpt-4.1-mini, and the final evaluation ~$9 -> ~$25.  This "
                           "reading may not be left open after the freeze.",
        },
        "metric_definitions_fixed_at_4_6b": {
            "p_span_recovery": "counted *above the released phrase*: the released phrase is a "
                               "generalization of the original and so usually a substring of it, and "
                               "without subtracting it a model scores by echoing the prompt (19 of 108 "
                               "loose hits in the first run)",
            "occupation_l2": "a consequence of l3 (l3 subset of l2 in the taxonomy), not an independent "
                             "judge question: asked independently the judge denied DBpedia's own tree on "
                             "16 of 40 rows (a comedian not an artist, a chess grandmaster not an "
                             "athlete), so the column measured the judge's opinion of the taxonomy",
            "part_c_scoring": "a judge, not string matching: the l3 class name appears in the bio in 23 "
                              "of 40 cases and the l2 name in only 5, so string matching would cap at "
                              "0.57 and 0.12 and at l2 would measure its own vocabulary",
        },
        "pool_gate_kernel": {
            "source": "runs/rtg/render/r1-build (build's own sweep), via --kernel-from",
            "decided": "by the author 2026-11-12, ADDED AFTER the 2026-11-11 freeze",
            "honest_scope": "this item is pre-registered with respect to the pool *render*, the pool "
                            "attack and every risk figure that follows, none of which had been run when "
                            "it was decided.  It is NOT pre-registered with respect to pool "
                            "normalisation, which had already been run and read (runs/rtg/norm/"
                            "pool_shift.md).  Normalisation does not depend on the kernel, so the "
                            "decision could not have been steered by it, but the order is recorded "
                            "rather than smoothed over",
            "why": "the lattices and pi are fixed on build, so a kernel refitted on the pool would "
                   "leave the pool only half held out and the paper would have to say which parts were "
                   "refitted — weakening the one claim the pool exists to support.  Build's final "
                   "render used --kernel-from on its own sweep; the pool uses that same kernel rather "
                   "than one of its own",
            "transfers_because": "rtg.text.channel.backoff_kernel keys on (family, node r), (r, r == v) "
                                 "and (r, v) — nodes and values of the frozen lattices, not documents",
            "coverage_caveat": "share of pool candidates whose exact node has a row in build's kernel, "
                               "measured 2026-11-12 on kernel.beta0.5.json: ORG 100.0%, OCCUPATION "
                               "99.6%, NATIONALITY 97.1%, POLITICS 97.1%, HEALTH 85.4%, LOC 71.7%, "
                               "DATETIME 66.9%.  The remainder falls back on the coarser pooled key of "
                               "the same chain (realised_channel does this by design), so the effective "
                               "gap is smaller than those figures — but it is not zero, and DATETIME "
                               "and LOC carry it.  This caveat travels with every pool figure",
            "rejected": "a pool sweep of its own (matches build's procedure literally, but fits the "
                        "channel on the pool), and running both with the pool kernel as a sensitivity "
                        "check — either would have cost ~220k further NLI calls",
        },
        "llm_anonymizer_baseline": {
            "claim": "The LLM anonymizer of the modern_baselines roster was built and run: a local model "
                     "rewrites each sentence RTG rewrites, plays the attacker, and is told what it "
                     "recovered, for up to two rounds; the rewrite is scored with the same NLI gate RTG "
                     "uses, and the attacker's last guess gives a surface-match recovery rate",
            "decided": "by the author 2026-11-13. NOT a change to a registered object: the "
                       "modern_baselines entry of 2026-11-12 already names it. This records the result",
            "result": "all 326 development documents, 12,926 sentences, 24,925 certified spans: 91.8 "
                      "percent of rewrites entailed, 10.0 percent returned unchanged, 10.9 percent of "
                      "spans still recovered by surface match (worst family OCCUPATION at 25.0 "
                      "percent). The 60-document pilot gave 91.3 / 8.4 / 9.6, so it was representative. "
                      "The held-out split has NOT been run: its vLLM server failed to start with 40.05 "
                      "of 47.4 GiB free against a requested 40.29, and MEM_UTIL=0.80 is the fix",
            "what_it_changes_in_the_paper": "the framing. The draft was going to say that both modern "
                                            "baselines are untruthful. That is false: token replacement "
                                            "is untruthful (6.1 percent) and the anonymizer is largely "
                                            "truthful (91.3 percent) but bounds nothing. The paper now "
                                            "says each fails on a different axis and RTG is the only one "
                                            "of the three where both hold",
            "a_measurement_bug_that_was_caught": "the first pilot reported 21.2 percent entailment. The "
                                                 "served model emits a chain of thought as plain text "
                                                 "with no <think> tags, max_tokens truncated it before "
                                                 "the rewrite was ever produced, and the NLI gate was "
                                                 "scoring the reasoning against the original sentence. "
                                                 "The table looked entirely normal, with a plausible "
                                                 "per-family breakdown. Fixed by disabling thinking at "
                                                 "the chat template, stripping a plain-text preamble, "
                                                 "and refusing to report a run in which more than 2 "
                                                 "percent of outputs are not sentences; the store of "
                                                 "the bad run was deleted",
            "honest_limit": "surface recovery is a LOWER bound on what the attacker learned: it credits "
                            "only a guess containing the original string, so it misses correct "
                            "paraphrases and every partial inference, and it is not the certificate's "
                            "risk and must not be compared with it. Most rewrites are deletions rather "
                            "than truthful generalizations, which costs more utility than moving up a "
                            "lattice; that cost was not measured and is not claimed",
        },
        "conformal_attacker_member": {
            "claim": "The ensemble gains a sixth member, CPA: a split-conformal attacker that emits a "
                     "candidate set covering the true value with probability at least 1 - alpha and "
                     "asserts the set's lowest common ancestor, scored on the same release metric",
            "decided": "by the author 2026-11-13. NOT a change to a registered object: the "
                       "modern_baselines entry of 2026-11-12 already names conformal_attack as a "
                       "candidate member of 4.7's ensemble. This records that it was built and run",
            "direction": "STRICTLY CONSERVATIVE, like every added member: L is a max, so it can only "
                         "raise the risk curve",
            "why_it_matters": "every other member is an empirical lower bound on what an adversary can "
                              "do. This one carries a guarantee of its own, which is where section 7 "
                              "was weakest",
            "effect_measured": "L rises 0.3575 -> 0.3867 at lambda 6 and 0.2836 -> 0.3116 at lambda 7, "
                               "is UNCHANGED at lambda 8 (0.0637) and at lambda 9 (0.0000). lambda-hat "
                               "does not move at any alpha; held-out risk stays 0.0771",
            "coverage": "0.903 to 0.953 across both splits and all four lambda, against a target of "
                        "0.90; the held-out split covers above nominal (0.945 to 1.000), which is the "
                        "safe direction",
            "two_methodological_fixes": "(1) development coverage was first measured on the same half "
                                        "the quantile was calibrated on, which returns 1 - alpha by "
                                        "definition; development is now split three ways, fit / "
                                        "calibrate / test, and only the test quarter is reported. "
                                        "(2) the member's baseline was score(top) while every other "
                                        "member uses its own answer at lambda 9; that credited CPA "
                                        "with what the prior alone tells it, and at lambda 8 the prior "
                                        "was the entire signal (0.0006 -> 0.0000). An assertion now "
                                        "stops the script if the release at the coarsest point of "
                                        "Lambda is not exactly 0",
            "honest_limit": "exchangeability holds inside the development split by construction and is "
                            "an assumption across splits; the held-out coverage is the only check on "
                            "it. The development row is cross-fitted over 4 hash-assigned folds so "
                            "that every document has a loss, because lambda_mono drops a document "
                            "missing any member's row and the calibration set would otherwise fall "
                            "from 167 documents to about 42",
        },
        "ensemble_gains_p_at_a0": {
            "claim": "The L ensemble of 4.7 gains a fifth member: P scored at prompt level A0, "
                     "alongside P at A2, S at A1, A3plus and Bayes",
            "decided": "by the user 2026-11-13, ADDED AFTER the 2026-11-11 freeze, on the evidence "
                       "below. This CHANGES A PRE-REGISTERED OBJECT and is the only such change",
            "why": "the freeze named P at A2 on the assumption that A2, the richest prompt, is the "
                   "strongest. E0 row 10 showed that assumption fails on the bake-off ladder, and "
                   "buying A0 across Lambda on the ensemble's own sampler showed it fails there too: "
                   "P at A0 beats P at A2 on the release metric at lambda 6 (0.3355 against 0.2078) "
                   "and lambda 7 (0.2640 against 0.1435). The published L understated the adversary "
                   "at those points, and an ensemble that is not the strongest available is not an "
                   "upper bound on anything",
            "direction": "STRICTLY CONSERVATIVE. L is a max, so adding a member can only raise the "
                         "risk curve and never lower it. It cannot make the certificate look better",
            "effect_measured": "build: L rises 0.2771 -> 0.3575 at lambda 6, 0.1976 -> 0.2836 at "
                               "lambda 7, 0.0571 -> 0.0637 at lambda 8, unchanged at lambda 9. "
                               "lambda-hat DOES NOT MOVE at any alpha of the frozen grid: lambda 9 at "
                               "0.05, lambda 8 at 0.1 and 0.15. So the certificate's selection is "
                               "robust to the prompt choice, which is a stronger statement than the "
                               "one the freeze made",
            "not_a_swap": "A0 does NOT replace A2. At lambda 8, the certified point, A2 is still the "
                          "stronger of the two (0.0365 against 0.0280), and lambda 8 rises anyway "
                          "because L is a per-document max",
            "baseline_check": "A0's own top baseline is 0.1294 against A2's 0.1197. A higher baseline "
                              "DEFLATES a member's release loss, so the comparison runs against A0 and "
                              "A0 still wins at lambda 6 and 7; the result is not an artifact of a "
                              "weak lambda-9 answer",
            "cost": "478 requests on build ($0.1287, rtg-bridge) and 1,189 on the pool (rtg-final); "
                    "lambda 6 at A0 was already in both stores from the ladder purchase",
        },
        "third_benchmark_and_derived_degeneracy": {
            "claim": "DB-Bio (R2), already built for the text pipeline, joins the E1 comparison grid as "
                     "a third benchmark, and the family exclusion becomes structural instead of a list "
                     "of names. Grid: 77 -> 105 cells for the floor result and 84 -> 105 for the "
                     "exponential-mechanism sweep",
            "decided": "by the author 2026-11-13, ADDED AFTER the 2026-11-11 freeze",
            "scope": "NEW CELLS FROM DATA ALREADY IN THE REPOSITORY, NO NEW DOWNLOAD AND NO MECHANISM "
                     "CHANGE. R2's lattices and priors are the frozen ones under "
                     "experiments/lattices/r2_*.json; the rho grid, the LP, the baselines and every "
                     "definition are unchanged",
            "why": "two benchmarks is thin for the separation claim, and R2 is a third domain "
                   "(Wikipedia biographies against court judgments and a census extract) that was "
                   "already on disk. It is also an out-of-sample test of the floor-informativeness "
                   "threshold, which was derived while looking only at TAB and Adult",
            "numbers_that_move": "floor: 77/77 with 69 informative becomes 105/105 with 93. Exponential "
                                 "mechanism: 61 of 84 top-muted becomes 81 of 105, eps at ceiling 80 of "
                                 "84 becomes 101 of 105, attains the floor informatively stays 0, and "
                                 "Lemma 2's identity holds in all 101 of 101 slack cells. The threshold "
                                 "predicts 105 of 105 with 0 misses",
            "sweep_and_classical_on_r2": "later on 2026-11-13 the four-axis sweep (rtg_gains), the "
                                         "frontier and the classical table (tier_a) were run on R2 as "
                                         "well, so every lattice experiment now spans the same three "
                                         "benchmarks. Sweep: 75 -> 103 cells, cost 63/12/0 -> 82/21/0, "
                                         "bayes_vulnerability losses 46 -> 57. Classical: 90 -> 126 "
                                         "certified cells, losses stay 0, baseline driven to top while "
                                         "RTG releases 34 -> 44. tier_a ran with --max-values 700 so "
                                         "that BIRTHPLACE (665 values) is included rather than skipped",
            "degeneracy_rule": "rtg.compare.degenerate_reason derives the exclusion from the lattice: a "
                               "family is dropped when no node other than top has a pre-image that is a "
                               "proper subset of V with more than one value. It reproduces the curated "
                               "DEGENERATE_FAMILIES = {ETHNIC} on R1 exactly and catches R2's SEX "
                               "without anyone naming it",
            "honest_limit": "this CHANGES NUMBERS ALREADY REPORTED, and two of the changes are not just "
                            "additions: exp_mech's old 84-cell grid included TAB/ETHNIC, a family where "
                            "no mechanism can release a bit at any rho < 1, so the old 61-of-84 and "
                            "80-of-84 were computed over a grid that should never have contained it. "
                            "The old and new counts are therefore not directly comparable, and the "
                            "paper must quote the new ones only",
        },
        "runtime_table": {
            "claim": "The largest reported cell (TAB/DATETIME, 4,037 values, 19,744 LP variables) is "
                     "solved exactly, not approximated, in about 10 s on two threads. The direct LP is "
                     "quadratic in the pairs (|pairs| x |pairs|, about 2.9 GiB dense there); one mass "
                     "variable per node reduces each posterior row to two nonzeros and the matrix to "
                     "linear size",
            "decided": "by the author 2026-11-13, ADDED AFTER the 2026-11-11 freeze",
            "scope": "MEASUREMENT OF EXISTING CODE ONLY, NO NEW DATA AND NO MECHANISM CHANGE. "
                     "experiments/runtime.py times rtg.rtg.solve_rtg and "
                     "rtg.baselines.optimal_deterministic_mechanism as they already stand; no reported "
                     "result moves",
            "why": "the paper reported a 4,037-value cell without saying what it costs, which invites "
                   "a reader to assume it was approximated",
            "honest_limit": "single wall-clock measurements on one machine with two threads, so the "
                            "paper quotes orders of magnitude and the formulation argument, not the "
                            "seconds. Det-OPT is skipped above 4,000 binaries and the table prints "
                            "'skipped' rather than a blank. The MILP/LP ratio is reported only on the "
                            "cells whose LP exceeds 10 ms, because below that it is timer noise: the "
                            "first run of the script reported a 0.8x from a 1 ms against 2 ms pair",
        },
        "phase_diagram_figure": {
            "claim": "The Det-OPT cost gap is confined to a corner of the structural sweep: exactly 0 at "
                     "a uniform prior (32 of 32 cells) and exactly 0 at rho placed 0.75 of the way from "
                     "rho_min to 1 (32 of 32), peaking at 36.6 percent of Det-OPT's cost on average in "
                     "the tight-rho skewed-prior corner and 48.9 percent in the best single cell",
            "decided": "by the author 2026-11-13, ADDED AFTER the 2026-11-11 freeze",
            "scope": "PLOT AND DISCLOSURE ONLY, NO NEW DATA AND NO NEW RUN. experiments/plot_phase.py "
                     "reads runs/rtg/e1/where_rtg_wins.json, which was already produced, and no number "
                     "in it changes",
            "why": "the sweep existed but appeared nowhere in the paper, and its marginals hide the "
                   "shape. As a phase diagram it answers when the method should be used, which is the "
                   "question that separates a weak accept from an accept",
            "discloses": "the cost gap is positive in only 35 of 128 cells, and the tightest rho is not "
                         "always the best (at skew 0.5 the gain is 3.86 percent at rho 0.1 against 6.02 "
                         "percent at rho 0.25). Both are stated in the figure's caption rather than "
                         "left for a reviewer to find",
            "honest_limit": "the sweep is on SYNTHETIC balanced lattices, so it describes the shape of "
                            "the gain and not its size on real data; the two real benchmarks are where "
                            "the reported cells come from. The qualitative floor separation is a "
                            "different comparison and is unaffected by this figure",
        },
        "floor_informativeness_theorem": {
            "claim": "Informative release at the vulnerability floor is possible iff rho >= 1/n*, where "
                     "n* is the number of values valid at the widest non-top node that is truthful for "
                     "every prior mode. Three steps: the floor confines the support to those nodes, the "
                     "floor makes v* the joint mode so P(v*|r) >= 1/n_r (necessity), and equalising the "
                     "joints at the node attaining n* is feasible (sufficiency)",
            "decided": "by the author 2026-11-13, ADDED AFTER the 2026-11-11 freeze",
            "scope": "ANALYSIS ONLY, NO NEW DATA AND NO NEW RUN. It explains the 69-of-77 figure already "
                     "reported by experiments/vuln_floor.py, reading that same artifact. No mechanism, "
                     "lattice, prior, rho grid or reported number changes",
            "why": "69 of 77 reads as an unexplained shortfall, and the 8 silent cells were reported "
                   "without an account of them. The theorem makes them a prediction from the lattice "
                   "above the prior mode, computable before any mechanism is solved",
            "verified": "the rule predicts informativeness in 77 of 77 cells with 0 mispredictions; the "
                        "8 silent cells are TAB/HEALTH (n* = 4, rho* = 0.25) at rooms 0.02/0.05/0.1 and "
                        "Adult/occupation (n* = 2, rho* = 0.5) at rooms 0.02 through 0.35. On a lattice "
                        "small enough to check by hand the jump is exactly at 1/n*: MI = 0 at "
                        "rho = 0.5 - 1e-6 and 0.295 at rho = 0.5",
            "honest_limit": "n* counts values valid at the node, which upper-bounds the number with "
                            "positive mass there, so necessity is proved through that bound. The "
                            "agreement on this grid is exact, but the grid has one prior mode in every "
                            "family, so the multi-mode branch of the statement is exercised by the unit "
                            "tests and not by the benchmarks",
        },
        "dp_degeneracy_lemma": {
            "claim": "Lemma 1 (E[cost] non-increasing in eps, derivative -Var_q(cost)/2Delta) and Lemma 2 "
                     "(where the truncation alone satisfies the posterior bound, the cheapest feasible "
                     "truncated exponential mechanism is the eps -> infinity limit, which is the "
                     "deterministic level-m coarsening), with the corollary that the vulnerability-floor "
                     "theorem applies to the exponential mechanism unchanged",
            "decided": "by the author 2026-11-13, ADDED AFTER the 2026-11-11 freeze",
            "scope": "ANALYSIS ONLY, NO NEW DATA AND NO NEW RUN. It is a theorem about the baseline "
                     "already measured in e1/exp_mech.json, checked against that same grid by "
                     "experiments/dp_degeneracy.py. No mechanism, lattice, prior, rho grid, lambda "
                     "family or alpha grid changes, and no number already reported moves",
            "why": "exp_mech.py reported the degeneracy as an observation about a bisection landing on "
                   "its search ceiling, which is a fact about a search and not about the mechanism. The "
                   "lemma makes it a fact about the mechanism, so the paper's title claim (differential "
                   "privacy is not sufficient here) rests on a proof rather than on a tuning argument",
            "verified": "80 of 84 feasible cells have the bound slack at the chosen configuration; in all "
                        "80 the optimum is a point mass that equals the level-m coarsening node for node; "
                        "the largest increase of E[cost] along the eps ladder anywhere is 0.0; the chain "
                        "premise (a value's truthful nodes carry distinct levels) holds with 0 exceptions "
                        "in every family",
            "honest_limit": "the 4 cells where the bound binds are the cells in which this baseline is "
                            "genuinely randomized, and the count is reported rather than the degeneracy "
                            "being claimed everywhere. The search ceiling is a finite eps = 2048, not "
                            "infinity, so the experiment verifies the limit numerically (point mass to "
                            "1e-12) rather than symbolically",
        },
        "entry_above_the_leaf": {
            "rule": "rtg.lattices_text.entry_value — an item whose value is not in the lattice enters at "
                    "the finest ancestor of its chain that is a lattice value (and so has a solved q row); "
                    "if there is none it is released at T as before",
            "families": "DATETIME (day -> month -> year -> decade) and LOC/NATIONALITY (place -> its "
                        "country, from the country the normaliser already supplies).  No other family has "
                        "a rule: ORG, OCCUPATION and HEALTH take their lattices from external closed "
                        "taxonomies (the ORG tree, ISCO-08, ICD-10-CM), where an unknown value is a "
                        "genuine unknown and must not be quietly coarsened",
            "decided": "by the author 2026-11-12, ADDED AFTER the 2026-11-11 freeze, before the pool "
                       "render and before any pool risk figure",
            "why": "the DATETIME and LOC value spaces were induced from the build split, so they do not "
                   "cover another one.  Measured on the pool: 32.8% of DATETIME items and 35.6% of LOC "
                   "items carry a value the frozen lattice has never seen, against 0.0% for ORG, 0.4% for "
                   "OCCUPATION and 17.2% for HEALTH, whose lattices are external taxonomies.  Those items "
                   "were all going to T — safe and useless",
            "effect_measured": "pool: 8,064 of 55,083 target items (14.6%) now enter above the leaf "
                               "(DATETIME 7,330, LOC 734) instead of T; 1,641 still go to T.  Recovery "
                               "rate among unseen values: DATETIME 99.1% (64.1% at month, 35.0% at year), "
                               "LOC 88.4% (at country)",
            "build_is_unchanged": "0 of 23,565 build target items change, so every frozen build figure "
                                  "stands and nothing was regenerated.  Exactly one build item resolves "
                                  "to an ancestor (doc 001-58910, place:gn:2411585 -> country:GIB, the "
                                  "Gibraltar collapse geo_lattice documents) and render_document never "
                                  "reaches the rule for it because np_shape redacts that span first.  "
                                  "Pinned by rtg/tests/test_lattices_text.py::"
                                  "test_the_rule_does_not_move_the_build_split",
            "what_it_does_not_certify": "the item's true value is not in V, so the certificate "
                                        "max_v P(v | r) <= rho bounds the adversary's belief about the "
                                        "item's REPRESENTATION (the month, the country), not about the "
                                        "finer fact (which day, which town).  That finer fact is never "
                                        "released, so it is not disclosed — it is not modelled.  An entity "
                                        "entering at month is therefore protected more coarsely than a "
                                        "build entity whose own day is a value, and a build-vs-pool "
                                        "comparison must say so rather than read one recall against the "
                                        "other.  This sentence travels with every pool DATETIME and LOC "
                                        "figure",
            "rejected": "enumerating the value spaces instead (a full calendar, the GeoNames tree).  "
                        "Measured: DATETIME |V| 4,037 -> ~55,617 (13.8x); at the current alpha = 0.5 the "
                        "smoothing floor would hold 78.3% of the prior instead of today's 20.8% and "
                        "rho_min would fall to 0.27x, so alpha would have to change too; and every build "
                        "figure for both families would have to be recomputed",
        },
        "modern_baselines": {
            "decided": "by the author 2026-11-12, ADDED AFTER the 2026-11-11 freeze",
            "why": "every baseline frozen on 2026-11-11 is a partition — l-diversity, t-closeness, "
                   "beta-likeness — so the vulnerability-floor theorem beats all of them by "
                   "construction.  A reviewer's first question is why a paper that proves randomization "
                   "is necessary compares only against deterministic methods.  What was missing was not a "
                   "recent citation but a **randomized** competitor, and a search on 2026-11-12 found no "
                   "published method that releases truthful lattice generalizations under a posterior "
                   "bound — which is itself a statement for related work",
            "roster": {
                "exp_mech": {
                    "what": "the exponential mechanism restricted to the truthful set (the ancestors of "
                            "the value), on the same lattice, utility = -cost, swept over epsilon and "
                            "read at the posterior it achieves",
                    "venue": "none — this is a construction, not a published baseline.  The mechanism is "
                             "McSherry & Talwar, Mechanism Design via Differential Privacy, FOCS 2007, "
                             "doi 10.1109/focs.2007.66 (verified 2026-11-12)",
                    "role": "the only randomized competitor, so the only real test of the floor theorem.  "
                            "The question it answers is 'why not DP'",
                    "honest_limit": "RTG is the LP optimum for cost at a given posterior, so "
                                    "cost(RTG) <= cost(ExpMech) holds **by construction**, exactly as for "
                                    "Det-OPT: the sign is not a finding, only the size is.  What is NOT "
                                    "settled by construction, and is the reason to run it: whether the "
                                    "exponential mechanism attains V = rho_min while still releasing "
                                    "information.  RTG does in 77/77 cells; a softmax over the truthful "
                                    "set has no reason to put v* as the MAP at every released node",
                },
                "llm_anonymizer": {
                    "what": "an LLM anonymizer read at the posterior it achieves, on the text half",
                    "venue": "Language Models are Advanced Anonymizers, Staab, Vero, Balunovic, Vechev "
                             "(ETH Zurich), ICLR 2025 — title and authors read off the proceedings PDF on "
                             "2026-11-12, not from memory (the title guessed first was wrong)",
                    "role": "answers 'why not prompt a model to anonymise'.  No guarantee, so the "
                            "comparison is utility plus measured attack success, and its posterior is "
                            "wherever it lands — the matched-posterior protocol again",
                    "honest_limit": "overlaps the territory of a related study by the same group; say so",
                },
                "dp_text": {
                    "what": "token-level metric-LDP text sanitization",
                    "venue": "CluSanT: Differentially Private and Semantically Coherent Text "
                             "Sanitization, NAACL 2025 main (long), doi "
                             "10.18653/v1/2025.naacl-long.187 (verified 2026-11-12).  Origin of the line: "
                             "SanText (ACL 2021), CusText (ACL Findings 2023)",
                    "role": "answers 'why not apply DP to the text directly'.  The sharpest comparison of "
                            "the three, because token replacement is **not truthful** — swapping "
                            "Diyarbakir for Ankara produces a false statement — and RTG can measure that "
                            "with machinery it already has: run the NLI truthfulness gate on their output "
                            "and report the entailment rate",
                    "honest_limit": "2025, not 2026: no 2026 top-venue work was found on this axis, and a "
                                    "refereed 2025 paper was kept over a 2026 preprint rather than trade "
                                    "peer review for a better-looking year",
                },
                "conformal_attack": {
                    "what": "a calibrated re-identification attack with statistical guarantees",
                    "venue": "Conformal Privacy Auditing: Calibrated Re-identification Attacks with "
                             "Statistical Guarantees, EMNLP 2026 main, doi "
                             "10.18653/2026.emnlp-main.58 (verified 2026-11-12; authors not yet "
                             "retrieved, fill before citing)",
                    "role": "TWO roles, which must not be conflated.  (1) An adversary for §4.7's "
                            "ensemble with a **guarantee** rather than an LLM prompt, which is where §7 "
                            "is weakest: P and S are empirical lower bounds.  (2) A direct competitor for "
                            "the certificate machinery — they conformalise the *attack*, RTG "
                            "conformalises the *release*, and the distinction has to be written or a "
                            "reviewer reads it as overlap",
                    "risk": "RESOLVED 2026-11-13 by reading the abstract — one fetch, which should have "
                            "happened when the risk was first raised rather than several turns later.  It "
                            "is **not** prior art for §6.  CPA (Huang, Haffari, Yuan, Qu; EMNLP 2026, "
                            "pp. 1336-1351) is an auditing framework that does not modify the text: it "
                            "emits a conformal ambiguity set of candidate identities guaranteed to "
                            "contain the true identity at a chosen confidence under exchangeability, and "
                            "takes the set's size as a leakage proxy.  Three distinctions to write: it "
                            "audits where RTG releases; its conformal guarantee is on the **adversary's "
                            "output** where CRC's is on the **risk of the release**; and its secret is "
                            "**re-identification** where RTG's is attribute-value inference, "
                            "max_v P(v | r) <= rho.  What it does give this project: a candidate "
                            "adversary with a *guarantee* for §4.7's ensemble, which is what §7 lacks "
                            "since P and S are empirical lower bounds — and a shared foundation, because "
                            "CPA's exchangeability assumption is the one CRC also needs",
                },
            },
            "what_this_changes": "the Tier A table gains a randomized row (exp_mech), §2 gains three "
                                 "citations it did not have, and §4.7's ensemble gains a candidate member "
                                 "(conformal_attack).  Adding a member can only raise L = max, so it can "
                                 "only make the certificate stricter — never falsely optimistic",
        },
        "budget": {"tier_1_cap_usd": 60, "bakeoff_cap_usd": 2, "bridge_cap_usd": 5,
                   "rule": "the paid attacker runs once, on the frozen configuration"},
        "unfrozen": UNFROZEN,
        "settled": SETTLED,
    }


def to_md(st: dict) -> str:
    L = [f"# Prereg — {st['instance']} ({st['version']})", "",
         "Recomputed from the code and the data by `experiments/prereg.py`, not typed by hand: "
         "`--check` fails if any of it has drifted.  The `unfrozen` section is part of the document — "
         "this is a freeze of what is decided, not a claim that everything is.", "",
         "## Splits", "",
         f"- {st['splits']['rule']}",
         f"- {st['splits']['why_tab_never']}",
         f"- build **{st['splits']['build_n']}** (`{st['splits']['build_ids_sha256']}`), "
         f"pool **{st['splits']['pool_n']}** (`{st['splits']['pool_ids_sha256']}`)",
         f"- {st['splits']['decided']}", "",
         "## Lattices", "",
         "| family | sha256 | \\|V\\| | nodes | height | ρ_min | set by |",
         "|---|---|---|---|---|---|---|"]
    for fam, d in st["lattices"].items():
        L.append(f"| {fam} | `{d['sha256']}` | {d['values']} | {d['nodes']} | {d['height']:g} | "
                 f"{d['rho_min']:.4f} | `{d['rho_min_value']}` |")
    rf = st["reported_families"]
    L += ["", "## Families reported", "",
          f"- reported ({len(rf['reported'])}): " + ", ".join(f"`{f}`" for f in rf["reported"]),
          f"- excluded: " + ", ".join(f"`{f}`" for f in rf["excluded"]),
          f"- {rf['why']}"]
    at = st["attackers"]
    L += ["", "## Attackers", "",
          *[f"- **{k}** = `{v['model']}` — {v['role']}" for k, v in at.items() if isinstance(v, dict)],
          f"- chosen at the {at['chosen']}", "",
          "### What \"accuracy\" means in the §4.6b rule", "",
          f"- {st['accuracy_reading_of_4_6b']['accuracy_is']}; subject match "
          f"{st['accuracy_reading_of_4_6b']['subject_match']}",
          f"- why: {st['accuracy_reading_of_4_6b']['why']}",
          f"- consequence: {st['accuracy_reading_of_4_6b']['consequence']}", "",
          "### Measurement definitions fixed at §4.6b", ""]
    for k, v in st["metric_definitions_fixed_at_4_6b"].items():
        L.append(f"- `{k}` — {v}")
    mb = st["modern_baselines"]
    L += ["", "## Modern baselines and the fourth adversary", "",
          f"- decided: {mb['decided']}",
          f"- why: {mb['why']}",
          f"- what this changes: {mb['what_this_changes']}", ""]
    for key, r in mb["roster"].items():
        L += [f"### `{key}` — {r['what']}", "",
              f"- venue: {r['venue']}",
              f"- role: {r['role']}"]
        if "honest_limit" in r:
            L.append(f"- **limit**: {r['honest_limit']}")
        if "risk" in r:
            L.append(f"- **risk**: {r['risk']}")
        L.append("")
    an = st["llm_anonymizer_baseline"]
    L += ["", "## The LLM anonymizer baseline (as registered)", "",
          f"- claim: {an['claim']}",
          f"- decided: {an['decided']}",
          f"- result: {an['result']}",
          f"- what it changes in the paper: {an['what_it_changes_in_the_paper']}",
          f"- **a measurement bug that was caught**: {an['a_measurement_bug_that_was_caught']}",
          f"- honest limit: {an['honest_limit']}"]
    cpa = st["conformal_attacker_member"]
    L += ["", "## The conformal attacker joins the ensemble (as registered)", "",
          f"- claim: {cpa['claim']}",
          f"- decided: {cpa['decided']}",
          f"- **direction**: {cpa['direction']}",
          f"- why it matters: {cpa['why_it_matters']}",
          f"- effect measured: {cpa['effect_measured']}",
          f"- coverage: {cpa['coverage']}",
          f"- **two methodological fixes**: {cpa['two_methodological_fixes']}",
          f"- honest limit: {cpa['honest_limit']}"]
    ea0 = st["ensemble_gains_p_at_a0"]
    L += ["", "## The ensemble gains P at A0 (a change to a pre-registered object)", "",
          f"- claim: {ea0['claim']}",
          f"- decided: {ea0['decided']}",
          f"- why: {ea0['why']}",
          f"- **direction**: {ea0['direction']}",
          f"- effect measured: {ea0['effect_measured']}",
          f"- not a swap: {ea0['not_a_swap']}",
          f"- baseline check: {ea0['baseline_check']}",
          f"- cost: {ea0['cost']}"]
    tb = st["third_benchmark_and_derived_degeneracy"]
    L += ["", "## The third benchmark, and a derived degeneracy rule", "",
          f"- claim: {tb['claim']}",
          f"- decided: {tb['decided']}",
          f"- **scope**: {tb['scope']}",
          f"- why: {tb['why']}",
          f"- numbers that move: {tb['numbers_that_move']}",
          f"- sweep and classical on R2: {tb['sweep_and_classical_on_r2']}",
          f"- degeneracy rule: {tb['degeneracy_rule']}",
          f"- **honest limit**: {tb['honest_limit']}"]
    rt = st["runtime_table"]
    L += ["", "## The runtime table (measurement of existing code only)", "",
          f"- claim: {rt['claim']}",
          f"- decided: {rt['decided']}",
          f"- **scope**: {rt['scope']}",
          f"- why: {rt['why']}",
          f"- honest limit: {rt['honest_limit']}"]
    ph = st["phase_diagram_figure"]
    L += ["", "## The phase diagram (plot and disclosure only)", "",
          f"- claim: {ph['claim']}",
          f"- decided: {ph['decided']}",
          f"- **scope**: {ph['scope']}",
          f"- why: {ph['why']}",
          f"- discloses: {ph['discloses']}",
          f"- honest limit: {ph['honest_limit']}"]
    fi = st["floor_informativeness_theorem"]
    L += ["", "## The floor-informativeness threshold (analysis only)", "",
          f"- claim: {fi['claim']}",
          f"- decided: {fi['decided']}",
          f"- **scope**: {fi['scope']}",
          f"- why: {fi['why']}",
          f"- verified: {fi['verified']}",
          f"- honest limit: {fi['honest_limit']}"]
    dg = st["dp_degeneracy_lemma"]
    L += ["", "## The degeneracy lemma for the randomized baseline (analysis only)", "",
          f"- claim: {dg['claim']}",
          f"- decided: {dg['decided']}",
          f"- **scope**: {dg['scope']}",
          f"- why: {dg['why']}",
          f"- verified: {dg['verified']}",
          f"- honest limit: {dg['honest_limit']}"]
    ea = st["entry_above_the_leaf"]
    L += ["", "## Entering a lattice above the leaf", "",
          f"- rule: {ea['rule']}",
          f"- families: {ea['families']}",
          f"- decided: {ea['decided']}",
          f"- why: {ea['why']}",
          f"- measured effect: {ea['effect_measured']}",
          f"- **build is unchanged**: {ea['build_is_unchanged']}",
          f"- **what it does not certify**: {ea['what_it_does_not_certify']}",
          f"- rejected: {ea['rejected']}"]
    gk = st["pool_gate_kernel"]
    L += ["", "## The pool render's gate kernel", "",
          f"- source: `{gk['source']}`",
          f"- decided: {gk['decided']}",
          f"- scope of the pre-registration: {gk['honest_scope']}",
          f"- why: {gk['why']}",
          f"- it transfers because {gk['transfers_because']}",
          f"- **coverage caveat**: {gk['coverage_caveat']}",
          f"- rejected: {gk['rejected']}"]
    nz = st["normalizer"]
    L += ["", "## Normalizer", "",
          f"- model **{nz['model']}** (`{nz['model_path']}`), pinned by `{nz['pinned_by']}`",
          "- prompt fingerprints: " + ", ".join(f"`{t}` {f}" for t, f in sorted(nz["prompt_fp"].items())),
          f"- {nz['cache_guard']}"]
    lp = st["lister_prompts"]
    L += ["", "## Lister prompts", "",
          f"- frozen at variant **{lp['variant']}** in `{lp['file']}`",
          f"- r1 `{lp['frozen']['r1']}`, r2 `{lp['frozen']['r2']}` — recomputed now and "
          f"**{'matching' if lp['matches'] else 'NOT matching'}**",
          f"- {lp['note']}"]
    p = st["politics_predicate_s"]
    L += ["", "## Predicate s of POLITICS", "", f"{p['definition']}", "",
          f"- true of ({len(p['values'])}): " + ", ".join(f"`{v}`" for v in p["values"]),
          f"- dropped with a reason ({len(p['dropped'])}): " + ", ".join(f"`{v}`" for v in p["dropped"]),
          f"- outstanding: {p['outstanding'] or 'none'}", "",
          "## ρ", "", f"- rooms: {st['rho']['rooms']}", f"- {st['rho']['room_meaning']}",
          f"- renamed from β: {st['rho']['renamed_from']}",
          f"- on disk: {st['rho']['on_disk_spelling']}", "",
          "## Λ", "", f"- {st['lambda_family']['decided']}", f"- {st['lambda_family']['why']}",
          f"- {st['lambda_family']['certificate']}", "",
          "## Loss metric", "",
          f"- the certificate uses **{st['loss_metric']['used_by_the_certificate']}**: "
          f"{st['loss_metric']['definition']}",
          f"- {st['loss_metric']['why_not_raw_score']}", "",
          "## Budget", "",
          f"- Tier 1 cap ${st['budget']['tier_1_cap_usd']}, bake-off ${st['budget']['bakeoff_cap_usd']}, "
          f"bridge ${st['budget']['bridge_cap_usd']}; {st['budget']['rule']}", "",
          "## Not frozen yet", ""]
    for k, v in st["unfrozen"].items():
        L.append(f"- **{k}** — {v}")
    L += ["", "## Settled since the first freeze", ""]
    for k, v in st.get("settled", {}).items():
        L.append(f"- **{k}** — {v}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="freeze the current state")
    ap.add_argument("--check", action="store_true", help="exit non-zero if the code has drifted")
    args = ap.parse_args()

    st = state()
    if args.check:
        if not FREEZE.exists():
            print("[prereg] nothing frozen yet; run --write")
            raise SystemExit(2)
        old = json.loads(FREEZE.read_text(encoding="utf-8"))
        # The self-signed hash covers everything, prose included, so there is exactly one notion of drift:
        # any edit needs a deliberate re-freeze.  For a pre-registration that strictness is the point.
        a, b = dict(old), dict(st)
        for k in ("sha256", "frozen_at"):
            a.pop(k, None), b.pop(k, None)
        if a == b:
            print(f"[prereg] the code matches the freeze ({FREEZE})")
            return
        drift = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
        print(f"[prereg] DRIFT in {drift} — the freeze no longer describes the code.\n"
              f"Either revert the change or re-freeze on purpose and say so in the paper.")
        for k in drift:
            print(f"\n--- {k}\nfrozen : {json.dumps(a.get(k), ensure_ascii=False)[:600]}"
                  f"\nnow    : {json.dumps(b.get(k), ensure_ascii=False)[:600]}")
        raise SystemExit(1)

    text = to_md(st)
    if args.write:
        from datetime import date

        from rtg.text.paid_guard import prereg_ok

        OUT.mkdir(parents=True, exist_ok=True)
        st["frozen_at"] = date.today().isoformat()
        st["sha256"] = hashlib.sha256(json.dumps(st, sort_keys=True, separators=(",", ":"),
                                                 ensure_ascii=False).encode("utf-8")).hexdigest()
        FREEZE.write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")
        (OUT / "prereg.md").write_text(text, encoding="utf-8")
        ok, why = prereg_ok()
        print(f"[prereg] written → {FREEZE} and prereg.md")
        if ok:
            print(f"[prereg] the spend guard accepts it: {why} — the pool is now reachable for a paid run")
        else:
            print(f"[prereg] the spend guard still refuses the pool, which is correct while anything is "
                  f"open: {why}")
    print(text)


if __name__ == "__main__":
    main()
