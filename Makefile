# One entry point for checking and regenerating everything derived.
#
#   make fetch     the public inputs (TAB, SPIA, Adult, ICD-10-CM, ISCO-08), checked against their sha256
#   make check     every consistency check: the tests, the pre-registration, the tables, the macros
#   make derive    regenerate the cheap derived artifacts, in dependency order (CPU, about a minute)
#
# Three steps of the full pipeline read the rewritten documents, which this artifact withholds:
# pool_shift.py, variant_fairness.py and paper_teaser.py.  Their outputs are included and are read like
# any other artifact, but those three scripts cannot be re-run from what is here.
#
# What is NOT here on purpose: anything that needs a GPU, money, or more than a few minutes of CPU
# (renders, attacks, lambda_mono, exp_mech, dp_degeneracy, runtime).  Those produce the artifacts
# `derive` reads; they are run deliberately, one at a time, and are listed under `make heavy-help`.
PY ?= python
export OMP_NUM_THREADS ?= 2
export OPENBLAS_NUM_THREADS ?= 2
export MPLCONFIGDIR ?= /tmp/rtg-mpl
RUN = nice -n 10 $(PY)

.PHONY: fetch check test derive heavy-help

fetch:
	bash experiments/fetch_data.sh

test:
	$(RUN) -m pytest rtg/tests -q

# Each line is a check that has caught a real error in this project; none is decorative.
check: test
	$(RUN) experiments/prereg.py --check
	$(RUN) experiments/check_tables.py
	$(RUN) experiments/paper_macros.py --check
	@echo "check: all passed"

# Order matters: each step reads what the one before it wrote.
derive:
	$(RUN) experiments/floor_informative.py > /dev/null
	$(RUN) experiments/plot_phase.py > /dev/null
	$(RUN) experiments/plot_dp_text.py > /dev/null
	$(RUN) experiments/e0_gate.py > /dev/null
	$(RUN) experiments/risk_ci.py > /dev/null
	$(RUN) experiments/paper_tables.py --write > /dev/null
	$(RUN) experiments/paper_macros.py > /dev/null
	@echo "derive: artifacts, tables and macros regenerated"

heavy-help:
	@echo "Run deliberately; each writes an artifact that 'make derive' reads:"
	@echo "  experiments/vuln_floor.py --dataset {tab,adult,r2}      the floor             (minutes, CPU)"
	@echo "  experiments/tier_a.py / rtg_gains.py --dataset ...      classical and sweep   (minutes-hours, CPU)"
	@echo "  experiments/exp_mech.py, dp_degeneracy.py, runtime.py   the DP baseline       (minutes, CPU)"
	@echo "  experiments/lambda_mono.py --dump-l, certify_text.py    L and the certificate (~20 min/split, CPU)"
	@echo "  experiments/conformal_attacker.py                       the conformal member  (minutes, CPU)"
	@echo "  experiments/verify_beta.py --json, optimality.py        bound on the released channel, inverter (CPU)"
	@echo "  experiments/determinism_collapse.py --dataset ...       the band where determinism is silent (hours, CPU)"
	@echo "  experiments/attr_attack.py --prepare / --score          one attacker vs every method (CPU around a GPU run)"
	@echo "  experiments/gpu/*.sh                                    renders and attackers (GPU)"
	@echo "  experiments/attack_paid.py                              the paid attacker     (money, guarded)"
