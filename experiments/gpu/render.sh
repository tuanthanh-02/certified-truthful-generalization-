#!/usr/bin/env bash
# Render and the truthful gate (docs/experiments.md §4.4): sample r by common random numbers, render every
# span, and check each rendered sentence with NLI.  You choose the cards and the port; nothing here picks them.
#
#   GPUS=0 PORT=8001 SMOKE=1 bash experiments/gpu/render.sh r1-build   # 20 documents, one β, to see it work
#   GPUS=0 PORT=8001 bash experiments/gpu/render.sh r1-build           # 400 judgments × 3 β
#   GPUS=0 PORT=8001 BETAS=0.5 FALLBACK=0 bash experiments/gpu/render.sh r2-build
#   GPUS=0 PORT=8001 SWEEP=1 bash experiments/gpu/render.sh r1-build   # the gate's kernel: every entity × every level
#   GPUS=0 PORT=8001 KERNEL_FROM=runs/rtg/render/r1-build bash experiments/gpu/render.sh r1-build   # gate-aware LP
#   GPUS=0 PORT=8001 LAMBDA=1 BETA=0.5 bash experiments/gpu/render.sh r1-build   # the nine points of Λ (§4.5)
#
# Two models, both on GPUS:
#   NLI   cross-encoder/nli-deberta-v3-large, in this process through transformers (~1.5 GB).  The gate.
#   Qwen3-8B, served by vLLM on PORT, only for the few spans the grammar rule cannot inflect (build
#         2026-10-30: 66 of 26 052 = 0.25%).  FALLBACK=0 skips it, and then no server is started at all.
# Because the two share the cards, MEM_UTIL defaults to 0.60 here rather than the 0.85 of the other scripts.
#
# Env: GPUS and PORT (required when FALLBACK=1), RHOS or BETAS ("0.2,0.5,0.8"), OMEGA (0), FALLBACK (1), THRESHOLD,
#      GATE_UNIT (entity | mention), SWEEP (1: write sweep/ and stop), KERNEL_FROM (a dir holding a sweep),
#      (0.5), LIMIT, SMOKE, MEM_UTIL (0.60), and the paths of common.sh.
# Output: $RTG_ROOT/runs/rtg/render/<instance>/ — report.md, edits.beta<b>.omega<w>.jsonl, and the caches
#         nli_cache.jsonl and phrase_cache.jsonl (a rerun only scores what is new).
set -euo pipefail
INSTANCE=${1:?usage: GPUS=<cards> PORT=<port> bash $0 r1-build|r1-pool|r2-build|r2-pool}
source "$(dirname "$0")/common.sh"
cd "$RTG_ROOT"
FALLBACK=${FALLBACK:-1}
# ρ was called β before 2026-11-11 (the collision with β-likeness); both env names work.
RHOS=${RHOS:-${BETAS:-0.2,0.5,0.8}}
BETAS=$RHOS
ARGS=(--instance "$INSTANCE" --rhos "$RHOS" --omega "${OMEGA:-0}" --threshold "${THRESHOLD:-0.5}"
      --device "${DEVICE:-cuda}"       # the driver defaults to cpu; a card is only ever taken on request
      --gate-unit "${GATE_UNIT:-entity}")
[ -n "${KERNEL_FROM:-}" ] && ARGS+=(--kernel-from "$KERNEL_FROM")   # gate-aware LP, see render_run.py
[ "${SWEEP:-0}" = 1 ] && ARGS+=(--sweep)
[ "${SMOKE:-0}" = 1 ] && { ARGS+=(--limit "${LIMIT:-20}" --rhos "${RHOS%%,*}"); }
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")

[ -f "runs/rtg/norm/$INSTANCE/normalized.jsonl" ] || {
  log "missing runs/rtg/norm/$INSTANCE/normalized.jsonl — run normalize --task assemble first"; exit 1; }
# The lattices this instance targets, not R1's: render_run.families() switches on the name, so an r2
# run used to be preflighted against files it never reads (2026-11-17).
case "$INSTANCE" in
  r2-*) LAT_NEEDED="r2_occupation r2_citizenship r2_birthplace r2_birth_decade"; LAT_HOW="python -m rtg.lattices_text" ;;
  *)    LAT_NEEDED="r1_health r1_org"; LAT_HOW="python -m rtg.lattices_r1" ;;
esac
for n in $LAT_NEEDED; do
  f="experiments/lattices/$n.json"
  [ -f "$f" ] || { log "missing $f — run $LAT_HOW first"; exit 1; }
done

if [ "$FALLBACK" = 1 ]; then
  : "${PORT:?set PORT to a free port of your choice for the vLLM server, e.g. PORT=8001}"
  mkdir -p "runs/rtg/render/$INSTANCE"
  MEM_UTIL=${MEM_UTIL:-0.60} serve_model "$PORT" qwen3-8b "${MODEL:-Qwen/Qwen3-8B}" \
    "runs/rtg/render/$INSTANCE/server.log"
  ARGS+=(--fallback-url "http://localhost:$PORT/v1")
else
  log "FALLBACK=0: no vLLM server, the grammar rule alone (0.25% of spans keep the rule's output)"
fi

: "${GPUS:?set GPUS to the card(s) for the NLI model, e.g. GPUS=0}"
if [ "${LAMBDA:-0}" = 1 ]; then
  # the nested path Λ of §4.5 instead of the β sweep: nine points at one β (E0 rows 6 and 10)
  LARGS=(--instance "$INSTANCE" --rho "${RHO:-${BETA:-${RHOS%%,*}}}" --omega "${OMEGA:-0}"
         --threshold "${THRESHOLD:-0.5}" --device "${DEVICE:-cuda}" --gate-unit "${GATE_UNIT:-entity}")
  [ -n "${KERNEL_FROM:-}" ] && LARGS+=(--kernel-from "$KERNEL_FROM")
  [ -n "${POINTS:-}" ] && LARGS+=(--points "$POINTS")
  [ -n "${LIMIT:-}" ] && LARGS+=(--limit "$LIMIT")
  [ "$FALLBACK" = 1 ] && LARGS+=(--fallback-url "http://localhost:$PORT/v1")
  CUDA_VISIBLE_DEVICES=$GPUS "$PY" experiments/run_text.py "${LARGS[@]}"
  log "done → runs/rtg/render/$INSTANCE/lambda/report.md  (E0 row 6 reads the monotonicity over Λ)"
else
  CUDA_VISIBLE_DEVICES=$GPUS "$PY" experiments/render_run.py "${ARGS[@]}"
  log "done → runs/rtg/render/$INSTANCE/report.md  (E0 row 5 reports first-try entailment by family)"
fi
