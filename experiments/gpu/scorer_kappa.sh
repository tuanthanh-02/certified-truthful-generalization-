#!/usr/bin/env bash
# E0 row 2 (docs/experiments.md §4.7): warm the scorer's maps, then ask SPIA's matcher.  Two models, one after the
# other, so two invocations: each stops its own server on exit.  You choose the cards and the port.
#
#   GPUS=0,1 PORT=8004 bash experiments/gpu/scorer_kappa.sh map     # Qwen2.5-32B, needs two 48 GB cards
#   GPUS=0,1 PORT=8004 bash experiments/gpu/scorer_kappa.sh judge   # Gemma-3-27B
#   FRESH=1 GPUS=0,1 PORT=8004 bash experiments/gpu/scorer_kappa.sh map    # the lattice-aware test, on unused pairs
#   FRESH=1 GPUS=0,1 PORT=8004 bash experiments/gpu/scorer_kappa.sh judge
#   FRESH=1 GPUS=0,1 PORT=8004 bash experiments/gpu/scorer_kappa.sh reason # the same question, Qwen3.6-27B reasoning
#
# First, on the RTG host (CPU): python experiments/scorer_kappa.py --prepare
# Then, on the RTG host (CPU):  python experiments/scorer_kappa.py --score
#
# Env: GPUS and PORT (required), FRESH, WORKERS (16), MODEL, MEM_UTIL (0.85), and the paths of common.sh.
set -euo pipefail
STEP=${1:?usage: GPUS=<cards> PORT=<port> bash $0 map|judge|reason}
source "$(dirname "$0")/common.sh"
: "${PORT:?set PORT to a free port of your choice for the vLLM server, e.g. PORT=8004}"
cd "$RTG_ROOT"
DIR=runs/rtg/scorer; FLAG=()
[ "${FRESH:-0}" = 1 ] && { DIR=$DIR/fresh; FLAG=(--fresh); }
mkdir -p "$DIR"
[ -f "$DIR/pairs.jsonl" ] || { log "no pairs: run experiments/scorer_kappa.py ${FLAG[*]:-} --prepare first"; exit 1; }
case "$STEP" in
  map)   NAME=qwen2.5-32b; DEFAULT=${MODEL_DIR:-$HOME/models}/Qwen2.5-32B-Instruct ;;
  judge) NAME=gemma3-27b;  DEFAULT=google/gemma-3-27b-it ;;
  reason) NAME=qwen36-27b; DEFAULT=Qwen/Qwen3.6-27B
         [ "${FRESH:-0}" = 1 ] || { log "reason needs FRESH=1"; exit 1; } ;;
  *)     log "unknown step $STEP (map | judge | reason)"; exit 1 ;;
esac
serve_model "$PORT" "$NAME" "${MODEL:-$DEFAULT}" "$DIR/server.$STEP.log"
STEPS=("--$STEP"); [ "$STEP" = reason ] && STEPS=(--judge --reason)
"$PY" experiments/scorer_kappa.py ${FLAG[@]+"${FLAG[@]}"} "${STEPS[@]}" --base-url "http://localhost:$PORT/v1" --model "$NAME" \
  --workers "${WORKERS:-16}"
log "done → $STEP.  After both steps, on the RTG host: python experiments/scorer_kappa.py ${FLAG[*]:-} --score"
