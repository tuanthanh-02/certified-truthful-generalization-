#!/usr/bin/env bash
# Normalisation, model part (docs/experiments.md §4.2): Art. 9 labels per judgment (R1) and value mapping —
# ORG → organisation type, OCCUPATION → ISCO-08 (R1) / DBpedia class (R2), HEALTH → ICD-10-CM block — with
# Qwen2.5-32B-Instruct, answers constrained by a JSON schema. Build only (prompts are tuned here).
# You choose the cards and the port; nothing here picks them. The 32B model needs two 48 GB cards (TP = 2) or one 80 GB card.
#
#   GPUS=0,1 PORT=8002 SMOKE=1 bash experiments/gpu/normalize.sh   # 5 judgments + 5 biographies, to see it work
#   GPUS=0,1 PORT=8002 bash experiments/gpu/normalize.sh           # r1-build art9 (≈ 900 calls), r1-build map
#                                                          # (≈ 280), r2-build map (≈ 770); roughly an hour
# Env: GPUS (required unless qwen2.5-32b already answers on PORT), PORT (required), WORKERS (32),
#      MODEL (a local Qwen2.5-32B-Instruct checkpoint), INSTANCES ("r1-build r2-build"), and the paths of common.sh.
# Output: $RTG_ROOT/runs/rtg/norm/<instance>/llm_art9.jsonl, llm_map_<task>.jsonl (caches: a rerun only asks
#         what is missing). Then, on the RTG host (CPU): python -m rtg.text.normalize --instance <i> --task assemble
#         and python experiments/normalize_eval.py --instance <i>.
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${PORT:?set PORT to a free port of your choice for the vLLM server, e.g. PORT=8002}"
NAME=qwen2.5-32b
cd "$RTG_ROOT"
LIMIT_ARG=()
LOGF=runs/rtg/norm/server.log
[ "${SMOKE:-0}" = 1 ] && { LIMIT_ARG=(--limit 5); LOGF=runs/rtg/norm/server.smoke.log; }
for inst in ${INSTANCES:-r1-build r2-build}; do      # plan only: fails early, before a GPU is taken
  [ -f "runs/rtg/norm/$inst/candidates.jsonl" ] || { log "missing runs/rtg/norm/$inst/candidates.jsonl"; exit 1; }
  "$PY" -m rtg.text.normalize --instance "$inst" --task art9 --plan "${LIMIT_ARG[@]}"
  "$PY" -m rtg.text.normalize --instance "$inst" --task map --plan "${LIMIT_ARG[@]}"
done
mkdir -p runs/rtg/norm
MAX_LEN=${MAX_LEN:-16384} serve_model "$PORT" "$NAME" "${MODEL:-${MODEL_DIR:-$HOME/models}/Qwen2.5-32B-Instruct}" "$LOGF"
for inst in ${INSTANCES:-r1-build r2-build}; do
  for task in art9 map; do
    "$PY" -m rtg.text.normalize --instance "$inst" --task "$task" --base-url "http://localhost:$PORT/v1" \
      --model "$NAME" --workers "${WORKERS:-32}" "${LIMIT_ARG[@]}"
  done
done
log "done → on the RTG host: python -m rtg.text.normalize --instance <i> --task assemble; python experiments/normalize_eval.py --instance <i>"
