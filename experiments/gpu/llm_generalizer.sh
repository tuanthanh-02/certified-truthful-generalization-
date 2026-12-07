#!/usr/bin/env bash
# The INTACT-style baseline (experiments/llm_generalizer.py): serve Qwen3-8B, let it propose truthful
# generalizations for the spans RTG rewrites and keep each only if its own inference attack fails, stop.
# You choose the card and the port; nothing here picks them.
#
#   GPUS=0 PORT=8009 LIMIT=10 bash experiments/gpu/llm_generalizer.sh    # a smoke run first
#   GPUS=0 PORT=8009 bash experiments/gpu/llm_generalizer.sh             # all 398 held-out documents
#   GPUS=0 PORT=8009 RESUME=1 bash experiments/gpu/llm_generalizer.sh    # carry on after a stop
#
# Qwen3-8B is the model the lister already uses, so it is on this host and needs one card.  The paper
# this reproduces used Mistral-7B-Instruct; a 7-8B instruct model is the comparable size.
#
# Scale, measured with --plan on r1-pool: 28,524 protected spans over 398 documents, 11,042 distinct
# (family, span) pairs to generalize once each, then one inference attack per candidate tried, stopping
# at the first safe one — so between 28k and 143k short calls on a 2,400-character window.  The
# candidate stage is cached by (family, span) in the store, so a rerun only does what is missing; the
# selection stage releases DOC_WORKERS documents at once and appends each as it lands, and RESUME=1
# keeps the documents already in the output file.  Measured on 2026-12-02: the candidate stage did
# 10,653 calls in 14 minutes at 16 workers, while the selection stage one call at a time managed about
# four a second with the card idle, which is why it is no longer one call at a time.
#
# Env: GPUS and PORT (required), INSTANCE (r1-pool), MODEL (Qwen/Qwen3-8B), NAME (qwen3-8b),
#      CANDIDATES (5), WINDOW (1200), WORKERS (16), DOC_WORKERS (= WORKERS), RESUME (0),
#      RAW_EMPTY (0, a diagnostic that prints unparsed answers and stops), LIMIT (0 = all),
#      and the paths of common.sh.
# Output: runs/rtg/e1/llm_generalizer.<instance>.jsonl and .store/candidates.jsonl
# After this, on the RTG host (CPU): python experiments/attr_attack.py --prepare, which picks the file
# up as a sixth variant, then --score as usual.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$RTG_ROOT"

INSTANCE=${INSTANCE:-r1-pool}
NAME=${NAME:-qwen3-8b}
: "${GPUS:?set GPUS to the card for the server, e.g. GPUS=0}"
: "${PORT:?set PORT to a free port of your choice, e.g. PORT=8009}"

[ -f "runs/rtg/render/$INSTANCE/lambda/l_matrix.release.json" ] || {
  log "missing the L matrix for $INSTANCE — run lambda_mono.py --dump-l first"; exit 1; }

serve_model "$PORT" "$NAME" "${MODEL:-Qwen/Qwen3-8B}" "runs/rtg/e1/llm_generalizer.$INSTANCE.server.log"

ARGS=(--instance "$INSTANCE" --base-url "http://localhost:$PORT/v1" --model "$NAME"
      --candidates "${CANDIDATES:-5}" --window "${WINDOW:-1200}" --workers "${WORKERS:-16}"
      --doc-workers "${DOC_WORKERS:-${WORKERS:-16}}")
[ -n "${LIMIT:-}" ] && [ "${LIMIT:-0}" != 0 ] && ARGS+=(--limit "$LIMIT")
[ "${RESUME:-0}" != 0 ] && ARGS+=(--resume)
[ "${RAW_EMPTY:-0}" != 0 ] && ARGS+=(--raw-empty "$RAW_EMPTY")

"$PY" experiments/llm_generalizer.py "${ARGS[@]}"
log "done → runs/rtg/e1/llm_generalizer.$INSTANCE.jsonl"
