#!/usr/bin/env bash
# Base lister of RTG on a GPU host (docs/experiments.md §4.1): prompt v6 + six headings, Qwen3-8B,
# run 0 at T = 0 and runs 1-5 at T = 0.7 (seeds 0-4). You choose the card and the port; nothing here picks them.
#
#   GPUS=0 PORT=8001 SMOKE=1 bash experiments/gpu/lister.sh r1-build   # smoke: 5 judgments, run 0 (80 calls, ~2 min once up)
#   GPUS=0 PORT=8001 bash experiments/gpu/lister.sh r1-build           # 400 judgments × 6 runs × 16 headings ≈ 38k calls, ~1 h
#                                                            # (+ 5 short screening calls per judgment and run, v3)
#   GPUS=0 PORT=8001 bash experiments/gpu/lister.sh r2-build           # 1 812 biographies × 6 × 11 ≈ 120k short calls, ~1-2 h
#   r1-pool / r2-pool refuse to run until the prompts are frozen (python -m rtg.text.lister --freeze, after build).
#   Two cards: one shell per card, each its own server and port, e.g.
#     GPUS=0 PORT=8001 SHARD=0/2 bash experiments/gpu/lister.sh r1-pool
#     GPUS=1 PORT=8011 SHARD=1/2 bash experiments/gpu/lister.sh r1-pool
#
# Env: GPUS (required unless a qwen3-8b server already answers on PORT), PORT (required), MEM_UTIL (0.85),
#      WORKERS (64), RUNS (0,1,2,3,4,5), LIMIT, SMOKE, SHARD (i/n), VARIANT (v3: prompt variant of the five Art. 9 headings,
#      chosen on r1-tune 2026-10-28), and the paths of common.sh.
# Output: $RTG_ROOT/runs/rtg/lister/<instance>/run{0..5}.jsonl (+ server.log). Resumable: re-run the same
#         command. Copy the directory back to the RTG host if the filesystem is not shared, then run
#         python experiments/lister_recall.py --instance <instance>   (CPU).
set -euo pipefail
INSTANCE=${1:?usage: GPUS=<cards> PORT=<port> bash $0 r1-build|r2-build|r1-pool|r2-pool}
source "$(dirname "$0")/common.sh"
: "${PORT:?set PORT to a free port of your choice for the vLLM server, e.g. PORT=8002}"
OUT=$RTG_ROOT/runs/rtg/lister/$INSTANCE
[ "${SMOKE:-0}" = 1 ] && { OUT=$OUT.smoke; LIMIT=${LIMIT:-5}; RUNS=${RUNS:-0}; }
mkdir -p "$OUT"
LOG=$OUT/server${SHARD:+.s${SHARD%%/*}}.log
cd "$RTG_ROOT"
# plan only: fails early (unfrozen pool, missing data) before a GPU is taken
"$PY" -m rtg.text.lister --instance "$INSTANCE" --variant "${VARIANT:-v3}" --out "$OUT" ${LIMIT:+--limit $LIMIT} \
  --runs "${RUNS:-0,1,2,3,4,5}" ${SHARD:+--shard $SHARD} --plan
serve_model "$PORT" qwen3-8b "${MODEL:-Qwen/Qwen3-8B}" "$LOG"
"$PY" -m rtg.text.lister --instance "$INSTANCE" --variant "${VARIANT:-v3}" --out "$OUT" ${LIMIT:+--limit $LIMIT} \
  --runs "${RUNS:-0,1,2,3,4,5}" ${SHARD:+--shard $SHARD} --base-url "http://localhost:$PORT/v1" --model qwen3-8b \
  --workers "${WORKERS:-64}"
log "done: $OUT"
