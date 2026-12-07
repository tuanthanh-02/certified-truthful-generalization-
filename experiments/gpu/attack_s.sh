#!/usr/bin/env bash
# S, the second certifying adversary (docs/experiments.md §4.6b, §4.7): serve a local model, ask it the
# questions P was asked, stop.  You choose the cards and the port; nothing here picks them.
#
#   GPUS=0,1 PORT=8003 bash experiments/gpu/attack_s.sh gemma4-26b              # S = A1, λ6…λ9, 645 asks
#   GPUS=0,1 PORT=8003 LIMIT=10 bash experiments/gpu/attack_s.sh gemma4-26b     # a smoke run first
#   GPUS=0,1 PORT=8003 MEMBER=H1 bash experiments/gpu/attack_s.sh qwen36-27b    # the held-out adversary
#
# Why this exists: §4.7 reads L = max{A2 on P, A1 on S, A3+, Bayes} and S has never been run, so the
# certificate stands on three of four members.  S costs nothing — it is a local server — and the only thing
# that makes its row usable is that it is asked *exactly* what P was asked, which is why
# experiments/attack_local.py calls attack_paid.build rather than building its own prompts.
#
# EVERY candidate needs two cards: on 47.4 GiB cards all three failed on one (bakeoff.sh records why).
#
# Env: GPUS and PORT (required), MEMBER (S), LEVEL (A1), POINTS (6,7,8,9), K (64), LIMIT (0 = all),
#      WORKERS (1; requests in flight -- 8 keeps the card busy),
#      HOLDOUT (0.5; pass 1.0 to score every document of the split, which is what the 780-document
#      L matrix needs), RTG_SKIP_PREFLIGHT (0),
#      INSTANCE (r1-build), MEM_UTIL (0.85), MAX_LEN (16384), and the paths of common.sh.
# Output: runs/rtg/attack/<instance>-L-<member>/ — the answer store and index.  Then, on the RTG host:
#   python experiments/p_member.py --instance <i> --attack-dir <that dir> --member <m>
set -euo pipefail
NAME=${1:?usage: GPUS=<cards> PORT=<port> bash $0 gemma4-26b|qwen36-27b|qwen3-30b-a3b}
source "$(dirname "$0")/common.sh"
cd "$RTG_ROOT"

# MODEL overrides the repo id with a directory of weights, for a host whose HF cache lacks the
# model (the cache is per host): MODEL=/path/to/gemma-4-26B-A4B-it bash $0 gemma4-26b
case "$NAME" in
  gemma4-26b)     MODEL=${MODEL:-google/gemma-4-26B-A4B-it} ;;
  qwen36-27b)     MODEL=${MODEL:-Qwen/Qwen3.6-27B} ;;
  qwen3-30b-a3b)  MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507} ;;
  *) log "unknown candidate '$NAME'"; exit 1 ;;
esac

INSTANCE=${INSTANCE:-r1-build}
MEMBER=${MEMBER:-S}
: "${PORT:?set PORT to a free port of your choice for the vLLM server, e.g. PORT=8003}"
N_CARDS=$(awk -F, '{print NF}' <<< "${GPUS:?set GPUS to the cards for this model, e.g. GPUS=0,1}")
# How many cards are enough is a question about memory, not about a count: the same guard as
# attr_attack.sh.  "needs two cards" is right for 47.4 GiB cards and refuses a single 80 GiB one that
# fits the model with room to spare (2026-12-03).  WEIGHTS_GIB is measured, not guessed: a TP=2 run
# logs "Model loading took 25.04 GiB memory" per rank for gemma4-26b.
case "$NAME" in
  gemma4-26b)    WEIGHTS_GIB=50.1 ;;
  qwen36-27b)    WEIGHTS_GIB=54.0 ;;
  qwen3-30b-a3b) WEIGHTS_GIB=61.0 ;;
esac
if [ "${RTG_SKIP_PREFLIGHT:-0}" != 0 ]; then
  log "RTG_SKIP_PREFLIGHT=1: not checking that GPUS=$GPUS can hold ${WEIGHTS_GIB} GiB"
elif command -v nvidia-smi >/dev/null; then
  SUM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$GPUS" 2>/dev/null |
            awk '{s += $1} END {print s+0}')
  BUDGET_GIB=$(awk -v m="$SUM_MIB" -v u="${MEM_UTIL:-0.85}" 'BEGIN{printf "%.1f", m*u/1024}')
  if awk -v b="$BUDGET_GIB" -v w="$WEIGHTS_GIB" 'BEGIN{exit !(b < w)}'; then
    log "$NAME needs ${WEIGHTS_GIB} GiB of weights, but GPUS=$GPUS gives only ${BUDGET_GIB} GiB"
    log "  (${MEM_UTIL:-0.85} of ${SUM_MIB} MiB). Add a card, or raise MEM_UTIL if the cards are idle."
    exit 1
  fi
  log "$NAME: ${WEIGHTS_GIB} GiB of weights into ${BUDGET_GIB} GiB on $N_CARDS card(s), TP=$N_CARDS"
fi

# Fail before a GPU is taken if the λ renders are not there.
"$PY" experiments/attack_local.py --instance "$INSTANCE" --base-url "http://localhost:$PORT/v1" \
  --model "$NAME" --member "$MEMBER" --level "${LEVEL:-A1}" --points "${POINTS:-6,7,8,9}" \
  --k "${K:-64}" --holdout "${HOLDOUT:-0.5}" --workers "${WORKERS:-1}" ${LIMIT:+--limit "$LIMIT"} --plan

mkdir -p "runs/rtg/attack/$INSTANCE-L-$MEMBER"
serve_model "$PORT" "$NAME" "$MODEL" "runs/rtg/attack/$INSTANCE-L-$MEMBER/server.log"
"$PY" experiments/attack_local.py --instance "$INSTANCE" --base-url "http://localhost:$PORT/v1" \
  --model "$NAME" --member "$MEMBER" --level "${LEVEL:-A1}" --points "${POINTS:-6,7,8,9}" \
  --k "${K:-64}" --holdout "${HOLDOUT:-0.5}" --workers "${WORKERS:-1}" ${LIMIT:+--limit "$LIMIT"}
log "done → on the RTG host: python experiments/p_member.py --instance $INSTANCE --attack-dir runs/rtg/attack/$INSTANCE-L-$MEMBER --member $MEMBER"
