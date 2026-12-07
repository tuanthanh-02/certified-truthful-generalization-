#!/usr/bin/env bash
# One attacker against every method (experiments/attr_attack.py): serve a local model, ask it to infer the
# protected values from six versions of each held-out document -- all-root, RTG, token-level DP at eps 1
# and 10, the LLM anonymizer, and the INTACT-style truthful generalizer -- and stop.  You choose the cards
# and the port.  The store is content-addressed, so adding the sixth variant asks only its own questions:
# 2,075 of 12,435 on 2026-12-02, the other 10,360 already answered.
#
#   GPUS=0,1 PORT=8007 LIMIT=20 bash experiments/gpu/attr_attack.sh gemma4-26b    # smoke run first
#   GPUS=0,1 PORT=8007 bash experiments/gpu/attr_attack.sh gemma4-26b             # all held-out documents
#
# gemma4-26b is S, the open-weight member of the certifying ensemble, so the attack on the baselines is the
# same attacker the certificate is measured against.  Two adjacent cards, as for every candidate
# (bakeoff.sh records why); if the server goes silent before "EngineCore failed to start", it hung in
# the NCCL rendezvous: retry the pair with NCCL_P2P_DISABLE=1 (see llm_anon.sh).
#
# Before this, on the RTG host (CPU):   python experiments/attr_attack.py --prepare
# After this, on the RTG host (CPU):    python experiments/attr_attack.py --score
# Env: GPUS and PORT (required), INSTANCE (r1-pool), WORKERS (16), MEM_UTIL (0.85), MAX_LEN (16384),
#      RTG_SKIP_PREFLIGHT=1 to run every check off and launch regardless.
# The answer store is content-addressed: an interrupted run resumes and asks only what is missing.
set -euo pipefail
NAME=${1:?usage: GPUS=<cards> PORT=<port> bash $0 gemma4-26b}
source "$(dirname "$0")/common.sh"
cd "$RTG_ROOT"

# MODEL overrides the repo id with a directory of weights, for a host whose HF cache lacks the
# model (the cache is per host): MODEL=/path/to/gemma-4-26B-A4B-it bash $0 gemma4-26b
# WEIGHTS_GIB is what the whole model occupies once loaded, measured, not guessed: a TP=2 run logs
# "Model loading took 25.04 GiB memory" per rank, so gemma4-26b is 50.1 GiB in total.  The number is
# here because how many cards are needed depends on how big they are, which the next block measures.
case "$NAME" in
  gemma4-26b)     MODEL=${MODEL:-google/gemma-4-26B-A4B-it}; WEIGHTS_GIB=50.1 ;;
  qwen36-27b)     MODEL=${MODEL:-Qwen/Qwen3.6-27B};          WEIGHTS_GIB=54.0 ;;
  *) log "unknown candidate '$NAME'"; exit 1 ;;
esac

INSTANCE=${INSTANCE:-r1-pool}
: "${PORT:?set PORT to a free port of your choice for the vLLM server, e.g. PORT=8007}"
N_CARDS=$(awk -F, '{print NF}' <<< "${GPUS:?set GPUS to the cards for this model, e.g. GPUS=0,1}")
# How many cards are enough is a question about memory, not about a count.  This guard used to read
# "needs two cards on 47.4 GiB hardware", which is right for the A6000s it was written on and refuses a
# single 80 GiB card that fits the model with room to spare (2026-12-03).  So measure: vLLM may use
# MEM_UTIL of each listed card's TOTAL memory, and the weights must fit in the sum of that.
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
else
  log "no nvidia-smi; cannot check that GPUS=$GPUS can hold ${WEIGHTS_GIB} GiB"
fi

V="runs/rtg/e1/attr_attack.$INSTANCE.variants.jsonl"
[ -s "$V" ] || { log "missing $V -- run: python experiments/attr_attack.py --prepare --instance $INSTANCE"; exit 1; }
# A smoke run asks about the first LIMIT documents.  This is passed through, never by trimming the
# variants file: a copy swapped back by a trap is lost to kill -9, and --score would then quietly
# report numbers for 20 documents as if they were the whole split.
LIM=(${LIMIT:+--limit "$LIMIT"})
"$PY" experiments/attr_attack.py --instance "$INSTANCE" --plan "${LIM[@]}"

serve_model "$PORT" "$NAME" "$MODEL" "runs/rtg/e1/attr_attack.$INSTANCE.server.log"
"$PY" experiments/attr_attack.py --instance "$INSTANCE" --base-url "http://localhost:$PORT/v1" \
  --model "$NAME" --workers "${WORKERS:-16}" "${LIM[@]}"
log "done -> on the RTG host: python experiments/attr_attack.py --instance $INSTANCE --score"
