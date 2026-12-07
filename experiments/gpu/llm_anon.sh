#!/usr/bin/env bash
# The LLM anonymizer baseline (Staab et al., arXiv 2402.13846): serve a local model, run the adversarial
# anonymize/attack loop on the sentences RTG rewrites, stop.  You choose the cards and the port.
#
#   GPUS=0,1 PORT=8005 LIMIT=60 bash experiments/gpu/llm_anon.sh qwen36-27b     # pilot, ~14k requests
#   GPUS=0,1 PORT=8005 bash experiments/gpu/llm_anon.sh qwen36-27b              # all of build, ~66k
#   GPUS=2,3 PORT=8006 INSTANCE=r1-pool bash experiments/gpu/llm_anon.sh qwen36-27b
#
# qwen36-27b and not gemma4-26b: gemma is S, a member of the certifying ensemble, and the anonymizer
# should not be the same model as an adversary the certificate is measured against.
#
# EVERY candidate needs two cards on 47.4 GiB hardware (bakeoff.sh records why).
# Env: GPUS and PORT (required), INSTANCE (r1-build), LIMIT (0 = all), ROUNDS (2), WORKERS (32),
#      NLI_DEVICE (cpu; e.g. cuda:2 to score on a third, free card -- ~13k pairs are slow on a CPU),
#      MEM_UTIL (0.85).  Lower it when the cards are not empty: the pool run on 2026-11-13 died
#      with "Free memory on device cuda:0 (40.05/47.4 GiB) ... less than desired GPU memory
#      utilization (0.85, 40.29 GiB)" -- short by 0.24 GiB.  MEM_UTIL=0.80 clears it.
#
# If the server logs the two workers and then goes SILENT for many minutes before
# "EngineCore failed to start", it hung in the NCCL rendezvous, not in anything this repo
# controls.  Seen on 2026-11-14 with GPUS=0,4; the runs that work used an adjacent pair.
# Prefer two adjacent cards, and if a pair still hangs, retry it with NCCL_P2P_DISABLE=1.
# Output: runs/rtg/e1/llm_anon.<instance>[.n<limit>].{md,json} and a resumable .store beside them;
# an interrupted run picks up where it stopped.
set -euo pipefail
NAME=${1:?usage: GPUS=<cards> PORT=<port> bash $0 qwen36-27b|gemma4-26b|qwen3-30b-a3b}
source "$(dirname "$0")/common.sh"
cd "$RTG_ROOT"

case "$NAME" in
  gemma4-26b)     MODEL=google/gemma-4-26B-A4B-it ;;
  qwen36-27b)     MODEL=Qwen/Qwen3.6-27B ;;
  qwen3-30b-a3b)  MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 ;;
  *) log "unknown candidate '$NAME'"; exit 1 ;;
esac

INSTANCE=${INSTANCE:-r1-build}
: "${PORT:?set PORT to a free port of your choice for the vLLM server, e.g. PORT=8005}"
N_CARDS=$(awk -F, '{print NF}' <<< "${GPUS:?set GPUS to the cards for this model, e.g. GPUS=0,1}")
[ "$N_CARDS" -ge 2 ] || { log "$NAME needs two cards on 47.4 GiB hardware; GPUS=$GPUS has $N_CARDS"; exit 1; }

ARGS=(--instance "$INSTANCE" --base-url "http://localhost:$PORT/v1" --model "$NAME"
      --rounds "${ROUNDS:-2}" --workers "${WORKERS:-32}" ${LIMIT:+--limit "$LIMIT"})

# Fail before a GPU is taken if the render is not there.
"$PY" experiments/llm_anonymizer.py "${ARGS[@]}" --plan

mkdir -p runs/rtg/e1
serve_model "$PORT" "$NAME" "$MODEL" "runs/rtg/e1/llm_anon.$INSTANCE.server.log"
# The NLI gate runs on the CPU unless told otherwise: the model server owns these cards.
"$PY" experiments/llm_anonymizer.py "${ARGS[@]}" --device "${NLI_DEVICE:-cpu}"
log "done → runs/rtg/e1/llm_anon.$INSTANCE*.md"
