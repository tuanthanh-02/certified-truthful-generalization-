#!/usr/bin/env bash
# Start one OpenAI-compatible vLLM server.  common.sh's start_model calls this; it is not meant to be run
# by hand, but it can be:
#   ANON_GPUS=0 ANON_MODEL=/path/to/Qwen3-8B ANON_NAME=qwen3-8b ANON_PORT=8001 bash experiments/gpu/serve_vllm.sh
# Hybrid-thinking models (Qwen3) have thinking switched off per request by the client, not here.
set -euo pipefail
ENV_DIR=${ENV_DIR:-$HOME/nlp}
# The env's sqlite3/libicu needs the env's newer libstdc++ (the system one lacks CXXABI_1.3.15).
export LD_LIBRARY_PATH=$ENV_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# The env's bin must come first: FlashInfer JIT-compiles its sampling kernel by calling `ninja`, and on one
# host /usr/local/bin/ninja is a pip wrapper whose interpreter has no ninja module, which killed the engine
# at startup on 2026-10-15.  The env ships a real ninja binary.
export PATH=$ENV_DIR/bin:$PATH

# GPUs are never chosen for you: set ANON_GPUS, or export CUDA_VISIBLE_DEVICES.
MODEL=${ANON_MODEL:-Qwen/Qwen3-8B}; NAME=${ANON_NAME:-qwen3-8b}
PORT=${ANON_PORT:-8001}; GPUS=${ANON_GPUS:-${CUDA_VISIBLE_DEVICES:-}}

# A repo id that is not in the HF cache makes vLLM download tens of GB with almost no output, which looks
# exactly like a hang at startup (2026-10-16).  The weights on this host live as plain directories under
# $MODEL_DIR, so when a repo id is given and the matching directory exists, say so and stop.
MODEL_DIR=${MODEL_DIR:-$HOME/models}
if [ ! -d "$MODEL" ] && [ -n "$MODEL" ]; then
  # HF_HUB_CACHE overrides HF_HOME/hub and is what this host actually uses.  Checking only HF_HOME said
  # "not cached" for a model that was cached, and vLLM re-downloaded 16 GB while the log looked like a
  # hang (2026-11-23).
  CACHE=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--${MODEL//\//--}
  LOCAL=$MODEL_DIR/${MODEL##*/}
  if [ ! -d "$CACHE" ] && [ -d "$LOCAL" ]; then
    echo "'$MODEL' is not in the HF cache ($CACHE), but the weights are on disk:"
    echo "    ANON_MODEL=$LOCAL ANON_NAME=$NAME bash $0"
    echo "Pass the directory, not the repo id: a repo id would start a multi-GB download that looks like a hang."
    exit 1
  fi
  if [ ! -d "$CACHE" ]; then
    echo "WARNING: '$MODEL' is neither a directory nor in the HF cache; vLLM will try to download it."
    echo "         Local weights available: $(ls "$MODEL_DIR" 2>/dev/null | tr '\n' ' ')"
    echo "         Press Ctrl-C within 10s to abort."; sleep 10
  fi
fi

# VLLM_EXTRA_ARGS: further vllm flags, word-split.  On PCIe A6000 pairs the custom all-reduce can die at
# warm-up with "CUDA error: unspecified launch failure" (2026-10-20); --disable-custom-all-reduce falls
# back to NCCL, and common.sh passes it whenever more than one card is used.
if [ -z "$GPUS" ]; then
  echo "No GPU selected. Example: ANON_GPUS=4,5 bash $0   (or: CUDA_VISIBLE_DEVICES=4,5 bash $0)"; exit 1
fi
TP=$(awk -F, '{print NF}' <<< "$GPUS")   # tensor-parallel size = number of GPUs listed

echo "serving $MODEL as '$NAME' on :$PORT, GPUs=$GPUS (TP=$TP), mem util=${MEM_UTIL:-0.85}"
CUDA_VISIBLE_DEVICES=$GPUS exec "$ENV_DIR/bin/vllm" serve "$MODEL" \
  --served-model-name "$NAME" --port "$PORT" \
  --tensor-parallel-size "$TP" --gpu-memory-utilization "${MEM_UTIL:-0.85}" \
  --max-model-len "${MAX_LEN:-32768}" --max-num-seqs "${MAX_SEQS:-128}" \
  --enable-prefix-caching ${VLLM_EXTRA_ARGS:-}
