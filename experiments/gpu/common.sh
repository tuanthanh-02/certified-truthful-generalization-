# Sourced by every script in experiments/gpu/ (§7 "GPU layout").
# Nothing here chooses a GPU: each script requires GPUS, which goes to serve_vllm.sh as ANON_GPUS.
# Every path can be overridden for another host; the defaults are the paths of the host the code was written on.
RTG_ROOT=${RTG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
ENV_DIR=${ENV_DIR:-$HOME/nlp}
PY=${PY:-$ENV_DIR/bin/python}
HF_HOME_WAS_SET=${HF_HOME:+yes}
export HF_HOME=${HF_HOME:-${HOME}/.cache/huggingface}
# This path is per host, not shared: the model cache is a local disk on each host (different
# host-A), so the same path holds a different cache on each machine, and a model one host can serve
# may be absent on the next.  On 2026-11-16 gemma-4-26B was in host-A's copy (49.9 GiB, there since
# October) and in host-A's not at all: two attack_s.sh runs there sat silent for 15 and 25 minutes
# and died, because serve_vllm.sh said truthfully that the model was not cached and vLLM then began
# downloading 50 GiB, which it reports by printing nothing.  The interrupted download left a snapshot
# holding the index and the smaller shard, and a run against *that* fails with "Weight files referenced in
# index but missing".  check_model below is the guard for both: it opens every shard the index names and
# exits before a card is taken.  HF_HUB_OFFLINE is deliberately left unset — with the preflight in front
# of it, it adds nothing, and setting it turns a half-downloaded snapshot into a traceback 80 lines deep.
# The server writes caches under $HOME: vLLM to ~/.cache/vllm, FlashInfer to ~/.cache/flashinfer,
# Triton to ~/.triton, and vLLM's usage reporter to ~/.config/vllm.  On 2026-11-15 three starts died in
# turn on exactly those three paths under the cache root, each with PermissionError, while a run the
# day before had written them: the account the server runs as differs from the owner of that $HOME, and
# ~/.cache there is mode 700.  Redirecting one library at a time just moves the failure to the next one,
# so the server gets a writable HOME of its own, under the shared cache every run already uses.  The
# explicit variables below are kept as well, so a reader can see where each cache went.
export RTG_SERVER_HOME=${RTG_SERVER_HOME:-$HOME/.cache/rtg-server-home}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$RTG_SERVER_HOME/.cache/vllm}
# FlashInfer appends ".cache/flashinfer" to its base, so the base is a home-like directory, not the cache.
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$RTG_SERVER_HOME}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$RTG_SERVER_HOME/.triton/cache}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$RTG_SERVER_HOME/.cache}
export XDG_CONFIG_HOME=${XDG_CONFIG_HOME:-$RTG_SERVER_HOME/.config}
# Thread pools, capped because these servers share a host.  Rayon, which the Rust tokenizer builds its
# global pool on, sizes that pool by core count, so on a 128-core machine a third server asks for threads
# the per-user limit has already given out.  On 2026-11-16 attr_attack.sh died exactly there, beside two
# attack_s.sh runs, after the weights had loaded and the chat template was read:
#   panicked at rayon-core/src/registry.rs: The global thread pool has not been initialized.:
#   ThreadPoolBuildError { kind: IOError(Os { code: 11, kind: WouldBlock, ... }) }
# EAGAIN from pthread_create, not a vLLM problem, and the same run alone had started.  Tokenisation is a
# small part of the work here (one pass over a document per request), so a small pool costs little.
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-8}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export VLLM_NO_USAGE_STATS=${VLLM_NO_USAGE_STATS:-1}   # it writes to ~/.config/vllm and fails noisily
export ENV_DIR
export PYTHONPATH=$RTG_ROOT${PYTHONPATH:+:$PYTHONPATH}
export LD_LIBRARY_PATH=$ENV_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

log() { echo "[$(date '+%F %T')] $*"; }

# Fail before a GPU is taken, not 90 seconds into a load: a cache that cannot be written kills the
# engine at startup, and the traceback names a file deep in flashinfer rather than the real problem.
check_caches() {
  if [ "${RTG_SKIP_PREFLIGHT:-0}" != 0 ]; then
    log "RTG_SKIP_PREFLIGHT=1: skipping the cache check -- you own the outcome"
    return 0
  fi
  local d
  for d in "$HF_HOME" "$RTG_SERVER_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" \
           "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer"; do
    mkdir -p "$d" 2>/dev/null || true
    if [ ! -d "$d" ] || [ ! -w "$d" ]; then
      log "cache directory not writable: $d"
      # Print who and what, because the usual cause is an ownership mismatch and the usual guess is
      # a full disk.  $HOME/.cache here is mode 700, so any account but its owner fails exactly this
      # way, and vLLM then dies much later inside flashinfer with a path and no explanation.
      log "  you are uid $(id -u) ($(id -un)), groups: $(id -Gn)"
      local up=$d
      while [ "$up" != "/" ] && [ ! -e "$up" ]; do up=$(dirname "$up"); done
      log "  nearest existing parent: $(ls -ld "$up" 2>&1)"
      log "  leave the cache variables unset to use the default cache,"
      log "  which is group-writable (mlcache).  If you are not in that group, point the server at a"
      log "  directory you can write: RTG_SERVER_HOME=/somewhere/you/own bash $0 ..."
      exit 1
    fi
  done
}

# check_model <model id or dir>: the weights are on this host, in the cache this run will read, and every
# shard the index names opens.  Both failures this guard is for are silent in the server's log — a repo id
# missing from HF_HOME becomes a multi-GB download, and a shard whose symlink does not resolve becomes a
# traceback 80 lines deep — so each is checked here, with its path printed, before a card is taken.
check_model() {
  if [ "${RTG_SKIP_PREFLIGHT:-0}" != 0 ]; then
    log "RTG_SKIP_PREFLIGHT=1: skipping the weight check -- you own the outcome"
    return 0
  fi
  local model=$1 cache dir
  if [ -d "$model" ]; then
    dir=$model                                      # a directory of weights, passed straight to vLLM
  else
    cache=$HF_HOME/hub/models--${model//\//--}
    if [ ! -d "$cache" ]; then
      log "the weights of '$model' are not in this run's HF cache"
      log "  looked for: $cache"
      log "  HF_HOME=$HF_HOME (set in your shell: ${HF_HOME_WAS_SET:-no})"
      log "  that cache holds: $(ls -d "$HF_HOME"/hub/models--*/ 2>/dev/null | sed 's#.*models--##;s#/$##' |
                                 tr '\n' ' ' | cut -c1-200)"
      log "  leave HF_HOME unset to use ${HOME}/.cache/huggingface, or pass a directory of weights"
      exit 1
    fi
    # the revision the hub would pick; with several snapshots, the one refs/main names
    dir=$(ls -d "$cache"/snapshots/*/ 2>/dev/null | head -1)
    [ -f "$cache/refs/main" ] && [ -d "$cache/snapshots/$(cat "$cache/refs/main")" ] &&
      dir=$cache/snapshots/$(cat "$cache/refs/main")
  fi
  # Every file the index names must open.  The shared cache stores one blob per content hash and links
  # the rest to it, so a shard can be listed by name and still be a symlink into nothing.
  "$PY" - "$dir" <<'EOF' || exit 1
import json, os, sys
d = sys.argv[1]
idx = os.path.join(d, "model.safetensors.index.json")
if not os.path.isfile(idx):
    sys.exit(0)                      # a single-file checkpoint: nothing to cross-check
with open(idx) as fh:
    files = sorted(set(json.load(fh)["weight_map"].values()))
bad = []
for f in files:
    p = os.path.join(d, f)
    try:
        with open(p, "rb") as fh:
            fh.read(1)
    except OSError as e:
        bad.append(f"{f}: {e.strerror}" + (f" -> {os.readlink(p)}" if os.path.islink(p) else ""))
if bad:
    print(f"[{__import__('time').strftime('%F %T')}] {len(bad)} of {len(files)} weight files the index "
          f"names do not open, under {d}:")
    for b in bad:
        print(f"    {b}")
    sys.exit(1)
EOF
}

# serve_model <port> <served name> <model id or dir> <log file>
# Reuses a server that already answers on <port> with <served name> (and then leaves it running);
# stops with an error if the port answers with another model.
SERVER_PID=""
# vLLM allocates MEM_UTIL of each card's TOTAL memory, not of what is free, so a card already holding
# someone else's job cannot serve this one -- and it does not fail cleanly: on 2026-12-02 three launches
# on cards that were 97% full died with "WorkerProc initialization failed" and no worker traceback at
# all, because CUDA could not even make a context.  That looks nothing like "the card is busy", so this
# measures it before a card is taken, the way check_model measures the weights.
check_gpu_free() {
  if [ "${RTG_SKIP_PREFLIGHT:-0}" != 0 ]; then
    log "RTG_SKIP_PREFLIGHT=1: skipping the free-memory check -- you own the outcome"
    return 0
  fi
  local gpus=$1 util=$2 bad=0
  command -v nvidia-smi >/dev/null || { log "no nvidia-smi; skipping the free-memory check"; return 0; }
  local out
  out=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -i "$gpus" 2>&1) || {
    log "nvidia-smi could not read cards '$gpus': $out"; exit 1; }
  while IFS=, read -r idx used total; do
    idx=${idx// /}; used=${used// /}; total=${total// /}
    [ -z "$idx" ] && continue
    local need free
    need=$(awk -v t="$total" -v u="$util" 'BEGIN{printf "%d", t*u}')
    free=$((total - used))
    if [ "$free" -lt "$need" ]; then
      log "card $idx has ${free} MiB free but vLLM will ask for ${need} MiB (${util} of ${total} MiB):"
      log "  something else is using it (${used} MiB). Choose other cards, or lower MEM_UTIL."
      bad=1
    else
      log "card $idx: ${free} MiB free, needs ${need} MiB"
    fi
  done <<< "$out"
  # Tensor parallelism splits the model evenly, so two cards of different size give the ranks different
  # budgets, and the smaller one sets the limit.  On 2026-12-03 cards 1 and 3 (47.4 and 44.42 GiB -- card
  # 3 is the only one with ECC on, which reserves memory) computed 40.29 and 37.76 GiB and then hung for
  # 21 minutes waiting to agree on a KV cache size.  This is a warning, not a refusal: llm_anon ran
  # TP=2 across mismatched cards on 2026-11-14 at MEM_UTIL=0.80 and was fine, so the asymmetry is
  # survivable when there is headroom.  It is named here so it is never again invisible.
  local totals
  totals=$(awk -F, '{gsub(/ /,"",$3); print $3}' <<< "$out" | sort -u | tr '\n' ' ')
  if [ "$(wc -w <<< "$totals")" -gt 1 ]; then
    log "WARNING: cards '$gpus' are not the same size (totals: $totals MiB)."
    log "  tensor parallelism gives each rank MEM_UTIL of its OWN card, so the ranks disagree and the"
    log "  smaller card sets the limit. If startup hangs after 'Graph capturing finished', this is why:"
    log "  use cards of equal size, or lower MEM_UTIL until the smaller card has headroom."
  fi
  [ "$bad" = 0 ] || exit 1
}

serve_model() {
  local port=$1 name=$2 model=$3 logf=$4
  local models
  if models=$(curl -s --max-time 5 "http://localhost:$port/v1/models" 2>/dev/null) && [ -n "$models" ]; then
    if grep -q "\"$name\"" <<< "$models"; then log "reusing the server on :$port ($name)"; return 0; fi
    log "port $port answers with another model: $models"; exit 1
  fi
  : "${GPUS:?set GPUS to the card(s) for this server, e.g. GPUS=0}"
  check_caches
  check_model "$model"
  check_gpu_free "$GPUS" "${MEM_UTIL:-0.85}"
  # vLLM binds with SO_REUSEPORT, so a second server on a taken port starts without error and the kernel
  # splits connections between the two (2026-10-29: r2-pool and r1-pool shard 0 both on :8001, one card idle).
  # A lock per port closes the window in which two scripts both see the port free; a plain bind test catches
  # anything else already listening (e.g. a server still loading its weights).
  exec {PORT_LOCK_FD}>"/tmp/rtg-vllm-port-$port.lock"
  flock -n "$PORT_LOCK_FD" || { log "another RTG script is starting a server on :$port; choose another PORT"; exit 1; }
  if ! "$PY" -c "import socket, sys; socket.socket().bind(('0.0.0.0', int(sys.argv[1])))" "$port" 2>/dev/null; then
    log "port $port is already taken by another process; choose another PORT"; exit 1
  fi
  # Keep the previous server's log.  vLLM is started with "> $logf", so every launch used to erase the
  # one before it; on 2026-12-02 a TP=2 hang on gemma4-26b could not be compared with the run of
  # 2026-11-16 that worked, because that log had been overwritten by the launch that failed.  The card
  # pair and the host are in those lines and nowhere else.
  if [ -s "$logf" ]; then
    prev="$logf.$(date -r "$logf" +%Y%m%d-%H%M%S)"
    mv -n "$logf" "$prev" && log "kept the previous server log as $(basename "$prev")"
  fi
  # Provenance, inside the log rather than only on the operator's terminal: the host is not recorded
  # anywhere in a server log, so six failed launches on 2026-12-02 could not be told apart by host.
  printf '# rtg: host=%s uid=%s gpus=%s port=%s model=%s mem_util=%s started=%s\n' \
    "$(hostname)" "$(id -un)" "$GPUS" "$port" "$model" "${MEM_UTIL:-0.85}" "$(date '+%F %T')" > "$logf"
  log "starting $model as '$name' on :$port, GPUS=$GPUS as uid $(id -u) ($(id -un)); caches under $RTG_SERVER_HOME (log: $logf)"
  # vLLM gives up on its own after VLLM_ENGINE_READY_TIMEOUT_S (600 s by default) while weights still load;
  # the first 32B load from the NAS hit that on 2026-10-29. Give it the same budget as the wait below.
  # On a PCIe A6000 pair, vLLM's custom all-reduce needs peer access it does not really have: it either
  # dies at warm-up with "CUDA error: unspecified launch failure" or, worse, runs -- at a tenth of a
  # token per second, which times the RPC out and reads as a hang.  serve_vllm.sh has carried the remedy
  # and the diagnosis since 2026-10-20, naming these very cards; ten launches on 2026-12-02/03
  # rediscovered it the hard way because nothing here passed the flag.  So it is passed by default
  # whenever more than one card is used, and VLLM_EXTRA_ARGS overrides it.
  local tp_cards extra
  tp_cards=$(awk -F, '{print NF}' <<< "$GPUS")
  extra=${VLLM_EXTRA_ARGS-}
  if [ -z "${VLLM_EXTRA_ARGS+x}" ] && [ "$tp_cards" -gt 1 ]; then
    extra="--disable-custom-all-reduce"
    log "TP=$tp_cards: adding --disable-custom-all-reduce (set VLLM_EXTRA_ARGS to override)"
  fi
  VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-$(( ${SERVER_WAIT_MIN:-90} * 60 ))} \
  VLLM_EXTRA_ARGS="$extra" \
  HOME=$RTG_SERVER_HOME \
  ANON_GPUS=$GPUS ANON_PORT=$port ANON_MODEL=$model ANON_NAME=$name MEM_UTIL=${MEM_UTIL:-0.85} \
    MAX_LEN=${MAX_LEN:-16384} ENV_DIR=$ENV_DIR bash "$RTG_ROOT/experiments/gpu/serve_vllm.sh" >> "$logf" 2>&1 < /dev/null &
  SERVER_PID=$!
  trap stop_model EXIT
  # Weights on network storage load at ~50 MB/s: a 32B checkpoint (61 GiB) takes 20+ min the first
  # time, then comes from the host's page cache. Wait up to SERVER_WAIT_MIN and report progress every minute.
  local waited=0 limit=$(( ${SERVER_WAIT_MIN:-90} * 6 ))
  while [ "$waited" -lt "$limit" ]; do
    sleep 10; waited=$((waited + 1))
    kill -0 "$SERVER_PID" 2>/dev/null || { log "server exited"; tail -20 "$logf"; exit 1; }
    curl -s --max-time 5 "http://localhost:$port/v1/models" | grep -q "\"$name\"" && { log "server up"; return 0; }
    if [ $((waited % 6)) -eq 0 ]; then
      log "server still loading ($((waited / 6)) min): $(tr '\r' '\n' < "$logf" | grep -E 'Completed \||Loading|took|Capturing|Started' | tail -1 | cut -c1-120)"
    fi
  done
  log "server not up after ${SERVER_WAIT_MIN:-90} min"; tail -20 "$logf"; exit 1
}

stop_model() {
  [ -n "$SERVER_PID" ] || return 0
  kill "$SERVER_PID" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 2; done
  SERVER_PID=""
}
