#!/usr/bin/env bash
# Lister on both pools, one vLLM server per card, documents split evenly (docs/experiments.md §4.1, §7).
# Each card runs its shard of r1-pool, then its shard of r2-pool; nothing waits on another card.
#
#   CARDS="0 1 2" PORTS="8001 8011 8021" bash experiments/gpu/lister_pool.sh   # 3 cards: ≈ 5.5 h (r1-pool)
#                                                                              # + ≈ 0.5 h (r2-pool)
#
# Card k (k-th entry of CARDS) serves on the k-th entry of PORTS and runs SHARD=k/n (documents k, k+n, …). Keep the
# same number of cards when resuming a pool: a run started with n shards resumes only with n shards. Runs in the background with
# nohup, so closing the terminal is fine. Logs: $RTG_ROOT/runs/rtg/lister/pool.card<k>.log (progress) and
# runs/rtg/lister/<instance>/server.s<k>.log (vLLM). Resumable: re-run the same command after a failure.
# Env: CARDS and PORTS (required, same length), and everything lister.sh / common.sh take (MEM_UTIL, WORKERS, paths).
set -euo pipefail
: "${CARDS:?set CARDS to the cards to use, e.g. CARDS=\"0 1 2\"}"
: "${PORTS:?set PORTS to one free port per card, e.g. PORTS=\"8001 8011 8021\"}"
source "$(dirname "$0")/common.sh"
read -ra C <<< "$CARDS"
read -ra P <<< "$PORTS"
n=${#C[@]}
[ "${#P[@]}" -eq "$n" ] || { log "PORTS has ${#P[@]} entries, CARDS has $n"; exit 1; }
mkdir -p "$RTG_ROOT/runs/rtg/lister"
cd "$RTG_ROOT"
for inst in r1-pool r2-pool; do      # fail now, before any GPU is taken, if the prompts are not frozen
  "$PY" -m rtg.text.lister --instance "$inst" --variant "${VARIANT:-v3}" --plan
done
for k in "${!C[@]}"; do
  port=${P[$k]}
  logf=$RTG_ROOT/runs/rtg/lister/pool.card$k.log
  nohup bash -c "GPUS=${C[$k]} PORT=$port SHARD=$k/$n bash experiments/gpu/lister.sh r1-pool && \
                 GPUS=${C[$k]} PORT=$port SHARD=$k/$n bash experiments/gpu/lister.sh r2-pool" > "$logf" 2>&1 < /dev/null &
  log "card ${C[$k]}: shard $k/$n on :$port, pid $! (log: $logf)"
done
log "started $n workers. Follow with: tail -f $RTG_ROOT/runs/rtg/lister/pool.card*.log"
