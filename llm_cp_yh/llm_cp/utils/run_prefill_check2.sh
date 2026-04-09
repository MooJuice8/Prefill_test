#!/bin/bash
# Wrapper to sweep prefill_check2.py across rotations/methods/seq_lens.
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash run_prefill_check2.sh [extra_args]
# Defaults:
#   MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
#   CP_SIZES from env CP_SIZES or defaults to (2 4 8)
#
# Notes:
# - WORLD_SIZE must equal cp_size per launch (CP-only).
# - Customize SEQ_LENS/METHODS/ROTATIONS below.

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
CP_SIZES=(${CP_SIZES:-2 4 8})

# Graceful termination
INTERRUPTED=0
cleanup() {
  INTERRUPTED=1
  echo "[CLEANUP] Caught signal, stopping torchrun..."
  pkill -9 -f "torchrun" 2>/dev/null || true
  pkill -9 -f "prefill_check2.py" 2>/dev/null || true
  exit 130
}
trap cleanup SIGINT SIGTERM

ROTATIONS=("allgather" "alltoall")
SEQ_LENS=(4096 8192 16384 32768 65536 131072)
METHODS=("all")  # expands to full list in prefill_check2.py
SCALING_MODE="local"
WARMUP=${WARMUP:-3}
ITERS=${ITERS:-10}

UTILS_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ_ROOT="$(cd "${UTILS_DIR}/../.." && pwd)"
CSV_OUT=${CSV_OUT:-${UTILS_DIR}/prefill_results2.csv}
TIMEOUT_SECONDS=${TIMEOUT_SECONDS:-180}

export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-NVL}
export HF_HOME=${HF_HOME:-/data/mhkim/.cache}
export PYTHONPATH="${PROJ_ROOT}:${PYTHONPATH:-}"
# NCCL watchdog / hang mitigation
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-180}

# Optional: run eviction-only experiment (skip baseline/quant/recomp/etc.)
# Usage:
#   EVICT_ONLY=1 bash run_prefill_check2.sh
# You can still override METHODS/SEQ_LENS/ROTATIONS via env vars below if needed.
EVICT_ONLY=${EVICT_ONLY:-0}
if [[ "${EVICT_ONLY}" == "1" ]]; then
  METHODS=("evict0.7" "evict0.8")
  # Write to a separate CSV by default to avoid mixing with full sweep.
  if [[ -z "${CSV_OUT+x}" || "${CSV_OUT}" == "${UTILS_DIR}/prefill_results2.csv" ]]; then
    CSV_OUT="${UTILS_DIR}/prefill_results2_evict.csv"
  fi
fi


for CP_SIZE in "${CP_SIZES[@]}"; do
  export WORLD_SIZE=${CP_SIZE}
  case "${CP_SIZE}" in
    2) export CUDA_VISIBLE_DEVICES=0,1 ;;
    4) export CUDA_VISIBLE_DEVICES=0,1,2,3 ;;
    8) export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ;;
    *) echo "[SKIP] Unsupported CP_SIZE=${CP_SIZE} (expected 2,4,8)"; continue ;;
  esac
  echo "[RUN] model=${MODEL_PATH} cp_size=${CP_SIZE} rotations=${ROTATIONS[*]} seq_lens=${SEQ_LENS[*]} methods=${METHODS[*]} warmup=${WARMUP} iters=${ITERS} csv=${CSV_OUT}"

  # Resume is handled by prefill_check2.py reading CSV_OUT. Restart up to 50 cycles.
  set +e
  attempt=0
  while (( attempt < 50 )); do
    attempt=$((attempt+1))
    echo "[ATTEMPT ${attempt}/50] cp_size=${CP_SIZE} timeout=${TIMEOUT_SECONDS}s csv=${CSV_OUT}"
    # Use a randomized master port per attempt to avoid rendezvous conflicts with
    # orphaned workers from a previous timed-out run.
    MASTER_PORT=$((12000 + (RANDOM % 20000)))
    export MASTER_PORT

    timeout --signal=SIGTERM --kill-after=15s "${TIMEOUT_SECONDS}" \
      torchrun --standalone --nproc_per_node="${CP_SIZE}" \
        "${UTILS_DIR}/prefill_check2.py" \
        --model_name_or_path "${MODEL_PATH}" \
        --rotations "${ROTATIONS[@]}" \
        --seq_lens "${SEQ_LENS[@]}" \
        --methods "${METHODS[@]}" \
        --scaling_mode "${SCALING_MODE}" \
        --warmup "${WARMUP}" \
        --iters "${ITERS}" \
        --csv_out "${CSV_OUT}" \
        "$@"
    rc=$?
    if [[ $rc -eq 0 ]]; then
      break
    else
      echo "[RESTART] torchrun exited with code ${rc}; restarting (resume via CSV=${CSV_OUT})..."
      # Best-effort cleanup: timeout sometimes kills only the launcher while workers linger.
      pkill -9 -f "torchrun" 2>/dev/null || true
      pkill -9 -f "prefill_check2.py" 2>/dev/null || true
      sleep 1
    fi
  done
  set -e
done


