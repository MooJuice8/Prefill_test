#!/bin/bash
# Wrapper to sweep prefill_check.py across common rotations/methods/seq_lens.
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash run_prefill_check.sh [extra_args]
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
}
trap cleanup SIGINT SIGTERM

ROTATIONS=("allgather" "alltoall")
SEQ_LENS=(4096 8192 16384 32768 65536 131072)
METHODS=("all")  # expands to full list in prefill_check.py
SCALING_MODE="local"

export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-NVL}
export HF_HOME=${HF_HOME:-/data/mhkim/.cache}
UTILS_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ_ROOT="$(cd "${UTILS_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJ_ROOT}:${PYTHONPATH:-}"
# NCCL watchdog / hang mitigation
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}

for CP_SIZE in "${CP_SIZES[@]}"; do
  export WORLD_SIZE=${CP_SIZE}
  case "${CP_SIZE}" in
    2) export CUDA_VISIBLE_DEVICES=0,1 ;;
    4) export CUDA_VISIBLE_DEVICES=0,1,2,3 ;;
    8) export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ;;
    *) echo "[SKIP] Unsupported CP_SIZE=${CP_SIZE} (expected 2,4,8)"; continue ;;
  esac
  echo "[RUN] model=${MODEL_PATH} cp_size=${CP_SIZE} rotations=${ROTATIONS[*]} seq_lens=${SEQ_LENS[*]} methods=${METHODS[*]}"

  torchrun --standalone --nproc_per_node="${CP_SIZE}" \
    "${UTILS_DIR}/prefill_check.py" \
    --model_name_or_path "${MODEL_PATH}" \
    --cp_sizes "${CP_SIZE}" \
    --rotations "${ROTATIONS[@]}" \
    --seq_lens "${SEQ_LENS[@]}" \
    --methods "${METHODS[@]}" \
    --scaling_mode "${SCALING_MODE}" \
    "$@"
done


# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash run_prefill_check.sh [extra_args]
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
}
trap cleanup SIGINT SIGTERM

ROTATIONS=("allgather" "alltoall")
SEQ_LENS=(4096 8192 16384 32768 65536 131072)
METHODS=("all")  # expands to full list in prefill_check.py
SCALING_MODE="local"

export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-NVL}
export HF_HOME=${HF_HOME:-/data/mhkim/.cache}
UTILS_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ_ROOT="$(cd "${UTILS_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJ_ROOT}:${PYTHONPATH:-}"
# NCCL watchdog / hang mitigation
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}

for CP_SIZE in "${CP_SIZES[@]}"; do
  export WORLD_SIZE=${CP_SIZE}
  case "${CP_SIZE}" in
    2) export CUDA_VISIBLE_DEVICES=0,1 ;;
    4) export CUDA_VISIBLE_DEVICES=0,1,2,3 ;;
    8) export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ;;
    *) echo "[SKIP] Unsupported CP_SIZE=${CP_SIZE} (expected 2,4,8)"; continue ;;
  esac
  echo "[RUN] model=${MODEL_PATH} cp_size=${CP_SIZE} rotations=${ROTATIONS[*]} seq_lens=${SEQ_LENS[*]} methods=${METHODS[*]}"

  torchrun --standalone --nproc_per_node="${CP_SIZE}" \
    "${UTILS_DIR}/prefill_check.py" \
    --model_name_or_path "${MODEL_PATH}" \
    --cp_sizes "${CP_SIZE}" \
    --rotations "${ROTATIONS[@]}" \
    --seq_lens "${SEQ_LENS[@]}" \
    --methods "${METHODS[@]}" \
    --scaling_mode "${SCALING_MODE}" \
    "$@"
done

