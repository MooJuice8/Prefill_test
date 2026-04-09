#!/bin/bash
# Simple pairwise-merge prefill runner for GQA patch experiments.
# Mirrors minimal_runner_gqa.sh but runs simple-merge-only sweeps.

set -euo pipefail

# -------------------- user config --------------------
CP_SIZES="${CP_SIZES:-2 4 8}"
SEQ_LENS="${SEQ_LENS:-4096 8192 16384 32768 65536 131072}"
BATCH="${BATCH:-1}"
WARMUP="${WARMUP:-3}"
REPO="${REPO:-Qwen/Qwen2.5-7B-Instruct}"
ROTATES="${ROTATES:-allgather alltoall}"

# Output dirs
BASE_OUT_DIR="${BASE_OUT_DIR:-/data/mhkim/cp_huggingface/prefill_check/gqa_test/prefill_merge}"
RESULTS_DIR="${RESULTS_DIR:-$BASE_OUT_DIR/results_prefill_merge_simple_gqa}"
SQLITE_DIR="${SQLITE_DIR:-$BASE_OUT_DIR/sqlite_dbs_prefill_merge_simple_gqa}"
LOGS_DIR="${LOGS_DIR:-$BASE_OUT_DIR/logs_prefill_merge_simple_gqa}"
PROFILES_DIR="${PROFILES_DIR:-$BASE_OUT_DIR/nsys_profiles_prefill_merge_simple_gqa}"
RUN_TIMEOUT_SEC="${RUN_TIMEOUT_SEC:-300}"
MAX_TIMEOUT_RETRIES="${MAX_TIMEOUT_RETRIES:-0}"

OOM_LOG="$LOGS_DIR/oom_failures.txt"
ERROR_LOG="$LOGS_DIR/other_failures.txt"

mkdir -p "$RESULTS_DIR" "$SQLITE_DIR" "$LOGS_DIR" "$PROFILES_DIR"
touch "$OOM_LOG" "$ERROR_LOG"

STOP_REQUESTED=0

terminate_children () {
  local pids
  pids=$(jobs -pr || true)
  if [[ -n "${pids:-}" ]]; then
    echo "Stopping child processes: $pids"
    kill -TERM $pids 2>/dev/null || true
    sleep 1
    kill -KILL $pids 2>/dev/null || true
  fi
}

on_interrupt () {
  STOP_REQUESTED=1
  echo
  echo "Interrupt received. Terminating all processes for this script..."
  terminate_children
  exit 130
}

trap on_interrupt INT TERM

export MASTER_PORT="${MASTER_PORT:-$((30000 + RANDOM % 30000))}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-300}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export PREFILL_ONLY="${PREFILL_ONLY:-1}"

if [[ "${ENABLE_GQA_DEBUG_LOGS:-0}" == "1" ]]; then
  export LONGBENCH_LOG_GQA_KV="${LONGBENCH_LOG_GQA_KV:-1}"
  export PREFILL_GQA_LOG_COMM="${PREFILL_GQA_LOG_COMM:-1}"
  export LONGBENCH_LOG_RING_QKV="${LONGBENCH_LOG_RING_QKV:-1}"
  export LONGBENCH_DEBUG="${LONGBENCH_DEBUG:-1}"
  export LONGBENCH_DEBUG_VERBOSE="${LONGBENCH_DEBUG_VERBOSE:-1}"
  export LONGBENCH_LOG_GQA_DEBUG="${LONGBENCH_LOG_GQA_DEBUG:-1}"
  export LONGBENCH_LOG_KV_MERGE_SIMPLE="${LONGBENCH_LOG_KV_MERGE_SIMPLE:-1}"
else
  export LONGBENCH_LOG_GQA_KV=0
  export PREFILL_GQA_LOG_COMM=0
  export LONGBENCH_LOG_RING_QKV=0
  export LONGBENCH_DEBUG=0
  export LONGBENCH_DEBUG_VERBOSE=0
  export LONGBENCH_LOG_GQA_DEBUG=0
  export LONGBENCH_LOG_KV_MERGE_SIMPLE=0
fi

# -------------------- scripts mapping --------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_MERGE="${SCRIPT_MERGE:-$SCRIPT_DIR/prefill_merge_simple_gqa.py}"

# -------------------- helpers --------------------
generate_name () {
  local method="$1"; shift
  local rotate="$1"; shift
  local extra="$*"
  local safe_extra
  safe_extra=$(echo "$extra" | tr ' ' '_' | tr '=' '-')
  if [[ -n "$safe_extra" ]]; then
    echo "${method}_cp${CP_SIZE}_seq${SEQ_LEN}_--rotate_${rotate}_${safe_extra}"
  else
    echo "${method}_cp${CP_SIZE}_seq${SEQ_LEN}_--rotate_${rotate}"
  fi
}

run_one () {
  local method="$1"; shift
  local rotate="$1"; shift
  local script="$1"; shift
  local args=("$@")

  local name
  name=$(generate_name "$method" "$rotate" "${args[@]}")

  local out_json="$RESULTS_DIR/${name}.json"
  local nsys_out="$PROFILES_DIR/${name}"
  local rep_path="${nsys_out}.nsys-rep"
  local log_file="$LOGS_DIR/${name}.log"

  echo "============================================================"
  echo "RUN: $method | CP=$CP_SIZE | Seq=$SEQ_LEN | rotate=$rotate"
  [[ ${#args[@]} -gt 0 ]] && echo "ARGS: ${args[*]}"
  echo "NAME: $name"
  echo "============================================================"

  if [[ -f "$out_json" && -f "$rep_path" ]]; then
    echo "  ✓ Skip (already completed)"
    echo "    $out_json"
    echo "    $rep_path"
    echo
    return 0
  fi

  if grep -Fxq "$name" "$OOM_LOG"; then
    echo "  ✓ Skip (previously marked OOM): $name"
    echo
    return 0
  fi

  local status=1
  local attempts=0
  while true; do
    if [[ "$STOP_REQUESTED" -eq 1 ]]; then
      echo "  ✗ Stop requested; aborting run: $name"
      return 130
    fi

    attempts=$((attempts + 1))
    echo "  Attempt #$attempts (timeout=${RUN_TIMEOUT_SEC}s)"

    set +e
    timeout --foreground "${RUN_TIMEOUT_SEC}s" \
      env CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((CP_SIZE - 1)))" \
      nsys profile \
        --trace=cuda,nvtx,osrt \
        --cuda-memory-usage=true \
        --force-overwrite=true \
        --output="$nsys_out" \
      torchrun \
        --nproc_per_node="$CP_SIZE" \
        --nnodes=1 \
        --node_rank=0 \
        --master_addr=localhost \
        --master_port=$((29500 + RANDOM % 1000)) \
        "$script" \
          --repo "$REPO" \
          --seq_len "$SEQ_LEN" \
          --batch "$BATCH" \
          --warmup "$WARMUP" \
          --rotate "$rotate" \
          --output "$out_json" \
          --load_balance \
          "${args[@]}" 2>&1 | tee "$log_file"
    status=${PIPESTATUS[0]}
    set -e

    if [[ "$status" -eq 124 ]]; then
      echo "  ⚠ Timeout after ${RUN_TIMEOUT_SEC}s: $name"
      rm -f "$out_json" "$rep_path"

      if [[ "$STOP_REQUESTED" -eq 1 ]]; then
        echo "  ✗ Stop requested; not retrying."
        return 130
      fi

      if [[ "$MAX_TIMEOUT_RETRIES" -gt 0 && "$attempts" -ge "$MAX_TIMEOUT_RETRIES" ]]; then
        echo "  ✗ Reached timeout retry limit ($MAX_TIMEOUT_RETRIES): $name"
        echo "$name (timeout after ${RUN_TIMEOUT_SEC}s, attempts=$attempts)" >> "$ERROR_LOG"
        return 1
      fi

      echo "  ↻ Retrying timed-out run..."
      sleep 2
      continue
    fi

    break
  done

  if [[ $status -ne 0 ]]; then
    if grep -qi "out of memory" "$log_file"; then
      echo "❌ OOM: $name"
      echo "$name" >> "$OOM_LOG"
    else
      echo "❌ ERROR (exit $status): $name"
      echo "$name (exit $status)" >> "$ERROR_LOG"
    fi
    rm -f "$out_json" "$rep_path"
    echo
    return 1
  fi

  sync
  echo "✓ DONE: $name"
  echo "  JSON  : $out_json"
  echo "  Log   : $log_file"
  echo "  Rep   : $rep_path (kept if exists)"
  echo
  sleep 1
}

# -------------------- main run --------------------
echo "=========================================="
echo "SIMPLE MERGE PREFILL TESTS"
echo "=========================================="
echo "CP_SIZES        : $CP_SIZES"
echo "SEQ_LENS        : $SEQ_LENS"
echo "BATCH           : $BATCH"
echo "WARMUP          : $WARMUP"
echo "REPO            : $REPO"
echo "ROTATES         : $ROTATES"
echo "------------------------------------------"
echo "Outputs:"
echo "  JSON  : $RESULTS_DIR/"
echo "  NSys  : $PROFILES_DIR/"
echo "  Logs  : $LOGS_DIR/"
echo "=========================================="
echo

fails=0

for cp in $CP_SIZES; do
  CP_SIZE="$cp"
  for seq in $SEQ_LENS; do
    SEQ_LEN="$seq"
    for rotate in $ROTATES; do
      run_one "merge_simple" "$rotate" "$SCRIPT_MERGE" || fails=$((fails+1))
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
    done
  done
done

echo "=========================================="
echo "ALL DONE"
echo "=========================================="
echo "Failures: $fails"
echo "OOM log  : $OOM_LOG"
echo "Err log  : $ERROR_LOG"
echo
echo "Next steps:"
echo "  nsys export --type=sqlite --output <name>.sqlite <name>.nsys-rep"
echo "  python extract_all_metrics.py --sqlite_dir $SQLITE_DIR --output prefill_merge_simple_metrics.csv"
echo
exit $fails
