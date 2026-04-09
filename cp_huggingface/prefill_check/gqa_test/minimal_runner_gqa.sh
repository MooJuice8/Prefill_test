#!/bin/bash
# Minimal prefill runner (exactly what you asked)
# CP=4, Seq=32786, Batch=1
# Methods:
#   1) baseline
#   2) quant-local
#   3) evict keep_ratio=0.8
#   4) recomp
#
# Default: run BOTH rotate methods (allgather + alltoall) for EACH method.
# If you want ONLY one rotate method, set ROTATES="allgather" (or "alltoall") below.

set -euo pipefail

# -------------------- user config --------------------
# CP_SIZE="${CP_SIZE:-4}"
# SEQ_LEN="${SEQ_LEN:-32786}"
CP_SIZES="${CP_SIZES:-2 4 8}"
SEQ_LENS="${SEQ_LENS:-4096 8192 16384 32768 65536 131072}"
BATCH="${BATCH:-1}"
WARMUP="${WARMUP:-3}"
REPO="${REPO:-Qwen/Qwen2.5-7B-Instruct}"
# REPO="${REPO:-NousResearch/Yarn-Llama-2-7b-128k}"

# Run both by default (common in your previous sweep)
ROTATES="${ROTATES:-allgather alltoall}"
METHODS="${METHODS:-baseline quant evict recomp hybrid-quant-evict hybrid-quant-recomp hybrid-evict-recomp hybrid-all-three merge merge-simple}"
LOAD_BALANCE="${LOAD_BALANCE:-1}"
BASE_DIR="${BASE_DIR:-}"

# Output dirs
if [[ -n "$BASE_DIR" ]]; then
  RESULTS_DIR="${RESULTS_DIR:-$BASE_DIR/results_prefill_minimal_gqa}"
  SQLITE_DIR="${SQLITE_DIR:-$BASE_DIR/sqlite_dbs_prefill_minimal_gqa}"
  LOGS_DIR="${LOGS_DIR:-$BASE_DIR/logs_prefill_minimal_gqa}"
  PROFILES_DIR="${PROFILES_DIR:-$BASE_DIR/nsys_profiles_prefill_minimal_gqa}"
else
  RESULTS_DIR="${RESULTS_DIR:-results_prefill_minimal_gqa}"
  SQLITE_DIR="${SQLITE_DIR:-sqlite_dbs_prefill_minimal_gqa}"
  LOGS_DIR="${LOGS_DIR:-logs_prefill_minimal_gqa}"
  PROFILES_DIR="${PROFILES_DIR:-nsys_profiles_prefill_minimal_gqa}"
fi
RUN_TIMEOUT_SEC="${RUN_TIMEOUT_SEC:-300}"   # 5 minutes default watchdog per run
MAX_TIMEOUT_RETRIES="${MAX_TIMEOUT_RETRIES:-0}"  # 0 means infinite retries on timeout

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

# Pick a random-ish master port range to avoid collisions
export MASTER_PORT="${MASTER_PORT:-$((30000 + RANDOM % 30000))}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-300}"
# Keep your default, but you can override depending on your setup
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export PREFILL_ONLY="${PREFILL_ONLY:-1}"
# Debug logs are noisy and can affect timing; keep them OFF by default even if
# the parent shell exported them. Set ENABLE_GQA_DEBUG_LOGS=1 to re-enable.
if [[ "${ENABLE_GQA_DEBUG_LOGS:-0}" == "1" ]]; then
  export LONGBENCH_LOG_GQA_KV="${LONGBENCH_LOG_GQA_KV:-1}"
  export PREFILL_GQA_LOG_COMM="${PREFILL_GQA_LOG_COMM:-1}"
  export LONGBENCH_LOG_RING_QKV="${LONGBENCH_LOG_RING_QKV:-1}"
  export LONGBENCH_DEBUG="${LONGBENCH_DEBUG:-1}"
  export LONGBENCH_DEBUG_VERBOSE="${LONGBENCH_DEBUG_VERBOSE:-1}"
  export LONGBENCH_LOG_GQA_DEBUG="${LONGBENCH_LOG_GQA_DEBUG:-1}"
  export RECOMP_DEBUG="${RECOMP_DEBUG:-1}"
  export QUANT_RING_DEBUG="${QUANT_RING_DEBUG:-1}"
  export LONGBENCH_LOG_QUANT_SCALE="${LONGBENCH_LOG_QUANT_SCALE:-1}"
  export LONGBENCH_LOG_FC_DEBUG="${LONGBENCH_LOG_FC_DEBUG:-1}"
else
  export LONGBENCH_LOG_GQA_KV=0
  export PREFILL_GQA_LOG_COMM=0
  export LONGBENCH_LOG_RING_QKV=0
  export LONGBENCH_DEBUG=0
  export LONGBENCH_DEBUG_VERBOSE=0
  export LONGBENCH_LOG_GQA_DEBUG=0
  export RECOMP_DEBUG=0
  export QUANT_RING_DEBUG=0
  export LONGBENCH_LOG_QUANT_SCALE=0
  export LONGBENCH_LOG_FC_DEBUG=0
fi

# -------------------- scripts mapping --------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_BASELINE="${SCRIPT_BASELINE:-$SCRIPT_DIR/prefill_baseline_gqa.py}"
SCRIPT_QUANT="${SCRIPT_QUANT:-$SCRIPT_DIR/prefill_quant_gqa.py}"
SCRIPT_EVICT="${SCRIPT_EVICT:-$SCRIPT_DIR/prefill_eviction_gqa.py}"
SCRIPT_RECOMP="${SCRIPT_RECOMP:-$SCRIPT_DIR/prefill_recomputation_gqa.py}"
SCRIPT_HYBRID="${SCRIPT_HYBRID:-$SCRIPT_DIR/prefill_hybrid_gqa.py}"
SCRIPT_MERGE="${SCRIPT_MERGE:-$SCRIPT_DIR/prefill_merge_gqa.py}"
SCRIPT_MERGE_SIMPLE="${SCRIPT_MERGE_SIMPLE:-$SCRIPT_DIR/prefill_merge_simple_gqa.py}"

# -------------------- helpers --------------------
generate_name () {
  local method="$1"; shift
  local rotate="$1"; shift
  local extra="$*"
  local safe_extra
  safe_extra=$(echo "$extra" | tr ' ' '_' | tr '=' '-')
  local lb_tag=""
  if [[ "$LOAD_BALANCE" != "1" && "$method" == "baseline" ]]; then
    method="baselinenolb"
  elif [[ "$LOAD_BALANCE" != "1" ]]; then
    lb_tag="_nolb"
  fi
  if [[ -n "$safe_extra" ]]; then
    echo "${method}${lb_tag}_cp${CP_SIZE}_seq${SEQ_LEN}_--rotate_${rotate}_${safe_extra}"
  else
    echo "${method}${lb_tag}_cp${CP_SIZE}_seq${SEQ_LEN}_--rotate_${rotate}"
  fi
}

method_enabled () {
  local target="$1"
  for method in $METHODS; do
    if [[ "$method" == "$target" ]]; then
      return 0
    fi
  done
  return 1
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
  local sqlite_final="$SQLITE_DIR/${name}.sqlite"
  local rep_path="${nsys_out}.nsys-rep"
  local log_file="$LOGS_DIR/${name}.log"

  echo "============================================================"
  echo "RUN: $method | CP=$CP_SIZE | Seq=$SEQ_LEN | rotate=$rotate"
  [[ ${#args[@]} -gt 0 ]] && echo "ARGS: ${args[*]}"
  echo "NAME: $name"
  echo "============================================================"

  # Skip if already done
  if [[ -f "$out_json" && -f "$rep_path" ]]; then
    echo "  ✓ Skip (already completed)"
    echo "    $out_json"
    echo "    $rep_path"
    echo
    return 0
  fi

  # Skip if previously OOM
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
          "${args[@]}" 2>&1 | tee "$log_file"
    status=${PIPESTATUS[0]}
    set -e

    # timeout returns 124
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

    # non-timeout result: break and handle below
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
echo "MINIMAL PREFILL TESTS"
echo "=========================================="
echo "CP_SIZES : $CP_SIZES"
echo "SEQ_LENS : $SEQ_LENS"
echo "BATCH    : $BATCH"
echo "WARMUP   : $WARMUP"
echo "REPO     : $REPO"
echo "ROTATES  : $ROTATES"
echo "METHODS  : $METHODS"
echo "LOAD_BAL : $LOAD_BALANCE"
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
      lb_args=()
      if [[ "$LOAD_BALANCE" == "1" ]]; then
        lb_args+=(--load_balance)
      else
        lb_args+=(--no-load_balance)
      fi

      # 1) baseline
      if method_enabled "baseline"; then
        run_one "baseline" "$rotate" "$SCRIPT_BASELINE" "${lb_args[@]}" || fails=$((fails+1))
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # 2) quant-local
      if method_enabled "quant"; then
        run_one "quant" "$rotate" "$SCRIPT_QUANT" "${lb_args[@]}" --scaling_mode local || fails=$((fails+1))
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # # 3) evict keep_ratio=0.8
      if method_enabled "evict"; then
        run_one "evict" "$rotate" "$SCRIPT_EVICT" "${lb_args[@]}" --keep_ratio 0.7 || fails=$((fails+1))
        [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
        run_one "evict" "$rotate" "$SCRIPT_EVICT" "${lb_args[@]}" --keep_ratio 0.9 || fails=$((fails+1))
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3


      # 4) recomp
      if method_enabled "recomp"; then
        run_one "recomp" "$rotate" "$SCRIPT_RECOMP" "${lb_args[@]}" || fails=$((fails+1))
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # 5) hybrid: quant-evict
      if method_enabled "hybrid-quant-evict"; then
        run_one "hybrid-quant-evict" "$rotate" "$SCRIPT_HYBRID" \
          "${lb_args[@]}" --hybrid_method quant-evict --keep_ratio 0.7 --scaling_mode local || fails=$((fails+1))
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # 6) hybrid: quant-recomp
      if method_enabled "hybrid-quant-recomp"; then
        run_one "hybrid-quant-recomp" "$rotate" "$SCRIPT_HYBRID" \
          "${lb_args[@]}" --hybrid_method quant-recomp --scaling_mode local || fails=$((fails+1))
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      #7) hybrid: evict-recomp
      if method_enabled "hybrid-evict-recomp"; then
        run_one "hybrid-evict-recomp" "$rotate" "$SCRIPT_HYBRID" \
          "${lb_args[@]}" --hybrid_method evict-recomp --keep_ratio 0.7 || fails=$((fails+1))
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # 8) hybrid: all-three
      if method_enabled "hybrid-all-three"; then
        run_one "hybrid-all-three" "$rotate" "$SCRIPT_HYBRID" \
          "${lb_args[@]}" --hybrid_method all-three --keep_ratio 0.7 --scaling_mode local || fails=$((fails+1))
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # 9) similarity merge (fixed: full local KV at i=0, merged KV sent to ring)
      if method_enabled "merge"; then
        run_one "merge" "$rotate" "$SCRIPT_MERGE" \
          "${lb_args[@]}" --similarity_threshold 0.95 || fails=$((fails+1))
        [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
        run_one "merge" "$rotate" "$SCRIPT_MERGE" \
          "${lb_args[@]}" --similarity_threshold 0.90 || fails=$((fails+1))
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # 10) simple pairwise merge (fixed: full local KV at i=0, merged KV sent to ring)
      if method_enabled "merge-simple"; then
        run_one "merge-simple" "$rotate" "$SCRIPT_MERGE_SIMPLE" \
          "${lb_args[@]}" || fails=$((fails+1))
      fi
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
echo "  python extract_all_metrics.py --sqlite_dir $SQLITE_DIR --output prefill_minimal_metrics.csv"
echo "  (then analyze/plot as you already do)"
echo
exit $fails
