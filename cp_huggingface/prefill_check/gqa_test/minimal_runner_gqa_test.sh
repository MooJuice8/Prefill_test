#!/bin/bash
# Prefill benchmark runner: merge (similarity + simple) + KnormPress + CURPress + LagKVPress (GQA-patched).
#
# Methods:
#   merge        -- similarity-based KV merge (fixed: full local KV at i=0)
#   merge-simple -- pairwise KV merge (fixed: full local KV at i=0)
#   knorm        -- KnormPress, compression_ratio 0.3 / 0.5
#   cur          -- CURPress kv_product, compression_ratio 0.3 / 0.5
#   cur-key      -- CURPress leverage_type=key, compression_ratio 0.5
#   cur-value    -- CURPress leverage_type=value, compression_ratio 0.5
#   lagkv        -- LagKVPress, compression_ratio 0.3 / 0.5
#
# Override any variable from the environment, e.g.:
#   METHODS="knorm cur lagkv" CP_SIZES="4" SEQ_LENS="32768" ./minimal_runner_gqa_test.sh

set -euo pipefail

# -------------------- user config --------------------
CP_SIZES="${CP_SIZES:-2 4 8}"
SEQ_LENS="${SEQ_LENS:-4096 8192 16384 32768 65536 131072}"
BATCH="${BATCH:-1}"
WARMUP="${WARMUP:-3}"
REPO="${REPO:-Qwen/Qwen2.5-7B-Instruct}"

ROTATES="${ROTATES:-allgather alltoall}"
# METHODS="${METHODS:-merge merge-simple knorm cur cur-key cur-value lagkv}"
METHODS="${METHODS:-lagkv}"
LOAD_BALANCE="${LOAD_BALANCE:-1}"

# All output under a single root so results are easy to compare.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_COMPRESS="${BASE_COMPRESS:-$SCRIPT_DIR/prefill_compress}"

RESULTS_DIR="${RESULTS_DIR:-$BASE_COMPRESS/results}"
SQLITE_DIR="${SQLITE_DIR:-$BASE_COMPRESS/sqlite_dbs}"
LOGS_DIR="${LOGS_DIR:-$BASE_COMPRESS/logs}"
PROFILES_DIR="${PROFILES_DIR:-$BASE_COMPRESS/nsys_profiles}"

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
  echo "Interrupt received. Terminating all processes..."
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
  export LONGBENCH_LOG_KV_PRESS="${LONGBENCH_LOG_KV_PRESS:-1}"
  export LONGBENCH_LOG_KV_MERGE="${LONGBENCH_LOG_KV_MERGE:-1}"
  export LONGBENCH_LOG_KV_MERGE_SIMPLE="${LONGBENCH_LOG_KV_MERGE_SIMPLE:-1}"
else
  export LONGBENCH_LOG_GQA_KV=0
  export PREFILL_GQA_LOG_COMM=0
  export LONGBENCH_LOG_KV_PRESS=0
  export LONGBENCH_LOG_KV_MERGE=0
  export LONGBENCH_LOG_KV_MERGE_SIMPLE=0
fi

# -------------------- script paths --------------------
# SCRIPT_MERGE="${SCRIPT_MERGE:-$SCRIPT_DIR/prefill_merge_gqa.py}"
# SCRIPT_MERGE_SIMPLE="${SCRIPT_MERGE_SIMPLE:-$SCRIPT_DIR/prefill_merge_simple_gqa.py}"
SCRIPT_KNORM="${SCRIPT_KNORM:-$SCRIPT_DIR/prefill_knorm_press_gqa.py}"
SCRIPT_CUR="${SCRIPT_CUR:-$SCRIPT_DIR/prefill_cur_press_gqa.py}"
SCRIPT_LAGKV="${SCRIPT_LAGKV:-$SCRIPT_DIR/prefill_lagkv_press_gqa.py}"

# -------------------- helpers --------------------
generate_name () {
  local method="$1"; shift
  local rotate="$1"; shift
  local extra="$*"
  local safe_extra
  safe_extra=$(echo "$extra" | tr ' ' '_' | tr '=' '-')
  local lb_tag=""
  [[ "$LOAD_BALANCE" != "1" ]] && lb_tag="_nolb"
  if [[ -n "$safe_extra" ]]; then
    echo "${method}${lb_tag}_cp${CP_SIZE}_seq${SEQ_LEN}_--rotate_${rotate}_${safe_extra}"
  else
    echo "${method}${lb_tag}_cp${CP_SIZE}_seq${SEQ_LEN}_--rotate_${rotate}"
  fi
}

method_enabled () {
  local target="$1"
  for m in $METHODS; do
    [[ "$m" == "$target" ]] && return 0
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
  local log_file="$LOGS_DIR/${name}.log"
  local rep_path="${nsys_out}.nsys-rep"

  echo "============================================================"
  echo "RUN: $method | CP=$CP_SIZE | Seq=$SEQ_LEN | rotate=$rotate"
  [[ ${#args[@]} -gt 0 ]] && echo "ARGS: ${args[*]}"
  echo "NAME: $name"
  echo "============================================================"

  if [[ -f "$out_json" && -f "$rep_path" ]]; then
    echo "  ✓ Skip (already completed)"
    return 0
  fi

  if grep -Fxq "$name" "$OOM_LOG"; then
    echo "  ✓ Skip (previously marked OOM)"
    return 0
  fi

  local status=1
  local attempts=0
  while true; do
    [[ "$STOP_REQUESTED" -eq 1 ]] && { echo "  ✗ Stop requested"; return 130; }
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

    if [[ "$status" -eq 124 ]]; then
      echo "  ⚠ Timeout after ${RUN_TIMEOUT_SEC}s: $name"
      rm -f "$out_json" "$rep_path"
      [[ "$STOP_REQUESTED" -eq 1 ]] && return 130
      if [[ "$MAX_TIMEOUT_RETRIES" -gt 0 && "$attempts" -ge "$MAX_TIMEOUT_RETRIES" ]]; then
        echo "  ✗ Reached retry limit: $name"
        echo "$name (timeout after ${RUN_TIMEOUT_SEC}s, attempts=$attempts)" >> "$ERROR_LOG"
        return 1
      fi
      echo "  ↻ Retrying..."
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
    return 1
  fi

  sync
  echo "✓ DONE: $name"
  echo "  JSON : $out_json"
  echo "  Log  : $log_file"
  echo
  sleep 1
}

# -------------------- main --------------------
echo "=========================================="
echo "COMPRESS PREFILL TESTS"
echo "  merge | merge-simple | knorm | cur | lagkv"
echo "=========================================="
echo "CP_SIZES  : $CP_SIZES"
echo "SEQ_LENS  : $SEQ_LENS"
echo "BATCH     : $BATCH"
echo "WARMUP    : $WARMUP"
echo "REPO      : $REPO"
echo "ROTATES   : $ROTATES"
echo "METHODS   : $METHODS"
echo "LOAD_BAL  : $LOAD_BALANCE"
echo "------------------------------------------"
echo "Output root : $BASE_COMPRESS"
echo "  JSON      : $RESULTS_DIR/"
echo "  NSys      : $PROFILES_DIR/"
echo "  Logs      : $LOGS_DIR/"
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

      # # ---- similarity merge (threshold 0.95 and 0.90) ----
      # if method_enabled "merge"; then
      #   run_one "merge" "$rotate" "$SCRIPT_MERGE" \
      #     "${lb_args[@]}" --similarity_threshold 0.95 || fails=$((fails+1))
      #   [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
      #   run_one "merge" "$rotate" "$SCRIPT_MERGE" \
      #     "${lb_args[@]}" --similarity_threshold 0.90 || fails=$((fails+1))
      #   [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
      # fi

      # # ---- simple pairwise merge ----
      # if method_enabled "merge-simple"; then
      #   run_one "merge-simple" "$rotate" "$SCRIPT_MERGE_SIMPLE" \
      #     "${lb_args[@]}" || fails=$((fails+1))
      #   [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
      # fi

      # ---- KnormPress ----
      if method_enabled "knorm"; then
        run_one "knorm" "$rotate" "$SCRIPT_KNORM" \
          "${lb_args[@]}" --compression_ratio 0.3 || fails=$((fails+1))
        [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
        run_one "knorm" "$rotate" "$SCRIPT_KNORM" \
          "${lb_args[@]}" --compression_ratio 0.5 || fails=$((fails+1))
        [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
      fi

      # ---- CURPress (kv_product) ----
      if method_enabled "cur"; then
        run_one "cur" "$rotate" "$SCRIPT_CUR" \
          "${lb_args[@]}" --compression_ratio 0.3 \
          --leverage_type kv_product --num_sinks 4 || fails=$((fails+1))
        [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
        run_one "cur" "$rotate" "$SCRIPT_CUR" \
          "${lb_args[@]}" --compression_ratio 0.5 \
          --leverage_type kv_product --num_sinks 4 || fails=$((fails+1))
        [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
      fi

      # ---- CURPress (leverage_type=key) ----
      if method_enabled "cur-key"; then
        run_one "cur-key" "$rotate" "$SCRIPT_CUR" \
          "${lb_args[@]}" --compression_ratio 0.5 \
          --leverage_type key --num_sinks 4 || fails=$((fails+1))
        [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
      fi

      # ---- CURPress (leverage_type=value) ----
      if method_enabled "cur-value"; then
        run_one "cur-value" "$rotate" "$SCRIPT_CUR" \
          "${lb_args[@]}" --compression_ratio 0.5 \
          --leverage_type value --num_sinks 4 || fails=$((fails+1))
        [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
      fi

      # ---- LagKVPress ----
      if method_enabled "lagkv"; then
        run_one "lagkv" "$rotate" "$SCRIPT_LAGKV" \
          "${lb_args[@]}" --compression_ratio 0.3 || fails=$((fails+1))
        [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
        run_one "lagkv" "$rotate" "$SCRIPT_LAGKV" \
          "${lb_args[@]}" --compression_ratio 0.5 || fails=$((fails+1))
        [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
      fi

    done
  done
done

echo "=========================================="
echo "ALL DONE"
echo "=========================================="
echo "Failures  : $fails"
echo "OOM log   : $OOM_LOG"
echo "Err log   : $ERROR_LOG"
echo
echo "Next steps:"
echo "  nsys export --type=sqlite --output <name>.sqlite <name>.nsys-rep"
echo "  python ../extract_all_metrics.py --sqlite_dir $SQLITE_DIR --output $BASE_COMPRESS/compress_metrics.csv"
echo
exit $fails
