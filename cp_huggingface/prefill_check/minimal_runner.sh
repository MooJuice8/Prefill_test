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
LOG_KV_HEADS="${LOG_KV_HEADS:-1}"

# Run both by default (common in your previous sweep)
ROTATES="${ROTATES:-allgather alltoall}"

# Output dirs
RESULTS_DIR="${RESULTS_DIR:-results_prefill_minimal_0326}"
SQLITE_DIR="${SQLITE_DIR:-sqlite_dbs_prefill_minimal_0326}"
LOGS_DIR="${LOGS_DIR:-logs_prefill_minimal_0326}"
PROFILES_DIR="${PROFILES_DIR:-nsys_profiles_prefill_minimal_0326}"

OOM_LOG="$LOGS_DIR/oom_failures.txt"
ERROR_LOG="$LOGS_DIR/other_failures.txt"

mkdir -p "$RESULTS_DIR" "$SQLITE_DIR" "$LOGS_DIR" "$PROFILES_DIR"
touch "$OOM_LOG" "$ERROR_LOG"

# Pick a random-ish master port range to avoid collisions
export MASTER_PORT="${MASTER_PORT:-$((30000 + RANDOM % 30000))}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-300}"
# Keep your default, but you can override depending on your setup
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"

# Optional ring Q/KV head logging (quant/recomp/hybrid paths that support it)
if [[ "${LOG_KV_HEADS}" == "1" ]]; then
  export LONGBENCH_LOG_GQA_KV="${LONGBENCH_LOG_GQA_KV:-1}"
  export LONGBENCH_LOG_RING_QKV="${LONGBENCH_LOG_RING_QKV:-1}"
  export LONGBENCH_LOG_GQA_DEBUG="${LONGBENCH_LOG_GQA_DEBUG:-1}"
  export BASELINE_LOG_RING_QKV="${BASELINE_LOG_RING_QKV:-1}"
else
  export LONGBENCH_LOG_GQA_KV="${LONGBENCH_LOG_GQA_KV:-0}"
  export LONGBENCH_LOG_RING_QKV="${LONGBENCH_LOG_RING_QKV:-0}"
  export LONGBENCH_LOG_GQA_DEBUG="${LONGBENCH_LOG_GQA_DEBUG:-0}"
  export BASELINE_LOG_RING_QKV="${BASELINE_LOG_RING_QKV:-0}"
fi

# -------------------- scripts mapping --------------------
SCRIPT_BASELINE="${SCRIPT_BASELINE:-prefill_baseline.py}"
SCRIPT_QUANT="${SCRIPT_QUANT:-prefill_quant.py}"
SCRIPT_EVICT="${SCRIPT_EVICT:-prefill_eviction.py}"
SCRIPT_RECOMP="${SCRIPT_RECOMP:-prefill_recomputation.py}"
SCRIPT_HYBRID="${SCRIPT_HYBRID:-prefill_hybrid.py}"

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

  # Run
  set +e
  CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((CP_SIZE - 1))) \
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
echo "LOG_KV_HEADS : $LOG_KV_HEADS"
echo "  LONGBENCH_LOG_GQA_KV   : $LONGBENCH_LOG_GQA_KV"
echo "  LONGBENCH_LOG_RING_QKV : $LONGBENCH_LOG_RING_QKV"
echo "  LONGBENCH_LOG_GQA_DEBUG: $LONGBENCH_LOG_GQA_DEBUG"
echo "  BASELINE_LOG_RING_QKV  : $BASELINE_LOG_RING_QKV"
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
      # 1) baseline
      run_one "baseline" "$rotate" "$SCRIPT_BASELINE" || fails=$((fails+1))

      # # 2) quant-local
      # run_one "quant" "$rotate" "$SCRIPT_QUANT" --scaling_mode local || fails=$((fails+1))

      # # 3) evict keep_ratio=0.8
      # run_one "evict" "$rotate" "$SCRIPT_EVICT" --keep_ratio 0.7 || fails=$((fails+1))
      # run_one "evict" "$rotate" "$SCRIPT_EVICT" --keep_ratio 0.9 || fails=$((fails+1))


      # 4) recomp
      # run_one "recomp" "$rotate" "$SCRIPT_RECOMP" || fails=$((fails+1))

      # # 5) hybrid: quant-evict
      # run_one "hybrid-quant-evict" "$rotate" "$SCRIPT_HYBRID" \
      #   --hybrid_method quant-evict --keep_ratio 0.8 --scaling_mode local || fails=$((fails+1))

      # # 6) hybrid: quant-recomp
      # run_one "hybrid-quant-recomp" "$rotate" "$SCRIPT_HYBRID" \
      #   --hybrid_method quant-recomp --scaling_mode local || fails=$((fails+1))

      # 7) hybrid: evict-recomp
      # run_one "hybrid-evict-recomp" "$rotate" "$SCRIPT_HYBRID" \
      #   --hybrid_method evict-recomp --keep_ratio 0.8 || fails=$((fails+1))

      # # 8) hybrid: all-three
      # run_one "hybrid-all-three" "$rotate" "$SCRIPT_HYBRID" \
      #   --hybrid_method all-three --keep_ratio 0.8 --scaling_mode local || fails=$((fails+1))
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
