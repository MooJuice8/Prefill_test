#!/bin/bash
#
# Run all prefill latency tests with NSys profiling
#
# Usage:
#   bash run_all_prefill_tests.sh [seq_len] [cp_size]
#
# Example:
#   bash run_all_prefill_tests.sh 32768 4
#

set -e

# Parameters
SEQ_LEN=${1:-32768}
CP_SIZE=${2:-4}
BATCH=1
REPO="Qwen/Qwen2.5-7B-Instruct"
WARMUP=3

# Output directories
RESULTS_DIR="results"
PROFILES_DIR="nsys_profiles"
SQLITE_DIR="sqlite_dbs"

mkdir -p "$RESULTS_DIR" "$PROFILES_DIR" "$SQLITE_DIR"

echo "=========================================="
echo "Prefill Latency Testing with NSys"
echo "=========================================="
echo "Sequence Length: $SEQ_LEN"
echo "CP Size: $CP_SIZE"
echo "Batch: $BATCH"
echo "Model: $REPO"
echo "=========================================="
echo ""

# Function to run with NSys profiling
run_with_nsys() {
    local name=$1
    local script=$2
    shift 2
    local args=("$@")
    
    echo "=========================================="
    echo "Testing: $name"
    echo "=========================================="
    
    local output_file="$RESULTS_DIR/${name}_seq${SEQ_LEN}_cp${CP_SIZE}.json"
    local nsys_file="$PROFILES_DIR/${name}_seq${SEQ_LEN}_cp${CP_SIZE}"
    
    # Run with NSys profiling
    nsys profile \
        --trace=cuda,nvtx,osrt,cudnn,cublas \
        --cuda-memory-usage=true \
        --force-overwrite=true \
        --output="$nsys_file" \
        --export=sqlite \
        torchrun \
            --nproc_per_node=$CP_SIZE \
            --nnodes=1 \
            --node_rank=0 \
            --master_addr=localhost \
            --master_port=$((29500 + RANDOM % 1000)) \
            "$script" \
            --repo "$REPO" \
            --seq_len $SEQ_LEN \
            --batch $BATCH \
            --warmup $WARMUP \
            --output "$output_file" \
            "${args[@]}"
    
    echo "✓ Completed: $name"
    echo "  Results: $output_file"
    echo "  Profile: ${nsys_file}.nsys-rep"
    echo ""
    
    # Move sqlite file if it exists
    if [ -f "${nsys_file}.sqlite" ]; then
        mv "${nsys_file}.sqlite" "$SQLITE_DIR/${name}_seq${SEQ_LEN}_cp${CP_SIZE}.sqlite"
        echo "  SQLite: $SQLITE_DIR/${name}_seq${SEQ_LEN}_cp${CP_SIZE}.sqlite"
    fi
    
    sleep 2
}

# 1. Baseline (no load balance)
run_with_nsys "baseline_no_lb" "prefill_baseline.py"

# 2. Baseline (with load balance)
run_with_nsys "baseline_lb" "prefill_baseline.py" --load_balance

# 3. Quantization - Global scaling
run_with_nsys "quant_global" "prefill_quant.py" --scaling_mode global

# 4. Quantization - Local scaling
run_with_nsys "quant_local" "prefill_quant.py" --scaling_mode local

# 5. Eviction - Multiple keep ratios
for keep_ratio in 0.7 0.8 0.9 0.95; do
    run_with_nsys "eviction_kr${keep_ratio}" "prefill_eviction.py" --keep_ratio $keep_ratio
done

# 6. Recomputation
run_with_nsys "recomputation" "prefill_recomputation.py"

echo ""
echo "=========================================="
echo "All tests completed!"
echo "=========================================="
echo "Results: $RESULTS_DIR/"
echo "Profiles: $PROFILES_DIR/"
echo "SQLite DBs: $SQLITE_DIR/"
echo ""
echo "To analyze results, run:"
echo "  python analyze_prefill_results.py"
echo ""

