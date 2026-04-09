#!/bin/bash
# Quick test script to compare all-gather tensor sizes between baseline and recomputation
# Usage: bash test_allgather_sizes.sh
# Can be run from host (uses docker exec) or inside container (runs directly)

set -e

CP_SIZE=8
SEQ_LEN=65536
REPO="Qwen/Qwen2.5-7B-Instruct"
WARMUP=1

# Detect if we're inside the container or on the host
if [ -f /.dockerenv ] || [ -n "$INSIDE_CONTAINER" ]; then
    # Running inside container - run directly
    RUN_CMD=""
    CONTAINER_PREFIX=""
    LOG_DIR="/data/mhkim/cp_huggingface/prefill_check/logs_allgather_test"
else
    # Running on host - use docker exec
    if ! command -v docker &> /dev/null; then
        echo "Error: docker command not found. Please run this script from the host machine."
        exit 1
    fi
    RUN_CMD="docker exec megatron-cp2 bash -c"
    CONTAINER_PREFIX="cd /data/mhkim/cp_huggingface/prefill_check && "
    LOG_DIR="/data/mhkim/cp_huggingface/prefill_check/logs_allgather_test"
fi

# Create log directory
mkdir -p "$LOG_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BASELINE_LOG="$LOG_DIR/baseline_cp${CP_SIZE}_seq${SEQ_LEN}_${TIMESTAMP}.log"
RECOMP_LOG="$LOG_DIR/recomp_cp${CP_SIZE}_seq${SEQ_LEN}_${TIMESTAMP}.log"

echo "=========================================="
echo "Testing All-Gather Tensor Sizes"
echo "CP_SIZE=$CP_SIZE, SEQ_LEN=$SEQ_LEN"
echo "Log files will be saved to:"
echo "  Baseline: $BASELINE_LOG"
echo "  Recomputation: $RECOMP_LOG"
echo "=========================================="
echo ""

# Test Baseline
echo ">>> Running BASELINE test..."
echo ">>> Logging to: $BASELINE_LOG"
echo ""
if [ -z "$RUN_CMD" ]; then
    # Inside container - run directly
    cd /data/mhkim/cp_huggingface/prefill_check && \
    CP_SIZE=$CP_SIZE TP_SIZE=1 \
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    torchrun \
        --nproc_per_node=$CP_SIZE \
        --nnodes=1 \
        --node_rank=0 \
        --master_addr=localhost \
        --master_port=29500 \
        prefill_baseline.py \
        --repo $REPO \
        --seq_len $SEQ_LEN \
        --batch 1 \
        --warmup $WARMUP \
        --load_balance \
        2>&1 | tee "$BASELINE_LOG"
else
    # On host - use docker exec
    $RUN_CMD "$CONTAINER_PREFIX \
    CP_SIZE=$CP_SIZE TP_SIZE=1 \
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    torchrun \
        --nproc_per_node=$CP_SIZE \
        --nnodes=1 \
        --node_rank=0 \
        --master_addr=localhost \
        --master_port=29500 \
        prefill_baseline.py \
        --repo $REPO \
        --seq_len $SEQ_LEN \
        --batch 1 \
        --warmup $WARMUP \
        --load_balance" 2>&1 | tee "$BASELINE_LOG"
fi
echo ""
echo ">>> Baseline test completed"
echo ">>> Full log saved to: $BASELINE_LOG"
echo ""

# Extract key information from baseline log
echo ">>> Baseline Summary (tensor sizes):"
grep -E '\[BASELINE\]' "$BASELINE_LOG" | head -30 || echo "  No [BASELINE] logs found"
echo ""

# Wait a bit between tests
sleep 5

# # Test Recomputation
# echo ">>> Running RECOMPUTATION test..."
# echo ">>> Logging to: $RECOMP_LOG"
# echo ""
# if [ -z "$RUN_CMD" ]; then
#     # Inside container - run directly
#     cd /data/mhkim/cp_huggingface/prefill_check && \
#     CP_SIZE=$CP_SIZE TP_SIZE=1 \
#     CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
#     torchrun \
#         --nproc_per_node=$CP_SIZE \
#         --nnodes=1 \
#         --node_rank=0 \
#         --master_addr=localhost \
#         --master_port=29501 \
#         prefill_recomputation.py \
#         --repo $REPO \
#         --seq_len $SEQ_LEN \
#         --batch 1 \
#         --warmup $WARMUP \
#         --load_balance \
#         2>&1 | tee "$RECOMP_LOG"
# else
#     # On host - use docker exec
#     $RUN_CMD "$CONTAINER_PREFIX \
#     CP_SIZE=$CP_SIZE TP_SIZE=1 \
#     CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
#     torchrun \
#         --nproc_per_node=$CP_SIZE \
#         --nnodes=1 \
#         --node_rank=0 \
#         --master_addr=localhost \
#         --master_port=29501 \
#         prefill_recomputation.py \
#         --repo $REPO \
#         --seq_len $SEQ_LEN \
#         --batch 1 \
#         --warmup $WARMUP \
#         --load_balance" 2>&1 | tee "$RECOMP_LOG"
# fi
# echo ""
# echo ">>> Recomputation test completed"
# echo ">>> Full log saved to: $RECOMP_LOG"
# echo ""

# # Extract key information from recomputation log
# echo ">>> Recomputation Summary (tensor sizes):"
# grep -E '\[RECOMP\]|\[BASELINE-FALLTHROUGH\]' "$RECOMP_LOG" | head -30 || echo "  No [RECOMP] logs found"
# echo ""

echo "=========================================="
echo "Tests completed!"
echo ""
echo "Full logs saved to:"
echo "  Baseline: $BASELINE_LOG"
echo "  Recomputation: $RECOMP_LOG"
echo ""
echo "To view tensor size comparisons:"
echo "  grep '\[BASELINE\]' $BASELINE_LOG"
echo "  grep '\[RECOMP\]' $RECOMP_LOG"
echo "=========================================="

