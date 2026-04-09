#!/bin/bash
#
# Comprehensive prefill latency testing with varying CP sizes and sequence lengths
# Tests hypothesis: Communication-computation overlap degrades with longer sequences and larger CP sizes in PCIe
#
# Usage:
#   bash run_comprehensive_tests.sh [methods] [cp_sizes] [seq_lengths]
#   bash run_comprehensive_tests.sh check    # Check for missing SQLite files
#   bash run_comprehensive_tests.sh resume   # Re-run tests with missing SQLite files
#
# Examples:
#   bash run_comprehensive_tests.sh "baseline quant evict" "1 2 4" "8192 16384 32768"
#   bash run_comprehensive_tests.sh "all" "1 2 4 8" "8192 16384 32768 65536"
#   bash run_comprehensive_tests.sh "hybrid" "4" "32768"
#   bash run_comprehensive_tests.sh check    # Check for missing files
#   bash run_comprehensive_tests.sh resume   # Resume missing tests

set -e
set -o pipefail

export MASTER_PORT=$(shuf -i 30000-65000 -n 1)
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-300}
export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-NVL}

# ========================= CONFIGURATION =========================

# Parse arguments or use defaults
if [ "$1" == "check" ]; then
    # Check mode: just verify SQLite files
    METHODS="baseline quant evict recomp hybrid"
    CP_SIZES="${2:-2 4 8}"
    SEQ_LENGTHS="${3:-4096 8192 16384 32768 65536 131072}"
    check_missing_files
    exit $?
elif [ "$1" == "resume" ]; then
    # Resume mode: re-run missing tests
    METHODS="baseline quant evict recomp hybrid"
    METHODS="baseline quant evict recomp hybrid"
    CP_SIZES="${2:-2 4 8}"
    SEQ_LENGTHS="${3:-4096 8192 16384 32768 65536 131072}"
    resume_missing_tests
    exit $?
elif [ "$1" == "all" ]; then
    METHODS="baseline quant evict recomp hybrid"
elif [ "$1" == "base" ]; then
    METHODS="baseline quant evict recomp"
elif [ "$1" == "hybrid" ]; then
    METHODS="hybrid"
elif [ -n "$1" ]; then
    METHODS="$1"
else
    METHODS="baseline quant evict recomp hybrid"
fi

if [ -n "$2" ]; then
    CP_SIZES="$2"
else
    # CP_SIZES="2 4 8"
    CP_SIZES="8"
fi

if [ -n "$3" ]; then
    SEQ_LENGTHS="$3"
else
    # Default sequence length sweep (1K → 128K)
    # SEQ_LENGTHS="4096 8192 16384 32768 65536 131072"
    SEQ_LENGTHS="65536"
fi

# Fixed parameters
BATCH=1
REPO="Qwen/Qwen2.5-7B-Instruct"
WARMUP=3

# Output directories
RESULTS_DIR="results_comprehensive"
SQLITE_DIR="sqlite_dbs_comprehensive"
LOGS_DIR="logs_comprehensive"
# Temporary directory for NSys output (will be cleaned up)
PROFILES_DIR="nsys_profiles_comprehensive"
OOM_LOG="$LOGS_DIR/oom_failures.txt"
ERROR_LOG="$LOGS_DIR/other_failures.txt"

mkdir -p "$RESULTS_DIR" "$SQLITE_DIR" "$LOGS_DIR" "$PROFILES_DIR"
touch "$OOM_LOG" "$ERROR_LOG"

# ========================= HEADER =========================

echo "=========================================="
echo "COMPREHENSIVE PREFILL LATENCY TESTING"
echo "=========================================="
echo "Hypothesis: Validate comm-compute overlap in CP with varying:"
echo "  - CP sizes: $CP_SIZES"
echo "  - Sequence lengths: $SEQ_LENGTHS"
echo "  - Methods: $METHODS"
echo "=========================================="
echo "Model: $REPO"
echo "Batch: $BATCH"
echo "Warmup: $WARMUP"
echo "=========================================="
echo ""

# ========================= HELPER FUNCTIONS =========================

generate_test_name() {
    local method=$1
    local cp_size=$2
    local seq_len=$3
    shift 3
    local params_str="$*"
    local safe_params=$(echo "$params_str" | tr ' ' '_' | tr '=' '-')
    if [ -n "$safe_params" ]; then
        echo "${method}_cp${cp_size}_seq${seq_len}_${safe_params}"
    else
        echo "${method}_cp${cp_size}_seq${seq_len}"
    fi
}

execute_test() {
    local method=$1
    local cp_size=$2
    local seq_len=$3
    shift 3

    if run_with_nsys "$method" "$cp_size" "$seq_len" "$@"; then
        ((completed_tests+=1))
        echo "Progress: $completed_tests/$total_tests tests completed"
        echo ""
    else
        ((completed_tests+=1))
        echo "Progress: $completed_tests/$total_tests tests completed (last test FAILED – see logs)"
        echo ""
    fi
}

run_with_nsys() {
    local method=$1
    local cp_size=$2
    local seq_len=$3
    shift 3
    local script_args=("$@")
    
    # Generate descriptive name
    local name
    name=$(generate_test_name "$method" "$cp_size" "$seq_len" "${script_args[@]}")
    local params_str="${script_args[*]}"
    
    echo "=========================================="
    echo "Testing: $method (CP=$cp_size, Seq=$seq_len)"
    if [ -n "$params_str" ]; then
        echo "Params: $params_str"
    fi
    echo "=========================================="
    
    local output_file="$RESULTS_DIR/${name}.json"
    local nsys_file="$PROFILES_DIR/${name}"
    local sqlite_path="$SQLITE_DIR/${name}.sqlite"
    local nsys_rep_path="${nsys_file}.nsys-rep"
    local log_file="$LOGS_DIR/${name}.log"
    
    # Skip if previously recorded as OOM failure
    if grep -Fxq "$name" "$OOM_LOG"; then
        echo "  Skipping (previously marked OOM): $name"
        echo ""
        return 0
    fi

    # Resume support: skip if results already exist (only check JSON and SQLite, not nsys-rep)
    if [ -f "$output_file" ] && [ -f "$sqlite_path" ]; then
        echo "  Skipping (already completed):"
        echo "    $output_file"
        echo "    $sqlite_path"
        echo ""
        return 0
    fi

    # Determine script
    local script=""
    case $method in
        baseline)
            script="prefill_baseline.py"
            ;;
        quant)
            script="prefill_quant.py"
            ;;
        evict)
            script="prefill_eviction.py"
            ;;
        recomp)
            script="prefill_recomputation.py"
            ;;
        hybrid)
            script="prefill_hybrid.py"
            ;;
        *)
            echo "❌ Unknown method: $method"
            return 1
            ;;
    esac
    
    # Run with NSys profiling
    echo "  Log: $log_file"

    set +e
    CP_SIZE=$cp_size TP_SIZE=1 \
    CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((cp_size - 1))) \
    nsys profile \
        --trace=cuda,nvtx,osrt \
        --cuda-memory-usage=true \
        --force-overwrite=true \
        --output="$nsys_file" \
        --export=sqlite \
        torchrun \
            --nproc_per_node=$cp_size \
            --nnodes=1 \
            --node_rank=0 \
            --master_addr=localhost \
            --master_port=$((29500 + RANDOM % 1000)) \
            "$script" \
            --repo "$REPO" \
            --seq_len $seq_len \
            --batch $BATCH \
            --warmup $WARMUP \
            --output "$output_file" \
            "${script_args[@]}" 2>&1 | tee "$log_file"
    nsys_status=${PIPESTATUS[0]}
    set -e

    if [ $nsys_status -ne 0 ]; then
        if grep -qi "out of memory" "$log_file"; then
            echo "❌ OOM encountered for $name – skipping and continuing."
            echo "$name" >> "$OOM_LOG"
        else
            echo "❌ Error running $name (exit code $nsys_status). Check $log_file for details."
            echo "$name (exit $nsys_status)" >> "$ERROR_LOG"
        fi
        # Remove partial outputs if any
        rm -f "$output_file" "$sqlite_path" "$nsys_rep_path"
        return 1
    fi

    # Check if SQLite file was generated
    if [ ! -f "${nsys_file}.sqlite" ]; then
        echo "⚠️  WARNING: SQLite file not generated for $name"
        echo "  Attempting to convert from .nsys-rep if available..."
        
        # Try to convert from .nsys-rep if it exists
        if [ -f "$nsys_rep_path" ]; then
            nsys export --type=sqlite --output="${nsys_file}.sqlite" "$nsys_rep_path" 2>&1 | tee -a "$log_file"
            if [ -f "${nsys_file}.sqlite" ]; then
                echo "  ✓ Successfully converted from .nsys-rep"
            else
                echo "  ❌ Failed to convert from .nsys-rep"
                echo "$name (missing sqlite)" >> "$ERROR_LOG"
                # Don't delete .nsys-rep yet, might need it for manual conversion
                return 1
            fi
        else
            echo "  ❌ No .nsys-rep file found either"
            echo "$name (missing sqlite and nsys-rep)" >> "$ERROR_LOG"
            return 1
        fi
    fi
    
    echo "✓ Completed: $name"
    echo "  Results: $output_file"
    echo "  Log: $log_file"
    echo ""
    
    # Move sqlite file to final location
    if [ -f "${nsys_file}.sqlite" ]; then
        mv "${nsys_file}.sqlite" "$SQLITE_DIR/${name}.sqlite"
        echo "  SQLite: $SQLITE_DIR/${name}.sqlite"
        
        # Verify SQLite file is valid (not empty/corrupted)
        if [ ! -s "$SQLITE_DIR/${name}.sqlite" ]; then
            echo "  ⚠️  WARNING: SQLite file is empty!"
            echo "$name (empty sqlite)" >> "$ERROR_LOG"
            rm -f "$SQLITE_DIR/${name}.sqlite"
            return 1
        fi
    fi
    
    # Keep .nsys-rep file for backup/debugging (move to profiles directory)
    if [ -f "$nsys_rep_path" ]; then
        # Keep it in the profiles directory
        echo "  NSys profile: $nsys_rep_path (kept for backup)"
    fi

    # Ensure data is flushed to disk (JSON and SQLite)
    sync
    
    sleep 2
}

# ========================= RESUME FUNCTION =========================

check_missing_files() {
    # Check for missing SQLite files and generate list for resume
    local missing_file="$LOGS_DIR/missing_sqlite.txt"
    > "$missing_file"  # Clear previous list
    
    echo "Checking for missing SQLite files..."
    local missing_count=0
    
    for cp_size in $CP_SIZES; do
        for seq_len in $SEQ_LENGTHS; do
            for method in $METHODS; do
                if [ "$cp_size" -eq 1 ] && [ "$method" != "baseline" ]; then
                    continue
                fi
                
                # Generate expected test names based on method
                case $method in
                    baseline)
                        for rotate in allgather alltoall; do
                            local name
                            name=$(generate_test_name "$method" "$cp_size" "$seq_len" --rotate "$rotate" --load_balance)
                            local sqlite_path="$SQLITE_DIR/${name}.sqlite"
                            local output_file="$RESULTS_DIR/${name}.json"
                            
                            # Check if SQLite is missing but JSON exists (incomplete run)
                            if [ -f "$output_file" ] && [ ! -f "$sqlite_path" ]; then
                                echo "$method $cp_size $seq_len --rotate $rotate --load_balance" >> "$missing_file"
                                ((missing_count++))
                            fi
                        done
                        ;;
                    quant)
                        for scaling in global local; do
                            for rotate in allgather alltoall; do
                                local name
                                name=$(generate_test_name "$method" "$cp_size" "$seq_len" --scaling_mode "$scaling" --rotate "$rotate" --load_balance)
                                local sqlite_path="$SQLITE_DIR/${name}.sqlite"
                                local output_file="$RESULTS_DIR/${name}.json"
                                
                                if [ -f "$output_file" ] && [ ! -f "$sqlite_path" ]; then
                                    echo "$method $cp_size $seq_len --scaling_mode $scaling --rotate $rotate --load_balance" >> "$missing_file"
                                    ((missing_count++))
                                fi
                            done
                        done
                        ;;
                    evict)
                        for keep_ratio in 0.8 0.9; do
                            for rotate in allgather alltoall; do
                                local name
                                name=$(generate_test_name "$method" "$cp_size" "$seq_len" --keep_ratio "$keep_ratio" --rotate "$rotate" --load_balance)
                                local sqlite_path="$SQLITE_DIR/${name}.sqlite"
                                local output_file="$RESULTS_DIR/${name}.json"
                                
                                if [ -f "$output_file" ] && [ ! -f "$sqlite_path" ]; then
                                    echo "$method $cp_size $seq_len --keep_ratio $keep_ratio --rotate $rotate --load_balance" >> "$missing_file"
                                    ((missing_count++))
                                fi
                            done
                        done
                        ;;
                    recomp)
                        for rotate in allgather alltoall; do
                            local name
                            name=$(generate_test_name "$method" "$cp_size" "$seq_len" --rotate "$rotate" --load_balance)
                            local sqlite_path="$SQLITE_DIR/${name}.sqlite"
                            local output_file="$RESULTS_DIR/${name}.json"
                            
                            if [ -f "$output_file" ] && [ ! -f "$sqlite_path" ]; then
                                echo "$method $cp_size $seq_len --rotate $rotate --load_balance" >> "$missing_file"
                                ((missing_count++))
                            fi
                        done
                        ;;
                    hybrid)
                        for hybrid_method in quant-evict quant-recomp evict-recomp all-three; do
                            for rotate in allgather alltoall; do
                                local name
                                if [ "$hybrid_method" == "quant-evict" ] || [ "$hybrid_method" == "all-three" ]; then
                                    name=$(generate_test_name "$method" "$cp_size" "$seq_len" --hybrid_method "$hybrid_method" --keep_ratio 0.8 --scaling_mode local --rotate "$rotate" --load_balance)
                                elif [ "$hybrid_method" == "evict-recomp" ]; then
                                    name=$(generate_test_name "$method" "$cp_size" "$seq_len" --hybrid_method "$hybrid_method" --keep_ratio 0.8 --rotate "$rotate" --load_balance)
                                else
                                    name=$(generate_test_name "$method" "$cp_size" "$seq_len" --hybrid_method "$hybrid_method" --scaling_mode local --rotate "$rotate" --load_balance)
                                fi
                                local sqlite_path="$SQLITE_DIR/${name}.sqlite"
                                local output_file="$RESULTS_DIR/${name}.json"
                                
                                if [ -f "$output_file" ] && [ ! -f "$sqlite_path" ]; then
                                    if [ "$hybrid_method" == "quant-evict" ] || [ "$hybrid_method" == "all-three" ]; then
                                        echo "$method $cp_size $seq_len --hybrid_method $hybrid_method --keep_ratio 0.8 --scaling_mode local --rotate $rotate --load_balance" >> "$missing_file"
                                    elif [ "$hybrid_method" == "evict-recomp" ]; then
                                        echo "$method $cp_size $seq_len --hybrid_method $hybrid_method --keep_ratio 0.8 --rotate $rotate --load_balance" >> "$missing_file"
                                    else
                                        echo "$method $cp_size $seq_len --hybrid_method $hybrid_method --scaling_mode local --rotate $rotate --load_balance" >> "$missing_file"
                                    fi
                                    ((missing_count++))
                                fi
                            done
                        done
                        ;;
                esac
            done
        done
    done
    
    if [ $missing_count -gt 0 ]; then
        echo "  Found $missing_count tests with missing SQLite files"
        echo "  Missing tests listed in: $missing_file"
        return 1
    else
        echo "  ✓ All SQLite files present"
        return 0
    fi
}

resume_missing_tests() {
    # Re-run tests that are missing SQLite files
    local missing_file="$LOGS_DIR/missing_sqlite.txt"
    
    if [ ! -f "$missing_file" ] || [ ! -s "$missing_file" ]; then
        echo "No missing tests to resume"
        return 0
    fi
    
    echo "Resuming missing tests from: $missing_file"
    local count=0
    
    while IFS= read -r line; do
        if [ -z "$line" ]; then
            continue
        fi
        
        # Parse the line: method cp_size seq_len [args...]
        # Split into array to handle arguments properly
        local args_array=($line)
        local method="${args_array[0]}"
        local cp_size="${args_array[1]}"
        local seq_len="${args_array[2]}"
        shift 3 2>/dev/null || true
        
        # Get remaining arguments
        local rest_args=("${args_array[@]:3}")
        
        # Remove JSON file to force re-run
        local name
        name=$(generate_test_name "$method" "$cp_size" "$seq_len" "${rest_args[@]}")
        local output_file="$RESULTS_DIR/${name}.json"
        
        if [ -f "$output_file" ]; then
            echo "Removing incomplete result: $output_file"
            rm -f "$output_file"
        fi
        
        # Re-run the test
        echo ""
        echo "Re-running: $line"
        execute_test "$method" "$cp_size" "$seq_len" "${rest_args[@]}"
        ((count++))
    done < "$missing_file"
    
    echo ""
    echo "Resumed $count missing tests"
}

# ========================= TEST MATRIX =========================

total_tests=0
completed_tests=0

# Count total tests
for cp_size in $CP_SIZES; do
    for seq_len in $SEQ_LENGTHS; do
        for method in $METHODS; do
            if [ "$cp_size" -eq 1 ] && [ "$method" != "baseline" ]; then
                continue
            fi
            case $method in
                baseline)
                    ((total_tests+=2)) # allgather/alltoall (load balance always on)
                    ;;
                quant)
                    ((total_tests+=4)) # Global/local × allgather/alltoall
                    ;;
                evict)
                    ((total_tests+=4)) # Two keep ratios (0.8, 0.9) × allgather/alltoall
                    ;;
                recomp)
                    ((total_tests+=2)) # allgather/alltoall
                    ;;
                hybrid)
                    ((total_tests+=8)) # Four hybrid methods × allgather/alltoall
                    ;;
            esac
        done
    done
done

echo "Total tests to run: $total_tests"
echo ""
sleep 3

# ========================= RUN TESTS =========================

for cp_size in $CP_SIZES; do
    for seq_len in $SEQ_LENGTHS; do
        
        echo ""
        echo "================================================================"
        echo "TESTING: CP=$cp_size, Seq=$seq_len"
        echo "================================================================"
        echo ""
        
        for method in $METHODS; do
            if [ "$cp_size" -eq 1 ] && [ "$method" != "baseline" ]; then
                continue
            fi
            case $method in
                baseline)
                    # Baseline - allgather (load balance always on)
                    execute_test "baseline" $cp_size $seq_len --rotate allgather --load_balance
                    
                    # Baseline - alltoall (load balance always on)
                    execute_test "baseline" $cp_size $seq_len --rotate alltoall --load_balance
                    ;;
                    
                quant)
                    # Quantization - Global scaling, allgather
                    execute_test "quant" $cp_size $seq_len --scaling_mode global --rotate allgather --load_balance
                    
                    # Quantization - Local scaling, allgather
                    execute_test "quant" $cp_size $seq_len --scaling_mode local --rotate allgather --load_balance
                    
                    # Quantization - Global scaling, alltoall
                    execute_test "quant" $cp_size $seq_len --scaling_mode global --rotate alltoall --load_balance
                    
                    # Quantization - Local scaling, alltoall
                    execute_test "quant" $cp_size $seq_len --scaling_mode local --rotate alltoall --load_balance
                    ;;
                    
                evict)
                    # Eviction - Keep ratio 0.8, allgather
                    execute_test "evict" $cp_size $seq_len --keep_ratio 0.8 --rotate allgather --load_balance
                    
                    # Eviction - Keep ratio 0.9, allgather
                    execute_test "evict" $cp_size $seq_len --keep_ratio 0.9 --rotate allgather --load_balance
                    
                    # Eviction - Keep ratio 0.8, alltoall
                    execute_test "evict" $cp_size $seq_len --keep_ratio 0.8 --rotate alltoall --load_balance
                    
                    # Eviction - Keep ratio 0.9, alltoall
                    execute_test "evict" $cp_size $seq_len --keep_ratio 0.9 --rotate alltoall --load_balance
                    ;;
                    
                recomp)
                    # Recomputation - allgather
                    execute_test "recomp" $cp_size $seq_len --rotate allgather --load_balance
                    
                    # Recomputation - alltoall
                    execute_test "recomp" $cp_size $seq_len --rotate alltoall --load_balance
                    ;;
                    
                hybrid)
                    # Hybrid method 1: quant-evict, allgather
                    execute_test "hybrid" $cp_size $seq_len --hybrid_method quant-evict --keep_ratio 0.8 --scaling_mode local --rotate allgather --load_balance
                    
                    # Hybrid method 2: quant-recomp, allgather
                    execute_test "hybrid" $cp_size $seq_len --hybrid_method quant-recomp --scaling_mode local --rotate allgather --load_balance
                    
                    # Hybrid method 3: evict-recomp, allgather
                    execute_test "hybrid" $cp_size $seq_len --hybrid_method evict-recomp --keep_ratio 0.8 --rotate allgather --load_balance
                    
                    # Hybrid method 4: all-three, allgather
                    execute_test "hybrid" $cp_size $seq_len --hybrid_method all-three --keep_ratio 0.8 --scaling_mode local --rotate allgather --load_balance
                    
                    # Hybrid method 1: quant-evict, alltoall
                    execute_test "hybrid" $cp_size $seq_len --hybrid_method quant-evict --keep_ratio 0.8 --scaling_mode local --rotate alltoall --load_balance
                    
                    # Hybrid method 2: quant-recomp, alltoall
                    execute_test "hybrid" $cp_size $seq_len --hybrid_method quant-recomp --scaling_mode local --rotate alltoall --load_balance
                    
                    # Hybrid method 3: evict-recomp, alltoall
                    execute_test "hybrid" $cp_size $seq_len --hybrid_method evict-recomp --keep_ratio 0.8 --rotate alltoall --load_balance
                    
                    # Hybrid method 4: all-three, alltoall
                    execute_test "hybrid" $cp_size $seq_len --hybrid_method all-three --keep_ratio 0.8 --scaling_mode local --rotate alltoall --load_balance
                    ;;
            esac
        done
    done
done

# ========================= SUMMARY =========================

echo ""
echo "=========================================="
echo "ALL TESTS COMPLETED!"
echo "=========================================="
echo "Total tests: $total_tests"
echo "Completed: $completed_tests"
echo ""
echo "Results: $RESULTS_DIR/"
echo "SQLite DBs: $SQLITE_DIR/"
echo "NSys Profiles: $PROFILES_DIR/"
echo "Logs: $LOGS_DIR/"
echo ""
echo "Next steps:"
echo "  1. Check for missing files: bash $0 check"
echo "  2. Resume missing tests: bash $0 resume"
echo "  3. Extract metrics: python extract_all_metrics.py --sqlite_dir $SQLITE_DIR --output comprehensive_metrics.csv"
echo "  4. Analyze results: python analyze_comprehensive_results.py"
echo ""
echo "Hypothesis validation:"
echo "  - Compare overlap_pct across CP sizes (expect degradation with larger CP)"
echo "  - Compare comm_exposed_pct across sequence lengths (expect increase with longer seq)"
echo "  - Check which optimization maintains best overlap"
echo ""

