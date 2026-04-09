# Prefill Latency Testing Suite (NSys-Based Metrics)

This directory contains scripts to test prefill latency for different optimization methods with NSys profiling.

**IMPORTANT**: All metrics (prefill latency, communication load, overlap) are extracted from NSys profiling data, NOT from in-script measurements. This ensures accuracy and consistency.

## Overview

The suite tests the following optimization methods:
1. **Baseline** - No optimizations (with/without load balancing)
2. **Quantization** - INT8 quantization (global/local scaling)
3. **Eviction** - KV cache eviction (multiple keep ratios: 0.7, 0.8, 0.9, 0.95)
4. **Recomputation** - Activation checkpointing

## Metrics Extraction

All metrics are extracted from NSys SQLite databases:
- **Prefill Latency**: Total execution time from NSys timeline
- **Communication Load**: Total bytes transferred (from NCCL kernels + memcpy events)
- **Communication-Computation Overlap**: Time when comm and compute happen simultaneously
- **Utilization**: Percentage of time spent in computation vs communication

## Files

### Test Scripts
- `prefill_baseline.py` - Baseline prefill test
- `prefill_quant.py` - Quantization prefill test
- `prefill_eviction.py` - Eviction prefill test
- `prefill_recomputation.py` - Recomputation prefill test

### Orchestration Scripts
- `run_all_prefill_tests.sh` - Run all tests with NSys profiling
- `nsys_to_sqlite.sh` - Convert NSys .nsys-rep files to SQLite

### Analysis Scripts
- **`extract_all_metrics.py`** - **PRIMARY TOOL**: Extract ALL metrics from NSys SQLite
- `compare_methods.py` - Compare different methods side-by-side
- `analyze_prefill_results.py` - Legacy: basic JSON analysis (deprecated)

## Quick Start

### 1. Run All Tests with NSys Profiling

```bash
# Run tests for sequence length 32768 with CP size 4
bash run_all_prefill_tests.sh 32768 4
```

This will:
- Run all optimization methods
- Generate NSys profiles (.nsys-rep files)
- Automatically export to SQLite databases
- Save JSON results (latency only)

### 2. Extract Complete Metrics from NSys

```bash
# Extract all metrics from SQLite databases
python extract_all_metrics.py

# Output: complete_metrics.csv with all metrics
```

This extracts:
- Prefill latency (ms)
- Communication load (MB)
- Overlap percentage
- Utilization breakdown
- Kernel counts

### 3. Compare Methods

```bash
# Side-by-side comparison
python compare_methods.py
```

## Workflow

```
┌─────────────────────┐
│ Run Tests with NSys │ → run_all_prefill_tests.sh
└──────────┬──────────┘
           │
           ├─→ .nsys-rep files (profiles)
           ├─→ .sqlite files (exported automatically)
           └─→ .json files (latency only)
           
┌─────────────────────┐
│ Extract Metrics     │ → extract_all_metrics.py
└──────────┬──────────┘
           │
           └─→ complete_metrics.csv (ALL metrics)
           
┌─────────────────────┐
│ Compare & Analyze   │ → compare_methods.py
└─────────────────────┘
```

## Running Individual Tests

### Baseline
```bash
nsys profile --trace=cuda,nvtx --export=sqlite --output=baseline \
  torchrun --nproc_per_node=4 prefill_baseline.py \
    --seq_len 32768 --batch 1
```

### Quantization (Global)
```bash
nsys profile --trace=cuda,nvtx --export=sqlite --output=quant_global \
  torchrun --nproc_per_node=4 prefill_quant.py \
    --seq_len 32768 --batch 1 --scaling_mode global
```

### Eviction (Keep Ratio 0.9)
```bash
nsys profile --trace=cuda,nvtx --export=sqlite --output=eviction_kr0.9 \
  torchrun --nproc_per_node=4 prefill_eviction.py \
    --seq_len 32768 --batch 1 --keep_ratio 0.9
```

### Recomputation
```bash
nsys profile --trace=cuda,nvtx --export=sqlite --output=recomputation \
  torchrun --nproc_per_node=4 prefill_recomputation.py \
    --seq_len 32768 --batch 1
```

## Output Structure

```
prefill_check/
├── results/              # JSON results (latency only)
├── nsys_profiles/        # NSys .nsys-rep profile files
├── sqlite_dbs/           # SQLite databases from NSys
├── complete_metrics.csv  # ✓ ALL METRICS (authoritative source)
└── comparison.csv        # Side-by-side comparison
```

## Metrics from NSys

### Primary Metrics (from complete_metrics.csv)
| Metric | Description | Source |
|--------|-------------|--------|
| `prefill_latency_ms` | Total execution time | NSys timeline (min start → max end) |
| `comm_load_mb` | Total bytes transferred | NCCL kernels + memcpy events |
| `overlap_pct` | % of comm time overlapped | Timeline analysis |
| `comm_exposed_pct` | % of time comm is NOT overlapped | Timeline analysis |

### Detailed Metrics
- `compute_time_s` - Total computation kernel time
- `comm_time_s` - Total communication kernel time  
- `overlap_time_s` - Time when both happen
- `compute_util_pct` - % of total time in computation
- `comm_util_pct` - % of total time in communication

### Kernel Counts
- `num_compute_kernels` - Number of computation kernels
- `num_comm_kernels` - Number of communication kernels
- `num_nccl_kernels` - Number of NCCL kernels specifically

## Example Analysis

```bash
# 1. Run all tests
bash run_all_prefill_tests.sh 32768 4

# 2. Extract complete metrics
python extract_all_metrics.py

# Output:
# COMPARISON TABLE
# method        params               prefill_latency_ms  comm_load_mb  overlap_pct  comm_exposed_pct
# baseline      no_load_balance     1234.56             789.01        45.2%        12.3%
# quant         global              1156.78             394.50        48.1%        10.5%
# eviction      keep_ratio=0.9      1189.34             710.11        46.8%        11.2%
# recomputation -                   1245.67             234.56        52.3%        8.9%

# 3. View best performers
# Lowest Latency:
#   quant           (global             ): 1156.78 ms
#   eviction        (keep_ratio=0.9     ): 1189.34 ms
#   baseline        (no_load_balance    ): 1234.56 ms
```

## Understanding Overlap

**Overlap Percentage** = (overlap_time / comm_time) × 100

- **High overlap (>50%)**: Communication is well-hidden behind computation
- **Low overlap (<30%)**: Communication is exposed, limiting performance

**Communication Exposed %** = (comm_exposed_time / total_time) × 100

- Shows the percentage of total time where communication is NOT overlapped
- Lower is better (means less communication overhead)

## Troubleshooting

### Missing pandas
```bash
pip install pandas
```

### NSys export failed
```bash
# Manual conversion
nsys export --type sqlite --output output.sqlite input.nsys-rep
```

### SQLite database empty
- Make sure NSys profiling completed successfully
- Check that `--export=sqlite` flag was used
- Verify the .nsys-rep file is not corrupted

## Notes

1. **NSys is the Source of Truth**: All metrics come from NSys profiling, ensuring accuracy
2. **Warmup**: 3 warmup iterations by default to ensure stable measurements
3. **Load Balance**: Most optimizations enable load balancing by default
4. **Sequence Length**: Must fit in GPU memory (32K is typical for 7B models)
5. **CP Size**: Must match --nproc_per_node in torchrun

## Advanced Usage

### Custom NSys Trace Options
```bash
nsys profile \
  --trace=cuda,nvtx,osrt,cudnn,cublas \
  --cuda-memory-usage=true \
  --force-overwrite=true \
  --output=custom_profile \
  --export=sqlite \
  torchrun --nproc_per_node=4 prefill_baseline.py --seq_len 32768
```

### Extract Metrics for Specific Profile
```bash
python extract_all_metrics.py --sqlite_dir sqlite_dbs --output my_metrics.csv
```

### Compare Specific Methods
```bash
python compare_methods.py --results_dir results
```

## Citation

This testing suite uses NSys profiling for accurate metrics extraction, following best practices for performance analysis in distributed training.
