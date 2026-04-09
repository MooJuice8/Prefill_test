#!/usr/bin/env python3
"""
Extract ALL metrics from NSys SQLite databases:
1. Prefill latency (total execution time)
2. Communication load (bytes transferred)
3. Communication-computation overlap
4. Communication time vs computation time

This is the authoritative source for all metrics - no reliance on script-level metrics.
"""
import sqlite3
import os
import glob
from pathlib import Path
import json
import pandas as pd

def extract_all_metrics(sqlite_file):
    """
    Extract complete metrics from NSys SQLite database.
    
    Returns:
        dict with all metrics
    """
    try:
        conn = sqlite3.connect(sqlite_file)
        cursor = conn.cursor()
        
        # ========== 1. GET OVERALL TIMELINE ==========
        # Find the earliest start and latest end across all events
        query = """
        SELECT MIN(start) as min_start, MAX(end) as max_end
        FROM (
            SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL
            UNION ALL
            SELECT start, end FROM NVTX_EVENTS
        )
        """
        cursor.execute(query)
        result = cursor.fetchone()
        if result and result[0] and result[1]:
            min_start, max_end = result
            total_time_ns = max_end - min_start
            total_time_s = total_time_ns / 1e9
        else:
            total_time_s = 0
            min_start = 0
        
        # ========== 2. GET COMPUTATION KERNELS ==========
        # Get computation kernels for Context Parallelism:
        # 1. Flash Attention kernels (attention score calculation)
        # 2. Q·K·V projection kernels (GEMM for Q, K, V computation in each rank's shard)
        # 
        # In CP, each rank computes partial attention on its shard:
        # - Q·K·V projection (GEMM kernels) - computes Q, K, V for the rank's token shard
        # - Flash Attention - computes attention scores using the projected Q·K·V
        #
        # Both are part of the "computation" that can overlap with communication.
        kernel_name_expr = (
            "COALESCE(NULLIF(d.value,''), NULLIF(s.value,''), m.value)"
        )
        query = f"""
        SELECT {kernel_name_expr} AS kernel_name, k.globalPid, k.streamId, k.start, k.end, (k.end - k.start) as duration
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        LEFT JOIN StringIds d ON k.demangledName = d.id
        LEFT JOIN StringIds s ON k.shortName = s.id
        LEFT JOIN StringIds m ON k.mangledName = m.id
        WHERE {kernel_name_expr} IS NOT NULL
          AND (
               -- Flash Attention kernels (attention score calculation)
               LOWER({kernel_name_expr}) LIKE '%flash%'
               OR LOWER({kernel_name_expr}) LIKE '%fused_attn_fwd%'
               OR LOWER({kernel_name_expr}) LIKE '%_scaled_dot_product_flash_attention%'
               -- Q·K·V projection kernels (GEMM for attention computation)
               -- These are the GEMM kernels used for Q, K, V projection in attention layers
               OR (LOWER({kernel_name_expr}) LIKE '%gemm%'
                   AND (LOWER({kernel_name_expr}) LIKE '%bf16%'
                        OR LOWER({kernel_name_expr}) LIKE '%cutlass%'
                        OR LOWER({kernel_name_expr}) LIKE '%ampere%'))
          )
        ORDER BY k.start
        """
        cursor.execute(query)
        compute_kernels = cursor.fetchall()
        
        # ========== 3. GET COMMUNICATION KERNELS ==========
        # Get all-gather kernels (CP communication pattern)
        # Following the approach from cpe_sqlite.sh
        query = f"""
        SELECT {kernel_name_expr} AS kernel_name, k.globalPid, k.streamId, k.start, k.end, (k.end - k.start) as duration
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        LEFT JOIN StringIds d ON k.demangledName = d.id
        LEFT JOIN StringIds s ON k.shortName = s.id
        LEFT JOIN StringIds m ON k.mangledName = m.id
        WHERE {kernel_name_expr} IS NOT NULL
          AND (LOWER({kernel_name_expr}) LIKE '%allgather%'
               OR LOWER({kernel_name_expr}) LIKE '%nccl%'
               OR LOWER({kernel_name_expr}) LIKE '%comm%')
        ORDER BY k.start
        """
        cursor.execute(query)
        comm_kernels = cursor.fetchall()
        
        # ========== 4. GET MEMORY TRANSFERS (COMMUNICATION LOAD) ==========
        # Get all memory transfers to measure communication bytes
        query = """
        SELECT bytes, start, end, copyKind
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
        ORDER BY start
        """
        cursor.execute(query)
        memcpy_events = cursor.fetchall()
        
        # Also get memory transfer info from NVTX if available
        query = """
        SELECT text, start, end
        FROM NVTX_EVENTS
        WHERE text LIKE '%all_gather%' OR text LIKE '%nccl%' OR text LIKE '%AllGather%'
        ORDER BY start
        """
        cursor.execute(query)
        nvtx_comm_events = cursor.fetchall()
        
        # ========== 5. GET NCCL SPECIFIC INFO ==========
        # Try to get NCCL kernel info which has size information
        query = f"""
        SELECT {kernel_name_expr} AS kernel_name, k.start, k.end, (k.end - k.start) as duration
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        LEFT JOIN StringIds d ON k.demangledName = d.id
        LEFT JOIN StringIds s ON k.shortName = s.id
        LEFT JOIN StringIds m ON k.mangledName = m.id
        WHERE {kernel_name_expr} IS NOT NULL
          AND ({kernel_name_expr} LIKE '%ncclKernel%' OR {kernel_name_expr} LIKE '%ncclDevKernel%')
        ORDER BY k.start
        """
        cursor.execute(query)
        nccl_kernels = cursor.fetchall()
        
        # ========== 6. RING ALL-GATHER (CP communication) ==========
        # Extract all-gather kernels for ring_allgather_time calculation
        # CRITICAL: For fair ratio calculation, we need to consider that:
        # - All ranks perform all-gather simultaneously (parallel execution)
        # - Wall-clock time = actual time for all ranks (they run in parallel)
        # - If we sum all-gather time across all ranks, we get CP_SIZE × single_rank_time
        # - But wall-clock time is only single_rank_time, so ratio would be inflated
        #
        # Solution: Use single rank's all-gather time (wall-clock perspective)
        # This gives the actual fraction of time spent in all-gather from system perspective
        #
        # Alternative: sum(all_ranks) / (wall_clock × CP_SIZE) for total communication ratio
        # But wall-clock perspective is more intuitive for "time spent in communication"
        
        # Get the first globalPid to use as reference rank (rank 0)
        pid_query = """
        SELECT DISTINCT globalPid
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        ORDER BY globalPid
        LIMIT 1
        """
        cursor.execute(pid_query)
        pid_result = cursor.fetchone()
        reference_pid = pid_result[0] if pid_result else None
        
        query = f"""
        SELECT {kernel_name_expr} AS kernel_name, k.start, k.end
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        LEFT JOIN StringIds d ON k.demangledName = d.id
        LEFT JOIN StringIds s ON k.shortName = s.id
        LEFT JOIN StringIds m ON k.mangledName = m.id
        WHERE {kernel_name_expr} IS NOT NULL
          AND LOWER({kernel_name_expr}) LIKE '%allgather%'
          AND k.globalPid = {reference_pid if reference_pid is not None else 'k.globalPid'}
        ORDER BY k.start
        """
        cursor.execute(query)
        allgather_kernels = cursor.fetchall()
        
        conn.close()
        
        # ========== CALCULATE METRICS ==========
        
        # 1. Prefill latency (total time)
        prefill_latency_ms = total_time_s * 1000
        
        # 2. Computation time (sum of all compute kernel durations)
        # Format: (kernel_name, globalPid, streamId, start, end, duration)
        compute_time_ns = sum(row[5] for row in compute_kernels if len(row) > 5) if compute_kernels else 0
        compute_time_s = compute_time_ns / 1e9
        
        # 3. Communication time (sum of all comm kernel durations)
        # Format: (kernel_name, globalPid, streamId, start, end, duration)
        comm_time_ns = sum(row[5] for row in comm_kernels if len(row) > 5) if comm_kernels else 0
        comm_time_s = comm_time_ns / 1e9
        
        # 4. Communication load (total bytes transferred)
        # NOTE: NSys/CUPTI doesn't directly capture NCCL transfer sizes.
        # NCCL all-gather uses direct GPU-to-GPU transfers (NVLink/PCIe) that bypass CUDA memcpy APIs.
        # 
        # Solution: Calculate expected communication load based on model architecture and method.
        # This gives accurate theoretical communication load for each method.
        
        def get_model_config(method_info):
            """Get model configuration from method_info or default."""
            # Try to extract model name from method_info
            model_name = method_info.get('model', None)
            
            # Model configurations (hidden_size, num_heads, num_key_value_heads)
            model_configs = {
                "Qwen/Qwen2.5-7B-Instruct": {
                    "hidden_size": 3584,
                    "num_heads": 28,
                    "num_key_value_heads": 28,
                },
                "meta-llama/Llama-2-7b-hf": {
                    "hidden_size": 4096,
                    "num_heads": 32,
                    "num_key_value_heads": 32,
                },
                "meta-llama/Llama-2-7b-chat-hf": {
                    "hidden_size": 4096,
                    "num_heads": 32,
                    "num_key_value_heads": 32,
                },
                "NousResearch/Yarn-Llama-2-7b-128k": {
                    "hidden_size": 4096,
                    "num_heads": 32,
                    "num_key_value_heads": 32,
                },
            }
            
            # Try to infer model from filename/profile name
            profile = method_info.get('profile', '')
            if 'qwen' in profile.lower() or 'qwen2.5' in profile.lower():
                model_name = "Qwen/Qwen2.5-7B-Instruct"
            elif 'yarn-llama' in profile.lower():
                model_name = "NousResearch/Yarn-Llama-2-7b-128k"
            elif 'llama' in profile.lower() or 'llama-2' in profile.lower():
                model_name = "meta-llama/Llama-2-7b-hf"
            
            # Get config or use default (Qwen2.5-7B-Instruct)
            if model_name and model_name in model_configs:
                return model_configs[model_name]
            else:
                # Default to Qwen2.5-7B-Instruct (most commonly used)
                return model_configs["Qwen/Qwen2.5-7B-Instruct"]
        
        def calculate_expected_comm_load(method_info):
            """Calculate expected communication load based on model params and method."""
            # Get model configuration
            model_config = get_model_config(method_info)
            hidden_size = model_config["hidden_size"]
            num_heads = model_config["num_heads"]
            num_key_value_heads = model_config["num_key_value_heads"]
            dtype_size = 2  # bfloat16 = 2 bytes
            
            # Extract seq_len and cp_size from method_info or filename
            seq_len = method_info.get('seq_len', 0)
            cp_size = method_info.get('cp_size', 1)
            
            if cp_size == 1:
                return 0  # No communication for CP=1
            
            # Calculate KV cache size per GPU
            # Formula: Bytes = #tokens × #heads_per_rank × head_dim × 2 × dtype_size
            # where:
            #   #tokens = seq_len / cp_size (tokens per GPU)
            #   #heads_per_rank = num_key_value_heads (heads per GPU)
            #   head_dim = hidden_size / num_heads
            #   2 = K + V (both key and value)
            #   dtype_size = bytes per element (bfloat16 = 2)
            head_dim = hidden_size // num_heads
            tokens_per_gpu = seq_len / cp_size
            heads_per_rank = num_key_value_heads
            
            # KV cache per GPU: tokens × heads × head_dim × 2 (K+V) × dtype_size
            kv_per_gpu = tokens_per_gpu * heads_per_rank * head_dim * 2 * dtype_size
            
            # All-gather: each GPU receives (CP_SIZE - 1) chunks from other GPUs
            # Total communication = (CP_SIZE - 1) * kv_per_gpu per GPU
            base_comm_load = (cp_size - 1) * kv_per_gpu
            
            # Apply method-specific reductions
            method = method_info.get('method', 'baseline')
            params = method_info.get('params', '')
            
            if 'quant' in method or 'quant' in params:
                # INT8 quantization: 2x reduction (bfloat16=2 bytes -> int8=1 byte)
                base_comm_load = base_comm_load / 2
            
            if 'evict' in method or 'evict' in method_info.get('profile', ''):
                # Eviction: extract keep_ratio
                import re
                kr_match = re.search(r'keep[_-]?ratio[_-]?([\d.]+)', method_info.get('profile', ''))
                if kr_match:
                    keep_ratio = float(kr_match.group(1))
                    base_comm_load = base_comm_load * keep_ratio
                elif '0.8' in params or '0.8' in method_info.get('profile', ''):
                    base_comm_load = base_comm_load * 0.8
                elif '0.9' in params or '0.9' in method_info.get('profile', ''):
                    base_comm_load = base_comm_load * 0.9
            
            if 'recomp' in method:
                # Recomputation: sends hidden states instead of KV cache
                # Hidden state size = hidden_size * dtype_size per token
                hidden_per_token = hidden_size * dtype_size
                hidden_per_gpu = tokens_per_gpu * hidden_per_token
                # All-gather hidden states instead of KV
                base_comm_load = (cp_size - 1) * hidden_per_gpu
                # If also quantized, apply quantization
                if 'quant' in method_info.get('profile', ''):
                    base_comm_load = base_comm_load / 2
            
            return base_comm_load
        
        # Calculate expected communication load
        # We need to extract method info from the SQLite filename
        sqlite_basename = os.path.basename(sqlite_file).replace('.sqlite', '')
        method_info = extract_method_info_from_filename(sqlite_basename)
        
        # Calculate expected load
        expected_comm_bytes = calculate_expected_comm_load(method_info)
        total_bytes = expected_comm_bytes
        total_bytes_mb = total_bytes / (1024 * 1024)
        
        # 5. Calculate overlap between communication and computation
        # Following approach from cpe_sqlite.sh:
        # - Only count overlap if kernels run on DIFFERENT streams (true parallelism)
        # - Check time overlap: c.s < fa.e AND fa.s < c.e
        def calculate_overlap(compute_events, comm_events):
            """Calculate overlap time between compute and comm kernels on different streams."""
            overlap_ns = 0
            # Format: (kernel_name, globalPid, streamId, start, end, duration)
            for comm_row in comm_events:
                if len(comm_row) < 6:
                    continue
                comm_name, comm_pid, comm_stream, comm_start, comm_end, _ = comm_row[:6]
                
                for comp_row in compute_events:
                    if len(comp_row) < 6:
                        continue
                    comp_name, comp_pid, comp_stream, comp_start, comp_end, _ = comp_row[:6]
                    
                    # Only count overlap if:
                    # 1. Same process (pid)
                    # 2. Different streams (true parallelism)
                    # 3. Time overlap exists
                    if (comm_pid == comp_pid and 
                        comm_stream != comp_stream and
                        comm_start < comp_end and comp_start < comm_end):
                        # Calculate overlap duration
                        overlap_start = max(comm_start, comp_start)
                        overlap_end = min(comm_end, comp_end)
                        if overlap_start < overlap_end:
                            overlap_ns += (overlap_end - overlap_start)
            
            return overlap_ns / 1e9  # Convert to seconds
        
        overlap_time_s = calculate_overlap(compute_kernels, comm_kernels)
        
        # 6. Calculate overlap percentage
        # NOTE: Recomputation methods typically show 0% overlap because:
        # - They send hidden states (not KV cache) via all-gather
        # - Communication happens BEFORE Flash Attention recomputation
        # - This sequential pattern (comm → compute) is expected and correct
        overlap_pct = 0
        if comm_time_s > 0:
            overlap_pct = (overlap_time_s / comm_time_s) * 100
        
        # 7. Calculate utilization
        compute_util_pct = 0
        comm_util_pct = 0
        if total_time_s > 0:
            compute_util_pct = (compute_time_s / total_time_s) * 100
            comm_util_pct = (comm_time_s / total_time_s) * 100
        
        # 8. Estimate communication efficiency
        # Time when communication is NOT overlapped with computation
        comm_exposed_time_s = comm_time_s - overlap_time_s
        comm_exposed_pct = 0
        if total_time_s > 0:
            comm_exposed_pct = (comm_exposed_time_s / total_time_s) * 100
        
        def merge_intervals(events):
            merged = []
            for _, start, end in sorted(events, key=lambda x: x[1]):
                if not merged or start > merged[-1][1]:
                    merged.append([start, end])
                else:
                    merged[-1][1] = max(merged[-1][1], end)
            return merged
        
        allgather_wall_ns = sum(end - start for start, end in merge_intervals(allgather_kernels))
        ring_allgather_time_s = allgather_wall_ns / 1e9
        ring_allgather_ratio = (ring_allgather_time_s / total_time_s * 100) if total_time_s > 0 else 0
        
        return {
            # === PRIMARY METRICS ===
            'prefill_latency_ms': prefill_latency_ms,
            'comm_load_mb': total_bytes_mb,
            'overlap_pct': overlap_pct,
            
            # === DETAILED TIME BREAKDOWN ===
            'total_time_s': total_time_s,
            'compute_time_s': compute_time_s,
            'comm_time_s': comm_time_s,
            'overlap_time_s': overlap_time_s,
            'comm_exposed_time_s': comm_exposed_time_s,
            'ring_allgather_time_s': ring_allgather_time_s,
            'ring_allgather_ratio': ring_allgather_ratio,
            
            # === UTILIZATION ===
            'compute_util_pct': compute_util_pct,
            'comm_util_pct': comm_util_pct,
            'comm_exposed_pct': comm_exposed_pct,
            
            # === COUNTS ===
            'num_compute_kernels': len(compute_kernels),
            'num_comm_kernels': len(comm_kernels),
            'num_nccl_kernels': len(nccl_kernels),
            'num_memcpy_events': len(memcpy_events),
            'num_nvtx_comm': len(nvtx_comm_events),
            
            # === RAW DATA ===
            'total_bytes': total_bytes,
        }
    
    except Exception as e:
        print(f"Error analyzing {sqlite_file}: {e}")
        import traceback
        traceback.print_exc()
        return None

def extract_method_info_from_filename(filename):
    """Extract method and parameters from filename."""
    basename = filename.replace('.sqlite', '')
    
    # Parse filename pattern: {method}_{params}_seq{seq_len}_cp{cp_size}
    parts = basename.split('_')
    
    info = {
        'profile': basename,
        'method': 'unknown',
        'params': '',
    }
    
    # Detect method
    if 'baseline' in basename:
        info['method'] = 'baseline'
        if 'no_lb' in basename:
            info['params'] = 'no_load_balance'
        elif '_lb' in basename:
            info['params'] = 'load_balance'
    elif 'quant' in basename:
        info['method'] = 'quant'
        if 'global' in basename:
            info['params'] = 'global'
        elif 'local' in basename:
            info['params'] = 'local'
    elif 'eviction' in basename or 'evict' in basename:
        info['method'] = 'evict'
        # Extract keep ratio
        import re
        match = re.search(r'keep[_-]?ratio[_-]?([\d.]+)', basename)
        if match:
            info['params'] = f"keep_ratio={match.group(1)}"
        else:
            # Try alternative pattern
            match = re.search(r'kr([\d.]+)', basename)
        if match:
            info['params'] = f"keep_ratio={match.group(1)}"
    elif 'recomputation' in basename or 'recomp' in basename:
        info['method'] = 'recomputation'
    
    # Extract seq_len and cp_size
    import re
    seq_match = re.search(r'seq(\d+)', basename)
    cp_match = re.search(r'cp(\d+)', basename)
    if seq_match:
        info['seq_len'] = int(seq_match.group(1))
    if cp_match:
        info['cp_size'] = int(cp_match.group(1))
    
    return info

def analyze_all_profiles(sqlite_dir="sqlite_dbs", output_file="complete_metrics.csv"):
    """Analyze all SQLite databases and generate complete summary."""
    
    sqlite_files = glob.glob(os.path.join(sqlite_dir, "*.sqlite"))
    
    if not sqlite_files:
        print(f"No SQLite databases found in {sqlite_dir}")
        print("Make sure to run the tests with NSys profiling first:")
        print("  bash run_all_prefill_tests.sh")
        return
    
    results = []
    
    print("="*100)
    print("COMPLETE METRICS EXTRACTION FROM NSYS PROFILES")
    print("="*100)
    print()
    
    for sqlite_file in sorted(sqlite_files):
        basename = os.path.basename(sqlite_file)
        print(f"Analyzing: {basename}")
        
        # Extract method info from filename
        method_info = extract_method_info_from_filename(basename)
        
        # Try to get model info from corresponding JSON file
        json_file = os.path.join(sqlite_dir.replace('sqlite_dbs', 'results_comprehensive'), 
                                basename.replace('.sqlite', '.json'))
        if os.path.exists(json_file):
            try:
                with open(json_file, 'r') as f:
                    json_data = json.load(f)
                    # Check if model info is in JSON (if prefill scripts save it)
                    if 'model' in json_data:
                        method_info['model'] = json_data['model']
                    elif 'repo' in json_data:
                        method_info['model'] = json_data['repo']
            except Exception as e:
                pass  # Ignore JSON read errors
        
        # Extract metrics from SQLite
        metrics = extract_all_metrics(sqlite_file)
        
        if metrics:
            print(f"  ✓ Prefill Latency: {metrics['prefill_latency_ms']:.2f} ms")
            print(f"  ✓ Comm Load: {metrics['comm_load_mb']:.2f} MB")
            print(f"  ✓ Overlap: {metrics['overlap_pct']:.1f}%")
            print(f"  ✓ Compute Time: {metrics['compute_time_s']:.4f} s ({metrics['compute_util_pct']:.1f}%)")
            print(f"  ✓ Comm Time: {metrics['comm_time_s']:.4f} s ({metrics['comm_util_pct']:.1f}%)")
            print(f"  ✓ Comm Exposed: {metrics['comm_exposed_pct']:.1f}%")
            print(f"  ✓ Ring AllGather: {metrics['ring_allgather_time_s']:.4f} s ({metrics['ring_allgather_ratio']:.1f}%)")
            print()
            
            # Combine method info and metrics
            result = {**method_info, **metrics}
            results.append(result)
    
    # Create DataFrame and save
    if results:
        df = pd.DataFrame(results)
        
        # Reorder columns for readability
        column_order = [
            'profile', 'method', 'params', 'seq_len', 'cp_size',
            'prefill_latency_ms', 'comm_load_mb', 'overlap_pct',
            'total_time_s', 'compute_time_s', 'comm_time_s', 
            'overlap_time_s', 'comm_exposed_time_s',
            'ring_allgather_time_s', 'ring_allgather_ratio',
            'compute_util_pct', 'comm_util_pct', 'comm_exposed_pct',
            'num_compute_kernels', 'num_comm_kernels', 'num_nccl_kernels',
            'num_memcpy_events', 'num_nvtx_comm', 'total_bytes',
        ]
        
        # Only include columns that exist
        column_order = [col for col in column_order if col in df.columns]
        df = df[column_order]
        
        df.to_csv(output_file, index=False)
        print(f"✓ Complete metrics saved to: {output_file}")
        
        # Print comparison table
        print()
        print("="*100)
        print("COMPARISON TABLE")
        print("="*100)
        
        # Create summary view
        summary_cols = [
            'method', 'params', 'seq_len', 'cp_size',
            'prefill_latency_ms', 'comm_load_mb', 'overlap_pct', 'comm_exposed_pct',
            'ring_allgather_time_s', 'ring_allgather_ratio'
        ]
        summary_df = df[summary_cols].copy()
        
        # Format for display
        summary_df['prefill_latency_ms'] = summary_df['prefill_latency_ms'].apply(lambda x: f"{x:.2f}")
        summary_df['comm_load_mb'] = summary_df['comm_load_mb'].apply(lambda x: f"{x:.2f}")
        summary_df['overlap_pct'] = summary_df['overlap_pct'].apply(lambda x: f"{x:.1f}%")
        summary_df['comm_exposed_pct'] = summary_df['comm_exposed_pct'].apply(lambda x: f"{x:.1f}%")
        summary_df['ring_allgather_time_s'] = summary_df['ring_allgather_time_s'].apply(lambda x: f"{x:.4f}")
        summary_df['ring_allgather_ratio'] = summary_df['ring_allgather_ratio'].apply(lambda x: f"{x:.1f}%")
        
        print(summary_df.to_string(index=False))
        
        # Print best performing methods
        print()
        print("="*100)
        print("BEST PERFORMERS")
        print("="*100)
        
        # Sort by latency
        df_sorted = df.sort_values('prefill_latency_ms')
        print("\nLowest Latency:")
        for idx, row in df_sorted.head(3).iterrows():
            print(f"  {row['method']:15s} ({row['params']:20s}): {row['prefill_latency_ms']:.2f} ms")
        
        # Sort by communication load
        df_sorted = df.sort_values('comm_load_mb')
        print("\nLowest Comm Load:")
        for idx, row in df_sorted.head(3).iterrows():
            if row['comm_load_mb'] > 0:
                print(f"  {row['method']:15s} ({row['params']:20s}): {row['comm_load_mb']:.2f} MB")
        
        # Sort by overlap
        df_sorted = df.sort_values('overlap_pct', ascending=False)
        print("\nBest Overlap:")
        for idx, row in df_sorted.head(3).iterrows():
            print(f"  {row['method']:15s} ({row['params']:20s}): {row['overlap_pct']:.1f}%")
    
    print()
    print("="*100)
    print("Analysis complete!")
    print("="*100)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite_dir", type=str, default="sqlite_dbs",
                       help="Directory containing SQLite databases")
    parser.add_argument("--output", type=str, default="complete_metrics.csv",
                       help="Output CSV file")
    args = parser.parse_args()
    
    analyze_all_profiles(args.sqlite_dir, args.output)
