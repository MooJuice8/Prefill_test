#!/usr/bin/env python3
"""
Analyze kernel overlaps for all methods in Current_nsys.
Identifies kernels that execute concurrently (overlapping time ranges).
"""
import sqlite3
import pandas as pd
from pathlib import Path
from collections import defaultdict

def get_prefill_time_range(sqlite_path):
    """Get prefill time range from NVTX PREFILL_E2E marker (first measured run, after warmup)."""
    conn = sqlite3.connect(sqlite_path)
    
    try:
        query = """
        SELECT 
            start/1e9 AS start_s,
            end/1e9 AS end_s,
            (end - start)/1e6 AS duration_ms
        FROM NVTX_EVENTS
        WHERE text = 'PREFILL_E2E'
        ORDER BY start ASC
        """
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if len(df) >= 4:
            measured_run = df.iloc[3]
            return measured_run['start_s'], measured_run['end_s'], measured_run['duration_ms']
        elif len(df) > 0:
            first_run = df.iloc[0]
            return first_run['start_s'], first_run['end_s'], first_run['duration_ms']
        else:
            return None, None, None
    except Exception as e:
        conn.close()
        return None, None, None

def get_kernels_in_range(sqlite_path, start_s, end_s):
    """Get all kernels in the specified time range."""
    conn = sqlite3.connect(sqlite_path)
    
    kernel_name_expr = """
        COALESCE(NULLIF(d.value,''), NULLIF(s.value,''), m.value)
    """
    
    query = f"""
    SELECT 
        k.globalPid,
        k.deviceId,
        k.streamId,
        {kernel_name_expr} AS kernel_name,
        k.start/1e9 AS start_s,
        k.end/1e9 AS end_s,
        (k.end - k.start)/1e6 AS duration_ms
    FROM CUPTI_ACTIVITY_KIND_KERNEL k
    LEFT JOIN StringIds d ON k.demangledName = d.id
    LEFT JOIN StringIds s ON k.shortName     = s.id
    LEFT JOIN StringIds m ON k.mangledName   = m.id
    WHERE k.start/1e9 >= ?
    AND k.end/1e9 <= ?
    ORDER BY k.start ASC
    """
    
    df = pd.read_sql_query(query, conn, params=(start_s, end_s))
    conn.close()
    
    return df

def find_overlapping_kernels(df):
    """Find kernels that overlap in time (execute concurrently)."""
    overlaps = []
    
    # Group by device to find overlaps
    for device_id in df['deviceId'].unique():
        device_kernels = df[df['deviceId'] == device_id].copy()
        device_kernels = device_kernels.sort_values('start_s').reset_index(drop=True)
        
        # Check overlaps within same device (different streams can overlap)
        for i in range(len(device_kernels)):
            kernel1 = device_kernels.iloc[i]
            
            # Find kernels that start before kernel1 ends
            overlapping = device_kernels[
                (device_kernels['start_s'] < kernel1['end_s']) &
                (device_kernels.index > i) &
                (device_kernels['streamId'] != kernel1['streamId'])  # Different streams
            ]
            
            for j, kernel2 in overlapping.iterrows():
                # Calculate overlap duration
                overlap_start = max(kernel1['start_s'], kernel2['start_s'])
                overlap_end = min(kernel1['end_s'], kernel2['end_s'])
                overlap_duration_ms = (overlap_end - overlap_start) * 1000
                
                if overlap_duration_ms > 0:
                    overlaps.append({
                        'device_id': device_id,
                        'kernel1_name': kernel1['kernel_name'],
                        'kernel1_stream': kernel1['streamId'],
                        'kernel1_duration_ms': kernel1['duration_ms'],
                        'kernel2_name': kernel2['kernel_name'],
                        'kernel2_stream': kernel2['streamId'],
                        'kernel2_duration_ms': kernel2['duration_ms'],
                        'overlap_duration_ms': overlap_duration_ms,
                    })
    
    return pd.DataFrame(overlaps)

def analyze_overlap_statistics(df, overlaps_df):
    """Analyze overlap statistics by kernel type."""
    kernel_pairs = defaultdict(lambda: {'count': 0, 'total_overlap_ms': 0, 'max_overlap_ms': 0})
    
    for _, row in overlaps_df.iterrows():
        # Create a canonical pair name (sorted)
        pair = tuple(sorted([row['kernel1_name'], row['kernel2_name']]))
        pair_name = f"{pair[0]} <-> {pair[1]}"
        
        kernel_pairs[pair_name]['count'] += 1
        kernel_pairs[pair_name]['total_overlap_ms'] += row['overlap_duration_ms']
        kernel_pairs[pair_name]['max_overlap_ms'] = max(
            kernel_pairs[pair_name]['max_overlap_ms'],
            row['overlap_duration_ms']
        )
    
    stats = []
    for pair_name, data in sorted(kernel_pairs.items(), key=lambda x: x[1]['total_overlap_ms'], reverse=True):
        stats.append({
            'kernel_pair': pair_name,
            'overlap_count': data['count'],
            'total_overlap_ms': data['total_overlap_ms'],
            'avg_overlap_ms': data['total_overlap_ms'] / data['count'] if data['count'] > 0 else 0,
            'max_overlap_ms': data['max_overlap_ms'],
        })
    
    return pd.DataFrame(stats)

def analyze_kernel_overlap_percentage(df, overlaps_df):
    """Calculate what percentage of each kernel's time is overlapped."""
    kernel_stats = defaultdict(lambda: {
        'total_time_ms': 0,
        'overlapped_time_ms': 0,
        'overlap_count': 0
    })
    
    # Calculate total time for each kernel
    for _, row in df.iterrows():
        kernel_name = row['kernel_name']
        kernel_stats[kernel_name]['total_time_ms'] += row['duration_ms']
    
    # Calculate overlapped time
    for _, row in overlaps_df.iterrows():
        k1_name = row['kernel1_name']
        k2_name = row['kernel2_name']
        overlap_ms = row['overlap_duration_ms']
        
        kernel_stats[k1_name]['overlapped_time_ms'] += overlap_ms
        kernel_stats[k1_name]['overlap_count'] += 1
        kernel_stats[k2_name]['overlapped_time_ms'] += overlap_ms
        kernel_stats[k2_name]['overlap_count'] += 1
    
    results = []
    for kernel_name, stats in sorted(kernel_stats.items(), key=lambda x: x[1]['overlapped_time_ms'], reverse=True):
        if stats['total_time_ms'] > 0:
            overlap_pct = (stats['overlapped_time_ms'] / stats['total_time_ms']) * 100
            results.append({
                'kernel_name': kernel_name,
                'total_time_ms': stats['total_time_ms'],
                'overlapped_time_ms': stats['overlapped_time_ms'],
                'overlap_percentage': overlap_pct,
                'overlap_count': stats['overlap_count'],
            })
    
    return pd.DataFrame(results)

def analyze_file(sqlite_path):
    """Analyze a single SQLite file."""
    if not sqlite_path.exists():
        return None
    
    print(f"\n📊 Analyzing: {sqlite_path.name}")
    
    # Get prefill time range
    prefill_start_s, prefill_end_s, prefill_duration_ms = get_prefill_time_range(sqlite_path)
    
    if prefill_start_s is None:
        print(f"  ⚠️  Could not get prefill time range")
        return None
    
    # Get all kernels in prefill range
    df = get_kernels_in_range(sqlite_path, prefill_start_s, prefill_end_s)
    
    if len(df) == 0:
        print(f"  ⚠️  No kernels found")
        return None
    
    # Find overlaps
    overlaps_df = find_overlapping_kernels(df)
    
    # Analyze overlap statistics
    overlap_stats = analyze_overlap_statistics(df, overlaps_df)
    kernel_overlap_pct = analyze_kernel_overlap_percentage(df, overlaps_df)
    
    # Calculate summary statistics
    total_kernel_time = df['duration_ms'].sum()
    total_overlap_time = overlaps_df['overlap_duration_ms'].sum() / 2 if len(overlaps_df) > 0 else 0
    overlap_efficiency = (total_overlap_time / total_kernel_time) * 100 if total_kernel_time > 0 else 0
    
    # Extract method name from filename
    filename = sqlite_path.stem
    if 'baseline' in filename:
        method = 'baseline'
    elif 'evict' in filename:
        method = 'evict'
    elif 'quant' in filename:
        method = 'quant'
    elif 'recomp' in filename:
        method = 'recomp'
    else:
        method = 'unknown'
    
    if 'allgather' in filename:
        comm = 'allgather'
    elif 'alltoall' in filename:
        comm = 'alltoall'
    else:
        comm = 'unknown'
    
    print(f"  Prefill: {prefill_duration_ms:.2f} ms")
    print(f"  Total kernels: {len(df):,}")
    print(f"  Total overlaps: {len(overlaps_df):,}")
    print(f"  Overlap efficiency: {overlap_efficiency:.2f}%")
    
    return {
        'method': method,
        'comm': comm,
        'file': sqlite_path.name,
        'prefill_duration_ms': prefill_duration_ms,
        'total_kernels': len(df),
        'unique_kernels': df['kernel_name'].nunique(),
        'total_kernel_time_ms': total_kernel_time,
        'total_overlaps': len(overlaps_df),
        'total_overlap_time_ms': total_overlap_time,
        'overlap_efficiency_pct': overlap_efficiency,
        'kernels_with_overlaps': len(kernel_overlap_pct[kernel_overlap_pct['overlap_percentage'] > 0]),
        'overlaps_df': overlaps_df,
        'overlap_stats': overlap_stats,
        'kernel_overlap_pct': kernel_overlap_pct,
    }

def main():
    base_dir = Path("/Users/moojuice/Downloads/Current_nsys")
    
    # Find all SQLite files
    sqlite_files = sorted(base_dir.glob("*.sqlite"))
    
    if not sqlite_files:
        print("❌ No SQLite files found in Current_nsys directory")
        return
    
    print("=" * 140)
    print("KERNEL OVERLAP ANALYSIS: All Methods (PREFILL_E2E Scope)")
    print("=" * 140)
    print(f"\nFound {len(sqlite_files)} SQLite files to analyze")
    
    results = []
    all_overlaps = []
    all_stats = []
    all_kernel_pct = []
    
    for sqlite_path in sqlite_files:
        result = analyze_file(sqlite_path)
        if result:
            results.append(result)
            
            # Add method/comm info to detailed data
            if len(result['overlaps_df']) > 0:
                overlaps_with_method = result['overlaps_df'].copy()
                overlaps_with_method['method'] = result['method']
                overlaps_with_method['comm'] = result['comm']
                all_overlaps.append(overlaps_with_method)
            
            if len(result['overlap_stats']) > 0:
                stats_with_method = result['overlap_stats'].copy()
                stats_with_method['method'] = result['method']
                stats_with_method['comm'] = result['comm']
                all_stats.append(stats_with_method)
            
            if len(result['kernel_overlap_pct']) > 0:
                pct_with_method = result['kernel_overlap_pct'].copy()
                pct_with_method['method'] = result['method']
                pct_with_method['comm'] = result['comm']
                all_kernel_pct.append(pct_with_method)
    
    if not results:
        print("\n❌ No valid results to analyze")
        return
    
    # Create summary DataFrame
    summary_df = pd.DataFrame([{
        'method': r['method'],
        'comm': r['comm'],
        'file': r['file'],
        'prefill_duration_ms': r['prefill_duration_ms'],
        'total_kernels': r['total_kernels'],
        'unique_kernels': r['unique_kernels'],
        'total_kernel_time_ms': r['total_kernel_time_ms'],
        'total_overlaps': r['total_overlaps'],
        'total_overlap_time_ms': r['total_overlap_time_ms'],
        'overlap_efficiency_pct': r['overlap_efficiency_pct'],
        'kernels_with_overlaps': r['kernels_with_overlaps'],
    } for r in results])
    
    # Save results
    output_dir = base_dir
    summary_df.to_csv(output_dir / "all_methods_overlap_summary.csv", index=False)
    
    if all_overlaps:
        pd.concat(all_overlaps, ignore_index=True).to_csv(
            output_dir / "all_methods_overlaps_detailed.csv", index=False
        )
    
    if all_stats:
        pd.concat(all_stats, ignore_index=True).to_csv(
            output_dir / "all_methods_overlap_statistics.csv", index=False
        )
    
    if all_kernel_pct:
        pd.concat(all_kernel_pct, ignore_index=True).to_csv(
            output_dir / "all_methods_kernel_overlap_percentage.csv", index=False
        )
    
    print(f"\n✅ Results saved to:")
    print(f"   - all_methods_overlap_summary.csv")
    if all_overlaps:
        print(f"   - all_methods_overlaps_detailed.csv")
    if all_stats:
        print(f"   - all_methods_overlap_statistics.csv")
    if all_kernel_pct:
        print(f"   - all_methods_kernel_overlap_percentage.csv")
    
    # Display summary
    print("\n" + "=" * 140)
    print("OVERLAP SUMMARY: All Methods")
    print("=" * 140)
    
    display_cols = ['method', 'comm', 'prefill_duration_ms', 'total_kernels', 
                    'total_overlaps', 'overlap_efficiency_pct', 'kernels_with_overlaps']
    print(summary_df[display_cols].to_string(index=False))
    
    # Comparison by communication type
    print("\n" + "=" * 140)
    print("COMPARISON BY COMMUNICATION TYPE")
    print("=" * 140)
    
    for comm_type in ['allgather', 'alltoall']:
        comm_df = summary_df[summary_df['comm'] == comm_type]
        if len(comm_df) > 0:
            print(f"\n📊 {comm_type.upper()} Methods:")
            print(comm_df[['method', 'prefill_duration_ms', 'total_kernels', 
                          'total_overlaps', 'overlap_efficiency_pct']].to_string(index=False))
            
            if len(comm_df) > 1:
                baseline = comm_df[comm_df['method'] == 'baseline']
                if len(baseline) > 0:
                    baseline_eff = baseline.iloc[0]['overlap_efficiency_pct']
                    print(f"\n   Overlap efficiency vs baseline ({baseline_eff:.2f}%):")
                    for _, row in comm_df.iterrows():
                        if row['method'] != 'baseline':
                            diff = row['overlap_efficiency_pct'] - baseline_eff
                            print(f"     {row['method']:10s}: {row['overlap_efficiency_pct']:6.2f}% ({diff:+.2f}%)")

if __name__ == "__main__":
    main()

