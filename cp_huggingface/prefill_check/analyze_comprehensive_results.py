#!/usr/bin/env python3
"""
Analyze comprehensive prefill results to validate hypothesis:
In PCIe environments, communication-computation overlap degrades with:
  - Larger CP sizes
  - Longer sequence lengths
  
Our optimizations should maintain better overlap and reduce TTFT.
"""
import sys
import json
import sqlite3
from pathlib import Path
from collections import defaultdict

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    print("⚠️  pandas not available, falling back to basic analysis")

def parse_filename(filename):
    """Parse filename to extract method, cp_size, seq_len, and params."""
    # Format: method_cp{N}_seq{M}[_params].json or .sqlite
    parts = Path(filename).stem.split('_')
    
    method = parts[0]
    cp_size = None
    seq_len = None
    params = {}
    
    i = 1
    while i < len(parts):
        part = parts[i]
        if part.startswith('cp'):
            cp_size = int(part[2:])
        elif part.startswith('seq'):
            seq_len = int(part[3:])
        elif '-' in part and i + 1 < len(parts):
            # Parameter like scaling-mode
            key = part
            value = parts[i + 1]
            params[key] = value
            i += 1
        i += 1
    
    return method, cp_size, seq_len, params

def extract_metrics_from_sqlite(sqlite_path):
    """Extract basic metrics from SQLite database."""
    try:
        conn = sqlite3.connect(sqlite_path)
        cursor = conn.cursor()
        
        # Get prefill latency (total time) - use rank 0 for wall-clock perspective
        # First get reference rank (rank 0)
        cursor.execute("""
            SELECT DISTINCT globalPid
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            ORDER BY globalPid
            LIMIT 1
        """)
        pid_result = cursor.fetchone()
        reference_pid = pid_result[0] if pid_result else None
        
        if reference_pid is not None:
            cursor.execute("""
                SELECT MIN(start), MAX(end) 
                FROM CUPTI_ACTIVITY_KIND_KERNEL
                WHERE globalPid = ?
            """, (reference_pid,))
        else:
            # Fallback: use all ranks if no reference PID found
            cursor.execute("""
                SELECT MIN(start), MAX(end) 
                FROM CUPTI_ACTIVITY_KIND_KERNEL
            """)
        result = cursor.fetchone()
        if result and result[0] and result[1]:
            prefill_latency_ns = result[1] - result[0]
            prefill_latency_ms = prefill_latency_ns / 1e6
        else:
            prefill_latency_ms = None
        
        # Count kernels
        cursor.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL")
        num_kernels = cursor.fetchone()[0]
        
        # Get NCCL kernels
        cursor.execute("""
            SELECT COUNT(*) 
            FROM CUPTI_ACTIVITY_KIND_KERNEL 
            WHERE demangledName LIKE '%nccl%'
        """)
        num_nccl_kernels = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            'prefill_latency_ms': prefill_latency_ms,
            'num_kernels': num_kernels,
            'num_nccl_kernels': num_nccl_kernels,
        }
    except Exception as e:
        print(f"⚠️  Error extracting from {sqlite_path}: {e}")
        return {}

def load_json_results(results_dir):
    """Load all JSON results."""
    results = []
    results_path = Path(results_dir)
    
    if not results_path.exists():
        print(f"⚠️  Results directory not found: {results_dir}")
        return results
    
    for json_file in results_path.glob("*.json"):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                # Parse filename for organization
                method, cp_size, seq_len, params = parse_filename(json_file.name)
                data['_filename'] = json_file.stem
                data['_method_parsed'] = method
                data['_cp_size_parsed'] = cp_size
                data['_seq_len_parsed'] = seq_len
                results.append(data)
        except Exception as e:
            print(f"⚠️  Error loading {json_file}: {e}")
    
    return results

def load_sqlite_metrics(sqlite_dir):
    """Load metrics from SQLite databases."""
    metrics = {}
    sqlite_path = Path(sqlite_dir)
    
    if not sqlite_path.exists():
        print(f"⚠️  SQLite directory not found: {sqlite_dir}")
        return metrics
    
    for sqlite_file in sqlite_path.glob("*.sqlite"):
        stem = sqlite_file.stem
        metrics[stem] = extract_metrics_from_sqlite(str(sqlite_file))
    
    return metrics

def merge_results(json_results, sqlite_metrics):
    """Merge JSON and SQLite data."""
    merged = []
    
    for result in json_results:
        filename = result.get('_filename')
        if filename in sqlite_metrics:
            result.update(sqlite_metrics[filename])
        merged.append(result)
    
    return merged

def analyze_hypothesis_pandas(df):
    """Analyze hypothesis using pandas (if available)."""
    print("\n" + "="*100)
    print("HYPOTHESIS VALIDATION ANALYSIS")
    print("="*100)
    
    # Hypothesis 1: Overlap degrades with larger CP sizes
    print("\n📊 HYPOTHESIS 1: Overlap vs CP Size")
    print("-"*100)
    
    # Use cp_size if available, otherwise try _cp_size_parsed
    cp_col = 'cp_size' if 'cp_size' in df.columns else '_cp_size_parsed'
    
    if 'overlap_pct' in df.columns and cp_col in df.columns:
        cp_analysis = df.groupby(cp_col).agg({
            'overlap_pct': 'mean',
            'comm_exposed_pct': 'mean',
            'prefill_latency_ms': 'mean'
        }).round(2)
        print(cp_analysis)
        
        print("\n💡 Interpretation:")
        if len(cp_analysis) > 1:
            overlap_trend = cp_analysis['overlap_pct'].diff().mean()
            if overlap_trend < 0:
                print(f"  ✓ Overlap DECREASES with larger CP (avg change: {overlap_trend:.2f}%)")
                print(f"    → Confirms hypothesis: Larger CP reduces overlap")
            else:
                print(f"  ✗ Overlap INCREASES with larger CP (avg change: {overlap_trend:.2f}%)")
                print(f"    → Contradicts hypothesis")
    else:
        print("  ⚠️  Overlap metrics not available in data")
    
    # Hypothesis 2: Exposed communication increases with longer sequences
    print("\n📊 HYPOTHESIS 2: Communication Overhead vs Sequence Length")
    print("-"*100)
    
    # Use seq_len if available, otherwise try _seq_len_parsed
    seq_col = 'seq_len' if 'seq_len' in df.columns else '_seq_len_parsed'
    
    if 'comm_exposed_pct' in df.columns and seq_col in df.columns:
        seq_analysis = df.groupby(seq_col).agg({
            'comm_exposed_pct': 'mean',
            'prefill_latency_ms': 'mean',
            'comm_load_mb': 'mean'
        }).round(2)
        print(seq_analysis)
        
        print("\n💡 Interpretation:")
        if len(seq_analysis) > 1:
            comm_trend = seq_analysis['comm_exposed_pct'].diff().mean()
            if comm_trend > 0:
                print(f"  ✓ Communication overhead INCREASES with longer sequences (avg change: {comm_trend:.2f}%)")
                print(f"    → Confirms hypothesis: Longer sequences expose more communication")
            else:
                print(f"  ✗ Communication overhead DECREASES (avg change: {comm_trend:.2f}%)")
                print(f"    → Contradicts hypothesis")
    else:
        print("  ⚠️  Communication metrics not available in data")
    
    # Hypothesis 3: Optimizations maintain better overlap
    print("\n📊 HYPOTHESIS 3: Optimization Effectiveness")
    print("-"*100)
    
    if 'method' in df.columns and 'prefill_latency_ms' in df.columns:
        method_analysis = df.groupby('method').agg({
            'prefill_latency_ms': 'mean',
            'comm_load_mb': 'mean',
            'overlap_pct': 'mean',
            'comm_exposed_pct': 'mean'
        }).round(2)
        
        # Sort by prefill latency (best first)
        method_analysis = method_analysis.sort_values('prefill_latency_ms')
        print(method_analysis)
        
        print("\n💡 Best Performing Methods:")
        top_3 = method_analysis.head(3)
        for i, (method, row) in enumerate(top_3.iterrows(), 1):
            print(f"  {i}. {method}: {row['prefill_latency_ms']:.2f} ms "
                  f"(comm: {row.get('comm_load_mb', 'N/A')} MB, "
                  f"overlap: {row.get('overlap_pct', 'N/A')}%)")
    else:
        print("  ⚠️  Method comparison metrics not available")
    
    # Detailed breakdown by method, CP, and seq
    print("\n📊 DETAILED BREAKDOWN: Method × CP Size × Seq Length")
    print("-"*100)
    
    # Use standard column names if available, otherwise try parsed versions
    method_col = 'method' if 'method' in df.columns else '_method_parsed'
    cp_col = 'cp_size' if 'cp_size' in df.columns else '_cp_size_parsed'
    seq_col = 'seq_len' if 'seq_len' in df.columns else '_seq_len_parsed'
    
    if all(col in df.columns for col in [method_col, cp_col, seq_col]):
        pivot = df.pivot_table(
            index=[method_col, cp_col],
            columns=seq_col,
            values='prefill_latency_ms',
            aggfunc='mean'
        ).round(2)
        print(pivot)
    else:
        print("  ⚠️  Insufficient data for detailed breakdown")

def analyze_hypothesis_basic(results):
    """Analyze hypothesis without pandas."""
    print("\n" + "="*100)
    print("HYPOTHESIS VALIDATION ANALYSIS (Basic)")
    print("="*100)
    
    # Group by CP size
    by_cp = defaultdict(list)
    by_seq = defaultdict(list)
    by_method = defaultdict(list)
    
    for r in results:
        cp_size = r.get('_cp_size_parsed') or r.get('cp_size')
        seq_len = r.get('_seq_len_parsed') or r.get('seq_len')
        method = r.get('_method_parsed') or r.get('method')
        latency = r.get('prefill_latency_ms')
        
        if cp_size and latency:
            by_cp[cp_size].append(latency)
        if seq_len and latency:
            by_seq[seq_len].append(latency)
        if method and latency:
            by_method[method].append(latency)
    
    # Hypothesis 1: CP size impact
    print("\n📊 HYPOTHESIS 1: Latency vs CP Size")
    print("-"*100)
    for cp_size in sorted(by_cp.keys()):
        latencies = by_cp[cp_size]
        avg_latency = sum(latencies) / len(latencies)
        print(f"  CP={cp_size}: {avg_latency:.2f} ms (n={len(latencies)})")
    
    # Hypothesis 2: Sequence length impact
    print("\n📊 HYPOTHESIS 2: Latency vs Sequence Length")
    print("-"*100)
    for seq_len in sorted(by_seq.keys()):
        latencies = by_seq[seq_len]
        avg_latency = sum(latencies) / len(latencies)
        print(f"  Seq={seq_len}: {avg_latency:.2f} ms (n={len(latencies)})")
    
    # Hypothesis 3: Method comparison
    print("\n📊 HYPOTHESIS 3: Latency by Method")
    print("-"*100)
    method_avgs = [(method, sum(latencies)/len(latencies)) 
                   for method, latencies in by_method.items()]
    method_avgs.sort(key=lambda x: x[1])  # Sort by latency
    
    for method, avg_latency in method_avgs:
        n = len(by_method[method])
        print(f"  {method}: {avg_latency:.2f} ms (n={n})")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Analyze comprehensive prefill results")
    parser.add_argument("--csv", type=str, default="comprehensive_metrics.csv",
                       help="CSV file with comprehensive metrics")
    parser.add_argument("--results_dir", type=str, default="results_comprehensive",
                       help="Directory containing JSON results (fallback)")
    parser.add_argument("--sqlite_dir", type=str, default="sqlite_dbs_comprehensive",
                       help="Directory containing SQLite databases (fallback)")
    parser.add_argument("--output", type=str, default="hypothesis_analysis.txt",
                       help="Output file for analysis")
    args = parser.parse_args()
    
    print("="*100)
    print("COMPREHENSIVE PREFILL RESULTS ANALYSIS")
    print("="*100)
    
    # Try to load CSV first (preferred)
    csv_path = Path(args.csv)
    if csv_path.exists() and HAS_PANDAS:
        print(f"Loading CSV: {args.csv}")
        df = pd.read_csv(csv_path)
        print(f"  Loaded {len(df)} results")
        
        # Filter out CP=1 for methods other than baseline (no communication)
        df = df[~((df['cp_size'] == 1) & (df['method'] != 'baseline'))]
        
        # Analyze
        analyze_hypothesis_pandas(df)
    else:
        # Fallback to JSON + SQLite
        print(f"CSV not found or pandas unavailable, using JSON + SQLite")
        print(f"Results directory: {args.results_dir}")
        print(f"SQLite directory: {args.sqlite_dir}")
        print("="*100)
        
        # Load data
        print("\nLoading JSON results...")
        json_results = load_json_results(args.results_dir)
        print(f"  Loaded {len(json_results)} JSON files")
        
        print("\nLoading SQLite metrics...")
        sqlite_metrics = load_sqlite_metrics(args.sqlite_dir)
        print(f"  Loaded {len(sqlite_metrics)} SQLite files")
        
        # Merge data
        print("\nMerging data...")
        merged_results = merge_results(json_results, sqlite_metrics)
        print(f"  Total results: {len(merged_results)}")
        
        if not merged_results:
            print("\n❌ No results found. Please run tests first.")
            return 1
        
        # Analyze
        if HAS_PANDAS:
            df = pd.DataFrame(merged_results)
            analyze_hypothesis_pandas(df)
        else:
            analyze_hypothesis_basic(merged_results)
    
    print("\n" + "="*100)
    print("ANALYSIS COMPLETE")
    print("="*100)
    print(f"\nFor detailed metrics, run:")
    print(f"  python extract_all_metrics.py --sqlite_dir sqlite_dbs_comprehensive")
    print(f"\nFor visualizations, run:")
    print(f"  python plot_overlap_trends.py --all")
    print()
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

