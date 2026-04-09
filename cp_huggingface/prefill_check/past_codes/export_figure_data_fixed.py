#!/usr/bin/env python3
"""
Export figure data to CSV tables for exact numbers.
Each figure gets its own CSV file with the specific data points.
"""
import sys
import argparse
from pathlib import Path
import re

try:
    import pandas as pd
    import numpy as np
    HAS_DEPS = True
except ImportError as e:
    print(f"❌ Missing dependencies: {e}")
    print("Install with: pip install pandas numpy")
    HAS_DEPS = False
    sys.exit(1)

def load_oom_failures(oom_file):
    """Load OOM failure configurations."""
    oom_configs = set()
    if Path(oom_file).exists():
        with open(oom_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    oom_configs.add(line)
    return oom_configs

def parse_profile_name(profile):
    """Parse profile name to extract method, cp_size, seq_len, and params."""
    cp_match = re.search(r'cp(\d+)', profile)
    cp_size = int(cp_match.group(1)) if cp_match else None
    
    seq_match = re.search(r'seq(\d+)', profile)
    seq_len = int(seq_match.group(1)) if seq_match else None
    
    method = 'unknown'
    params = None
    
    if 'hybrid' in profile:
        if 'all-three' in profile:
            method = 'all-three'
        elif 'quant-recomp' in profile:
            method = 'quant-recomp'
        elif 'quant-evict' in profile:
            method = 'quant-evict'
        elif 'evict-recomp' in profile:
            method = 'evict-recomp'
    elif 'quant' in profile and 'hybrid' not in profile:
        method = 'quant'
        if 'global' in profile:
            params = 'global'
        elif 'local' in profile:
            params = 'local'
    elif 'evict' in profile and 'hybrid' not in profile:
        method = 'evict'
        # Try both formats: kr0.8 and --keep_ratio_0.8
        kr_match = re.search(r'kr([\d.]+)', profile)
        if not kr_match:
            kr_match = re.search(r'keep_ratio_([\d.]+)', profile)
        if kr_match:
            params = f'kr{kr_match.group(1)}'
    elif 'recomp' in profile and 'hybrid' not in profile:
        method = 'recomp'
    elif 'baseline' in profile:
        method = 'baseline'
    
    return method, cp_size, seq_len, params

def export_fig1_data(df, oom_configs, output_dir):
    """Export Figure 1 data (OOM effectiveness)."""
    # Filter to baseline only (without load_balance)
    baseline_df = df[df['method'] == 'baseline'].copy()
    baseline_df = baseline_df[~baseline_df['profile'].str.contains('load_balance', na=False)]
    
    cp_sizes = sorted([cp for cp in baseline_df['cp_size'].unique() if cp > 0])
    seq_lengths = sorted(baseline_df['seq_len'].unique())
    
    # 1a: Heatmap data
    heatmap_data = []
    for cp_size in cp_sizes:
        cp_oom_seqs = set()
        for oom in oom_configs:
            if f'baseline_cp{cp_size}_seq' in oom and 'load_balance' not in oom:
                seq_match = re.search(r'seq(\d+)', oom)
                if seq_match:
                    cp_oom_seqs.add(int(seq_match.group(1)))
        
        for seq_len in seq_lengths:
            seq_data = baseline_df[(baseline_df['cp_size'] == cp_size) & 
                                 (baseline_df['seq_len'] == seq_len)]
            if len(seq_data) > 0:
                status = 'Success'
            elif seq_len in cp_oom_seqs:
                status = 'OOM'
            else:
                status = 'Not Tested'
            
            heatmap_data.append({
                'cp_size': cp_size,
                'seq_len': seq_len,
                'seq_len_label': f'{seq_len//1024}K' if seq_len >= 1024 else str(seq_len),
                'status': status
            })
    
    heatmap_df = pd.DataFrame(heatmap_data)
    heatmap_df.to_csv(output_dir / 'fig1a_oom_heatmap.csv', index=False)
    print(f"✓ Exported fig1a_oom_heatmap.csv ({len(heatmap_df)} rows)")
    
    # 1b: Max successful sequence length
    max_seq_data = []
    for cp_size in cp_sizes:
        cp_data = baseline_df[baseline_df['cp_size'] == cp_size]
        if len(cp_data) > 0:
            max_seq = cp_data['seq_len'].max()
        else:
            max_seq = 0
        
        cp_oom_seqs = set()
        for oom in oom_configs:
            if f'baseline_cp{cp_size}_seq' in oom and 'load_balance' not in oom:
                seq_match = re.search(r'seq(\d+)', oom)
                if seq_match:
                    cp_oom_seqs.add(int(seq_match.group(1)))
        
        oom_threshold = min(cp_oom_seqs) if cp_oom_seqs else None
        
        max_seq_data.append({
            'cp_size': cp_size,
            'max_successful_seq_len': max_seq,
            'max_successful_seq_len_label': f'{max_seq//1024}K' if max_seq >= 1024 else str(max_seq),
            'oom_threshold': oom_threshold,
            'oom_threshold_label': f'{oom_threshold//1024}K' if oom_threshold and oom_threshold >= 1024 else (str(oom_threshold) if oom_threshold else 'N/A')
        })
    
    max_seq_df = pd.DataFrame(max_seq_data)
    max_seq_df.to_csv(output_dir / 'fig1b_max_seq_length.csv', index=False)
    print(f"✓ Exported fig1b_max_seq_length.csv ({len(max_seq_df)} rows)")
    
    # 1c: Memory distribution
    memory_data = []
    for cp_size in cp_sizes:
        cp_data = baseline_df[baseline_df['cp_size'] == cp_size]
        if len(cp_data) > 0:
            max_seq = cp_data['seq_len'].max()
            tokens_per_gpu = max_seq / cp_size if max_seq > 0 else 0
        else:
            tokens_per_gpu = 0
        
        memory_data.append({
            'cp_size': cp_size,
            'tokens_per_gpu': tokens_per_gpu,
            'tokens_per_gpu_label': f'{int(tokens_per_gpu)//1024}K' if tokens_per_gpu >= 1024 else f'{int(tokens_per_gpu)}'
        })
    
    memory_df = pd.DataFrame(memory_data)
    memory_df.to_csv(output_dir / 'fig1c_memory_distribution.csv', index=False)
    print(f"✓ Exported fig1c_memory_distribution.csv ({len(memory_df)} rows)")

def export_fig2_data(df, output_dir):
    """Export Figure 2 data (Communication vs sequence length)."""
    # Parse methods from profile names
    df_plot = df.copy()
    for idx, row in df_plot.iterrows():
        if pd.notna(row.get('profile')):
            method, _, _, params = parse_profile_name(row['profile'])
            if params:
                if method == 'quant':
                    df_plot.at[idx, 'method_label'] = f'{method}-{params}'
                elif method == 'evict':
                    df_plot.at[idx, 'method_label'] = f'{method}-{params}'
                else:
                    df_plot.at[idx, 'method_label'] = method
            else:
                df_plot.at[idx, 'method_label'] = method
    
    main_methods = ['baseline', 'quant-global', 'quant-local', 'evict-kr0.8', 'evict-kr0.9', 
                   'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']
    df_plot = df_plot[df_plot['method_label'].isin(main_methods)]
    df_plot = df_plot[df_plot['cp_size'] > 1]
    
    comm_data = []
    cp_sizes = sorted(df_plot['cp_size'].unique())
    
    for cp_size in cp_sizes:
        cp_data = df_plot[df_plot['cp_size'] == cp_size]
        seq_lengths = sorted(cp_data['seq_len'].unique())
        methods = sorted([m for m in main_methods if m in cp_data['method_label'].unique()])
        
        for method in methods:
            method_data = cp_data[cp_data['method_label'] == method]
            for seq_len in seq_lengths:
                seq_data = method_data[method_data['seq_len'] == seq_len]
                if len(seq_data) > 0:
                    comm_load = seq_data['comm_load_mb'].mean()
                    comm_data.append({
                        'cp_size': cp_size,
                        'method': method,
                        'seq_len': seq_len,
                        'seq_len_label': f'{seq_len//1024}K' if seq_len >= 1024 else str(seq_len),
                        'comm_load_mb': comm_load
                    })
    
    comm_df = pd.DataFrame(comm_data)
    comm_df.to_csv(output_dir / 'fig2_comm_vs_seqlen.csv', index=False)
    print(f"✓ Exported fig2_comm_vs_seqlen.csv ({len(comm_df)} rows)")

def export_fig3_data(df, output_dir):
    """Export Figure 3 data (Latency comparison)."""
    # Parse methods from profile names
    df_plot = df.copy()
    for idx, row in df_plot.iterrows():
        if pd.notna(row.get('profile')):
            method, _, _, params = parse_profile_name(row['profile'])
            if params:
                if method == 'quant':
                    method_label = f'{method}-{params}'
                elif method == 'evict':
                    method_label = f'{method}-{params}'
                else:
                    method_label = method
            else:
                method_label = method
            
            if method_label in ['baseline', 'quant-global', 'quant-local', 'evict-kr0.8', 'evict-kr0.9', 
                               'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']:
                df_plot.at[idx, 'method'] = method_label
            elif method in ['baseline', 'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']:
                df_plot.at[idx, 'method'] = method
    
    main_methods = ['baseline', 'quant-global', 'quant-local', 'evict-kr0.8', 'evict-kr0.9', 
                   'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']
    df_plot = df_plot[df_plot['method'].isin(main_methods)]
    # 2) ✅ Keep ONLY baseline with load_balance (drop baseline no_lb)
    is_baseline = df_plot['method'] == 'baseline'
    has_lb_flag = df_plot['profile'].astype(str).str.contains(r'--load_balance', regex=True, na=False)
    df_plot = df_plot[~is_baseline | has_lb_flag].copy()
    
    df_plot = df_plot[df_plot['cp_size'] > 1]
    
    latency_data = []
    cp_sizes = sorted(df_plot['cp_size'].unique())
    
    # First pass: collect all data
    for cp_size in cp_sizes:
        cp_data = df_plot[df_plot['cp_size'] == cp_size]
        seq_lengths = sorted(cp_data['seq_len'].unique())
        methods = sorted([m for m in main_methods if m in cp_data['method'].unique()])
        
        for method in methods:
            method_data = cp_data[cp_data['method'] == method]
            for seq_len in seq_lengths:
                seq_data = method_data[method_data['seq_len'] == seq_len]
                if len(seq_data) > 0:
                    latency = seq_data['prefill_latency_ms'].mean()
                    latency_data.append({
                        'cp_size': cp_size,
                        'method': method,
                        'seq_len': seq_len,
                        'seq_len_label': f'{seq_len//1024}K' if seq_len >= 1024 else str(seq_len),
                        'prefill_latency_ms': latency
                    })
    
    latency_df = pd.DataFrame(latency_data)
    
    # Second pass: calculate baseline improvement percentage
    latency_df['improvement_pct'] = None
    for cp_size in cp_sizes:
        cp_latency = latency_df[latency_df['cp_size'] == cp_size]
        seq_lengths = sorted(cp_latency['seq_len'].unique())
        
        for seq_len in seq_lengths:
            baseline_data = cp_latency[(cp_latency['method'] == 'baseline') & 
                                      (cp_latency['seq_len'] == seq_len)]
            if len(baseline_data) > 0:
                baseline_latency = baseline_data['prefill_latency_ms'].iloc[0]
                
                # Calculate improvement for all methods
                for idx, row in cp_latency[cp_latency['seq_len'] == seq_len].iterrows():
                    if row['method'] != 'baseline':
                        method_latency = row['prefill_latency_ms']
                        improvement = ((baseline_latency - method_latency) / baseline_latency) * 100
                        latency_df.at[idx, 'improvement_pct'] = improvement
                    else:
                        latency_df.at[idx, 'improvement_pct'] = 0.0  # Baseline itself
    
    # Reorder columns
    latency_df = latency_df[['cp_size', 'method', 'seq_len', 'seq_len_label', 
                             'prefill_latency_ms', 'improvement_pct']]
    
    latency_df.to_csv(output_dir / 'fig3_latency_comparison.csv', index=False)
    print(f"✓ Exported fig3_latency_comparison.csv ({len(latency_df)} rows)")

def export_fig4_data(df, output_dir):
    """Export Figure 4 data (Overlap comparison)."""
    # Parse methods from profile names
    df_plot = df.copy()
    for idx, row in df_plot.iterrows():
        if pd.notna(row.get('profile')):
            method, _, _, params = parse_profile_name(row['profile'])
            if params:
                if method == 'quant':
                    method_label = f'{method}-{params}'
                elif method == 'evict':
                    method_label = f'{method}-{params}'
                else:
                    method_label = method
            else:
                method_label = method
            
            if method_label in ['baseline', 'quant-global', 'quant-local', 'evict-kr0.8', 'evict-kr0.9', 
                               'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']:
                df_plot.at[idx, 'method'] = method_label
            elif method in ['baseline', 'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']:
                df_plot.at[idx, 'method'] = method
    
    main_methods = ['baseline', 'quant-global', 'quant-local', 'evict-kr0.8', 'evict-kr0.9', 
                   'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']
    df_plot = df_plot[df_plot['method'].isin(main_methods)]
    df_plot = df_plot[df_plot['cp_size'] > 1]
    
    overlap_data = []
    cp_sizes = sorted(df_plot['cp_size'].unique())
    
    # First pass: collect all data
    for cp_size in cp_sizes:
        cp_data = df_plot[df_plot['cp_size'] == cp_size]
        seq_lengths = sorted(cp_data['seq_len'].unique())
        methods = sorted([m for m in main_methods if m in cp_data['method'].unique()])
        
        for method in methods:
            method_data = cp_data[cp_data['method'] == method]
            grouped = method_data.groupby('seq_len')['overlap_pct'].mean()
            
            for seq_len, overlap in grouped.items():
                overlap_data.append({
                    'cp_size': cp_size,
                    'method': method,
                    'seq_len': seq_len,
                    'seq_len_label': f'{seq_len//1024}K' if seq_len >= 1024 else str(seq_len),
                    'overlap_pct': overlap
                })
    
    overlap_df = pd.DataFrame(overlap_data)
    
    # Second pass: calculate baseline improvement percentage (overlap increase)
    overlap_df['improvement_pct'] = None
    for cp_size in cp_sizes:
        cp_overlap = overlap_df[overlap_df['cp_size'] == cp_size]
        seq_lengths = sorted(cp_overlap['seq_len'].unique())
        
        for seq_len in seq_lengths:
            baseline_data = cp_overlap[(cp_overlap['method'] == 'baseline') & 
                                      (cp_overlap['seq_len'] == seq_len)]
            if len(baseline_data) > 0:
                baseline_overlap = baseline_data['overlap_pct'].iloc[0]
                
                # Calculate improvement for all methods
                for idx, row in cp_overlap[cp_overlap['seq_len'] == seq_len].iterrows():
                    if row['method'] != 'baseline':
                        method_overlap = row['overlap_pct']
                        if baseline_overlap > 0:
                            # Improvement = increase in overlap percentage
                            improvement = method_overlap - baseline_overlap
                        else:
                            # If baseline is 0, improvement is just the method's overlap
                            improvement = method_overlap if method_overlap > 0 else 0.0
                        overlap_df.at[idx, 'improvement_pct'] = improvement
                    else:
                        overlap_df.at[idx, 'improvement_pct'] = 0.0  # Baseline itself
    
    # Reorder columns
    overlap_df = overlap_df[['cp_size', 'method', 'seq_len', 'seq_len_label', 
                            'overlap_pct', 'improvement_pct']]
    
    overlap_df.to_csv(output_dir / 'fig4_overlap_comparison.csv', index=False)
    print(f"✓ Exported fig4_overlap_comparison.csv ({len(overlap_df)} rows)")

def main():
    parser = argparse.ArgumentParser(description="Export figure data to CSV")
    parser.add_argument("--csv", type=str, default="comprehensive_metrics.csv",
                       help="CSV file with comprehensive metrics")
    parser.add_argument("--oom", type=str, default="logs_comprehensive/oom_failures.txt",
                       help="OOM failures file")
    parser.add_argument("--output-dir", type=str, default="figures",
                       help="Output directory for CSV files")
    
    args = parser.parse_args()
    
    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"❌ CSV file not found: {csv_path}")
        sys.exit(1)
    
    print("="*80)
    print("EXPORTING FIGURE DATA TO CSV")
    print("="*80)
    print(f"Loading CSV: {csv_path}")
    
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} results")
    
    oom_configs = load_oom_failures(args.oom)
    print(f"Loading OOM failures: {args.oom}")
    print(f"  Found {len(oom_configs)} OOM configurations")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print("\nExporting figure data...")
    
    # Export each figure's data
    export_fig1_data(df, oom_configs, output_dir)
    export_fig2_data(df, output_dir)
    export_fig3_data(df, output_dir)
    export_fig4_data(df, output_dir)
    
    print("\n" + "="*80)
    print(f"✓ All CSV files exported to {output_dir}/")
    print("="*80)

if __name__ == "__main__":
    main()

