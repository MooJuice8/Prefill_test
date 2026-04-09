#!/usr/bin/env python3
"""
Plot NCCL all-gather communication ratio from total prefill latency.
Creates separate plots for each CP size (2, 4, 8).
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Set style
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

def plot_allgather_ratio_by_cp(csv_file='comprehensive_metrics.csv', output_dir='figures'):
    """Plot all-gather ratio for each CP size."""
    
    # Load data
    df = pd.read_csv(csv_file)
    
    # Filter out CP=1 (no communication)
    df = df[df['cp_size'] > 1]
    
    # Calculate all-gather ratio from prefill latency
    # ring_allgather_time_s is in seconds, prefill_latency_ms is in milliseconds
    df['allgather_ratio_pct'] = (df['ring_allgather_time_s'] * 1000 / df['prefill_latency_ms'] * 100).fillna(0)
    
    # Get unique CP sizes
    cp_sizes = sorted(df['cp_size'].unique())
    
    # Method order and colors (consistent with other plots)
    method_order = ['baseline', 'quant-global', 'quant-local', 'evict-kr0.8', 'evict-kr0.9', 
                    'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']
    
    # Parse method names
    def parse_method(row):
        method = row['method']
        params = str(row.get('params', '') or '')
        profile = str(row.get('profile', '') or '')
        
        if method == 'baseline':
            return 'baseline'
        elif method == 'quant':
            if 'global' in params or 'global' in profile:
                return 'quant-global'
            else:
                return 'quant-local'
        elif method == 'evict':
            if '0.8' in params or '0.8' in profile:
                return 'evict-kr0.8'
            elif '0.9' in params or '0.9' in profile:
                return 'evict-kr0.9'
            else:
                return 'evict-kr0.8'  # default
        elif method == 'recomputation' or method == 'recomp':
            return 'recomp'
        elif 'hybrid' in profile or 'hybrid' in str(method):
            if 'all-three' in profile:
                return 'all-three'
            elif 'quant-evict' in profile:
                return 'quant-evict'
            elif 'quant-recomp' in profile:
                return 'quant-recomp'
            elif 'evict-recomp' in profile:
                return 'evict-recomp'
            else:
                return 'unknown'
        else:
            return method
    
    df['method_parsed'] = df.apply(parse_method, axis=1)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Colors for methods
    colors = {
        'baseline': '#e74c3c',
        'quant-global': '#3498db',
        'quant-local': '#2980b9',
        'evict-kr0.8': '#f39c12',
        'evict-kr0.9': '#e67e22',
        'recomp': '#9b59b6',
        'quant-evict': '#1abc9c',
        'quant-recomp': '#16a085',
        'evict-recomp': '#d35400',
        'all-three': '#2ecc71',
    }
    
    # Create figure with subplots for each CP size
    fig, axes = plt.subplots(1, len(cp_sizes), figsize=(6*len(cp_sizes), 6))
    if len(cp_sizes) == 1:
        axes = [axes]
    
    for ax_idx, cp_size in enumerate(cp_sizes):
        ax = axes[ax_idx]
        
        # Filter data for this CP size
        cp_data = df[df['cp_size'] == cp_size].copy()
        
        # Get unique sequence lengths
        seq_lens = sorted(cp_data['seq_len'].unique())
        
        # Prepare data for plotting
        plot_data = []
        for method in method_order:
            method_data = cp_data[cp_data['method_parsed'] == method]
            if len(method_data) == 0:
                continue
            
            # Average across load_balance variants if they exist
            method_avg = method_data.groupby('seq_len')['allgather_ratio_pct'].mean().reset_index()
            method_avg['method'] = method
            
            plot_data.append(method_avg)
        
        if len(plot_data) == 0:
            continue
        
        # Combine all methods
        plot_df = pd.concat(plot_data, ignore_index=True)
        
        # Plot each method
        for method in method_order:
            method_df = plot_df[plot_df['method'] == method]
            if len(method_df) == 0:
                continue
            
            color = colors.get(method, '#95a5a6')
            ax.plot(method_df['seq_len'], method_df['allgather_ratio_pct'], 
                   marker='o', linewidth=2, markersize=8, label=method, color=color, alpha=0.8)
        
        ax.set_xlabel('Sequence Length', fontsize=12, fontweight='bold')
        ax.set_ylabel('All-Gather Ratio (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'CP Size = {cp_size}\nNCCL All-Gather Time / Prefill Latency', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
        
        # Format x-axis
        ax.set_xticks(seq_lens)
        ax.set_xticklabels([f'{s:,}' for s in seq_lens], rotation=45, ha='right')
        
        # Format y-axis as percentage
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1f}%'))
    
    plt.tight_layout()
    
    # Save figure
    output_file = output_path / 'allgather_ratio_by_cp.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_file}")
    
    # Also create individual plots for each CP size
    for cp_size in cp_sizes:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        # Filter data for this CP size
        cp_data = df[df['cp_size'] == cp_size].copy()
        
        # Get unique sequence lengths
        seq_lens = sorted(cp_data['seq_len'].unique())
        
        # Prepare data for plotting
        plot_data = []
        for method in method_order:
            method_data = cp_data[cp_data['method_parsed'] == method]
            if len(method_data) == 0:
                continue
            
            # Average across load_balance variants if they exist
            method_avg = method_data.groupby('seq_len')['allgather_ratio_pct'].mean().reset_index()
            method_avg['method'] = method
            
            plot_data.append(method_avg)
        
        if len(plot_data) == 0:
            continue
        
        # Combine all methods
        plot_df = pd.concat(plot_data, ignore_index=True)
        
        # Plot each method
        for method in method_order:
            method_df = plot_df[plot_df['method'] == method]
            if len(method_df) == 0:
                continue
            
            color = colors.get(method, '#95a5a6')
            ax.plot(method_df['seq_len'], method_df['allgather_ratio_pct'], 
                   marker='o', linewidth=2.5, markersize=10, label=method, color=color, alpha=0.8)
        
        ax.set_xlabel('Sequence Length', fontsize=14, fontweight='bold')
        ax.set_ylabel('All-Gather Ratio (%)', fontsize=14, fontweight='bold')
        ax.set_title(f'CP Size = {cp_size}: NCCL All-Gather Time / Prefill Latency', 
                    fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='best', fontsize=11, framealpha=0.9)
        
        # Format x-axis
        ax.set_xticks(seq_lens)
        ax.set_xticklabels([f'{s:,}' for s in seq_lens], rotation=45, ha='right', fontsize=11)
        
        # Format y-axis as percentage
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1f}%'))
        ax.tick_params(axis='y', labelsize=11)
        
        plt.tight_layout()
        
        # Save individual figure
        output_file = output_path / f'allgather_ratio_cp{cp_size}.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_file}")
        plt.close()
    
    plt.close('all')
    print("\n✓ All plots generated successfully!")

if __name__ == '__main__':
    import sys
    csv_file = sys.argv[1] if len(sys.argv) > 1 else 'comprehensive_metrics.csv'
    output_dir = sys.argv[2] if len(sys.argv) > 2 else 'figures'
    plot_allgather_ratio_by_cp(csv_file, output_dir)

