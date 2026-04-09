#!/usr/bin/env python3
"""
Generate specific figures for paper:
1. CP effectiveness in solving OOM
2. Communication vs seq length for different CP sizes
3. Prefill latency comparison across methods
4. Overlap comparison
"""
import sys
import argparse
from pathlib import Path
import re

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib
    import numpy as np
    matplotlib.use('Agg')  # Non-interactive backend
    HAS_DEPS = True
except ImportError as e:
    print(f"❌ Missing dependencies: {e}")
    print("Install with: pip install pandas matplotlib numpy")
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
    # Extract CP size
    cp_match = re.search(r'cp(\d+)', profile)
    cp_size = int(cp_match.group(1)) if cp_match else None
    
    # Extract seq length
    seq_match = re.search(r'seq(\d+)', profile)
    seq_len = int(seq_match.group(1)) if seq_match else None
    
    # Extract method and params - check hybrid first since it can contain other keywords
    method = 'unknown'
    params = None
    
    if 'hybrid' in profile:
        if 'all-three' in profile:
            method = 'all-three'
        elif 'quant-evict' in profile:
            method = 'quant-evict'
        elif 'quant-recomp' in profile:
            method = 'quant-recomp'
        elif 'evict-recomp' in profile:
            method = 'evict-recomp'
        else:
            method = 'hybrid'
    elif 'baseline' in profile:
        method = 'baseline'
        if 'load_balance' in profile:
            params = 'load_balance'
    elif 'quant' in profile and 'hybrid' not in profile:
        method = 'quant'
        if 'scaling_mode_global' in profile:
            params = 'global'
        elif 'scaling_mode_local' in profile:
            params = 'local'
    elif 'evict' in profile and 'hybrid' not in profile:
        method = 'evict'
        # Extract keep ratio
        kr_match = re.search(r'keep_ratio_([\d.]+)', profile)
        if kr_match:
            params = f"kr{kr_match.group(1)}"
    elif 'recomp' in profile and 'hybrid' not in profile:
        method = 'recomp'
    
    return method, cp_size, seq_len, params

def plot_1_oom_effectiveness(df, oom_configs, output_file="fig1_oom_effectiveness.png"):
    """
    Plot 1: Show CP effectiveness in solving OOM.
    Split into 3 separate figures for better clarity.
    Uses: Baseline method only (without load_balance).
    """
    # Filter to baseline only (without load_balance)
    baseline_df = df[df['method'] == 'baseline'].copy()
    # Filter out load_balance profiles
    baseline_df = baseline_df[~baseline_df['profile'].str.contains('load_balance', na=False)]
    
    # Get all unique CP sizes and sequence lengths
    cp_sizes = sorted([cp for cp in baseline_df['cp_size'].unique() if cp > 0])
    seq_lengths = sorted(baseline_df['seq_len'].unique())
    
    # Prepare data for all plots
    max_successful_seq = {}
    oom_thresholds = {}
    success_matrix = []
    oom_matrix = []
    
    for cp_size in cp_sizes:
        cp_row_success = []
        cp_row_oom = []
        
        # Find all OOM failures for this CP size (baseline only)
        cp_oom_seqs = set()
        for oom in oom_configs:
            if f'baseline_cp{cp_size}_seq' in oom and 'load_balance' not in oom:
                seq_match = re.search(r'seq(\d+)', oom)
                if seq_match:
                    cp_oom_seqs.add(int(seq_match.group(1)))
        
        # Find max successful seq length for baseline
        cp_data = baseline_df[baseline_df['cp_size'] == cp_size]
        if len(cp_data) > 0:
            max_successful_seq[cp_size] = cp_data['seq_len'].max()
        else:
            max_successful_seq[cp_size] = 0
        
        if cp_oom_seqs:
            oom_thresholds[cp_size] = min(cp_oom_seqs)
        else:
            oom_thresholds[cp_size] = None
        
        for seq_len in seq_lengths:
            # Check if this configuration succeeded
            seq_data = baseline_df[(baseline_df['cp_size'] == cp_size) & 
                                  (baseline_df['seq_len'] == seq_len)]
            if len(seq_data) > 0:
                cp_row_success.append(1)  # Success
                cp_row_oom.append(0)
            elif seq_len in cp_oom_seqs:
                cp_row_success.append(0)  # OOM
                cp_row_oom.append(1)
            else:
                cp_row_success.append(0.5)  # Not tested
                cp_row_oom.append(0)
        
        success_matrix.append(cp_row_success)
        oom_matrix.append(cp_row_oom)
    
    cp_list = sorted(max_successful_seq.keys())
    max_seqs = [max_successful_seq[cp] for cp in cp_list]
    
    # Calculate memory per GPU
    memory_per_gpu = []
    for cp_size in cp_list:
        max_seq = max_successful_seq[cp_size]
        if max_seq > 0:
            memory_per_gpu.append(max_seq / cp_size)
        else:
            memory_per_gpu.append(0)
    
    # ========== Figure 1a: Heatmap ==========
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    
    success_array = np.array(success_matrix)
    im = ax1.imshow(success_array, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1, 
                    interpolation='nearest', origin='lower')
    
    # Add text annotations with better spacing
    for i, cp_size in enumerate(cp_sizes):
        for j, seq_len in enumerate(seq_lengths):
            if success_matrix[i][j] == 1:
                ax1.text(j, i, '✓', ha='center', va='center', fontsize=16, 
                        fontweight='bold', color='darkgreen')
            elif success_matrix[i][j] == 0 and oom_matrix[i][j] == 1:
                ax1.text(j, i, '✗', ha='center', va='center', fontsize=16, 
                        fontweight='bold', color='darkred')
    
    ax1.set_xticks(range(len(seq_lengths)))
    ax1.set_xticklabels([f'{s//1024}K' if s >= 1024 else str(s) for s in seq_lengths], 
                        fontsize=12, rotation=0, ha='center')
    ax1.set_yticks(range(len(cp_sizes)))
    ax1.set_yticklabels([f'CP={cp}' for cp in cp_sizes], fontsize=13)
    ax1.set_xlabel('Sequence Length', fontsize=14, fontweight='bold', labelpad=10)
    ax1.set_ylabel('CP Size', fontsize=14, fontweight='bold', labelpad=10)
    ax1.set_title('OOM Success/Failure Matrix\n(Green=Success, Red=OOM, Yellow=Not Tested)', 
                  fontsize=15, fontweight='bold', pad=15)
    
    # Add colorbar with better spacing
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.08)
    cbar.set_label('Status', fontsize=12, fontweight='bold')
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(['OOM', 'Not Tested', 'Success'], fontsize=11)
    
    plt.tight_layout()
    # Handle Path objects
    if isinstance(output_file, Path):
        output_file_1a = output_file.parent / (output_file.stem + '_1a_heatmap.png')
    else:
        output_file_1a = str(output_file).replace('.png', '_1a_heatmap.png')
    plt.savefig(output_file_1a, dpi=300, bbox_inches='tight')
    print(f"✓ Plot 1a (Heatmap) saved: {output_file_1a}")
    plt.close()
    
    # ========== Figure 1b: Max Successful Sequence Length ==========
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    
    ax2.plot(cp_list, max_seqs, marker='o', linewidth=3.5, markersize=16, 
            color='#2ecc71', label='Maximum Successful Sequence Length', alpha=0.9, zorder=3)
    ax2.fill_between(cp_list, [0] * len(cp_list), max_seqs, 
                    color='#2ecc71', alpha=0.2, label='Supported Sequence Lengths', zorder=1)
    
    # Add value annotations with better positioning
    for cp, max_seq in zip(cp_list, max_seqs):
        label = f'{max_seq//1024}K' if max_seq >= 1024 else f'{max_seq}'
        ax2.annotate(label, xy=(cp, max_seq), xytext=(0, 20), 
                    textcoords='offset points', fontsize=13, fontweight='bold',
                    ha='center', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.6', facecolor='white', 
                             edgecolor='#2ecc71', linewidth=2.5, alpha=0.95),
                    zorder=4)
    
    # Mark OOM thresholds if available
    for cp_size in cp_list:
        oom_thresh = oom_thresholds.get(cp_size)
        if oom_thresh and oom_thresh > max_successful_seq[cp_size]:
            ax2.scatter(cp_size, oom_thresh, marker='x', s=250, color='red', 
                       linewidths=4, zorder=5, 
                       label='OOM Threshold' if cp_size == cp_list[0] else '')
    
    ax2.set_xlabel('CP Size', fontsize=14, fontweight='bold', labelpad=10)
    ax2.set_ylabel('Maximum Successful Sequence Length', fontsize=14, fontweight='bold', labelpad=10)
    ax2.set_title('Maximum Successful Sequence Length by CP Size\n(Higher CP sizes enable longer sequences)', 
                 fontsize=15, fontweight='bold', pad=15)
    ax2.set_xticks(cp_list)
    ax2.set_xticklabels([f'CP={cp}' for cp in cp_list], fontsize=12)
    ax2.set_ylim(bottom=0)
    ax2.set_xlim(left=min(cp_list) - 0.5, right=max(cp_list) + 0.5)
    
    # Format y-axis to show K notation
    y_ticks = ax2.get_yticks()
    ax2.set_yticks(y_ticks)  # Set ticks first
    ax2.set_yticklabels([f'{int(t)//1024}K' if t >= 1024 else f'{int(t)}' 
                        for t in y_ticks], fontsize=11)
    
    ax2.legend(fontsize=12, loc='lower right', framealpha=0.95, frameon=True)
    ax2.grid(True, alpha=0.3, linestyle='--', axis='both', zorder=1)
    
    plt.tight_layout()
    if isinstance(output_file, Path):
        output_file_1b = output_file.parent / (output_file.stem + '_1b_max_seq.png')
    else:
        output_file_1b = str(output_file).replace('.png', '_1b_max_seq.png')
    plt.savefig(output_file_1b, dpi=300, bbox_inches='tight')
    print(f"✓ Plot 1b (Max Seq Length) saved: {output_file_1b}")
    plt.close()
    
    # ========== Figure 1c: Memory Distribution ==========
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    
    bars = ax3.bar(range(len(cp_list)), memory_per_gpu, color='#3498db', alpha=0.8, 
                  edgecolor='black', linewidth=2, zorder=2)
    
    ax3.set_xticks(range(len(cp_list)))
    ax3.set_xticklabels([f'CP={cp}' for cp in cp_list], fontsize=13)
    ax3.set_ylabel('Tokens per GPU\n(Sequence Length / CP Size)', fontsize=14, fontweight='bold', labelpad=10)
    ax3.set_title('Memory Distribution: Tokens per GPU at Maximum Successful Sequence Length\n(Shows how memory is distributed across GPUs)', 
                 fontsize=15, fontweight='bold', pad=15)
    ax3.grid(True, alpha=0.3, axis='y', linestyle='--', zorder=1)
    ax3.set_ylim(bottom=0)
    
    # Add value labels on bars with better formatting
    for i, (cp, mem) in enumerate(zip(cp_list, memory_per_gpu)):
        if mem > 0:
            label = f'{int(mem)//1024}K' if mem >= 1024 else f'{int(mem)}'
            ax3.text(i, mem, label, ha='center', va='bottom', fontsize=13, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                             edgecolor='#3498db', linewidth=2, alpha=0.9),
                    zorder=3)
    
    # Format y-axis
    y_ticks = ax3.get_yticks()
    ax3.set_yticks(y_ticks)  # Set ticks first
    ax3.set_yticklabels([f'{int(t)//1024}K' if t >= 1024 else f'{int(t)}' 
                        for t in y_ticks], fontsize=11)
    
    plt.tight_layout()
    if isinstance(output_file, Path):
        output_file_1c = output_file.parent / (output_file.stem + '_1c_memory.png')
    else:
        output_file_1c = str(output_file).replace('.png', '_1c_memory.png')
    plt.savefig(output_file_1c, dpi=300, bbox_inches='tight')
    print(f"✓ Plot 1c (Memory Distribution) saved: {output_file_1c}")
    plt.close()
    
    # Also create a combined figure for reference
    fig_combined, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Heatmap
    im = axes[0].imshow(success_array, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1, 
                       interpolation='nearest', origin='lower')
    for i, cp_size in enumerate(cp_sizes):
        for j, seq_len in enumerate(seq_lengths):
            if success_matrix[i][j] == 1:
                axes[0].text(j, i, '✓', ha='center', va='center', fontsize=12, 
                            fontweight='bold', color='darkgreen')
            elif success_matrix[i][j] == 0 and oom_matrix[i][j] == 1:
                axes[0].text(j, i, '✗', ha='center', va='center', fontsize=12, 
                            fontweight='bold', color='darkred')
    axes[0].set_xticks(range(len(seq_lengths)))
    axes[0].set_xticklabels([f'{s//1024}K' if s >= 1024 else str(s) for s in seq_lengths], 
                           fontsize=9, rotation=0, ha='center')
    axes[0].set_yticks(range(len(cp_sizes)))
    axes[0].set_yticklabels([f'CP={cp}' for cp in cp_sizes], fontsize=10)
    axes[0].set_xlabel('Sequence Length', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('CP Size', fontsize=11, fontweight='bold')
    axes[0].set_title('(a) OOM Matrix', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    
    # Line plot
    axes[1].plot(cp_list, max_seqs, marker='o', linewidth=3, markersize=12, 
                color='#2ecc71', alpha=0.9)
    axes[1].fill_between(cp_list, [0] * len(cp_list), max_seqs, 
                        color='#2ecc71', alpha=0.2)
    for cp, max_seq in zip(cp_list, max_seqs):
        label = f'{max_seq//1024}K' if max_seq >= 1024 else f'{max_seq}'
        axes[1].annotate(label, xy=(cp, max_seq), xytext=(0, 15), 
                        textcoords='offset points', fontsize=10, fontweight='bold',
                        ha='center', va='bottom')
    axes[1].set_xlabel('CP Size', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Max Seq Length', fontsize=11, fontweight='bold')
    axes[1].set_title('(b) Max Successful', fontsize=12, fontweight='bold')
    axes[1].set_xticks(cp_list)
    axes[1].set_xticklabels([f'{cp}' for cp in cp_list], fontsize=10)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].set_ylim(bottom=0)
    
    # Bar chart
    axes[2].bar(range(len(cp_list)), memory_per_gpu, color='#3498db', alpha=0.8, 
                edgecolor='black', linewidth=1.5)
    for i, (cp, mem) in enumerate(zip(cp_list, memory_per_gpu)):
        if mem > 0:
            label = f'{int(mem)//1024}K' if mem >= 1024 else f'{int(mem)}'
            axes[2].text(i, mem, label, ha='center', va='bottom', fontsize=10, fontweight='bold')
    axes[2].set_xticks(range(len(cp_list)))
    axes[2].set_xticklabels([f'CP={cp}' for cp in cp_list], fontsize=10)
    axes[2].set_ylabel('Tokens/GPU', fontsize=11, fontweight='bold')
    axes[2].set_title('(c) Memory Distribution', fontsize=12, fontweight='bold')
    axes[2].grid(True, alpha=0.3, axis='y', linestyle='--')
    axes[2].set_ylim(bottom=0)
    
    plt.suptitle('CP Effectiveness in Solving OOM (Baseline Method)', 
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Plot 1 (Combined) saved: {output_file}")
    plt.close()

def plot_2_comm_vs_seqlen(df, output_file="fig2_comm_vs_seqlen.png"):
    """
    Plot 2: Communication load vs sequence length for different methods and CP sizes.
    Bar chart showing comm_load_mb vs seq_len, comparing all methods.
    Uses: All methods separately (like fig3), not averaged.
    """
    # Parse methods from profile names to get proper method names with params
    df_plot = df.copy()
    for idx, row in df_plot.iterrows():
        if pd.notna(row.get('profile')):
            method, _, _, params = parse_profile_name(row['profile'])
            # Create method label with params
            if params:
                if method == 'quant':
                    df_plot.at[idx, 'method_label'] = f'{method}-{params}'
                elif method == 'evict':
                    df_plot.at[idx, 'method_label'] = f'{method}-{params}'
                else:
                    df_plot.at[idx, 'method_label'] = method
            else:
                df_plot.at[idx, 'method_label'] = method
    
    # Filter to main methods and exclude CP=1
    main_methods = ['baseline', 'quant-global', 'quant-local', 'evict-kr0.8', 'evict-kr0.9', 
                   'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']
    df_plot = df_plot[df_plot['method_label'].isin(main_methods)]
    df_plot = df_plot[df_plot['cp_size'] > 1]  # Exclude CP=1 (no communication)
    
    # Create subplots for different CP sizes
    cp_sizes = sorted(df_plot['cp_size'].unique())
    n_cp = len(cp_sizes)
    fig, axes = plt.subplots(1, n_cp, figsize=(6*n_cp, 6))
    
    if n_cp == 1:
        axes = [axes]
    
    colors_map = {
        'baseline': '#e74c3c',
        'quant-global': '#3498db',
        'quant-local': '#5dade2',
        'evict-kr0.8': '#f39c12',
        'evict-kr0.9': '#e67e22',
        'recomp': '#2ecc71',
        'quant-evict': '#9b59b6',
        'quant-recomp': '#1abc9c',
        'evict-recomp': '#e67e22',
        'all-three': '#34495e'
    }
    
    for ax_idx, cp_size in enumerate(cp_sizes):
        ax = axes[ax_idx]
        cp_data = df_plot[df_plot['cp_size'] == cp_size]
        
        seq_lengths = sorted(cp_data['seq_len'].unique())
        methods = sorted([m for m in main_methods if m in cp_data['method_label'].unique()])
        
        x = np.arange(len(seq_lengths))
        width = 0.1
        
        # Plot each method
        for i, method in enumerate(methods):
            method_data = cp_data[cp_data['method_label'] == method]
            comm_loads = []
            
            for seq_len in seq_lengths:
                seq_data = method_data[method_data['seq_len'] == seq_len]
                if len(seq_data) > 0:
                    comm_loads.append(seq_data['comm_load_mb'].mean())
                else:
                    comm_loads.append(0)
            
            # Only plot non-zero values
            valid_indices = [j for j, val in enumerate(comm_loads) if val > 0]
            valid_loads = [comm_loads[j] for j in valid_indices]
            valid_x = [x[j] for j in valid_indices]
            
            if valid_loads:
                bars = ax.bar([pos + i * width for pos in valid_x], valid_loads,
                             width, label=method, color=colors_map.get(method, '#95a5a6'),
                             alpha=0.8, edgecolor='black', linewidth=0.3)
        
        ax.set_xlabel('Sequence Length', fontsize=12, fontweight='bold')
        ax.set_ylabel('Communication Load (MB)', fontsize=12, fontweight='bold')
        ax.set_title(f'CP={cp_size}', fontsize=14, fontweight='bold')
        ax.set_xticks([pos + width * (len(methods) - 1) / 2 for pos in x])
        ax.set_xticklabels([f'{s//1024}K' if s >= 1024 else str(s) for s in seq_lengths], 
                          fontsize=10, rotation=45, ha='right')
        ax.legend(fontsize=8, loc='upper left', ncol=2)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.set_ylim(bottom=0)
    
    plt.suptitle('Communication Load vs Sequence Length\n(Grouped by CP Size)', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Plot 2 saved: {output_file}")

def plot_3_latency_comparison(df, output_file="fig3_latency_comparison.png", fig3_csv=None):
    """
    Plot 3: Prefill latency comparison across methods, CP sizes, and seq lengths.
    Line graph showing latency trends with baseline reference and improvement bars.
    """
    # Try to load improvement data from CSV if provided
    improvement_df = None
    if fig3_csv and Path(fig3_csv).exists():
        try:
            improvement_df = pd.read_csv(fig3_csv)
            print(f"  Loaded improvement data from {fig3_csv}")
        except Exception as e:
            print(f"  Warning: Could not load {fig3_csv}: {e}")
    
    # Filter to main methods with params (quant-global, quant-local, evict-kr0.8, evict-kr0.9, etc.)
    main_methods = ['baseline', 'quant-global', 'quant-local', 'evict-kr0.8', 'evict-kr0.9', 
                   'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']
    
    # Map methods based on profile name (override CSV method column for accuracy)
    df_plot = df.copy()
    for idx, row in df_plot.iterrows():
        if pd.notna(row.get('profile')):
            method, _, _, params = parse_profile_name(row['profile'])
            # Create method label with params
            if params:
                if method == 'quant':
                    method_label = f'{method}-{params}'
                elif method == 'evict':
                    method_label = f'{method}-{params}'
                else:
                    method_label = method
            else:
                method_label = method
            
            if method_label in main_methods:
                df_plot.at[idx, 'method'] = method_label
            elif method in ['baseline', 'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']:
                df_plot.at[idx, 'method'] = method
    
    # Filter to main methods only
    df_plot = df_plot[df_plot['method'].isin(main_methods)]
    
    # Create subplots for different CP sizes
    cp_sizes = sorted([cp for cp in df_plot['cp_size'].unique() if cp > 1])  # Exclude CP=1
    
    n_cp = len(cp_sizes)
    # Create figure with 2 rows: latency lines (top) and improvement bars (bottom)
    # Increased width to accommodate grouped bars with better spacing
    fig, axes = plt.subplots(2, n_cp, figsize=(7*n_cp, 12))
    
    if n_cp == 1:
        axes = axes.reshape(2, 1)
    
    # Color scheme: Group-based colors
    # Group 1: Baseline (red tones)
    # Group 2: Basic methods (quant, evict, recomp) - blue/green tones
    # Group 3: Hybrid methods - purple/orange tones
    colors_map = {
        # Baseline group (red)
        'baseline': '#e74c3c',        # bright red
        
        # Basic methods group (blue/green tones - similar hues)
        'quant-global': '#3498db',    # blue
        'quant-local': '#2980b9',     # darker blue (similar to global)
        'evict-kr0.8': '#16a085',     # teal (green-blue)
        'evict-kr0.9': '#1abc9c',     # turquoise (similar to kr0.8)
        'recomp': '#27ae60',          # green (similar hue family)
        
        # Hybrid methods group (purple/orange tones - similar hues)
        'quant-evict': '#9b59b6',     # purple
        'quant-recomp': '#8e44ad',    # darker purple (similar to quant-evict)
        'evict-recomp': '#d35400',    # dark orange
        'all-three': '#c0392b'        # dark red-orange (similar to evict-recomp)
    }
    
    # Markers for better distinction
    markers = {
        'baseline': 'o',
        'quant-global': 's',
        'quant-local': '^',
        'evict-kr0.8': 'D',
        'evict-kr0.9': 'v',
        'recomp': 'p',
        'quant-evict': '*',
        'quant-recomp': 'X',
        'evict-recomp': 'h',
        'all-three': 'P'
    }
    
    # Line styles for group distinction
    line_styles = {
        'baseline': '-',              # solid for baseline
        'quant-global': '-',          # solid for basic methods
        'quant-local': '--',          # dashed variant
        'evict-kr0.8': '-',
        'evict-kr0.9': '--',
        'recomp': '-.',
        'quant-evict': '-',           # solid for hybrid
        'quant-recomp': '--',         # dashed variant
        'evict-recomp': '-',
        'all-three': '--'
    }
    
    # Define method order for better visibility
    method_order = [
        'baseline',
        'quant-global', 'quant-local',
        'evict-kr0.8', 'evict-kr0.9',
        'recomp',
        'quant-evict',
        'quant-recomp',
        'evict-recomp',
        'all-three'
    ]
    
    for ax_idx, cp_size in enumerate(cp_sizes):
        # Top subplot: Latency lines
        ax_latency = axes[0, ax_idx]
        cp_data = df_plot[df_plot['cp_size'] == cp_size]
        
        seq_lengths = sorted(cp_data['seq_len'].unique())
        # Sort methods according to predefined order
        available_methods = [m for m in main_methods if m in cp_data['method'].unique()]
        methods = [m for m in method_order if m in available_methods]
        
        # Get baseline data for reference line
        baseline_data = cp_data[cp_data['method'] == 'baseline']
        baseline_latencies = []
        for seq_len in seq_lengths:
            seq_data = baseline_data[baseline_data['seq_len'] == seq_len]
            if len(seq_data) > 0:
                baseline_latencies.append(seq_data['prefill_latency_ms'].mean())
            else:
                baseline_latencies.append(np.nan)
        
        # Plot baseline reference line (red dotted)
        valid_baseline_indices = [j for j, val in enumerate(baseline_latencies) if not np.isnan(val)]
        if valid_baseline_indices:
            valid_baseline_latencies = [baseline_latencies[j] for j in valid_baseline_indices]
            valid_baseline_seqs = [seq_lengths[j] for j in valid_baseline_indices]
            ax_latency.plot(valid_baseline_seqs, valid_baseline_latencies,
                          linestyle='--', linewidth=2, color='#e74c3c', alpha=0.7,
                          label='Baseline (reference)', zorder=1)
        
        # Plot each method as a line
        for method in methods:
            method_data = cp_data[cp_data['method'] == method]
            latencies = []
            
            for seq_len in seq_lengths:
                seq_data = method_data[method_data['seq_len'] == seq_len]
                if len(seq_data) > 0:
                    latencies.append(seq_data['prefill_latency_ms'].mean())
                else:
                    latencies.append(np.nan)
            
            # Only plot non-NaN values
            valid_indices = [j for j, val in enumerate(latencies) if not np.isnan(val)]
            valid_latencies = [latencies[j] for j in valid_indices]
            valid_seqs = [seq_lengths[j] for j in valid_indices]
            
            if valid_latencies:
                ax_latency.plot(valid_seqs, valid_latencies,
                      marker=markers.get(method, 'o'),
                      linewidth=2.5, markersize=8,
                      label=method, color=colors_map.get(method, '#95a5a6'),
                      linestyle=line_styles.get(method, '-'),
                      alpha=0.9, zorder=2)
        
        ax_latency.set_xlabel('Sequence Length', fontsize=12, fontweight='bold')
        ax_latency.set_ylabel('Prefill Latency (ms)', fontsize=12, fontweight='bold')
        ax_latency.set_title(f'CP={cp_size}', fontsize=14, fontweight='bold')
        ax_latency.set_xticks(seq_lengths)
        ax_latency.set_xticklabels([f'{s//1024}K' if s >= 1024 else str(s) for s in seq_lengths], 
                          fontsize=10, rotation=45, ha='right')
        ax_latency.legend(fontsize=8, loc='upper left', ncol=2, framealpha=0.9)
        ax_latency.grid(True, alpha=0.3, linestyle='--', axis='both')
        ax_latency.set_ylim(bottom=0)
        
        # Bottom subplot: Improvement bars
        ax_improve = axes[1, ax_idx]
        
        # Initialize variables needed for x-axis setup
        methods_no_baseline = [m for m in methods if m != 'baseline']
        n_methods = len(methods_no_baseline)
        n_seqs = len(seq_lengths)
        
        # Use grouped bar chart approach with better spacing
        # Calculate bar width based on number of methods to avoid overlap
        width = min(0.06, 0.8 / (n_methods + 1))  # Adaptive width, max 0.8 total
        group_width = width * n_methods  # Total width for one group
        group_spacing = 0.15  # Space between groups
        
        # Calculate x positions for groups (one per sequence length)
        x_groups = np.arange(n_seqs) * (group_width + group_spacing)
        
        # Method colors (consistent with top plot)
        method_colors = {
            'quant-global': '#3498db',
            'quant-local': '#2980b9',
            'evict-kr0.8': '#16a085',
            'evict-kr0.9': '#1abc9c',
            'recomp': '#27ae60',
            'quant-evict': '#9b59b6',
            'quant-recomp': '#8e44ad',
            'evict-recomp': '#d35400',
            'all-three': '#c0392b'
        }
        
        # Store bar data for later labeling
        bar_data = []
        
        if improvement_df is not None:
            # Load improvement data for this CP size
            cp_improve = improvement_df[improvement_df['cp_size'] == cp_size]
            
            for i, method in enumerate(methods_no_baseline):
                improvements = []
                for seq_len in seq_lengths:
                    method_seq_data = cp_improve[(cp_improve['method'] == method) & 
                                                (cp_improve['seq_len'] == seq_len)]
                    if len(method_seq_data) > 0:
                        improvements.append(method_seq_data['improvement_pct'].iloc[0])
                    else:
                        improvements.append(0)
                
                # Calculate x positions for this method's bars
                x_positions = x_groups + i * width
                
                # Color bars: green for positive, red for negative
                bar_colors = []
                for imp in improvements:
                    if imp > 0:
                        bar_colors.append('#2ecc71')
                    elif imp < 0:
                        bar_colors.append('#e74c3c')
                    else:
                        bar_colors.append('#95a5a6')
                
                # Method number (1-indexed for display)
                method_num = i + 1
                
                bars = ax_improve.bar(x_positions, improvements,
                                     width, label=f'{method_num}. {method}', color=bar_colors, alpha=0.8,
                                     edgecolor='black', linewidth=0.8)
                
                # Store data for labeling
                bar_data.append({
                    'method_num': method_num,
                    'x_positions': x_positions,
                    'improvements': improvements,
                    'bars': bars
                })
        
        # After all bars are drawn, get the y-axis limits
        # Draw zero line first
        ax_improve.axhline(y=0, color='black', linestyle='-', linewidth=1.5, zorder=0)
        
        # Get current y-axis limits (after bars are drawn)
        y_min, y_max = ax_improve.get_ylim()
        
        # Now add method numbers and value labels with correct positioning
        for data in bar_data:
            method_num = data['method_num']
            x_positions = data['x_positions']
            improvements = data['improvements']
            bars = data['bars']
            
            # Add method number on baseline (y=0)
            for bar, x_pos in zip(bars, x_positions):
                # Get the actual bar center x position from the bar object
                bar_center_x = bar.get_x() + bar.get_width() / 2
                # Place number at y=0 (baseline)
                ax_improve.text(bar_center_x, 0, str(method_num),
                              ha='center', va='center',
                              fontsize=7, fontweight='bold',
                              bbox=dict(boxstyle='round,pad=0.2', facecolor='lightgray', 
                                       edgecolor='black', linewidth=0.5, alpha=0.8),
                              zorder=10)  # Above zero line
            
            # Add value labels on bars (all values, rotated vertically, within plot bounds)
            for bar, imp in zip(bars, improvements):
                if abs(imp) > 0.01:  # Only label if non-zero
                    height = imp
                    # Use the actual bar center x position from the bar object
                    bar_center_x = bar.get_x() + bar.get_width() / 2
                    
                    # Place value label on top of bar (or bottom if negative)
                    # But ensure it stays within plot bounds
                    if height >= 0:
                        # For positive bars: place at top of bar, but within y_max
                        y_pos = min(height + abs(height) * 0.05, y_max * 0.98)
                    else:
                        # For negative bars: place at bottom of bar, but above y_min
                        y_pos = max(height - abs(height) * 0.05, y_min * 1.05)
                    
                    # Only add label if it's in the valid plot area
                    if y_min <= y_pos <= y_max:
                        ax_improve.text(bar_center_x, y_pos,
                                      f'{imp:.1f}%', ha='center', 
                                      va='bottom' if height >= 0 else 'top',
                                      fontsize=6, fontweight='bold',
                                      rotation=90)
        
        ax_improve.set_xlabel('Sequence Length', fontsize=12, fontweight='bold')
        ax_improve.set_ylabel('Improvement vs Baseline (%)', fontsize=12, fontweight='bold')
        ax_improve.set_title(f'CP={cp_size} - Improvement', fontsize=14, fontweight='bold')
        ax_improve.set_xticks(x_groups + group_width / 2)
        ax_improve.set_xticklabels([f'{s//1024}K' if s >= 1024 else str(s) for s in seq_lengths], 
                          fontsize=10, rotation=45, ha='right')
        # Only show legend if there are labeled artists (bars were plotted)
        if improvement_df is not None and len(methods_no_baseline) > 0:
            # Get axis limits to position legend in lower right without overlapping bars
            y_min, y_max = ax_improve.get_ylim()
            x_min, x_max = ax_improve.get_xlim()
            
            # Position legend in lower right corner, avoiding bar area
            # Use bbox_to_anchor to place it in the corner
            ax_improve.legend(fontsize=7, loc='lower right', ncol=2, framealpha=0.95, 
                            columnspacing=0.8, handlelength=1.2,
                            bbox_to_anchor=(0.98, 0.02))
        ax_improve.grid(True, alpha=0.3, linestyle='--', axis='y', zorder=0)
    
    plt.suptitle('Prefill Latency Comparison & Improvement vs Baseline\n(Grouped by CP Size)', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Plot 3 saved: {output_file}")

def plot_4_overlap_comparison(df, output_file="fig4_overlap_comparison.png", fig4_csv=None):
    """
    Plot 4: Overlap comparison across methods and configurations.
    Line graph showing overlap_pct vs seq_len with baseline reference and improvement bars.
    """
    # Try to load improvement data from CSV if provided
    improvement_df = None
    if fig4_csv and Path(fig4_csv).exists():
        try:
            improvement_df = pd.read_csv(fig4_csv)
            print(f"  Loaded improvement data from {fig4_csv}")
        except Exception as e:
            print(f"  Warning: Could not load {fig4_csv}: {e}")
    
    # Filter to main methods with params
    main_methods = ['baseline', 'quant-global', 'quant-local', 'evict-kr0.8', 'evict-kr0.9', 
                   'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']
    
    # Map methods based on profile name (override CSV method column for accuracy)
    df_plot = df.copy()
    for idx, row in df_plot.iterrows():
        if pd.notna(row.get('profile')):
            method, _, _, params = parse_profile_name(row['profile'])
            # Create method label with params
            if params:
                if method == 'quant':
                    method_label = f'{method}-{params}'
                elif method == 'evict':
                    method_label = f'{method}-{params}'
                else:
                    method_label = method
            else:
                method_label = method
            
            if method_label in main_methods:
                df_plot.at[idx, 'method'] = method_label
            elif method in ['baseline', 'recomp', 'quant-evict', 'quant-recomp', 'evict-recomp', 'all-three']:
                df_plot.at[idx, 'method'] = method
    
    df_plot = df_plot[df_plot['method'].isin(main_methods)]
    df_plot = df_plot[df_plot['cp_size'] > 1]  # Exclude CP=1 (no communication)
    
    # Create subplots for different CP sizes
    cp_sizes = sorted(df_plot['cp_size'].unique())
    
    n_cp = len(cp_sizes)
    # Create figure with 2 rows: overlap lines (top) and improvement bars (bottom)
    # Increased width to accommodate grouped bars with better spacing
    fig, axes = plt.subplots(2, n_cp, figsize=(7*n_cp, 12))
    
    if n_cp == 1:
        axes = axes.reshape(2, 1)
    
    colors_map = {
        'baseline': '#e74c3c',
        'quant-global': '#3498db',
        'quant-local': '#5dade2',
        'evict-kr0.8': '#f39c12',
        'evict-kr0.9': '#e67e22',
        'recomp': '#2ecc71',
        'quant-evict': '#9b59b6',
        'quant-recomp': '#1abc9c',
        'evict-recomp': '#e67e22',
        'all-three': '#34495e'
    }
    
    markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'X']
    
    # Define method order for better visibility
    method_order = [
        'baseline',
        'quant-global', 'quant-local',
        'evict-kr0.8', 'evict-kr0.9',
        'recomp',
        'quant-evict',
        'quant-recomp',
        'evict-recomp',
        'all-three'
    ]
    
    for ax_idx, cp_size in enumerate(cp_sizes):
        # Top subplot: Overlap lines
        ax_overlap = axes[0, ax_idx]
        cp_data = df_plot[df_plot['cp_size'] == cp_size]
        
        seq_lengths = sorted(cp_data['seq_len'].unique())
        # Sort methods according to predefined order
        available_methods = [m for m in main_methods if m in cp_data['method'].unique()]
        methods = [m for m in method_order if m in available_methods]
        
        # Get baseline data for reference line
        baseline_data = cp_data[cp_data['method'] == 'baseline']
        baseline_overlaps = []
        for seq_len in seq_lengths:
            seq_data = baseline_data[baseline_data['seq_len'] == seq_len]
            if len(seq_data) > 0:
                grouped = seq_data.groupby('seq_len')['overlap_pct'].mean()
                if seq_len in grouped.index:
                    baseline_overlaps.append(grouped[seq_len])
                else:
                    baseline_overlaps.append(np.nan)
            else:
                baseline_overlaps.append(np.nan)
        
        # Plot baseline reference line (red dotted)
        valid_baseline_indices = [j for j, val in enumerate(baseline_overlaps) if not np.isnan(val)]
        if valid_baseline_indices:
            valid_baseline_overlaps = [baseline_overlaps[j] for j in valid_baseline_indices]
            valid_baseline_seqs = [seq_lengths[j] for j in valid_baseline_indices]
            ax_overlap.plot(valid_baseline_seqs, valid_baseline_overlaps,
                          linestyle='--', linewidth=2, color='#e74c3c', alpha=0.7,
                          label='Baseline (reference)', zorder=1)
        
        for i, method in enumerate(methods):
            method_data = cp_data[cp_data['method'] == method]
            
            # Group by seq_len and compute mean overlap
            grouped = method_data.groupby('seq_len')['overlap_pct'].mean()
            
            seq_lens = grouped.index.tolist()
            overlaps = grouped.values.tolist()
            
            ax_overlap.plot(seq_lens, overlaps, marker=markers[i % len(markers)],
                   linewidth=2.5, markersize=8, label=method,
                   color=colors_map.get(method, '#95a5a6'), alpha=0.8, zorder=2)
        
        ax_overlap.set_xlabel('Sequence Length', fontsize=12, fontweight='bold')
        ax_overlap.set_ylabel('Overlap (%)', fontsize=12, fontweight='bold')
        ax_overlap.set_title(f'CP={cp_size}', fontsize=14, fontweight='bold')
        
        # Set x-axis to show specific seq lengths
        ax_overlap.set_xticks(seq_lengths)
        ax_overlap.set_xticklabels([f'{s//1024}K' if s >= 1024 else str(s) for s in seq_lengths],
                          fontsize=10, rotation=45, ha='right')
        
        ax_overlap.legend(fontsize=8, loc='best', ncol=2, framealpha=0.9)
        ax_overlap.grid(True, alpha=0.3, linestyle='--')
        ax_overlap.set_ylim(bottom=0)
        
        # Bottom subplot: Improvement bars
        ax_improve = axes[1, ax_idx]
        
        # Initialize variables needed for x-axis setup
        methods_no_baseline = [m for m in methods if m != 'baseline']
        n_methods = len(methods_no_baseline)
        n_seqs = len(seq_lengths)
        
        # Use grouped bar chart approach with better spacing
        # Calculate bar width based on number of methods to avoid overlap
        width = min(0.06, 0.8 / (n_methods + 1))  # Adaptive width, max 0.8 total
        group_width = width * n_methods  # Total width for one group
        group_spacing = 0.15  # Space between groups
        
        # Calculate x positions for groups (one per sequence length)
        x_groups = np.arange(n_seqs) * (group_width + group_spacing)
        
        # Method colors (consistent with top plot)
        method_colors = {
            'quant-global': '#3498db',
            'quant-local': '#2980b9',
            'evict-kr0.8': '#16a085',
            'evict-kr0.9': '#1abc9c',
            'recomp': '#27ae60',
            'quant-evict': '#9b59b6',
            'quant-recomp': '#8e44ad',
            'evict-recomp': '#d35400',
            'all-three': '#c0392b'
        }
        
        # Store bar data for later labeling
        bar_data = []
        
        if improvement_df is not None:
            # Load improvement data for this CP size
            cp_improve = improvement_df[improvement_df['cp_size'] == cp_size]
            
            for i, method in enumerate(methods_no_baseline):
                improvements = []
                for seq_len in seq_lengths:
                    method_seq_data = cp_improve[(cp_improve['method'] == method) & 
                                                (cp_improve['seq_len'] == seq_len)]
                    if len(method_seq_data) > 0:
                        improvements.append(method_seq_data['improvement_pct'].iloc[0])
                    else:
                        improvements.append(0)
                
                # Calculate x positions for this method's bars
                x_positions = x_groups + i * width
                
                # Color bars: green for positive, red for negative
                bar_colors = []
                for imp in improvements:
                    if imp > 0:
                        bar_colors.append('#2ecc71')
                    elif imp < 0:
                        bar_colors.append('#e74c3c')
                    else:
                        bar_colors.append('#95a5a6')
                
                # Method number (1-indexed for display)
                method_num = i + 1
                
                bars = ax_improve.bar(x_positions, improvements,
                                     width, label=f'{method_num}. {method}', color=bar_colors, alpha=0.8,
                                     edgecolor='black', linewidth=0.8)
                
                # Store data for labeling
                bar_data.append({
                    'method_num': method_num,
                    'x_positions': x_positions,
                    'improvements': improvements,
                    'bars': bars
                })
        
        # After all bars are drawn, get the y-axis limits
        # Draw zero line first
        ax_improve.axhline(y=0, color='black', linestyle='-', linewidth=1.5, zorder=0)
        
        # Get current y-axis limits (after bars are drawn)
        y_min, y_max = ax_improve.get_ylim()
        
        # Now add method numbers and value labels with correct positioning
        for data in bar_data:
            method_num = data['method_num']
            x_positions = data['x_positions']
            improvements = data['improvements']
            bars = data['bars']
            
            # Add method number on baseline (y=0)
            for bar, x_pos in zip(bars, x_positions):
                # Get the actual bar center x position from the bar object
                bar_center_x = bar.get_x() + bar.get_width() / 2
                # Place number at y=0 (baseline)
                ax_improve.text(bar_center_x, 0, str(method_num),
                              ha='center', va='center',
                              fontsize=7, fontweight='bold',
                              bbox=dict(boxstyle='round,pad=0.2', facecolor='lightgray', 
                                       edgecolor='black', linewidth=0.5, alpha=0.8),
                              zorder=10)  # Above zero line
            
            # Add value labels on bars (all values, rotated vertically, within plot bounds)
            for bar, imp in zip(bars, improvements):
                if abs(imp) > 0.01:  # Only label if non-zero
                    height = imp
                    # Use the actual bar center x position from the bar object
                    bar_center_x = bar.get_x() + bar.get_width() / 2
                    
                    # Place value label on top of bar (or bottom if negative)
                    # But ensure it stays within plot bounds
                    if height >= 0:
                        # For positive bars: place at top of bar, but within y_max
                        y_pos = min(height + abs(height) * 0.05, y_max * 0.98)
                    else:
                        # For negative bars: place at bottom of bar, but above y_min
                        y_pos = max(height - abs(height) * 0.05, y_min * 1.05)
                    
                    # Only add label if it's in the valid plot area
                    if y_min <= y_pos <= y_max:
                        ax_improve.text(bar_center_x, y_pos,
                                      f'{imp:.1f}pp', ha='center', 
                                      va='bottom' if height >= 0 else 'top',
                                      fontsize=6, fontweight='bold',
                                      rotation=90)
        
        ax_improve.set_xlabel('Sequence Length', fontsize=12, fontweight='bold')
        ax_improve.set_ylabel('Improvement vs Baseline (pp)', fontsize=12, fontweight='bold')
        ax_improve.set_title(f'CP={cp_size} - Improvement', fontsize=14, fontweight='bold')
        ax_improve.set_xticks(x_groups + group_width / 2)
        ax_improve.set_xticklabels([f'{s//1024}K' if s >= 1024 else str(s) for s in seq_lengths], 
                          fontsize=10, rotation=45, ha='right')
        # Only show legend if there are labeled artists (bars were plotted)
        if improvement_df is not None and len(methods_no_baseline) > 0:
            # Position legend in lower right corner, avoiding bar area
            ax_improve.legend(fontsize=7, loc='lower right', ncol=2, framealpha=0.95, 
                            columnspacing=0.8, handlelength=1.2,
                            bbox_to_anchor=(0.98, 0.02))
        ax_improve.grid(True, alpha=0.3, linestyle='--', axis='y', zorder=0)
    
    plt.suptitle('Communication-Computation Overlap Comparison & Improvement vs Baseline\n(Grouped by CP Size)', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Plot 4 saved: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Generate specific figures for paper")
    parser.add_argument("--csv", type=str, default="comprehensive_metrics.csv",
                       help="CSV file with comprehensive metrics")
    parser.add_argument("--oom_file", type=str, default="logs_comprehensive/oom_failures.txt",
                       help="File listing OOM failures")
    parser.add_argument("--output_dir", type=str, default="figures",
                       help="Output directory for figures")
    args = parser.parse_args()
    
    if not HAS_DEPS:
        return 1
    
    print("="*80)
    print("GENERATING FIGURES")
    print("="*80)
    
    # Load data
    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"❌ CSV file not found: {args.csv}")
        return 1
    
    print(f"Loading CSV: {args.csv}")
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} results")
    
    # Load OOM failures
    print(f"Loading OOM failures: {args.oom_file}")
    oom_configs = load_oom_failures(args.oom_file)
    print(f"  Found {len(oom_configs)} OOM configurations")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Generate plots
    print("\nGenerating plots...")
    plot_1_oom_effectiveness(df, oom_configs, output_dir / "fig1_oom_effectiveness.png")
    plot_2_comm_vs_seqlen(df, output_dir / "fig2_comm_vs_seqlen.png")
    
    # Try to load improvement CSV files
    fig3_csv = output_dir / "fig3_latency_comparison.csv"
    fig4_csv = output_dir / "fig4_overlap_comparison.csv"
    
    plot_3_latency_comparison(df, output_dir / "fig3_latency_comparison.png", 
                             fig3_csv=fig3_csv if fig3_csv.exists() else None)
    plot_4_overlap_comparison(df, output_dir / "fig4_overlap_comparison.png",
                             fig4_csv=fig4_csv if fig4_csv.exists() else None)
    
    print("\n" + "="*80)
    print(f"✓ All figures saved to {output_dir}/")
    print("="*80)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

