#!/usr/bin/env python3
"""
Plot communication-computation overlap trends
Visualize how overlap changes with CP size and sequence length
"""
import sys
import argparse
from pathlib import Path

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    HAS_DEPS = True
except ImportError as e:
    print(f"❌ Missing dependencies: {e}")
    print("Install with: pip install pandas matplotlib")
    HAS_DEPS = False
    sys.exit(1)

def load_comprehensive_metrics(csv_path):
    """Load comprehensive metrics CSV."""
    if not Path(csv_path).exists():
        print(f"❌ Metrics file not found: {csv_path}")
        print("Run: python extract_all_metrics.py --sqlite_dir sqlite_dbs_comprehensive")
        return None
    
    df = pd.read_csv(csv_path)
    print(f"✓ Loaded {len(df)} results from {csv_path}")
    return df

def plot_metric_vs_axis(df, metric, x_axis, output_file="overlap_trends.png"):
    """Plot metric vs x_axis for different methods."""
    if metric not in df.columns:
        print(f"❌ Metric '{metric}' not found in data")
        print(f"Available metrics: {', '.join(df.columns)}")
        return
    
    if x_axis not in df.columns:
        print(f"❌ X-axis '{x_axis}' not found in data")
        print(f"Available columns: {', '.join(df.columns)}")
        return
    
    # Get unique methods
    methods = df['method'].unique()
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot each method
    for method in methods:
        method_df = df[df['method'] == method]
        
        # Group by x_axis and compute mean
        grouped = method_df.groupby(x_axis)[metric].mean()
        
        ax.plot(grouped.index, grouped.values, marker='o', linewidth=2, 
                markersize=8, label=method, alpha=0.8)
    
    # Formatting
    ax.set_xlabel(x_axis.replace('_', ' ').title(), fontsize=14)
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=14)
    ax.set_title(f'{metric.replace("_", " ").title()} vs {x_axis.replace("_", " ").title()}', 
                 fontsize=16, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Plot saved to {output_file}")

def plot_heatmap(df, metric, output_file="overlap_heatmap.png"):
    """Plot heatmap of metric across CP size and sequence length."""
    if metric not in df.columns:
        print(f"❌ Metric '{metric}' not found in data")
        return
    
    if 'cp_size' not in df.columns or 'seq_len' not in df.columns:
        print(f"❌ cp_size or seq_len not found in data")
        return
    
    # Pivot table for each method
    methods = df['method'].unique()
    
    n_methods = len(methods)
    fig, axes = plt.subplots(1, n_methods, figsize=(5*n_methods, 4))
    
    if n_methods == 1:
        axes = [axes]
    
    for i, method in enumerate(methods):
        method_df = df[df['method'] == method]
        pivot = method_df.pivot_table(
            index='seq_len',
            columns='cp_size',
            values=metric,
            aggfunc='mean'
        )
        
        im = axes[i].imshow(pivot.values, cmap='RdYlGn', aspect='auto')
        axes[i].set_title(f'{method}\n{metric.replace("_", " ")}', fontsize=12, fontweight='bold')
        axes[i].set_xlabel('CP Size', fontsize=10)
        axes[i].set_ylabel('Sequence Length', fontsize=10)
        
        # Set ticks
        axes[i].set_xticks(range(len(pivot.columns)))
        axes[i].set_xticklabels(pivot.columns)
        axes[i].set_yticks(range(len(pivot.index)))
        axes[i].set_yticklabels(pivot.index)
        
        # Add colorbar
        plt.colorbar(im, ax=axes[i])
        
        # Add text annotations
        for row in range(len(pivot.index)):
            for col in range(len(pivot.columns)):
                value = pivot.values[row, col]
                if not pd.isna(value):
                    axes[i].text(col, row, f'{value:.1f}', 
                               ha='center', va='center', color='black', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Heatmap saved to {output_file}")

def plot_comparison(df, output_dir="plots"):
    """Generate comprehensive comparison plots."""
    Path(output_dir).mkdir(exist_ok=True)
    
    # 1. Overlap vs CP Size
    plot_metric_vs_axis(df, 'overlap_pct', 'cp_size', 
                       f"{output_dir}/overlap_vs_cp_size.png")
    
    # 2. Latency vs CP Size
    plot_metric_vs_axis(df, 'prefill_latency_ms', 'cp_size', 
                       f"{output_dir}/latency_vs_cp_size.png")
    
    # 3. Exposed Comm vs Seq Length
    plot_metric_vs_axis(df, 'comm_exposed_pct', 'seq_len', 
                       f"{output_dir}/exposed_comm_vs_seq_len.png")
    
    # 4. Latency vs Seq Length
    plot_metric_vs_axis(df, 'prefill_latency_ms', 'seq_len', 
                       f"{output_dir}/latency_vs_seq_len.png")
    
    # 5. Comm Load vs Seq Length
    plot_metric_vs_axis(df, 'comm_load_mb', 'seq_len', 
                       f"{output_dir}/comm_load_vs_seq_len.png")
    
    # 6. Heatmaps
    plot_heatmap(df, 'overlap_pct', f"{output_dir}/overlap_heatmap.png")
    plot_heatmap(df, 'prefill_latency_ms', f"{output_dir}/latency_heatmap.png")
    
    print(f"\n✓ All plots saved to {output_dir}/")

def main():
    parser = argparse.ArgumentParser(description="Plot overlap trends from comprehensive tests")
    parser.add_argument("--csv", type=str, default="comprehensive_metrics.csv",
                       help="CSV file with comprehensive metrics")
    parser.add_argument("--metric", type=str, default=None,
                       help="Metric to plot (e.g., overlap_pct, prefill_latency_ms)")
    parser.add_argument("--x_axis", type=str, default=None,
                       help="X-axis variable (e.g., cp_size, seq_len)")
    parser.add_argument("--output", type=str, default="overlap_trends.png",
                       help="Output file for plot")
    parser.add_argument("--all", action="store_true",
                       help="Generate all comparison plots")
    parser.add_argument("--output_dir", type=str, default="plots",
                       help="Directory for all plots (with --all)")
    args = parser.parse_args()
    
    if not HAS_DEPS:
        return 1
    
    print("="*80)
    print("PLOTTING OVERLAP TRENDS")
    print("="*80)
    
    # Load data
    df = load_comprehensive_metrics(args.csv)
    if df is None:
        return 1
    
    # Parse column names (might have prefixes like '_cp_size_parsed')
    if 'cp_size' not in df.columns and '_cp_size_parsed' in df.columns:
        df['cp_size'] = df['_cp_size_parsed']
    if 'seq_len' not in df.columns and '_seq_len_parsed' in df.columns:
        df['seq_len'] = df['_seq_len_parsed']
    if 'method' not in df.columns and '_method_parsed' in df.columns:
        df['method'] = df['_method_parsed']
    
    # Generate plots
    if args.all:
        plot_comparison(df, args.output_dir)
    elif args.metric and args.x_axis:
        plot_metric_vs_axis(df, args.metric, args.x_axis, args.output)
    else:
        print("Usage:")
        print("  # Single plot")
        print("  python plot_overlap_trends.py --metric overlap_pct --x_axis cp_size")
        print()
        print("  # All plots")
        print("  python plot_overlap_trends.py --all")
        return 1
    
    print("="*80)
    print("DONE")
    print("="*80)
    return 0

if __name__ == "__main__":
    sys.exit(main())

