#!/usr/bin/env python3
"""
Grouped bar plots for comm reduction and compute increase from comm_compute_compare_0113.csv.
One subplot per cp_size, x-axis = seq_len, bars = methods (fig3-style).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


METHOD_ORDER = [
    "baselinenolb",
    "quant-local",
    "evict-kr0.7",
    "evict-kr0.9",
    "knorm-cr0.3",
    "knorm-cr0.5",
    "cur-kv_product-cr0.3",
    "cur-kv_product-cr0.5",
]

METHOD_LABELS = {
    "baselinenolb": "baseline(no LB)",
    "evict-kr0.7": "evict(kr=0.7)",
    "evict-kr0.9": "evict(kr=0.9)",
    "quant-local": "quant(local)",
    "knorm-cr0.3": "knorm(cr=0.3)",
    "knorm-cr0.5": "knorm(cr=0.5)",
    "cur-kv_product-cr0.3": "cur(kv_product,0.3)",
    "cur-kv_product-cr0.5": "cur(kv_product,0.5)",
}

METHOD_COLORS = {
    "baselinenolb": "#4d4d4d",
    "evict-kr0.7": "#2ca02c",
    "evict-kr0.9": "#98df8a",
    "quant-local": "#d62728",
    "knorm-cr0.3": "#1f77b4",
    "knorm-cr0.5": "#6baed6",
    "cur-kv_product-cr0.3": "#ff7f0e",
    "cur-kv_product-cr0.5": "#ffbb78",
}


def load_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    def method_plot(row: pd.Series) -> str:
        method = str(row.get("method", "") or "")
        file = str(row.get("file", "") or "")
        if method == "baselinenolb":
            return "baselinenolb"
        if method == "knorm_press":
            cr = re.search(r"compression_ratio_([0-9]+(?:\.[0-9]+)?)", file)
            return f"knorm-cr{cr.group(1)}" if cr else "knorm"
        if method == "evict":
            kr = re.search(r"keep_ratio_([0-9]+(?:\.[0-9]+)?)", file)
            return f"evict-kr{kr.group(1)}" if kr else "evict"
        if method == "quant":
            if "scaling_mode_local" in file:
                return "quant-local"
            if "scaling_mode_global" in file:
                return "quant-global"
            return "quant"
        if method == "cur_press":
            cr = re.search(r"compression_ratio_([0-9]+(?:\.[0-9]+)?)", file)
            return f"cur-kv_product-cr{cr.group(1)}" if cr else "cur-kv_product"
        return method
    df["method_plot"] = df.apply(method_plot, axis=1)
    df = df[df["method_plot"].isin(METHOD_ORDER)]
    return df


def plot_bars(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
    out_path: Path,
    rotate_methods: list[str],
    cp_sizes: list[int],
    include_baseline: bool = False,
) -> None:
    nrows = len(rotate_methods)
    ncols = len(cp_sizes)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(3.8 * max(ncols, 1), 3.2 * max(nrows, 1)),
        sharex="col",
        sharey="row",
    )
    if nrows == 1 and ncols == 1:
        axes = [[axes]]
    elif nrows == 1:
        axes = [axes]
    elif ncols == 1:
        axes = [[ax] for ax in axes]

    for i, rot in enumerate(rotate_methods):
        for j, cp in enumerate(cp_sizes):
            ax = axes[i][j]
            sub = df[(df["cp_size"] == cp) & (df["rotate_method"] == rot)]
            if sub.empty:
                ax.set_axis_off()
                continue

            # limit seqs to baseline availability
            baseline_seq = sub[sub["method_plot"] == "baselinenolb"]
            if not baseline_seq.empty:
                seqs = sorted(baseline_seq["seq_len"].unique())
            else:
                seqs = sorted(sub["seq_len"].unique())

            methods = [m for m in METHOD_ORDER if m in set(sub["method_plot"])]
            if not include_baseline:
                methods = [m for m in methods if m != "baselinenolb"]
            if not methods:
                ax.set_axis_off()
                continue

            width = min(0.06, 0.8 / (len(methods) + 1))
            group_width = width * len(methods)
            group_spacing = 0.15
            x_groups = np.arange(len(seqs)) * (group_width + group_spacing)

            bar_data = []
            for k, method in enumerate(methods):
                msub = sub[sub["method_plot"] == method]
                vals = []
                oom_flags = []
                for s in seqs:
                    seq_rows = msub[msub["seq_len"] == s]
                    if seq_rows.empty:
                        vals.append(np.nan)
                        oom_flags.append(True)
                        continue
                    vals.append(seq_rows[metric_col].mean())
                    oom_flags.append(False)
                x_positions = x_groups + k * width
                color = METHOD_COLORS.get(method, "#95a5a6")
                bars = ax.bar(
                    x_positions,
                    vals,
                    width=width,
                    label=METHOD_LABELS.get(method, method),
                    color=color,
                    edgecolor="black",
                    linewidth=0.6,
                    alpha=0.9,
                )
                bar_data.append((bars, vals, oom_flags, color))

            ax.axhline(0, color="#666666", linewidth=0.8, linestyle="--", alpha=0.6)
            ax.set_title(f"CP={cp}")
            if j == 0:
                ax.set_ylabel(f"{rot}\n{metric_col}")
            ax.set_xticks(x_groups + group_width / 2)
            ax.set_xticklabels([f"{s//1024}K" if s >= 1024 else str(s) for s in seqs])

            y_min, y_max = ax.get_ylim()
            for bars, vals, oom_flags, color in bar_data:
                for bar, val, oom_flag in zip(bars, vals, oom_flags):
                    if val is None or np.isnan(val):
                        if not oom_flag:
                            continue
                        bar_center_x = bar.get_x() + bar.get_width() / 2
                        y_pos = 0.0
                        if not (y_min <= y_pos <= y_max):
                            y_pos = y_min * 0.9
                        ax.text(
                            bar_center_x,
                            y_pos,
                            "OOM",
                            ha="center",
                            va="bottom",
                            fontsize=6,
                            fontweight="bold",
                            rotation=90,
                            color=color,
                        )
                        continue
                    height = val
                    bar_center_x = bar.get_x() + bar.get_width() / 2
                    if height >= 0:
                        y_pos = min(height + abs(height) * 0.05, y_max * 0.98)
                        va = "bottom"
                    else:
                        y_pos = max(height - abs(height) * 0.05, y_min * 1.02)
                        va = "top"
                    if y_min <= y_pos <= y_max:
                        ax.text(
                            bar_center_x,
                            y_pos,
                            f"{height:.1f}%",
                            ha="center",
                            va=va,
                            fontsize=6,
                            fontweight="bold",
                            rotation=90,
                        )

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(title, y=0.99, fontsize=12)
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.955),
            ncol=min(len(labels), 5),
            frameon=False,
            fontsize=8,
            columnspacing=0.8,
            handlelength=1.2,
        )
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    script_dir = Path(__file__).resolve().parent
    p.add_argument(
        "--base_dir",
        type=Path,
        default=script_dir,
    )
    p.add_argument(
        "--rotate",
        type=str,
        default="allgather,alltoall",
        help="Comma-separated rotate methods (default: allgather,alltoall)",
    )
    p.add_argument(
        "--cp_sizes",
        type=str,
        default="",
        help="Comma-separated CP sizes (default: infer from data)",
    )
    p.add_argument(
        "--out_dir",
        type=Path,
        default=script_dir / "figs_comm_compute_compress",
    )
    args = p.parse_args()

    rotates = [r.strip() for r in args.rotate.split(",") if r.strip()]
    data_path = args.base_dir / "comm_compute_compare_0113.csv"
    df = load_table(data_path)

    if args.cp_sizes:
        cp_sizes = [int(v.strip()) for v in args.cp_sizes.split(",") if v.strip()]
    else:
        cp_sizes = sorted(df["cp_size"].unique())

    plot_bars(
        df,
        "comm_reduction_pct",
        "Comm Time Reduction (%) vs Baseline (No LB)",
        args.out_dir / "comm_reduction_pct.png",
        rotates,
        cp_sizes,
    )
    plot_bars(
        df,
        "compute_increase_pct",
        "Compute Time Increase (%) vs Baseline (No LB)",
        args.out_dir / "compute_increase_pct.png",
        rotates,
        cp_sizes,
    )
    plot_bars(
        df,
        "comm_exposed_max_reduction_pct",
        "Exposed Comm Reduction (%) vs Baseline (No LB)",
        args.out_dir / "comm_exposed_reduction_pct.png",
        rotates,
        cp_sizes,
        include_baseline=False,
    )
    plot_bars(
        df,
        "compute_exposed_max_increase_pct",
        "Exposed Compute Increase (%) vs Baseline (No LB)",
        args.out_dir / "compute_exposed_increase_pct.png",
        rotates,
        cp_sizes,
        include_baseline=False,
    )
    plot_bars(
        df,
        "comm_exposed_max_pct_of_prefill",
        "Exposed Comm Max (% of Prefill)",
        args.out_dir / "comm_exposed_pct_of_prefill.png",
        rotates,
        cp_sizes,
        include_baseline=True,
    )
    plot_bars(
        df,
        "compute_exposed_max_pct_of_prefill",
        "Exposed Compute Max (% of Prefill)",
        args.out_dir / "compute_exposed_pct_of_prefill.png",
        rotates,
        cp_sizes,
        include_baseline=True,
    )


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
