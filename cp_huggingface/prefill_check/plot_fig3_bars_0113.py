#!/usr/bin/env python3
"""
Grouped bar plots (fig3-style) using improvement % tables for 0113.
One subplot per cp_size, x-axis = seq_len, bars = methods.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


METHOD_ORDER = [
    "quant-local",
    "evict-kr0.7",
    "evict-kr0.8",
    "evict-kr0.9",
    "recomp",
    "quant-evict",
    "quant-recomp",
    "evict-recomp",
    "all-three",
]

METHOD_LABELS = {
    "quant-local": "quant(local)",
    "evict-kr0.7": "eviction(kr=0.7)",
    "evict-kr0.8": "eviction(kr=0.8)",
    "evict-kr0.9": "eviction(kr=0.9)",
    "recomp": "recomp",
    "quant-evict": "quant-evict",
    "quant-recomp": "quant-recomp",
    "evict-recomp": "evict-recomp",
    "all-three": "all-three",
}

METHOD_COLORS = {
    "quant-local": "#1f77b4",
    "evict-kr0.7": "#ffbb78",
    "evict-kr0.8": "#ff7f0e",
    "evict-kr0.9": "#d62728",
    "recomp": "#2ca02c",
    "quant-evict": "#9467bd",
    "quant-recomp": "#8c564b",
    "evict-recomp": "#e377c2",
    "all-three": "#7f7f7f",
}


def parse_pct(val) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() == "OOM":
        return None
    if s.endswith("%"):
        s = s[:-1]
    try:
        return float(s)
    except ValueError:
        return None


def load_table(path: Path, pct_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["pct"] = df[pct_col].apply(parse_pct)
    if "status" in df.columns:
        df.loc[df["status"] == "OOM", "pct"] = np.nan
    df = df.dropna(subset=["pct", "status"], how="all")
    return df


def plot_bars(
    df: pd.DataFrame,
    title: str,
    out_path: Path,
    rotate_methods: list[str],
    cp_sizes: list[int],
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

            baseline_seq = sub[(sub["method"] == "baseline") & sub["pct"].notna()]
            if "status" in sub.columns:
                baseline_seq = baseline_seq[baseline_seq["status"] != "OOM"]
            if not baseline_seq.empty:
                seqs = sorted(baseline_seq["seq_len"].unique())
            else:
                seqs = sorted(sub["seq_len"].unique())
            methods = [m for m in METHOD_ORDER if m in set(sub["method"]) and m != "baseline"]
            if not methods:
                ax.set_axis_off()
                continue

            width = min(0.06, 0.8 / (len(methods) + 1))
            group_width = width * len(methods)
            group_spacing = 0.15
            x_groups = np.arange(len(seqs)) * (group_width + group_spacing)

            bar_data = []
            for k, method in enumerate(methods):
                msub = sub[sub["method"] == method]
                raw = []
                oom_flags = []
                for s in seqs:
                    seq_rows = msub[msub["seq_len"] == s]
                    if seq_rows.empty:
                        raw.append(np.nan)
                        oom_flags.append(False)
                        continue
                    if "status" in seq_rows.columns and (seq_rows["status"] == "OOM").any():
                        raw.append(np.nan)
                        oom_flags.append(True)
                        continue
                    raw.append(seq_rows["pct"].mean())
                    oom_flags.append(False)
                # Flip sign so reduced latency is upward
                vals = [(-v if v is not None and not np.isnan(v) else np.nan) for v in raw]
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
                ax.set_ylabel(f"{rot}\nImprovement (%)")
            ax.set_xticks(x_groups + group_width / 2)
            ax.set_xticklabels([f"{s//1024}K" if s >= 1024 else str(s) for s in seqs])

            # Add % labels on top of bars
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
    p.add_argument(
        "--base_dir",
        type=Path,
        default=Path("/data/mhkim/cp_huggingface/prefill_check/prefill_check_0113"),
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
        default=Path("/data/mhkim/cp_huggingface/prefill_check/prefill_check_0113/figs_bars"),
    )
    args = p.parse_args()

    rotates = [r.strip() for r in args.rotate.split(",") if r.strip()]

    table_nvtx_prefill = args.base_dir / "table_nvtx_prefill_e2e.csv"
    table_nvtx_ttft = args.base_dir / "table_nvtx_ttft_e2e.csv"
    table_wall_prefill = args.base_dir / "table_wall_prefill.csv"
    table_wall_ttft = args.base_dir / "table_wall_ttft.csv"

    df_nvtx_prefill = load_table(table_nvtx_prefill, "improvement_pct")
    df_nvtx_ttft = load_table(table_nvtx_ttft, "improvement_pct")
    df_wall_prefill = load_table(table_wall_prefill, "delta_prefill_pct")
    df_wall_ttft = load_table(table_wall_ttft, "delta_ttft_pct")

    if args.cp_sizes:
        cp_sizes = [int(v.strip()) for v in args.cp_sizes.split(",") if v.strip()]
    else:
        cp_sizes = sorted(
            set(df_nvtx_prefill["cp_size"].unique())
            | set(df_nvtx_ttft["cp_size"].unique())
            | set(df_wall_prefill["cp_size"].unique())
            | set(df_wall_ttft["cp_size"].unique())
        )

    plot_bars(
        df_nvtx_prefill,
        "NVTX PREFILL_E2E Improvement (%)",
        args.out_dir / "fig3_bars_nvtx_prefill.png",
        rotates,
        cp_sizes,
    )
    plot_bars(
        df_nvtx_ttft,
        "NVTX TTFT_E2E Improvement (%)",
        args.out_dir / "fig3_bars_nvtx_ttft.png",
        rotates,
        cp_sizes,
    )
    plot_bars(
        df_wall_prefill,
        "Wall Prefill Improvement (%)",
        args.out_dir / "fig3_bars_wall_prefill.png",
        rotates,
        cp_sizes,
    )
    plot_bars(
        df_wall_ttft,
        "Wall TTFT Improvement (%)",
        args.out_dir / "fig3_bars_wall_ttft.png",
        rotates,
        cp_sizes,
    )


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
