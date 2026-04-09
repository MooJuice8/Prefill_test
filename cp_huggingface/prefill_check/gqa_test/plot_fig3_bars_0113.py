#!/usr/bin/env python3
"""
Grouped bar plots (fig3-style) from merged GQA summary CSV.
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
    "merge-simple",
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
    "merge-simple": "merge-simple",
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
    "merge-simple": "#17becf",
}


def canonical_method(row: pd.Series) -> str | None:
    method = str(row.get("method", "") or "").strip()
    hybrid_method = str(row.get("hybrid_method", "") or "").strip()
    scaling_mode = str(row.get("scaling_mode", "") or "").strip()
    keep_ratio = row.get("keep_ratio")

    if method == "baseline":
        return "baseline"
    if method == "quant":
        return "quant-local" if scaling_mode == "local" else "quant"
    if method == "eviction":
        try:
            return f"evict-kr{float(keep_ratio):.1f}"
        except Exception:
            return "eviction"
    if method == "recomputation":
        return "recomp"
    if method == "hybrid":
        return hybrid_method or "hybrid"
    if method == "merge_simple":
        return "merge-simple"
    return method or None


def build_improvement_table(summary_path: Path, value_col: str, baseline_col: str) -> pd.DataFrame:
    df = pd.read_csv(summary_path)
    df["method"] = df.apply(canonical_method, axis=1)
    if value_col not in df.columns:
        df[value_col] = np.nan
    key_cols = ["cp_size", "seq_len", "rotate_method"]
    if baseline_col in df.columns and df[baseline_col].notna().any():
        pass
    else:
        baseline_df = (
            df[df["method"] == "baseline"][key_cols + [value_col]]
            .rename(columns={value_col: baseline_col})
            .drop_duplicates(subset=key_cols)
        )
        df = df.merge(baseline_df, on=key_cols, how="left")
    df["pct"] = np.where(
        df[baseline_col].notna() & (df[baseline_col] != 0) & df[value_col].notna(),
        ((df[value_col] - df[baseline_col]) / df[baseline_col]) * 100.0,
        np.nan,
    )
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
        default=script_dir / "figs_bars_gqa",
    )
    args = p.parse_args()

    rotates = [r.strip() for r in args.rotate.split(",") if r.strip()]

    summary_csv = args.base_dir / "prefill_merge" / "summary_prefill_gqa.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(f"Missing summary CSV: {summary_csv}")

    df_nvtx_prefill = build_improvement_table(
        summary_csv, "PREFILL_E2E_ms", "baseline_PREFILL_E2E_ms"
    )
    df_nvtx_ttft = build_improvement_table(
        summary_csv, "TTFT_E2E_ms", "baseline_TTFT_E2E_ms"
    )
    df_wall_prefill = build_improvement_table(
        summary_csv, "prefill_latency_ms", "baseline_prefill_latency_ms"
    )
    df_wall_ttft = build_improvement_table(
        summary_csv, "ttft_ms", "baseline_ttft_ms"
    )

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
