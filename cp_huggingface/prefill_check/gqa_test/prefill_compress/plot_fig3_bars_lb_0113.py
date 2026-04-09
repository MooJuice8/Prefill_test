#!/usr/bin/env python3
"""
Grouped bar plots (fig3-style) for compress methods, but compared against the
regular load-balance baseline from the GQA baseline experiment.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_ORDER = [
    "quant-local",
    "evict-kr0.7",
    "evict-kr0.9",
    "knorm-cr0.3",
    "knorm-cr0.5",
    "cur-kv_product-cr0.3",
    "cur-kv_product-cr0.5",
    "lagkv-cr0.3",
    "lagkv-cr0.5",
]

METHOD_LABELS = {
    "evict-kr0.7": "evict(kr=0.7)",
    "evict-kr0.9": "evict(kr=0.9)",
    "quant-local": "quant(local)",
    "knorm-cr0.3": "knorm(cr=0.3)",
    "knorm-cr0.5": "knorm(cr=0.5)",
    "cur-kv_product-cr0.3": "cur(kv_product,0.3)",
    "cur-kv_product-cr0.5": "cur(kv_product,0.5)",
    "lagkv-cr0.3": "lagkv(cr=0.3)",
    "lagkv-cr0.5": "lagkv(cr=0.5)",
}

METHOD_COLORS = {
    "evict-kr0.7": "#2ca02c",
    "evict-kr0.9": "#98df8a",
    "quant-local": "#d62728",
    "knorm-cr0.3": "#1f77b4",
    "knorm-cr0.5": "#6baed6",
    "cur-kv_product-cr0.3": "#ff7f0e",
    "cur-kv_product-cr0.5": "#ffbb78",
    "lagkv-cr0.3": "#8c564b",
    "lagkv-cr0.5": "#c49c94",
}


def canonical_method(row: pd.Series) -> str | None:
    method = str(row.get("method", "") or "").strip()
    if method == "baseline":
        return "baseline"
    if method == "knorm_press":
        cr = row.get("compression_ratio")
        try:
            return f"knorm-cr{float(cr):.1f}"
        except Exception:
            return "knorm"
    if method == "lagkv_press":
        cr = row.get("compression_ratio")
        try:
            return f"lagkv-cr{float(cr):.1f}"
        except Exception:
            return "lagkv"
    if method == "eviction":
        kr = row.get("keep_ratio")
        try:
            return f"evict-kr{float(kr):.1f}"
        except Exception:
            return "evict"
    if method == "quant":
        mode = str(row.get("scaling_mode", "") or "").strip()
        return f"quant-{mode}" if mode else "quant"
    if method == "cur_press":
        cr = row.get("compression_ratio")
        lt = str(row.get("leverage_type", "") or "kv_product").strip()
        try:
            return f"cur-{lt}-cr{float(cr):.1f}"
        except Exception:
            return f"cur-{lt}"
    return method or None


def build_improvement_table(summary_path: Path, lb_baseline_path: Path, value_col: str) -> pd.DataFrame:
    df = pd.read_csv(summary_path)
    df["method_plot"] = df.apply(canonical_method, axis=1)
    if value_col not in df.columns:
        df[value_col] = np.nan

    base_df = pd.read_csv(lb_baseline_path)
    base_df["method_plot"] = base_df.apply(canonical_method, axis=1)
    if value_col not in base_df.columns:
        base_df[value_col] = np.nan

    key_cols = ["cp_size", "seq_len", "rotate_method"]
    baseline_df = (
        base_df[base_df["method_plot"] == "baseline"][key_cols + [value_col]]
        .rename(columns={value_col: "lb_baseline_value"})
        .drop_duplicates(subset=key_cols)
    )

    df = df.merge(baseline_df, on=key_cols, how="left")
    df["pct"] = np.where(
        df["lb_baseline_value"].notna() & (df["lb_baseline_value"] != 0) & df[value_col].notna(),
        ((df[value_col] - df["lb_baseline_value"]) / df["lb_baseline_value"]) * 100.0,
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

            baseline_seq = sub[sub["lb_baseline_value"].notna()]
            seqs = sorted(baseline_seq["seq_len"].unique()) if not baseline_seq.empty else sorted(sub["seq_len"].unique())
            methods = [m for m in METHOD_ORDER if m in set(sub["method_plot"])]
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
                ax.set_ylabel(f"{rot}\nImprovement vs LB Baseline (%)")
            ax.set_xticks(x_groups + group_width / 2)
            ax.set_xticklabels([f"{s//1024}K" if s >= 1024 else str(s) for s in seqs])

            y_min, y_max = ax.get_ylim()
            for bars, vals, oom_flags, color in bar_data:
                for bar, val, oom_flag in zip(bars, vals, oom_flags):
                    if val is None or np.isnan(val):
                        if not oom_flag:
                            continue
                        bar_center_x = bar.get_x() + bar.get_width() / 2
                        y_pos = 0.0 if y_min <= 0.0 <= y_max else y_min * 0.9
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
    p.add_argument("--base_dir", type=Path, default=script_dir)
    p.add_argument(
        "--lb_baseline_csv",
        type=Path,
        default=script_dir.parent / "prefill_qwen2.5" / "summary_prefill_gqa.csv",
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
        default=script_dir / "figs_bars_compress_lb",
    )
    args = p.parse_args()

    rotates = [r.strip() for r in args.rotate.split(",") if r.strip()]
    summary_path = args.base_dir / "summary_prefill_compress.csv"

    df_prefill = build_improvement_table(summary_path, args.lb_baseline_csv, "PREFILL_E2E_ms")
    df_ttft = build_improvement_table(summary_path, args.lb_baseline_csv, "TTFT_E2E_ms")
    df_wall_prefill = build_improvement_table(summary_path, args.lb_baseline_csv, "prefill_latency_ms")
    df_wall_ttft = build_improvement_table(summary_path, args.lb_baseline_csv, "ttft_ms")

    if args.cp_sizes:
        cp_sizes = [int(v.strip()) for v in args.cp_sizes.split(",") if v.strip()]
    else:
        cp_sizes = sorted(df_prefill["cp_size"].dropna().astype(int).unique())

    plot_bars(
        df_prefill,
        "CP Compress Methods vs LB Baseline (NVTX Prefill)",
        args.out_dir / "fig3_bars_nvtx_prefill_lb.png",
        rotates,
        cp_sizes,
    )
    plot_bars(
        df_ttft,
        "CP Compress Methods vs LB Baseline (NVTX TTFT)",
        args.out_dir / "fig3_bars_nvtx_ttft_lb.png",
        rotates,
        cp_sizes,
    )
    plot_bars(
        df_wall_prefill,
        "CP Compress Methods vs LB Baseline (Wall Prefill)",
        args.out_dir / "fig3_bars_wall_prefill_lb.png",
        rotates,
        cp_sizes,
    )
    plot_bars(
        df_wall_ttft,
        "CP Compress Methods vs LB Baseline (Wall TTFT)",
        args.out_dir / "fig3_bars_wall_ttft_lb.png",
        rotates,
        cp_sizes,
    )


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
