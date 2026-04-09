#!/usr/bin/env python3
import argparse
import json
import os
import sqlite3
from pathlib import Path

import pandas as pd


NVTX_MARKERS = [
    "PREFILL_E2E",
    "PREFILL_FWD",
    "TTFT_E2E",
    "DECODE_FWD",
    "CP_COMM_ALLGATHER",
    "CP_COMM_ALLTOALL",
    "TRANSFORM_PRE",
    "TRANSFORM_POST",
    "COMM_REPLACEMENT",
]


def load_json_metrics(json_path: Path) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["name"] = json_path.stem
    return data


def load_nvtx_metrics(sqlite_path: Path) -> dict:
    metrics = {}
    if not sqlite_path.exists():
        return metrics
    con = sqlite3.connect(str(sqlite_path))
    cur = con.cursor()
    q_marks = ",".join("?" for _ in NVTX_MARKERS)
    query = f"""
        SELECT text, COUNT(*), SUM(end - start)
        FROM NVTX_EVENTS
        WHERE text IN ({q_marks})
        GROUP BY text
    """
    cur.execute(query, NVTX_MARKERS)
    rows = cur.fetchall()
    con.close()
    for text, count, dur_ns in rows:
        if dur_ns is None:
            dur_ns = 0
        metrics[f"{text}_count"] = int(count or 0)
        metrics[f"{text}_ms"] = float(dur_ns) / 1e6
    return metrics


def enrich_with_baseline(df: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["cp_size", "seq_len", "rotate_method", "load_balance"]
    nvtx_cols = [
        "PREFILL_E2E_ms",
        "PREFILL_FWD_ms",
        "DECODE_FWD_ms",
        "TTFT_E2E_ms",
        "CP_COMM_ALLGATHER_ms",
        "CP_COMM_ALLTOALL_ms",
        "COMM_REPLACEMENT_ms",
    ]
    base = df[df["method"] == "baseline"].copy()
    if base.empty:
        return df
    for col in nvtx_cols:
        if col not in df.columns:
            df[col] = None
    for col in ["prefill_latency_ms", "decode_latency_ms", "ttft_ms"]:
        if col not in df.columns:
            df[col] = None
    select_cols = key_cols + ["prefill_latency_ms", "decode_latency_ms", "ttft_ms"] + nvtx_cols
    base = base.reindex(columns=select_cols)
    base = base.rename(
        columns={
            "prefill_latency_ms": "baseline_prefill_latency_ms",
            "decode_latency_ms": "baseline_decode_latency_ms",
            "ttft_ms": "baseline_ttft_ms",
            "PREFILL_E2E_ms": "baseline_PREFILL_E2E_ms",
            "PREFILL_FWD_ms": "baseline_PREFILL_FWD_ms",
            "DECODE_FWD_ms": "baseline_DECODE_FWD_ms",
            "TTFT_E2E_ms": "baseline_TTFT_E2E_ms",
            "CP_COMM_ALLGATHER_ms": "baseline_CP_COMM_ALLGATHER_ms",
            "CP_COMM_ALLTOALL_ms": "baseline_CP_COMM_ALLTOALL_ms",
            "COMM_REPLACEMENT_ms": "baseline_COMM_REPLACEMENT_ms",
        }
    )
    merged = df.merge(base, on=key_cols, how="left")
    merged["delta_prefill_ms"] = merged["prefill_latency_ms"] - merged["baseline_prefill_latency_ms"]
    merged["delta_decode_ms"] = merged["decode_latency_ms"] - merged["baseline_decode_latency_ms"]
    merged["delta_ttft_ms"] = merged["ttft_ms"] - merged["baseline_ttft_ms"]
    def _pct(delta, base):
        try:
            if base is None or pd.isna(base) or base == 0:
                return None
            return (delta / base) * 100.0
        except Exception:
            return None
    merged["delta_prefill_pct"] = merged.apply(
        lambda r: _pct(r["delta_prefill_ms"], r["baseline_prefill_latency_ms"]), axis=1
    )
    merged["delta_decode_pct"] = merged.apply(
        lambda r: _pct(r["delta_decode_ms"], r["baseline_decode_latency_ms"]), axis=1
    )
    merged["delta_ttft_pct"] = merged.apply(
        lambda r: _pct(r["delta_ttft_ms"], r["baseline_ttft_ms"]), axis=1
    )
    # NVTX deltas + pct vs baseline
    for col in nvtx_cols:
        delta_col = f"delta_{col}"
        base_col = f"baseline_{col}"
        merged[delta_col] = merged[col] - merged[base_col]
        merged[f"delta_{col}_pct"] = merged.apply(
            lambda r: _pct(r[delta_col], r[base_col]), axis=1
        )
    return merged


def main():
    p = argparse.ArgumentParser()
    script_dir = Path(__file__).resolve().parent
    p.add_argument(
        "--base_dir",
        type=Path,
        default=script_dir,
    )
    p.add_argument(
        "--json_dir",
        type=Path,
        default=None,
    )
    p.add_argument(
        "--sqlite_dir",
        type=Path,
        default=None,
    )
    p.add_argument(
        "--out_csv",
        type=Path,
        default=script_dir / "summary_prefill_compress.csv",
    )
    p.add_argument(
        "--out_delta_csv",
        type=Path,
        default=script_dir / "summary_prefill_compress_deltas.csv",
    )
    p.add_argument(
        "--out_compare_csv",
        type=Path,
        default=script_dir / "summary_prefill_compress_compare.csv",
    )
    args = p.parse_args()

    json_dir = args.json_dir if args.json_dir is not None else (args.base_dir / "results")
    sqlite_dir = args.sqlite_dir if args.sqlite_dir is not None else (args.base_dir / "sqlite_dbs")

    rows = []
    for json_path in sorted(json_dir.glob("*.json")):
        record = load_json_metrics(json_path)
        sqlite_path = sqlite_dir / f"{json_path.stem}.sqlite"
        record.update(load_nvtx_metrics(sqlite_path))
        rows.append(record)

    if not rows:
        print(f"No JSON files found in {json_dir}")
        return

    df = pd.DataFrame(rows)

    for col in ["prefill_latency_ms", "decode_latency_ms", "ttft_ms"]:
        if col not in df.columns:
            df[col] = None

    df = enrich_with_baseline(df)

    df = df.sort_values(["cp_size", "seq_len", "rotate_method", "method", "name"])

    main_cols = [
        "method",
        "hybrid_method",
        "scorer",
        "compression_ratio",
        "leverage_type",
        "keep_ratio",
        "scaling_mode",
        "seq_len",
        "cp_size",
        "rotate_method",
        "load_balance",
        "prefill_latency_ms",
        "decode_latency_ms",
        "ttft_ms",
        "PREFILL_E2E_count",
        "PREFILL_E2E_ms",
        "PREFILL_FWD_count",
        "PREFILL_FWD_ms",
        "DECODE_FWD_count",
        "DECODE_FWD_ms",
        "TTFT_E2E_count",
        "TTFT_E2E_ms",
        "CP_COMM_ALLGATHER_count",
        "CP_COMM_ALLGATHER_ms",
        "CP_COMM_ALLTOALL_count",
        "CP_COMM_ALLTOALL_ms",
        "COMM_REPLACEMENT_count",
        "COMM_REPLACEMENT_ms",
        "baseline_prefill_latency_ms",
        "baseline_decode_latency_ms",
        "baseline_ttft_ms",
        "delta_prefill_ms",
        "delta_decode_ms",
        "delta_ttft_ms",
        "name",
    ]
    for col in main_cols:
        if col not in df.columns:
            df[col] = None
    df_main = df[main_cols]
    df_main.to_csv(args.out_csv, index=False)
    print(f"Saved: {args.out_csv}")

    delta_cols = [
        "method",
        "hybrid_method",
        "scorer",
        "compression_ratio",
        "leverage_type",
        "keep_ratio",
        "scaling_mode",
        "seq_len",
        "cp_size",
        "rotate_method",
        "load_balance",
        "prefill_latency_ms",
        "decode_latency_ms",
        "ttft_ms",
        "baseline_prefill_latency_ms",
        "baseline_decode_latency_ms",
        "baseline_ttft_ms",
        "delta_prefill_ms",
        "delta_decode_ms",
        "delta_ttft_ms",
        "delta_prefill_pct",
        "delta_decode_pct",
        "delta_ttft_pct",
        "PREFILL_E2E_ms",
        "PREFILL_FWD_ms",
        "DECODE_FWD_ms",
        "TTFT_E2E_ms",
        "CP_COMM_ALLGATHER_ms",
        "CP_COMM_ALLTOALL_ms",
        "COMM_REPLACEMENT_ms",
        "baseline_PREFILL_E2E_ms",
        "baseline_PREFILL_FWD_ms",
        "baseline_DECODE_FWD_ms",
        "baseline_TTFT_E2E_ms",
        "baseline_CP_COMM_ALLGATHER_ms",
        "baseline_CP_COMM_ALLTOALL_ms",
        "baseline_COMM_REPLACEMENT_ms",
        "delta_PREFILL_E2E_ms",
        "delta_PREFILL_E2E_ms_pct",
        "delta_PREFILL_FWD_ms",
        "delta_PREFILL_FWD_ms_pct",
        "delta_DECODE_FWD_ms",
        "delta_DECODE_FWD_ms_pct",
        "delta_TTFT_E2E_ms",
        "delta_TTFT_E2E_ms_pct",
        "delta_CP_COMM_ALLGATHER_ms",
        "delta_CP_COMM_ALLGATHER_ms_pct",
        "delta_CP_COMM_ALLTOALL_ms",
        "delta_CP_COMM_ALLTOALL_ms_pct",
        "delta_COMM_REPLACEMENT_ms",
        "delta_COMM_REPLACEMENT_ms_pct",
        "name",
    ]
    for col in delta_cols:
        if col not in df.columns:
            df[col] = None
    df_delta = df[delta_cols]
    df_delta.to_csv(args.out_delta_csv, index=False)
    print(f"Saved: {args.out_delta_csv}")

    compare_cols = [
        "method",
        "hybrid_method",
        "keep_ratio",
        "scaling_mode",
        "seq_len",
        "cp_size",
        "rotate_method",
        "delta_prefill_pct",
        "delta_decode_pct",
        "delta_ttft_pct",
        "delta_PREFILL_E2E_ms_pct",
        "delta_PREFILL_FWD_ms_pct",
        "delta_DECODE_FWD_ms_pct",
        "delta_TTFT_E2E_ms_pct",
        "PREFILL_E2E_ms",
        "PREFILL_FWD_ms",
        "TTFT_E2E_ms",
        "CP_COMM_ALLGATHER_ms",
        "CP_COMM_ALLTOALL_ms",
        "name",
    ]
    for col in compare_cols:
        if col not in df.columns:
            df[col] = None
    df_compare = df[compare_cols]
    df_compare.to_csv(args.out_compare_csv, index=False)
    print(f"Saved: {args.out_compare_csv}")


if __name__ == "__main__":
    main()
