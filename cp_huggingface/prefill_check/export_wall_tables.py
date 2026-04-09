#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path


METHOD_PRIORITY = {
    "baseline": 1,
    "quant-local": 2,
    "evict-kr0.7": 3,
    "evict-kr0.8": 4,
    "evict-kr0.9": 5,
    "recomp": 6,
    "quant-evict": 7,
    "quant-recomp": 8,
    "evict-recomp": 9,
    "all-three": 10,
}


def build_method_label(row):
    method = row.get("method", "")
    if method == "hybrid":
        return row.get("hybrid_method") or "hybrid"
    if method == "quant":
        mode = row.get("scaling_mode")
        return f"quant-{mode}" if mode else "quant"
    if method == "eviction":
        kr = row.get("keep_ratio")
        return f"evict-kr{kr}" if kr else "evict"
    if method == "recomputation":
        return "recomp"
    return method


def parse_oom_name(name: str) -> dict:
    cp_match = re.search(r"(?:^|_)cp(\d+)(?:_|$)", name)
    seq_match = re.search(r"(?:^|_)seq(\d+)(?:_|$)", name)
    rotate_match = re.search(r"_--rotate_(allgather|alltoall)", name)
    cp_size = cp_match.group(1) if cp_match else ""
    seq_len = seq_match.group(1) if seq_match else ""
    rotate_method = rotate_match.group(1) if rotate_match else ""

    method = "unknown"
    if name.startswith("hybrid-"):
        if "all-three" in name:
            method = "all-three"
        elif "quant-evict" in name:
            method = "quant-evict"
        elif "quant-recomp" in name:
            method = "quant-recomp"
        elif "evict-recomp" in name:
            method = "evict-recomp"
        else:
            method = "hybrid"
    elif name.startswith("baseline"):
        method = "baseline"
    elif name.startswith("quant"):
        if "scaling_mode_global" in name:
            method = "quant-global"
        elif "scaling_mode_local" in name:
            method = "quant-local"
        else:
            method = "quant"
    elif name.startswith("evict"):
        kr_match = re.search(r"keep_ratio_([\d.]+)", name)
        if kr_match:
            method = f"evict-kr{kr_match.group(1)}"
        else:
            method = "evict"
    elif name.startswith("recomp"):
        method = "recomp"

    return {
        "cp_size": cp_size,
        "seq_len": seq_len,
        "rotate_method": rotate_method,
        "method": method,
        "name": name,
    }


def _to_int(v):
    try:
        return int(v)
    except Exception:
        return 10**9


def trend_label(val, base):
    try:
        v = float(val)
        b = float(base)
    except Exception:
        return ""
    if v < b:
        return "reduced"
    if v > b:
        return "increased"
    return "same"


def format_pct(val):
    try:
        v = float(val)
    except Exception:
        return ""
    return f"{v:.1f}%"


def export_table(rows, metric_col, baseline_col, delta_pct_col, out_csv):
    out_rows = []
    for r in rows:
        parsed = None
        if r.get("status") == "OOM" or not r.get("cp_size") or not r.get("seq_len") or not r.get("rotate_method"):
            parsed = parse_oom_name(r.get("name", ""))
        if parsed:
            if not r.get("cp_size"):
                r["cp_size"] = parsed.get("cp_size", "")
            if not r.get("seq_len"):
                r["seq_len"] = parsed.get("seq_len", "")
            if not r.get("rotate_method"):
                r["rotate_method"] = parsed.get("rotate_method", "")
            if not r.get("method"):
                r["method"] = parsed.get("method", "")
        is_oom = r.get("status") == "OOM"
        trend = "" if is_oom else trend_label(r.get(metric_col), r.get(baseline_col))
        delta_pct = "" if is_oom else format_pct(r.get(delta_pct_col))
        out_rows.append(
            {
                "cp_size": r.get("cp_size"),
                "seq_len": r.get("seq_len"),
                "rotate_method": r.get("rotate_method"),
                "method": build_method_label(r),
                metric_col: "OOM" if is_oom else r.get(metric_col),
                baseline_col: "" if is_oom else r.get(baseline_col),
                delta_pct_col: delta_pct,
                "trend": trend,
                "status": r.get("status", ""),
            }
        )

    def _sort_key(r):
        method = r.get("method", "")
        return (
            _to_int(r.get("cp_size")),
            _to_int(r.get("seq_len")),
            r.get("rotate_method", ""),
            METHOD_PRIORITY.get(method, 999),
        )

    out_rows.sort(key=_sort_key)
    fieldnames = [
        "cp_size",
        "seq_len",
        "rotate_method",
        "method",
        metric_col,
        baseline_col,
        delta_pct_col,
        "trend",
        "status",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--delta_csv",
        type=Path,
        default=Path(
            "/data/mhkim/cp_huggingface/prefill_check/prefill_check_0113/summary_prefill_0113_deltas.csv"
        ),
    )
    p.add_argument(
        "--oom_file",
        type=Path,
        default=Path(
            "/data/mhkim/cp_huggingface/prefill_check/prefill_check_0113/logs_prefill_minimal/oom_failures.txt"
        ),
    )
    p.add_argument(
        "--out_prefill",
        type=Path,
        default=Path(
            "/data/mhkim/cp_huggingface/prefill_check/prefill_check_0113/table_wall_prefill.csv"
        ),
    )
    p.add_argument(
        "--out_ttft",
        type=Path,
        default=Path(
            "/data/mhkim/cp_huggingface/prefill_check/prefill_check_0113/table_wall_ttft.csv"
        ),
    )
    args = p.parse_args()

    oom_names = set()
    if args.oom_file.exists():
        with open(args.oom_file, "r") as f:
            oom_names = {line.strip() for line in f if line.strip()}

    with open(args.delta_csv, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for r in rows:
        name = r.get("name", "")
        if name in oom_names:
            r["status"] = "OOM"

    existing_names = {r.get("name", "") for r in rows}
    for name in sorted(oom_names):
        if name in existing_names:
            continue
        parsed = parse_oom_name(name)
        rows.append(
            {
                "cp_size": parsed["cp_size"],
                "seq_len": parsed["seq_len"],
                "rotate_method": parsed["rotate_method"],
                "method": parsed["method"],
                "status": "OOM",
                "name": name,
            }
        )

    export_table(
        rows,
        "prefill_latency_ms",
        "baseline_prefill_latency_ms",
        "delta_prefill_pct",
        args.out_prefill,
    )
    export_table(
        rows,
        "ttft_ms",
        "baseline_ttft_ms",
        "delta_ttft_pct",
        args.out_ttft,
    )
    print(f"Saved: {args.out_prefill}")
    print(f"Saved: {args.out_ttft}")


if __name__ == "__main__":
    main()
