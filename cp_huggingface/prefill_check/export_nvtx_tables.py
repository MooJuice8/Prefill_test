#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path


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


def improvement_pct(val, base):
    try:
        v = float(val)
        b = float(base)
    except Exception:
        return ""
    if b == 0:
        return ""
    delta = (v - b) / b * 100.0
    return f"{delta:.1f}%"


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


def export_table(rows, metric_col, baseline_col, out_csv):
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
        metric_val = "OOM" if is_oom else r.get(metric_col)
        baseline_val = "" if is_oom else r.get(baseline_col)
        improvement = "" if is_oom else improvement_pct(r.get(metric_col), r.get(baseline_col))
        trend = "" if is_oom else trend_label(r.get(metric_col), r.get(baseline_col))
        out_rows.append(
            {
                "cp_size": r.get("cp_size"),
                "seq_len": r.get("seq_len"),
                "rotate_method": r.get("rotate_method"),
                "method": build_method_label(r),
                metric_col: metric_val,
                baseline_col: baseline_val,
                "improvement_pct": improvement,
                "trend": trend,
                "status": r.get("status", ""),
            }
        )
    fieldnames = [
        "cp_size",
        "seq_len",
        "rotate_method",
        "method",
        metric_col,
        baseline_col,
        "improvement_pct",
        "trend",
        "status",
    ]
    def _to_int(v):
        try:
            return int(v)
        except Exception:
            return 10**9
    method_priority = {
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
    def _sort_key(r):
        method = r.get("method", "")
        return (
            _to_int(r.get("cp_size")),
            _to_int(r.get("seq_len")),
            r.get("rotate_method", ""),
            method_priority.get(method, 999),
            r.get("name", ""),
        )
    out_rows.sort(key=_sort_key)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)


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
        "--out_ttft",
        type=Path,
        default=Path(
            "/data/mhkim/cp_huggingface/prefill_check/prefill_check_0113/table_nvtx_ttft_e2e.csv"
        ),
    )
    p.add_argument(
        "--out_prefill",
        type=Path,
        default=Path(
            "/data/mhkim/cp_huggingface/prefill_check/prefill_check_0113/table_nvtx_prefill_e2e.csv"
        ),
    )
    p.add_argument(
        "--oom_file",
        type=Path,
        default=Path(
            "/data/mhkim/cp_huggingface/prefill_check/prefill_check_0113/logs_prefill_minimal/oom_failures.txt"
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

    export_table(rows, "TTFT_E2E_ms", "baseline_TTFT_E2E_ms", args.out_ttft)
    export_table(rows, "PREFILL_E2E_ms", "baseline_PREFILL_E2E_ms", args.out_prefill)
    print(f"Saved: {args.out_ttft}")
    print(f"Saved: {args.out_prefill}")


if __name__ == "__main__":
    main()
