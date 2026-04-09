#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path


def _norm_text(value):
    text = str(value or "").strip()
    return text.rstrip("_")


METHOD_PRIORITY = {
    "baseline": 1,
    "baselinenolb": 2,
    "quant-local": 2,
    "evict-kr0.7": 3,
    "evict-kr0.8": 4,
    "evict-kr0.9": 5,
    "knorm-cr0.3": 6,
    "knorm-cr0.5": 7,
    "cur-kv_product-cr0.3": 8,
    "cur-kv_product-cr0.5": 9,
    "cur-key-cr0.5": 10,
    "cur-value-cr0.5": 11,
    "lagkv-cr0.3": 12,
    "lagkv-cr0.5": 13,
    "recomp": 14,
    "quant-evict": 15,
    "quant-recomp": 16,
    "evict-recomp": 17,
    "all-three": 18,
}


def build_method_label(row):
    method = row.get("method", "")
    lb = str(row.get("load_balance", "")).lower()
    if method == "baseline" and lb == "false":
        return "baselinenolb"
    if method == "lagkv_press":
        cr = row.get("compression_ratio")
        return f"lagkv-cr{cr}" if cr else "lagkv"
    if method == "knorm_press":
        cr = row.get("compression_ratio")
        return f"knorm-cr{cr}" if cr else "knorm"
    if method == "cur_press":
        cr = row.get("compression_ratio")
        lt = _norm_text(row.get("leverage_type") or "kv_product")
        return f"cur-{lt}-cr{cr}" if cr else f"cur-{lt}"
    if method == "cur_press_key":
        cr = row.get("compression_ratio")
        return f"cur-key-cr{cr}" if cr else "cur-key"
    if method == "cur_press_value":
        cr = row.get("compression_ratio")
        return f"cur-value-cr{cr}" if cr else "cur-value"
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
    if name.startswith("baselinenolb"):
        method = "baseline"
    elif name.startswith("lagkv"):
        kr_match = re.search(r"compression_ratio_([\d.]+)", name)
        method = f"lagkv-cr{kr_match.group(1)}" if kr_match else "lagkv"
    elif name.startswith("knorm"):
        kr_match = re.search(r"compression_ratio_([\d.]+)", name)
        method = f"knorm-cr{kr_match.group(1)}" if kr_match else "knorm"
    elif name.startswith("cur-key"):
        kr_match = re.search(r"compression_ratio_([\d.]+)", name)
        method = f"cur-key-cr{kr_match.group(1)}" if kr_match else "cur-key"
    elif name.startswith("cur-value"):
        kr_match = re.search(r"compression_ratio_([\d.]+)", name)
        method = f"cur-value-cr{kr_match.group(1)}" if kr_match else "cur-value"
    elif name.startswith("cur"):
        kr_match = re.search(r"compression_ratio_([\d.]+)", name)
        lt_match = re.search(r"leverage_type_([A-Za-z0-9_]+)", name)
        lt = lt_match.group(1) if lt_match else "kv_product"
        method = f"cur-{lt}-cr{kr_match.group(1)}" if kr_match else f"cur-{lt}"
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
    baseline_by_key = {}
    for r in rows:
        method_label = build_method_label(r)
        if method_label != "baselinenolb":
            continue
        key = (r.get("cp_size"), r.get("seq_len"), r.get("rotate_method"))
        baseline_by_key[key] = r.get(metric_col)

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
        if is_oom:
            baseline_val = ""
        else:
            baseline_val = r.get(baseline_col)
            if baseline_val in ("", None) or str(baseline_val).lower() == "nan":
                key = (r.get("cp_size"), r.get("seq_len"), r.get("rotate_method"))
                baseline_val = baseline_by_key.get(key, "")

        trend = "" if is_oom else trend_label(r.get(metric_col), baseline_val)
        if is_oom:
            delta_pct = ""
        else:
            raw_delta_pct = r.get(delta_pct_col)
            if raw_delta_pct in ("", None) or str(raw_delta_pct).lower() == "nan":
                try:
                    metric_f = float(r.get(metric_col))
                    base_f = float(baseline_val)
                    raw_delta_pct = ((metric_f - base_f) / base_f) * 100.0 if base_f != 0 else ""
                except Exception:
                    raw_delta_pct = ""
            delta_pct = format_pct(raw_delta_pct)
        out_rows.append(
            {
                "cp_size": r.get("cp_size"),
                "seq_len": r.get("seq_len"),
                "rotate_method": r.get("rotate_method"),
                "method": build_method_label(r),
                metric_col: "OOM" if is_oom else r.get(metric_col),
                baseline_col: baseline_val,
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
    script_dir = Path(__file__).resolve().parent
    gqa_dir = script_dir
    p.add_argument(
        "--delta_csv",
        type=Path,
        default=gqa_dir / "summary_prefill_compress_deltas.csv",
    )
    p.add_argument(
        "--oom_file",
        type=Path,
        default=gqa_dir / "logs" / "oom_failures.txt",
    )
    p.add_argument(
        "--out_prefill",
        type=Path,
        default=gqa_dir / "table_wall_prefill_compress.csv",
    )
    p.add_argument(
        "--out_ttft",
        type=Path,
        default=gqa_dir / "table_wall_ttft_compress.csv",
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
                "load_balance": "false" if name.startswith("baselinenolb") else "",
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
