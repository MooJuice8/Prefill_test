#!/usr/bin/env python3
"""
Extract comm/compute union times from NSys SQLite profiles and compare vs baseline.

All comm/compute exposure is computed from unioned intervals on the same GPU,
to keep it consistent with overlap math.
"""
import csv
import re
import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SQLITE_DIR = BASE_DIR / "sqlite_dbs"
OUTPUT = BASE_DIR / "comm_compute_compare_0113.csv"
NVTX_SUMMARY = BASE_DIR / "summary_prefill_compress.csv"


def parse_meta_from_file(name: str):
    cp_match = re.search(r"cp(\d+)", name)
    seq_match = re.search(r"seq(\d+)", name)
    rotate_match = re.search(r"--rotate_(allgather|alltoall)", name)
    cp_size = int(cp_match.group(1)) if cp_match else None
    seq_len = int(seq_match.group(1)) if seq_match else None
    rotate = rotate_match.group(1) if rotate_match else None
    return cp_size, seq_len, rotate


def parse_method_from_file(name: str) -> str:
    if name.startswith("baselinenolb"):
        return "baselinenolb"
    if "hybrid" in name:
        if "all-three" in name:
            return "hybrid-all-three"
        if "quant-evict" in name:
            return "hybrid-quant-evict"
        if "quant-recomp" in name:
            return "hybrid-quant-recomp"
        if "evict-recomp" in name:
            return "hybrid-evict-recomp"
        return "hybrid"
    if name.startswith("baseline"):
        return "baseline"
    if name.startswith("lagkv"):
        return "lagkv_press"
    if name.startswith("knorm"):
        return "knorm_press"
    if name.startswith("cur-key"):
        return "cur_press_key"
    if name.startswith("cur-value"):
        return "cur_press_value"
    if name.startswith("cur"):
        return "cur_press"
    if name.startswith("quant"):
        return "quant"
    if name.startswith("evict"):
        return "evict"
    if name.startswith("recomp"):
        return "recomp"
    if name.startswith("merge-simple"):
        return "merge_simple"
    if name.startswith("merge"):
        return "merge"
    return "unknown"


def get_prefill_range(conn):
    rows = conn.execute(
        """
        SELECT start/1e9 AS start_s, end/1e9 AS end_s
        FROM NVTX_EVENTS
        WHERE text = 'PREFILL_E2E'
        ORDER BY start ASC
        """
    ).fetchall()
    if len(rows) >= 4:
        return rows[3][0], rows[3][1]
    if rows:
        return rows[0][0], rows[0][1]
    return None, None


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x[0])
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        last = merged[-1]
        if start <= last[1]:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def overlap_duration(a_intervals, b_intervals):
    i = j = 0
    total = 0.0
    while i < len(a_intervals) and j < len(b_intervals):
        a_start, a_end = a_intervals[i]
        b_start, b_end = b_intervals[j]
        start = max(a_start, b_start)
        end = min(a_end, b_end)
        if start < end:
            total += end - start
        if a_end <= b_end:
            i += 1
        else:
            j += 1
    return total


def get_times(sqlite_path: Path):
    conn = sqlite3.connect(str(sqlite_path))
    try:
        start_s, end_s = get_prefill_range(conn)
        if start_s is None:
            return None

        kernel_name_expr = """
            COALESCE(NULLIF(d.value,''), NULLIF(s.value,''), m.value)
        """
        query = f"""
        SELECT
            k.deviceId,
            {kernel_name_expr} AS kernel_name,
            k.start/1e9 AS start_s,
            k.end/1e9 AS end_s
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        LEFT JOIN StringIds d ON k.demangledName = d.id
        LEFT JOIN StringIds s ON k.shortName     = s.id
        LEFT JOIN StringIds m ON k.mangledName   = m.id
        WHERE k.start/1e9 >= ?
          AND k.end/1e9 <= ?
          AND {kernel_name_expr} IS NOT NULL
        """
        rows = conn.execute(query, (start_s, end_s)).fetchall()
        if not rows:
            return None

        comm_intervals = {}
        compute_intervals = {}
        for device_id, name, k_start, k_end in rows:
            if not name or k_start is None or k_end is None:
                continue
            n = name.lower()
            if "nccl" in n or "allgather" in n or "sendrecv" in n:
                comm_intervals.setdefault(device_id, []).append((k_start, k_end))
                continue
            if (
                "flash" in n
                or "fused_attn" in n
                or "scaled_dot_product" in n
                or ("gemm" in n and ("bf16" in n or "cutlass" in n or "ampere" in n))
                or "elementwise" in n
                or "vectorized" in n
                or "unrolled" in n
                or "copy" in n
                or "catarray" in n
            ):
                compute_intervals.setdefault(device_id, []).append((k_start, k_end))

        comm_union_s = 0.0
        compute_union_s = 0.0
        overlap_incl_s = 0.0
        comm_exposed_by_device = {}
        compute_exposed_by_device = {}
        for device_id in set(comm_intervals) | set(compute_intervals):
            comm_union = merge_intervals(comm_intervals.get(device_id, []))
            compute_union = merge_intervals(compute_intervals.get(device_id, []))
            comm_total = sum(e - s for s, e in comm_union)
            compute_total = sum(e - s for s, e in compute_union)
            overlap = overlap_duration(comm_union, compute_union)
            comm_union_s += comm_total
            compute_union_s += compute_total
            overlap_incl_s += overlap
            comm_exposed_by_device[device_id] = max(comm_total - overlap, 0.0)
            compute_exposed_by_device[device_id] = max(compute_total - overlap, 0.0)

        def stats(values):
            if not values:
                return 0.0, 0.0
            vals = list(values)
            return max(vals), sum(vals) / len(vals)

        comm_exposed_max, comm_exposed_avg = stats(comm_exposed_by_device.values())
        compute_exposed_max, compute_exposed_avg = stats(compute_exposed_by_device.values())

        return (
            comm_union_s,
            compute_union_s,
            overlap_incl_s,
            comm_exposed_max,
            comm_exposed_avg,
            compute_exposed_max,
            compute_exposed_avg,
        )
    finally:
        conn.close()


def main():
    sqlite_files = sorted(SQLITE_DIR.glob("*.sqlite"))
    if not sqlite_files:
        print(f"No SQLite files found in {SQLITE_DIR}")
        return
    if not NVTX_SUMMARY.exists():
        print(f"Missing NVTX summary file: {NVTX_SUMMARY}")
        return

    records = []
    for path in sqlite_files:
        name = path.stem
        cp_size, seq_len, rotate = parse_meta_from_file(name)
        if cp_size is None or seq_len is None or rotate is None:
            continue
        method = parse_method_from_file(name)
        times = get_times(path)
        if times is None:
            continue
        (
            comm_s,
            compute_s,
            overlap_incl_s,
            comm_exposed_max_s,
            comm_exposed_avg_s,
            compute_exposed_max_s,
            compute_exposed_avg_s,
        ) = times
        records.append(
            {
                "file": path.name,
                "method": method,
                "cp_size": cp_size,
                "seq_len": seq_len,
                "rotate_method": rotate,
                "comm_time_s": comm_s,
                "compute_time_s": compute_s,
                "overlap_inclusive_s": overlap_incl_s,
                "comm_exposed_max_s": comm_exposed_max_s,
                "comm_exposed_avg_s": comm_exposed_avg_s,
                "compute_exposed_max_s": compute_exposed_max_s,
                "compute_exposed_avg_s": compute_exposed_avg_s,
            }
        )

    # Load NVTX PREFILL_E2E_ms per run name
    nvtx_prefill_ms = {}
    with NVTX_SUMMARY.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("name")
            if not name:
                continue
            try:
                prefill_ms = float(row.get("PREFILL_E2E_ms") or 0.0)
            except Exception:
                prefill_ms = 0.0
            nvtx_prefill_ms[name] = prefill_ms

    # Index baselines by (cp_size, seq_len, rotate_method)
    baseline = {}
    for r in records:
        if r["method"] == "baseline":
            key = (r["cp_size"], r["seq_len"], r["rotate_method"])
            baseline[key] = r

    out_rows = []
    for r in records:
        key = (r["cp_size"], r["seq_len"], r["rotate_method"])
        base = baseline.get(key)
        if base:
            comm_red_s = base["comm_time_s"] - r["comm_time_s"]
            comm_red_pct = (comm_red_s / base["comm_time_s"] * 100.0) if base["comm_time_s"] > 0 else ""
            comp_inc_s = r["compute_time_s"] - base["compute_time_s"]
            comp_inc_pct = (comp_inc_s / base["compute_time_s"] * 100.0) if base["compute_time_s"] > 0 else ""
            base_comm = base["comm_time_s"]
            base_comp = base["compute_time_s"]
            base_overlap = base.get("overlap_inclusive_s", 0.0)
            base_comm_exposed_max = base.get("comm_exposed_max_s", 0.0)
            base_comm_exposed_avg = base.get("comm_exposed_avg_s", 0.0)
            base_compute_exposed_max = base.get("compute_exposed_max_s", 0.0)
            base_compute_exposed_avg = base.get("compute_exposed_avg_s", 0.0)
        else:
            comm_red_s = comm_red_pct = comp_inc_s = comp_inc_pct = ""
            base_comm = base_comp = ""
            base_overlap = 0.0
            base_comm_exposed_max = base_comm_exposed_avg = ""
            base_compute_exposed_max = base_compute_exposed_avg = ""

        overlap_incl_s = r.get("overlap_inclusive_s", 0.0)
        comm_exposed_s = max(r["comm_time_s"] - overlap_incl_s, 0.0)
        compute_exposed_s = max(r["compute_time_s"] - overlap_incl_s, 0.0)
        baseline_comm_exposed_s = max(base_comm - base_overlap, 0.0) if base_comm != "" else ""
        baseline_compute_exposed_s = max(base_comp - base_overlap, 0.0) if base_comp != "" else ""
        comm_exposed_overhead_s = (
            baseline_comm_exposed_s - comm_exposed_s
            if baseline_comm_exposed_s != ""
            else ""
        )
        compute_exposed_overhead_s = (
            compute_exposed_s - baseline_compute_exposed_s
            if baseline_compute_exposed_s != ""
            else ""
        )
        comm_exposed_overhead_pct = (
            (comm_exposed_overhead_s / baseline_comm_exposed_s) * 100.0
            if baseline_comm_exposed_s not in ("", 0.0)
            else ""
        )
        compute_exposed_overhead_pct = (
            (compute_exposed_overhead_s / baseline_compute_exposed_s) * 100.0
            if baseline_compute_exposed_s not in ("", 0.0)
            else ""
        )
        comm_exposed_max_reduction_s = (
            (base_comm_exposed_max - r["comm_exposed_max_s"])
            if base_comm_exposed_max != ""
            else ""
        )
        comm_exposed_max_reduction_pct = (
            (comm_exposed_max_reduction_s / base_comm_exposed_max) * 100.0
            if base_comm_exposed_max not in ("", 0.0)
            else ""
        )
        comm_exposed_avg_reduction_s = (
            (base_comm_exposed_avg - r["comm_exposed_avg_s"])
            if base_comm_exposed_avg != ""
            else ""
        )
        comm_exposed_avg_reduction_pct = (
            (comm_exposed_avg_reduction_s / base_comm_exposed_avg) * 100.0
            if base_comm_exposed_avg not in ("", 0.0)
            else ""
        )
        compute_exposed_max_increase_s = (
            (r["compute_exposed_max_s"] - base_compute_exposed_max)
            if base_compute_exposed_max != ""
            else ""
        )
        compute_exposed_max_increase_pct = (
            (compute_exposed_max_increase_s / base_compute_exposed_max) * 100.0
            if base_compute_exposed_max not in ("", 0.0)
            else ""
        )
        compute_exposed_avg_increase_s = (
            (r["compute_exposed_avg_s"] - base_compute_exposed_avg)
            if base_compute_exposed_avg != ""
            else ""
        )
        compute_exposed_avg_increase_pct = (
            (compute_exposed_avg_increase_s / base_compute_exposed_avg) * 100.0
            if base_compute_exposed_avg not in ("", 0.0)
            else ""
        )

        run_name = r["file"].replace(".sqlite", "")
        prefill_ms = nvtx_prefill_ms.get(run_name, 0.0)
        comm_exposed_pct_prefill = (
            (comm_exposed_s * 1000.0 / prefill_ms) * 100.0 if prefill_ms > 0 else ""
        )
        compute_exposed_pct_prefill = (
            (compute_exposed_s * 1000.0 / prefill_ms) * 100.0 if prefill_ms > 0 else ""
        )
        comm_exposed_max_pct_prefill = (
            (r["comm_exposed_max_s"] * 1000.0 / prefill_ms) * 100.0 if prefill_ms > 0 else ""
        )
        comm_exposed_avg_pct_prefill = (
            (r["comm_exposed_avg_s"] * 1000.0 / prefill_ms) * 100.0 if prefill_ms > 0 else ""
        )
        compute_exposed_max_pct_prefill = (
            (r["compute_exposed_max_s"] * 1000.0 / prefill_ms) * 100.0 if prefill_ms > 0 else ""
        )
        compute_exposed_avg_pct_prefill = (
            (r["compute_exposed_avg_s"] * 1000.0 / prefill_ms) * 100.0 if prefill_ms > 0 else ""
        )
        baseline_run_name = base["file"].replace(".sqlite", "") if base else ""
        baseline_prefill_ms = nvtx_prefill_ms.get(baseline_run_name, 0.0) if baseline_run_name else 0.0
        baseline_comm_exposed_pct_prefill = (
            (baseline_comm_exposed_s * 1000.0 / baseline_prefill_ms) * 100.0
            if baseline_prefill_ms > 0 and baseline_comm_exposed_s != ""
            else ""
        )
        baseline_compute_exposed_pct_prefill = (
            (baseline_compute_exposed_s * 1000.0 / baseline_prefill_ms) * 100.0
            if baseline_prefill_ms > 0 and baseline_compute_exposed_s != ""
            else ""
        )
        baseline_comm_exposed_max_pct_prefill = (
            (base_comm_exposed_max * 1000.0 / baseline_prefill_ms) * 100.0
            if baseline_prefill_ms > 0 and base_comm_exposed_max != ""
            else ""
        )
        baseline_comm_exposed_avg_pct_prefill = (
            (base_comm_exposed_avg * 1000.0 / baseline_prefill_ms) * 100.0
            if baseline_prefill_ms > 0 and base_comm_exposed_avg != ""
            else ""
        )
        baseline_compute_exposed_max_pct_prefill = (
            (base_compute_exposed_max * 1000.0 / baseline_prefill_ms) * 100.0
            if baseline_prefill_ms > 0 and base_compute_exposed_max != ""
            else ""
        )
        baseline_compute_exposed_avg_pct_prefill = (
            (base_compute_exposed_avg * 1000.0 / baseline_prefill_ms) * 100.0
            if baseline_prefill_ms > 0 and base_compute_exposed_avg != ""
            else ""
        )
        comm_exposed_max_pct_of_prefill_delta = (
            (comm_exposed_max_pct_prefill - baseline_comm_exposed_max_pct_prefill)
            if baseline_comm_exposed_max_pct_prefill != ""
            else ""
        )
        comm_exposed_avg_pct_of_prefill_delta = (
            (comm_exposed_avg_pct_prefill - baseline_comm_exposed_avg_pct_prefill)
            if baseline_comm_exposed_avg_pct_prefill != ""
            else ""
        )
        compute_exposed_max_pct_of_prefill_delta = (
            (compute_exposed_max_pct_prefill - baseline_compute_exposed_max_pct_prefill)
            if baseline_compute_exposed_max_pct_prefill != ""
            else ""
        )
        compute_exposed_avg_pct_of_prefill_delta = (
            (compute_exposed_avg_pct_prefill - baseline_compute_exposed_avg_pct_prefill)
            if baseline_compute_exposed_avg_pct_prefill != ""
            else ""
        )

        out_rows.append(
            {
                **r,
                "baseline_comm_time_s": base_comm,
                "baseline_compute_time_s": base_comp,
                "comm_reduction_s": comm_red_s,
                "comm_reduction_pct": comm_red_pct,
                "compute_increase_s": comp_inc_s,
                "compute_increase_pct": comp_inc_pct,
                "overlap_inclusive_s": overlap_incl_s,
                "comm_exposed_s": comm_exposed_s,
                "compute_exposed_s": compute_exposed_s,
                "comm_exposed_max_s": r["comm_exposed_max_s"],
                "comm_exposed_avg_s": r["comm_exposed_avg_s"],
                "compute_exposed_max_s": r["compute_exposed_max_s"],
                "compute_exposed_avg_s": r["compute_exposed_avg_s"],
                "baseline_comm_exposed_s": baseline_comm_exposed_s,
                "baseline_compute_exposed_s": baseline_compute_exposed_s,
                "baseline_comm_exposed_max_s": base_comm_exposed_max,
                "baseline_comm_exposed_avg_s": base_comm_exposed_avg,
                "baseline_compute_exposed_max_s": base_compute_exposed_max,
                "baseline_compute_exposed_avg_s": base_compute_exposed_avg,
                "comm_exposed_reduction_s": comm_exposed_overhead_s,
                "compute_exposed_increase_s": compute_exposed_overhead_s,
                "comm_exposed_reduction_pct": comm_exposed_overhead_pct,
                "compute_exposed_increase_pct": compute_exposed_overhead_pct,
                "comm_exposed_max_reduction_s": comm_exposed_max_reduction_s,
                "comm_exposed_max_reduction_pct": comm_exposed_max_reduction_pct,
                "comm_exposed_avg_reduction_s": comm_exposed_avg_reduction_s,
                "comm_exposed_avg_reduction_pct": comm_exposed_avg_reduction_pct,
                "compute_exposed_max_increase_s": compute_exposed_max_increase_s,
                "compute_exposed_max_increase_pct": compute_exposed_max_increase_pct,
                "compute_exposed_avg_increase_s": compute_exposed_avg_increase_s,
                "compute_exposed_avg_increase_pct": compute_exposed_avg_increase_pct,
                "comm_exposed_pct_of_prefill": comm_exposed_pct_prefill,
                "compute_exposed_pct_of_prefill": compute_exposed_pct_prefill,
                "comm_exposed_max_pct_of_prefill": comm_exposed_max_pct_prefill,
                "comm_exposed_avg_pct_of_prefill": comm_exposed_avg_pct_prefill,
                "compute_exposed_max_pct_of_prefill": compute_exposed_max_pct_prefill,
                "compute_exposed_avg_pct_of_prefill": compute_exposed_avg_pct_prefill,
                "baseline_comm_exposed_pct_of_prefill": baseline_comm_exposed_pct_prefill,
                "baseline_compute_exposed_pct_of_prefill": baseline_compute_exposed_pct_prefill,
                "baseline_comm_exposed_max_pct_of_prefill": baseline_comm_exposed_max_pct_prefill,
                "baseline_comm_exposed_avg_pct_of_prefill": baseline_comm_exposed_avg_pct_prefill,
                "baseline_compute_exposed_max_pct_of_prefill": baseline_compute_exposed_max_pct_prefill,
                "baseline_compute_exposed_avg_pct_of_prefill": baseline_compute_exposed_avg_pct_prefill,
                "comm_exposed_max_pct_of_prefill_delta": comm_exposed_max_pct_of_prefill_delta,
                "comm_exposed_avg_pct_of_prefill_delta": comm_exposed_avg_pct_of_prefill_delta,
                "compute_exposed_max_pct_of_prefill_delta": compute_exposed_max_pct_of_prefill_delta,
                "compute_exposed_avg_pct_of_prefill_delta": compute_exposed_avg_pct_of_prefill_delta,
            }
        )

    fieldnames = [
        "file",
        "method",
        "cp_size",
        "seq_len",
        "rotate_method",
        "comm_time_s",
        "compute_time_s",
        "baseline_comm_time_s",
        "baseline_compute_time_s",
        "comm_reduction_s",
        "comm_reduction_pct",
        "compute_increase_s",
        "compute_increase_pct",
        "overlap_inclusive_s",
        "comm_exposed_s",
        "compute_exposed_s",
        "comm_exposed_max_s",
        "comm_exposed_avg_s",
        "compute_exposed_max_s",
        "compute_exposed_avg_s",
        "baseline_comm_exposed_s",
        "baseline_compute_exposed_s",
        "baseline_comm_exposed_max_s",
        "baseline_comm_exposed_avg_s",
        "baseline_compute_exposed_max_s",
        "baseline_compute_exposed_avg_s",
        "comm_exposed_reduction_s",
        "compute_exposed_increase_s",
        "comm_exposed_reduction_pct",
        "compute_exposed_increase_pct",
        "comm_exposed_max_reduction_s",
        "comm_exposed_max_reduction_pct",
        "comm_exposed_avg_reduction_s",
        "comm_exposed_avg_reduction_pct",
        "compute_exposed_max_increase_s",
        "compute_exposed_max_increase_pct",
        "compute_exposed_avg_increase_s",
        "compute_exposed_avg_increase_pct",
        "comm_exposed_pct_of_prefill",
        "compute_exposed_pct_of_prefill",
        "comm_exposed_max_pct_of_prefill",
        "comm_exposed_avg_pct_of_prefill",
        "compute_exposed_max_pct_of_prefill",
        "compute_exposed_avg_pct_of_prefill",
        "baseline_comm_exposed_pct_of_prefill",
        "baseline_compute_exposed_pct_of_prefill",
        "baseline_comm_exposed_max_pct_of_prefill",
        "baseline_comm_exposed_avg_pct_of_prefill",
        "baseline_compute_exposed_max_pct_of_prefill",
        "baseline_compute_exposed_avg_pct_of_prefill",
        "comm_exposed_max_pct_of_prefill_delta",
        "comm_exposed_avg_pct_of_prefill_delta",
        "compute_exposed_max_pct_of_prefill_delta",
        "compute_exposed_avg_pct_of_prefill_delta",
    ]
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
