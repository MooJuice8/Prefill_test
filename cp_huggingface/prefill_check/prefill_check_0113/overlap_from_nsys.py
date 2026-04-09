#!/usr/bin/env python3
"""
Compute comm-compute overlap for all NSys SQLite profiles in this directory.

Outputs a CSV with strict (Flash/GEMM) and inclusive (Flash/GEMM + elementwise/copy)
compute overlap percentages within the PREFILL_E2E NVTX window.
"""
import csv
import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SQLITE_DIR = BASE_DIR / "nsys_profiles_prefill_minimal"


def get_prefill_time_range(sqlite_path: Path):
    conn = sqlite3.connect(str(sqlite_path))
    try:
        query = """
        SELECT start/1e9 AS start_s, end/1e9 AS end_s
        FROM NVTX_EVENTS
        WHERE text = 'PREFILL_E2E'
        ORDER BY start ASC
        """
        rows = conn.execute(query).fetchall()
        if len(rows) >= 4:
            return rows[3][0], rows[3][1]
        if rows:
            return rows[0][0], rows[0][1]
        return None, None
    finally:
        conn.close()


def load_kernels(sqlite_path: Path, start_s: float, end_s: float):
    conn = sqlite3.connect(str(sqlite_path))
    try:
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
        ORDER BY k.start ASC
        """
        return conn.execute(query, (start_s, end_s)).fetchall()
    finally:
        conn.close()


def is_comm_kernel(name: str) -> bool:
    n = name.lower()
    return "nccl" in n or "allgather" in n or "sendrecv" in n or "alltoall" in n


def is_compute_strict(name: str) -> bool:
    n = name.lower()
    return (
        "flash" in n
        or "fused_attn" in n
        or "scaled_dot_product" in n
        or ("gemm" in n and ("bf16" in n or "cutlass" in n or "ampere" in n))
    )


def is_compute_inclusive(name: str) -> bool:
    if is_compute_strict(name):
        return True
    n = name.lower()
    return (
        "elementwise" in n
        or "vectorized" in n
        or "unrolled" in n
        or "copy" in n
        or "catarray" in n
    )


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


def method_from_name(name: str) -> str:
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
    if "baseline" in name:
        return "baseline"
    if "quant" in name:
        return "quant"
    if "evict" in name:
        return "evict"
    if "recomp" in name:
        return "recomp"
    return "unknown"


def comm_from_name(name: str) -> str:
    if "allgather" in name:
        return "allgather"
    if "alltoall" in name:
        return "alltoall"
    return "unknown"


def analyze(sqlite_path: Path):
    prefill_start, prefill_end = get_prefill_time_range(sqlite_path)
    if prefill_start is None:
        return None
    kernels = load_kernels(sqlite_path, prefill_start, prefill_end)
    if not kernels:
        return None

    comm_intervals = {}
    comp_strict_intervals = {}
    comp_incl_intervals = {}

    for device_id, name, start_s, end_s in kernels:
        if is_comm_kernel(name):
            comm_intervals.setdefault(device_id, []).append((start_s, end_s))
        if is_compute_strict(name):
            comp_strict_intervals.setdefault(device_id, []).append((start_s, end_s))
        if is_compute_inclusive(name):
            comp_incl_intervals.setdefault(device_id, []).append((start_s, end_s))

    comm_time = 0.0
    overlap_strict = 0.0
    overlap_incl = 0.0
    for device_id in set(comm_intervals) | set(comp_strict_intervals) | set(comp_incl_intervals):
        comm_union = merge_intervals(comm_intervals.get(device_id, []))
        comp_strict_union = merge_intervals(comp_strict_intervals.get(device_id, []))
        comp_incl_union = merge_intervals(comp_incl_intervals.get(device_id, []))

        comm_time += sum(e - s for s, e in comm_union)
        overlap_strict += overlap_duration(comm_union, comp_strict_union)
        overlap_incl += overlap_duration(comm_union, comp_incl_union)

    overlap_strict_pct = (overlap_strict / comm_time * 100.0) if comm_time > 0 else 0.0
    overlap_incl_pct = (overlap_incl / comm_time * 100.0) if comm_time > 0 else 0.0
    comm_exposed = max(comm_time - overlap_incl, 0.0)
    prefill_time = prefill_end - prefill_start
    comm_exposed_pct_prefill = (comm_exposed / prefill_time * 100.0) if prefill_time > 0 else 0.0

    return {
        "file": sqlite_path.name,
        "method": method_from_name(sqlite_path.stem),
        "comm": comm_from_name(sqlite_path.stem),
        "prefill_ms": (prefill_end - prefill_start) * 1000.0,
        "comm_ms": comm_time * 1000.0,
        "overlap_strict_ms": overlap_strict * 1000.0,
        "overlap_strict_pct": overlap_strict_pct,
        "overlap_inclusive_ms": overlap_incl * 1000.0,
        "overlap_inclusive_pct": overlap_incl_pct,
        "comm_exposed_ms": comm_exposed * 1000.0,
        "comm_exposed_pct_of_prefill": comm_exposed_pct_prefill,
    }


def main():
    sqlite_files = sorted(SQLITE_DIR.glob("*.sqlite"))
    if not sqlite_files:
        print(f"No SQLite files found in {SQLITE_DIR}")
        return

    out_csv = BASE_DIR / "overlap_summary_prefill_minimal.csv"
    rows = []
    for path in sqlite_files:
        result = analyze(path)
        if result:
            rows.append(result)

    if not rows:
        print("No valid overlap results produced.")
        return

    fieldnames = [
        "file",
        "method",
        "comm",
        "prefill_ms",
        "comm_ms",
        "overlap_strict_ms",
        "overlap_strict_pct",
        "overlap_inclusive_ms",
        "overlap_inclusive_pct",
        "comm_exposed_ms",
        "comm_exposed_pct_of_prefill",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
