#!/usr/bin/env python3
"""
Extract average execution time of the LAST N NCCL all-gather kernels
(from NSys SQLite), excluding warmup.
"""

import sqlite3
import argparse
import statistics

def extract_last_allgather_kernels(sqlite_path, n_last=28):
    conn = sqlite3.connect(sqlite_path)
    cursor = conn.cursor()

    # 커널 이름 복원 (demangled / short / mangled 순서)
    kernel_name_expr = """
        COALESCE(NULLIF(d.value,''), NULLIF(s.value,''), m.value)
    """

    query = f"""
    SELECT
        {kernel_name_expr} AS kernel_name,
        start,
        end,
        (end - start) AS duration_ns
    FROM CUPTI_ACTIVITY_KIND_KERNEL k
    LEFT JOIN StringIds d ON k.demangledName = d.id
    LEFT JOIN StringIds s ON k.shortName     = s.id
    LEFT JOIN StringIds m ON k.mangledName   = m.id
    WHERE {kernel_name_expr} LIKE 'ncclDevKernel_AllGather_RING_LL%'
    ORDER BY start DESC
    LIMIT ?
    """

    cursor.execute(query, (n_last,))
    rows = cursor.fetchall()
    conn.close()

    if not rows:
        raise RuntimeError("No matching NCCL all-gather kernels found")

    # 시간순 복원 (optional, 가독성용)
    rows.reverse()

    durations_ms = [(row[3] / 1e6) for row in rows]  # ns → ms

    return durations_ms

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite", required=True, help="NSys SQLite file")
    parser.add_argument("--n", type=int, default=28, help="Number of last kernels to use")
    args = parser.parse_args()

    durations = extract_last_allgather_kernels(args.sqlite, args.n)

    print("=" * 80)
    print(f"Last {len(durations)} NCCL AllGather kernels")
    print("=" * 80)
    print(f"Average : {statistics.mean(durations):.4f} ms")
    print(f"Min     : {min(durations):.4f} ms")
    print(f"Max     : {max(durations):.4f} ms")
    print("=" * 80)

if __name__ == "__main__":
    main()