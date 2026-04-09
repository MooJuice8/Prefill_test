#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# BASE_DIR="${1:-$SCRIPT_DIR/prefill_qwen2.5/nsys_profiles_prefill_minimal_gqa}"
BASE_DIR="${1:-$SCRIPT_DIR/prefill_merge/nsys_profiles_prefill_merge_simple_gqa}"
# OUT_DIR="${2:-$SCRIPT_DIR/prefill_qwen2.5/sqlite_dbs_prefill_minimal_gqa}"
OUT_DIR="${2:-$SCRIPT_DIR/prefill_merge/sqlite_dbs_prefill_merge_simple_gqa}"
NSYS_BIN="${NSYS_BIN:-nsys}"

if [[ ! -d "$BASE_DIR" ]]; then
  echo "Missing directory: $BASE_DIR" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

if ! command -v "$NSYS_BIN" >/dev/null 2>&1; then
  echo "Missing nsys binary: $NSYS_BIN" >&2
  exit 1
fi

shopt -s nullglob
reps=("$BASE_DIR"/*.nsys-rep)

if [[ ${#reps[@]} -eq 0 ]]; then
  echo "No .nsys-rep files found in $BASE_DIR"
  exit 0
fi

failed=0
for rep in "${reps[@]}"; do
  base_name="$(basename "${rep%.nsys-rep}")"
  sqlite="$OUT_DIR/${base_name}.sqlite"
  if [[ -f "$sqlite" ]]; then
    echo "Skip (sqlite exists): $(basename "$sqlite")"
    continue
  fi
  echo "Exporting: $(basename "$rep") -> $(basename "$sqlite")"
  if ! "$NSYS_BIN" export --type=sqlite --output="$sqlite" "$rep"; then
    echo "Export failed: $(basename "$rep")" >&2
    failed=$((failed + 1))
    rm -f "$sqlite"
  fi
done

if [[ $failed -gt 0 ]]; then
  echo "Completed with $failed export failures." >&2
  exit 1
fi
