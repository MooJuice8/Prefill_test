#!/bin/bash
set -euo pipefail

BASE_DIR="${1:-/data/mhkim/cp_huggingface/prefill_check/prefill_check_0113/nsys_profiles_prefill_minimal}"

if [[ ! -d "$BASE_DIR" ]]; then
  echo "Missing directory: $BASE_DIR" >&2
  exit 1
fi

shopt -s nullglob
reps=("$BASE_DIR"/*.nsys-rep)

if [[ ${#reps[@]} -eq 0 ]]; then
  echo "No .nsys-rep files found in $BASE_DIR"
  exit 0
fi

for rep in "${reps[@]}"; do
  sqlite="${rep%.nsys-rep}.sqlite"
  if [[ -f "$sqlite" ]]; then
    echo "Skip (sqlite exists): $(basename "$sqlite")"
    continue
  fi
  echo "Exporting: $(basename "$rep") -> $(basename "$sqlite")"
  nsys export --type=sqlite --output="$sqlite" "$rep"
done
