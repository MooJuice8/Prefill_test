#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONTEXT_DIR="${1:-/tmp/prefill_only_image_context}"

rm -rf "${CONTEXT_DIR}"
mkdir -p "${CONTEXT_DIR}/cp_huggingface/prefill_check"
mkdir -p "${CONTEXT_DIR}/llm_cp_yh/llm_cp"

# Copy only the prefill runtime and lightweight analysis scripts.
rsync -a \
  --prune-empty-dirs \
  --include '*/' \
  --include 'prefill_*.py' \
  --include 'ttft_utils.py' \
  --include 'minimal_runner.sh' \
  --include 'run_comprehensive_tests.sh' \
  --include 'extract_all_metrics.py' \
  --include 'export_nsys_to_sqlite.sh' \
  --include 'export_nvtx_tables.py' \
  --include 'export_wall_tables.py' \
  --include 'analyze_comprehensive_results.py' \
  --include 'prefill_only_requirements.txt' \
  --include 'Dockerfile.prefill_only' \
  --exclude '*' \
  "${ROOT_DIR}/cp_huggingface/prefill_check/" \
  "${CONTEXT_DIR}/cp_huggingface/prefill_check/"

# Copy the llm_cp package used by the prefill scripts, but drop caches and old CSV artifacts.
rsync -a \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude 'prefill_results*.csv' \
  --exclude 'run_prefill_check*.sh' \
  "${ROOT_DIR}/llm_cp_yh/llm_cp/" \
  "${CONTEXT_DIR}/llm_cp_yh/llm_cp/"

cp "${SCRIPT_DIR}/Dockerfile.prefill_only" "${CONTEXT_DIR}/Dockerfile"

echo "Created prefill-only Docker context at: ${CONTEXT_DIR}"
echo "Included:"
echo "  - cp_huggingface/prefill_check runtime scripts"
echo "  - llm_cp_yh/llm_cp package"
