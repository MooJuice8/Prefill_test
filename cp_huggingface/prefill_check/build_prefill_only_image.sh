#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_TAG="${1:-mhkim/prefill-check:25.04}"
CONTEXT_DIR="${PREFILL_CONTEXT_DIR:-/tmp/prefill_only_image_context}"

"${SCRIPT_DIR}/create_prefill_only_context.sh" "${CONTEXT_DIR}"

echo "Building image: ${IMAGE_TAG}"
docker build -t "${IMAGE_TAG}" "${CONTEXT_DIR}"

echo "Build complete: ${IMAGE_TAG}"
