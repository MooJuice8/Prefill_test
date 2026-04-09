#!/usr/bin/env python3
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
PREFILL_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(PREFILL_ROOT))

from prefill_gqa_patch import apply_gqa_context_parallel_patch

apply_gqa_context_parallel_patch()

import prefill_recomputation as recomputation


if __name__ == "__main__":
    recomputation.main()
