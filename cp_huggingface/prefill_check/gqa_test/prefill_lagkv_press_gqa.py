#!/usr/bin/env python3
"""GQA-patched wrapper for LagKVPress CP prefill benchmark."""
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
PREFILL_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(PREFILL_ROOT))

from prefill_gqa_patch import apply_gqa_context_parallel_patch

apply_gqa_context_parallel_patch()

# Inject --scorer lagkv as the first positional-style flag so that argparse
# picks it up even if the caller didn't supply it, while still allowing an
# explicit --scorer override from the command line.
if "--scorer" not in sys.argv:
    sys.argv.insert(1, "--scorer")
    sys.argv.insert(2, "lagkv")

import prefill_press as press

if __name__ == "__main__":
    press.main()
