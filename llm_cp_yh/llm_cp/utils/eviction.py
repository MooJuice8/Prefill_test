# Eviction plugin for communication optimization
# Input-level truncation approach: Truncate input_ids to A+W before CP sharding
# This reduces KV size per rank from the start → communication reduction
import torch
import torch.distributed as dist

# Eviction configuration (used for input-level truncation)
# Note: window_size is computed dynamically as: W = keep_ratio * input_length - A
EVICTION_CONFIG = {
    'anchor_tokens': 128,  # Number of prefix anchor tokens to always preserve (fixed)
    'window_size': 512,    # Legacy: not used (window is computed dynamically from keep_ratio)
    'min_keep': 64,        # Minimum number of tokens to keep
}

# Global state (minimal, just for compatibility)
_EVICTION_ENABLED = False


def enable_eviction(anchor_tokens: int = None, window_size: int = None,
                   min_keep: int = None, fixed_keep: int = None,
                   keep_ratio: float = None, verbose: bool = False):
    """
    Update eviction configuration (for input-level truncation).
    
    Note: Input-level truncation is handled in longbench_eval_four_methods.py
    before CP sharding. This function just updates the config.
    
    Window size is computed dynamically as: W = keep_ratio * input_length - A
    (where A is fixed anchor_tokens).

    Args:
        anchor_tokens: Number of prefix tokens to preserve (default: 128, fixed)
        window_size: Not used - window is computed dynamically from keep_ratio
        min_keep: Minimum tokens to keep (default: 64)
        fixed_keep: Not used (legacy parameter, kept for compatibility)
        keep_ratio: Not used here - passed to evaluate_sample() function
        verbose: Not used (legacy parameter, kept for compatibility)
    """
    global _EVICTION_ENABLED

    # Update config
    if anchor_tokens is not None:
        EVICTION_CONFIG['anchor_tokens'] = anchor_tokens
    if window_size is not None:
        EVICTION_CONFIG['window_size'] = window_size  # Legacy: stored but not used
    if min_keep is not None:
        EVICTION_CONFIG['min_keep'] = min_keep

    _EVICTION_ENABLED = True

    anchors = EVICTION_CONFIG['anchor_tokens']
    min_k = EVICTION_CONFIG['min_keep']

    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        print(
            f"[EVICTION] Configuration updated for input-level truncation: "
            f"anchors={anchors} (fixed), min_keep={min_k}, "
            f"window computed dynamically from keep_ratio"
        )


def disable_eviction():
    """Clear eviction state (for compatibility)."""
    global _EVICTION_ENABLED
    _EVICTION_ENABLED = False

    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        print("[EVICTION] Disabled")


def set_verbosity(verbose: bool):
    """Set verbosity (no-op, kept for compatibility)."""
    pass


# ====================== Compatibility functions ======================

def set_active_position_ids(position_ids):
    """No-op: position handling is done during input truncation."""
    pass


def clear_active_position_ids():
    """No-op: position handling is done during input truncation."""
    pass
