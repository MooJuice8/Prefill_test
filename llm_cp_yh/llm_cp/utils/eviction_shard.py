# Shard-wise eviction utility for CP prefill
# Truncation is applied AFTER CP sharding on each local shard.
import torch
import torch.distributed as dist


EVICTION_SHARD_CONFIG = {
    "anchor_tokens": 128,
    "min_keep": 64,
    "keep_ratio": 1.0,
    # Keep CP load-balance chunk structure intact (local shard is 2 chunks).
    "preserve_load_balance_chunks": True,
}

_EVICTION_SHARD_ENABLED = False


def _rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def enable_eviction_shard(
    anchor_tokens: int = None,
    min_keep: int = None,
    keep_ratio: float = None,
    preserve_load_balance_chunks: bool = None,
):
    """Enable shard-wise eviction and update config."""
    global _EVICTION_SHARD_ENABLED

    if anchor_tokens is not None:
        EVICTION_SHARD_CONFIG["anchor_tokens"] = int(anchor_tokens)
    if min_keep is not None:
        EVICTION_SHARD_CONFIG["min_keep"] = int(min_keep)
    if keep_ratio is not None:
        EVICTION_SHARD_CONFIG["keep_ratio"] = float(keep_ratio)
    if preserve_load_balance_chunks is not None:
        EVICTION_SHARD_CONFIG["preserve_load_balance_chunks"] = bool(
            preserve_load_balance_chunks
        )

    _EVICTION_SHARD_ENABLED = True

    if _rank0():
        print(
            "[EVICTION-SHARD] Enabled: "
            f"anchors={EVICTION_SHARD_CONFIG['anchor_tokens']}, "
            f"min_keep={EVICTION_SHARD_CONFIG['min_keep']}, "
            f"keep_ratio={EVICTION_SHARD_CONFIG['keep_ratio']:.4f}, "
            f"preserve_lb_chunks={EVICTION_SHARD_CONFIG['preserve_load_balance_chunks']}"
        )


def disable_eviction_shard():
    """Disable shard-wise eviction."""
    global _EVICTION_SHARD_ENABLED
    _EVICTION_SHARD_ENABLED = False
    if _rank0():
        print("[EVICTION-SHARD] Disabled")


def eviction_shard_enabled() -> bool:
    """Return whether shard-wise eviction is enabled."""
    return _EVICTION_SHARD_ENABLED


def compute_shard_keep_plan(
    shard_len: int,
    keep_ratio: float = None,
    anchor_tokens: int = None,
    min_keep: int = None,
):
    """
    Compute local shard keep plan.

    Returns:
        (target_keep, anchors, window)
    """
    if shard_len <= 0:
        return 0, 0, 0

    if keep_ratio is None:
        keep_ratio = EVICTION_SHARD_CONFIG["keep_ratio"]
    if anchor_tokens is None:
        anchor_tokens = EVICTION_SHARD_CONFIG["anchor_tokens"]
    if min_keep is None:
        min_keep = EVICTION_SHARD_CONFIG["min_keep"]

    keep_ratio = float(keep_ratio)
    keep_ratio = max(0.0, min(1.0, keep_ratio))
    anchor_tokens = max(0, int(anchor_tokens))
    min_keep = max(0, int(min_keep))

    target_keep = max(min_keep, int(round(shard_len * keep_ratio)))
    target_keep = min(target_keep, shard_len)

    anchors = min(anchor_tokens, target_keep)
    window = max(0, target_keep - anchors)

    return target_keep, anchors, window


def truncate_shard_inputs(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor = None,
    attention_mask: torch.Tensor = None,
    keep_ratio: float = None,
    anchor_tokens: int = None,
    min_keep: int = None,
    enabled: bool = None,
):
    """
    Apply shard-wise anchor+window truncation on already-sharded tensors.

    Args:
        input_ids: [B, T_local]
        position_ids: [B, T_local], optional
        attention_mask: [B, T_local], optional
        keep_ratio: local keep ratio
        anchor_tokens: local anchors to keep from shard prefix
        min_keep: local minimum keep tokens
        enabled: optional override for feature switch

    Returns:
        (input_ids_out, position_ids_out, attention_mask_out, info_dict)
    """
    if input_ids is None:
        raise ValueError("input_ids must not be None")
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be rank-2 [B, T], got shape={tuple(input_ids.shape)}")

    is_enabled = _EVICTION_SHARD_ENABLED if enabled is None else bool(enabled)
    if not is_enabled:
        info = {
            "applied": False,
            "reason": "disabled",
            "input_len": int(input_ids.size(1)),
            "output_len": int(input_ids.size(1)),
            "target_keep": int(input_ids.size(1)),
            "anchors": int(input_ids.size(1)),
            "window": 0,
        }
        return input_ids, position_ids, attention_mask, info

    bsz, local_len = input_ids.shape
    if position_ids is not None and tuple(position_ids.shape) != (bsz, local_len):
        raise ValueError(
            f"position_ids shape mismatch: expected {(bsz, local_len)}, got {tuple(position_ids.shape)}"
        )
    if attention_mask is not None and tuple(attention_mask.shape) != (bsz, local_len):
        raise ValueError(
            f"attention_mask shape mismatch: expected {(bsz, local_len)}, got {tuple(attention_mask.shape)}"
        )

    if keep_ratio is None:
        keep_ratio = EVICTION_SHARD_CONFIG["keep_ratio"]
    if anchor_tokens is None:
        anchor_tokens = EVICTION_SHARD_CONFIG["anchor_tokens"]
    if min_keep is None:
        min_keep = EVICTION_SHARD_CONFIG["min_keep"]

    preserve_lb_chunks = bool(EVICTION_SHARD_CONFIG.get("preserve_load_balance_chunks", True))

    target_keep, anchors, window = compute_shard_keep_plan(
        shard_len=local_len,
        keep_ratio=keep_ratio,
        anchor_tokens=anchor_tokens,
        min_keep=min_keep,
    )

    if local_len <= target_keep:
        info = {
            "applied": False,
            "reason": "no_truncation_needed",
            "input_len": int(local_len),
            "output_len": int(local_len),
            "target_keep": int(target_keep),
            "anchors": int(anchors),
            "window": int(window),
        }
        return input_ids, position_ids, attention_mask, info

    # CP load-balance keeps local shards as two concatenated chunks.
    # Preserve that 2-chunk layout so ring-attention chunk(2) logic remains valid.
    if preserve_lb_chunks and (local_len % 2 == 0):
        half = local_len // 2
        # Force even keep so each chunk keeps identical token count.
        target_keep_even = max(2, min(local_len, (target_keep // 2) * 2))
        keep_per_chunk = max(1, target_keep_even // 2)
        anchors_per_chunk = min(anchor_tokens, keep_per_chunk)
        window_per_chunk = max(0, keep_per_chunk - anchors_per_chunk)

        first = input_ids[:, :half]
        second = input_ids[:, half:]

        first_head = first[:, :anchors_per_chunk]
        first_tail = first[:, -window_per_chunk:] if window_per_chunk > 0 else first_head[:, :0]
        second_head = second[:, :anchors_per_chunk]
        second_tail = second[:, -window_per_chunk:] if window_per_chunk > 0 else second_head[:, :0]

        first_out = torch.cat([first_head, first_tail], dim=1)
        second_out = torch.cat([second_head, second_tail], dim=1)
        out_ids = torch.cat([first_out, second_out], dim=1).contiguous()
        anchors = anchors_per_chunk
        window = window_per_chunk
        target_keep = out_ids.size(1)
        info_reason = "truncated_lb_preserved"
    else:
        head = input_ids[:, :anchors]
        tail = input_ids[:, -window:] if window > 0 else head[:, :0]
        out_ids = torch.cat([head, tail], dim=1).contiguous()
        info_reason = "truncated"

    out_pos = position_ids
    if position_ids is not None:
        if preserve_lb_chunks and (local_len % 2 == 0):
            half = local_len // 2
            p1 = position_ids[:, :half]
            p2 = position_ids[:, half:]
            p1_head = p1[:, :anchors]
            p1_tail = p1[:, -window:] if window > 0 else p1_head[:, :0]
            p2_head = p2[:, :anchors]
            p2_tail = p2[:, -window:] if window > 0 else p2_head[:, :0]
            out_pos = torch.cat([torch.cat([p1_head, p1_tail], dim=1), torch.cat([p2_head, p2_tail], dim=1)], dim=1).contiguous()
        else:
            pos_head = position_ids[:, :anchors]
            pos_tail = position_ids[:, -window:] if window > 0 else pos_head[:, :0]
            out_pos = torch.cat([pos_head, pos_tail], dim=1).contiguous()

    out_mask = attention_mask
    if attention_mask is not None:
        if preserve_lb_chunks and (local_len % 2 == 0):
            half = local_len // 2
            m1 = attention_mask[:, :half]
            m2 = attention_mask[:, half:]
            m1_head = m1[:, :anchors]
            m1_tail = m1[:, -window:] if window > 0 else m1_head[:, :0]
            m2_head = m2[:, :anchors]
            m2_tail = m2[:, -window:] if window > 0 else m2_head[:, :0]
            out_mask = torch.cat([torch.cat([m1_head, m1_tail], dim=1), torch.cat([m2_head, m2_tail], dim=1)], dim=1).contiguous()
        else:
            mask_head = attention_mask[:, :anchors]
            mask_tail = attention_mask[:, -window:] if window > 0 else mask_head[:, :0]
            out_mask = torch.cat([mask_head, mask_tail], dim=1).contiguous()

    info = {
        "applied": True,
        "reason": info_reason,
        "input_len": int(local_len),
        "output_len": int(out_ids.size(1)),
        "target_keep": int(target_keep),
        "anchors": int(anchors),
        "window": int(window),
        "preserve_lb_chunks": bool(preserve_lb_chunks and (local_len % 2 == 0)),
        "reduction_ratio": 1.0 - (float(out_ids.size(1)) / float(local_len)),
    }

    return out_ids, out_pos, out_mask, info
