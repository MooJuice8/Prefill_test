# KnormPress and CURPress adapted for CP ring attention
#
# Both methods score KV tokens by importance and prune the lowest-scoring ones
# before sending over the ring, reducing communication by `compression_ratio`.
#
# Key CP-specific design:
#   i=0 (local step): use FULL unmerged KV with is_causal=True (correct causal attention)
#                     send PRUNED KV into the ring for communication reduction
#   i>0 (remote steps): receive and attend with PRUNED KV from remote ranks (is_causal=False)
#
# This avoids the is_causal / half-length KV bug identified in merge_dual.py where the
# bottom-right causal mask zeros out the first seq_len//2 query outputs permanently.
#
# Supports both allgather and alltoall rotate methods.
# With preserve_load_balance_chunks=True, pruning is applied independently to each
# half-chunk so that chunk(2, dim=2) in the load-balance branches remains valid.

import math
import os
from typing import Callable, Literal

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as fc
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh

from .quant_dual import CommTransform


def _maybe_expand_kv_heads(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand KV heads to match Q heads for GQA, if needed."""
    if q.dim() < 2 or k.dim() < 2:
        return k, v
    q_heads = q.size(1)
    kv_heads = k.size(1)
    if q_heads == kv_heads:
        return k, v
    if kv_heads <= 0 or q_heads % kv_heads != 0:
        return k, v  # let op fail with a clear error
    repeat_factor = q_heads // kv_heads
    k_exp = k.repeat_interleave(repeat_factor, dim=1)
    v_exp = v.repeat_interleave(repeat_factor, dim=1)
    return k_exp, v_exp


# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

_PRESS_CONFIG: dict = {
    "scorer": "knorm",            # "knorm", "cur", or "lagkv"
    "compression_ratio": 0.5,
    "preserve_load_balance_chunks": True,
    # CURPress-specific
    "num_sinks": 128,
    "leverage_type": "kv_product",
    "use_random_leverage": False,
    "use_local_approximation": True,
    "local_window_size": 16,
    # LagKVPress-specific
    "lagkv_n_sink": 64,
    "lagkv_lag_size": 128,
}

_PRESS_ENABLED = False
_ORIGINAL_RING_ATTENTION = None
_ORIGINAL_ALLTOALL_FUNCTIONS: dict = {}
_PRESS_RING_ATTENTION_CALL_COUNT = 0
_PRESS_ACTIVE_CALL_ID = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _press_log_enabled() -> bool:
    return os.environ.get("LONGBENCH_LOG_KV_PRESS", "0") == "1"


def _rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def _resolve_process_group(group):
    if group is None:
        return None
    if isinstance(group, DeviceMesh):
        return group.get_group()
    return group


def _press_log(msg: str) -> None:
    if not _press_log_enabled():
        return
    rank = dist.get_rank() if dist.is_initialized() else 0
    print(f"[KV-PRESS][r{rank}] {msg}", flush=True)


def _format_tensor_shape(x: torch.Tensor) -> str:
    return str(tuple(int(v) for v in x.shape))


def _get_current_layer_id() -> int:
    if _PRESS_ACTIVE_CALL_ID is not None:
        return int(_PRESS_ACTIVE_CALL_ID)
    return int(_PRESS_RING_ATTENTION_CALL_COUNT)


# ---------------------------------------------------------------------------
# Scoring functions
# Both take (key, value) of shape [B, H, T, D] and return scores [B, H, T].
# Higher score = more important = kept.
# ---------------------------------------------------------------------------

def _knorm_scores(key: torch.Tensor, value: torch.Tensor, **_) -> torch.Tensor:
    """KnormPress: importance = L2 norm of each key vector."""
    return -key.norm(dim=-1)


# ---------------------------------------------------------------------------
# LagKV helpers
# ---------------------------------------------------------------------------

def _lagkv_partition_score(target_v: torch.Tensor) -> torch.Tensor:
    """
    Lag-relative score for each partition except the last.

    target_v : [B, H, num_partitions, lag_size, D]
    Returns  : [B, H, num_partitions-1, lag_size]

    Each partition p is scored by how much its tokens deviate from the
    min/max range of partition p+1 (the "lag reference").  Scores are
    softmax-normalised within each partition so they lie in (0, 1).
    """
    ref = target_v[:, :, 1:]    # [B, H, P-1, lag_size, D]
    v   = target_v[:, :, :-1]   # [B, H, P-1, lag_size, D]

    min_r = ref.min(dim=-2).values.unsqueeze(-2).expand_as(v)
    max_r = ref.max(dim=-2).values.unsqueeze(-2).expand_as(v)

    denom = (max_r - min_r).clamp_min(1e-12)
    score = ((v - min_r) / denom).std(dim=-1)  # [B, H, P-1, lag_size]
    return score.softmax(dim=-1)


def _lagkv_scores(
    key: torch.Tensor,
    value: torch.Tensor,
    n_sink: int = 64,
    lag_size: int = 128,
    **_,
) -> torch.Tensor:
    """
    LagKVPress: lag-relative information-based KV scoring for CP ring attention.

    Tokens in the compressible region are grouped into partitions of ``lag_size``.
    Each partition p is scored using partition p+1 as a reference (lag-relative
    information).  The last partition in the segmented region has no reference, so
    it is treated as part of the always-kept tail together with any remainder
    tokens beyond ``end_idx``.

    n_sink initial tokens are always protected (score = 1.0).
    If the local shard is shorter than ``n_sink + 2 * lag_size`` no compression
    is applied — consistent with the original LagKVPress behaviour and safe for
    CP half-chunk scoring under ``preserve_load_balance_chunks``.

    Higher score = more important = kept (compatible with topk selection in
    ``_select_segment``).
    """
    bsz, num_kv_heads, q_len, d = key.shape

    if lag_size <= 0:
        raise ValueError(f"lag_size must be positive, got {lag_size}")
    if n_sink < 0:
        raise ValueError(f"n_sink must be non-negative, got {n_sink}")

    if q_len < n_sink + 2 * lag_size:
        # Shard too short — no compression; rank sliding part so topk works.
        score = torch.ones((bsz, num_kv_heads, q_len), dtype=key.dtype, device=key.device)
        if q_len > n_sink:
            score[:, :, n_sink:] = (
                torch.arange(q_len - n_sink, device=key.device) / (q_len - n_sink)
            ).to(key.dtype)
        _press_log(
            f"lagkv_short_shard q_len={q_len} threshold={n_sink + 2 * lag_size} "
            f"n_sink={n_sink} lag_size={lag_size} "
            f"shape={_format_tensor_shape(key)} no_compression=yes"
        )
        return score

    end_idx = n_sink + ((q_len - n_sink) // lag_size) * lag_size
    # tail_len covers the last reference partition + any remainder past end_idx
    tail_len = lag_size + q_len - end_idx
    num_partitions = (end_idx - n_sink) // lag_size

    # ---- score compressible region [n_sink : end_idx] ----
    # reshape to [B, H, num_partitions, lag_size, D]
    key_parts = key[:, :, n_sink:end_idx].view(bsz, num_kv_heads, -1, lag_size, d)
    val_parts = value[:, :, n_sink:end_idx].view(bsz, num_kv_heads, -1, lag_size, d)

    key_score = _lagkv_partition_score(key_parts)  # [B, H, P-1, lag_size]
    val_score = _lagkv_partition_score(val_parts)
    score = (key_score + val_score) / 2            # [B, H, P-1, lag_size]

    # Rank-normalise within each partition → values in [0, 1)
    score = score.argsort(dim=-1).argsort(dim=-1) / lag_size
    score = score.to(key.dtype)

    # ---- assemble full score vector ----
    sink_score = torch.ones((bsz, num_kv_heads, n_sink), dtype=key.dtype, device=key.device)
    tail_score = torch.ones((bsz, num_kv_heads, tail_len), dtype=key.dtype, device=key.device)
    full_score = torch.cat([sink_score, score.reshape(bsz, num_kv_heads, -1), tail_score], dim=-1)
    if _press_log_enabled():
        mid_tokens = max(0, q_len - n_sink - tail_len)
        protected = n_sink + tail_len
        score_min = float(full_score.min().item()) if full_score.numel() > 0 else float("nan")
        score_mean = float(full_score.mean().item()) if full_score.numel() > 0 else float("nan")
        score_max = float(full_score.max().item()) if full_score.numel() > 0 else float("nan")
        _press_log(
            f"lagkv_score q_len={q_len} n_sink={n_sink} lag_size={lag_size} "
            f"partitions={num_partitions} protected={protected} mid_tokens={mid_tokens} "
            f"tail_len={tail_len} score[min={score_min:.6f},mean={score_mean:.6f},max={score_max:.6f}]"
        )
    return full_score


def _cur_scores(
    key: torch.Tensor,
    value: torch.Tensor,
    num_sinks: int = 4,
    leverage_type: str = "kv_product",
    use_random_leverage: bool = False,
    use_local_approximation: bool = True,
    local_window_size: int = 16,
    **_,
) -> torch.Tensor:
    """CURPress: approximate CUR leverage scores from squared key/value norms."""
    if use_random_leverage:
        r = 20
        G = torch.randn(key.shape[-1], r, device=key.device, dtype=key.dtype) / math.sqrt(r)
        key = key @ G
        value = value @ G

    k2 = (key ** 2).sum(dim=-1)    # [B, H, T]
    v2 = (value ** 2).sum(dim=-1)  # [B, H, T]

    if use_local_approximation:
        b, h, n = k2.shape
        w = local_window_size
        pad = (w - n % w) % w
        k2 = F.pad(k2, (0, pad)).reshape(b, h, -1, w)
        k2 = (k2 / k2.sum(dim=-1, keepdim=True).clamp_min(1e-12)).reshape(b, h, -1)[:, :, :n]
        v2 = F.pad(v2, (0, pad)).reshape(b, h, -1, w)
        v2 = (v2 / v2.sum(dim=-1, keepdim=True).clamp_min(1e-12)).reshape(b, h, -1)[:, :, :n]

    if leverage_type == "key":
        scores = k2
    elif leverage_type == "value":
        scores = v2
    elif leverage_type == "kv_avg":
        scores = (k2 + v2) / 2
    elif leverage_type == "kv_product":
        scores = k2 * v2
    else:
        raise ValueError(
            f"Unknown leverage_type={leverage_type!r}. "
            "Choose from 'key', 'value', 'kv_avg', 'kv_product'."
        )

    scores = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Protect attention-sink tokens (always keep them)
    if num_sinks > 0 and scores.size(-1) > 0:
        scores[:, :, :num_sinks] = 1.0

    return scores


# ---------------------------------------------------------------------------
# Selection core
# ---------------------------------------------------------------------------

def _select_segment(
    k_seg: torch.Tensor,
    v_seg: torch.Tensor,
    n_keep: int,
    scorer_fn: Callable,
    scorer_kwargs: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Keep n_keep tokens from a segment [B, H, seg_len, D] by score.
    Tokens are sorted back to their original position order after selection.
    """
    n_keep = min(n_keep, k_seg.size(2))
    scores = scorer_fn(k_seg, v_seg, **scorer_kwargs)  # [B, H, seg_len]
    idx = scores.topk(n_keep, dim=-1).indices           # [B, H, n_keep]
    idx, _ = idx.sort(dim=-1)                           # restore original order
    idx_kv = idx.unsqueeze(-1).expand(-1, -1, -1, k_seg.size(-1))
    if _press_log_enabled():
        score_min = float(scores.min().item()) if scores.numel() > 0 else float("nan")
        score_max = float(scores.max().item()) if scores.numel() > 0 else float("nan")
        score_mean = float(scores.mean().item()) if scores.numel() > 0 else float("nan")
        first_sel = int(idx[..., 0].min().item()) if idx.numel() > 0 else -1
        last_sel = int(idx[..., -1].max().item()) if idx.numel() > 0 else -1
        _press_log(
            f"segment_select seg_shape={_format_tensor_shape(k_seg)} "
            f"n_keep={n_keep} score[min={score_min:.6f},mean={score_mean:.6f},max={score_max:.6f}] "
            f"sel_range=[{first_sel},{last_sel}]"
        )
    return k_seg.gather(2, idx_kv).contiguous(), v_seg.gather(2, idx_kv).contiguous()


def select_kv_by_scoring(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    seq_dim: int,
    compression_ratio: float,
    scorer_fn: Callable,
    scorer_kwargs: dict,
    preserve_load_balance_chunks: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Prune KV tokens using a scoring function, keeping (1 - compression_ratio) fraction.

    With preserve_load_balance_chunks=True the sequence is split into two equal halves
    and selection is applied independently to each half, preserving the two-chunk layout
    that PyTorch CP's chunk(2, dim=2) load-balance logic relies on.

    Returns (pruned_key, pruned_value, meta).
    """
    if key.shape != value.shape:
        raise ValueError(
            f"Key/value shape mismatch: {tuple(key.shape)} vs {tuple(value.shape)}"
        )

    seq_len = int(key.size(seq_dim))
    n_keep_total = max(1, int(seq_len * (1 - compression_ratio)))
    if scorer_kwargs.get("lag_size") is not None:
        n_sink = int(scorer_kwargs.get("n_sink", 0))
        lag_size = int(scorer_kwargs["lag_size"])
        protected_min = seq_len if seq_len < n_sink + 2 * lag_size else (n_sink + lag_size + (seq_len - (n_sink + ((seq_len - n_sink) // lag_size) * lag_size)))
        if n_keep_total < protected_min:
            _press_log(
                f"lagkv_keep_warning seq_len={seq_len} n_keep={n_keep_total} "
                f"protected_min={protected_min} n_sink={n_sink} lag_size={lag_size} "
                f"compression_ratio={compression_ratio:.4f}"
            )

    # Work with seq in dim=2
    k = key.movedim(seq_dim, 2).contiguous()
    v = value.movedim(seq_dim, 2).contiguous()

    if preserve_load_balance_chunks and seq_len % 2 == 0:
        half = seq_len // 2
        n_keep_first = n_keep_total // 2
        n_keep_second = n_keep_total - n_keep_first

        k1, v1 = _select_segment(k[:, :, :half], v[:, :, :half], n_keep_first, scorer_fn, scorer_kwargs)
        k2, v2 = _select_segment(k[:, :, half:], v[:, :, half:], n_keep_second, scorer_fn, scorer_kwargs)
        sel_k = torch.cat([k1, k2], dim=2)
        sel_v = torch.cat([v1, v2], dim=2)
        segment_keeps = [n_keep_first, n_keep_second]
    else:
        sel_k, sel_v = _select_segment(k, v, n_keep_total, scorer_fn, scorer_kwargs)
        segment_keeps = [n_keep_total]

    sel_key = sel_k.movedim(2, seq_dim).contiguous()
    sel_value = sel_v.movedim(2, seq_dim).contiguous()

    meta = {
        "input_tokens": seq_len,
        "output_tokens": int(sel_key.size(seq_dim)),
        "compression_ratio": compression_ratio,
        "segment_keeps": segment_keeps,
    }
    _press_log(
        f"select_kv scorer={scorer_fn.__name__} "
        f"input={seq_len} output={meta['output_tokens']} keeps={segment_keeps} "
        f"key={_format_tensor_shape(key)} -> {_format_tensor_shape(sel_key)} "
        f"value={_format_tensor_shape(value)} -> {_format_tensor_shape(sel_value)}"
    )
    return sel_key, sel_value, meta


# ---------------------------------------------------------------------------
# AllToAll rotater patch (handles variable-size pruned KV buffers)
# Mirrors the pattern in merge_dual.py.
# ---------------------------------------------------------------------------

def _patch_alltoall_rotater_for_press():
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    if "_AllToAllRotater_exchange_buffers_press" not in _ORIGINAL_ALLTOALL_FUNCTIONS:
        _ORIGINAL_ALLTOALL_FUNCTIONS["_AllToAllRotater_exchange_buffers_press"] = (
            _AllToAllRotater.exchange_buffers
        )
    if "_AllToAllRotater_next_buffer_press" not in _ORIGINAL_ALLTOALL_FUNCTIONS:
        _ORIGINAL_ALLTOALL_FUNCTIONS["_AllToAllRotater_next_buffer_press"] = (
            _AllToAllRotater.next_buffer
        )

    def patched_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
        if not _PRESS_ENABLED:
            return _ORIGINAL_ALLTOALL_FUNCTIONS[
                "_AllToAllRotater_exchange_buffers_press"
            ](self, curr_buffer)

        current_layer = _get_current_layer_id()
        if getattr(self, "_press_layer", None) != current_layer:
            self._press_layer = current_layer
            self._press_step = 0
            self._press_flat_buf = None

        step = getattr(self, "_press_step", 0)
        size = dist.get_world_size(self._pg)
        dsts = list(range(1, size)) + [0]

        if step == 0:
            # First call: send what was passed (pruned KV from local rank)
            send_flat = curr_buffer.contiguous().view(-1)
        else:
            # Subsequent calls: forward the buffer received from the previous rank.
            # _press_flat_buf is updated by patched_next_buffer to the received buffer.
            send_flat = getattr(self, "_press_flat_buf", None)
            if send_flat is None:
                send_flat = curr_buffer.contiguous().view(-1)

        self._buffer = fc.permute_tensor(send_flat, dsts, self._pg)
        self._press_flat_buf = send_flat
        self._press_step = step + 1
        _press_log(
            f"alltoall_send layer={current_layer} step={step} send_numel={send_flat.numel()}"
        )

    def patched_next_buffer(self) -> torch.Tensor:
        current_layer = _get_current_layer_id()
        if getattr(self, "_press_layer", None) != current_layer:
            return _ORIGINAL_ALLTOALL_FUNCTIONS[
                "_AllToAllRotater_next_buffer_press"
            ](self)

        assert self._buffer is not None
        recv = self._buffer.wait() if hasattr(self._buffer, "wait") else self._buffer
        # Update so exchange_buffers at the next step forwards this received buffer.
        self._press_flat_buf = recv.contiguous()
        _press_log(
            f"alltoall_next layer={current_layer} recv_numel={recv.numel()}"
        )
        return self._press_flat_buf

    _AllToAllRotater.exchange_buffers = patched_exchange_buffers
    _AllToAllRotater.next_buffer = patched_next_buffer


def _restore_alltoall_rotater_for_press():
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    orig_ex = _ORIGINAL_ALLTOALL_FUNCTIONS.pop(
        "_AllToAllRotater_exchange_buffers_press", None
    )
    orig_nb = _ORIGINAL_ALLTOALL_FUNCTIONS.pop(
        "_AllToAllRotater_next_buffer_press", None
    )
    if orig_ex is not None:
        _AllToAllRotater.exchange_buffers = orig_ex
    if orig_nb is not None:
        _AllToAllRotater.next_buffer = orig_nb


# ---------------------------------------------------------------------------
# Ring attention patch
# ---------------------------------------------------------------------------

def _build_scorer() -> tuple[Callable, dict]:
    """Build (scorer_fn, scorer_kwargs) from current _PRESS_CONFIG."""
    scorer = _PRESS_CONFIG["scorer"]
    if scorer == "knorm":
        return _knorm_scores, {}
    elif scorer == "cur":
        return _cur_scores, {
            "num_sinks": int(_PRESS_CONFIG["num_sinks"]),
            "leverage_type": str(_PRESS_CONFIG["leverage_type"]),
            "use_random_leverage": bool(_PRESS_CONFIG["use_random_leverage"]),
            "use_local_approximation": bool(_PRESS_CONFIG["use_local_approximation"]),
            "local_window_size": int(_PRESS_CONFIG["local_window_size"]),
        }
    elif scorer == "lagkv":
        return _lagkv_scores, {
            "n_sink": int(_PRESS_CONFIG["lagkv_n_sink"]),
            "lag_size": int(_PRESS_CONFIG["lagkv_lag_size"]),
        }
    else:
        raise ValueError(f"Unknown scorer: {scorer!r}")


def _patch_ring_attention_for_press():
    global _ORIGINAL_RING_ATTENTION, _PRESS_ACTIVE_CALL_ID, _PRESS_RING_ATTENTION_CALL_COUNT
    import torch.distributed.tensor.experimental._attention as attention_module
    from torch.distributed.tensor.experimental._attention import (
        _CausalBehavior,
        _SDPAMerger,
        _cp_options,
        _create_rotater,
        _is_causal_behavior,
    )

    if _ORIGINAL_RING_ATTENTION is None:
        _ORIGINAL_RING_ATTENTION = attention_module._templated_ring_attention

    def patched_ring_attention(group, seq_dim, op, query, key, value, is_causal=False, **kwargs):
        global _PRESS_ACTIVE_CALL_ID, _PRESS_RING_ATTENTION_CALL_COUNT

        if not _PRESS_ENABLED:
            return _ORIGINAL_RING_ATTENTION(
                group, seq_dim, op, query, key, value, is_causal, **kwargs
            )

        if is_causal and (query.size(2) != key.size(2)):
            raise NotImplementedError(
                "is_causal requires the same query and context sequence lengths"
            )
        if not is_causal and _cp_options.enable_load_balance:
            raise RuntimeError("Load balancing requires `is_causal=True`.")

        pg = _resolve_process_group(group)
        assert isinstance(pg, dist.ProcessGroup), "process group must be single dimension"
        rank = dist.get_rank(pg)
        size = dist.get_world_size(pg)

        key = key.contiguous()
        value = value.contiguous()

        preserve_lb = (
            bool(_PRESS_CONFIG["preserve_load_balance_chunks"])
            and bool(_cp_options.enable_load_balance)
        )
        scorer_fn, scorer_kwargs = _build_scorer()

        call_id = _PRESS_RING_ATTENTION_CALL_COUNT
        _PRESS_ACTIVE_CALL_ID = call_id
        try:
            _press_log(
                f"ring_enter call_id={call_id} scorer={_PRESS_CONFIG['scorer']} "
                f"ratio={_PRESS_CONFIG['compression_ratio']} "
                f"rotate={_cp_options.rotate_method} lb={_cp_options.enable_load_balance} "
                f"q={tuple(query.shape)} k={tuple(key.shape)} v={tuple(value.shape)} "
                f"q_heads={query.size(1) if query.dim() > 1 else -1} "
                f"kv_heads={key.size(1) if key.dim() > 1 else -1}"
            )

            # --- Prune local KV for communication (not for local compute) ---
            send_key, send_value, meta = select_kv_by_scoring(
                key,
                value,
                seq_dim=seq_dim,
                compression_ratio=float(_PRESS_CONFIG["compression_ratio"]),
                scorer_fn=scorer_fn,
                scorer_kwargs=scorer_kwargs,
                preserve_load_balance_chunks=preserve_lb,
            )
            send_key_numel = send_key.numel()
            send_key_shape = tuple(send_key.shape)
            send_value_shape = tuple(send_value.shape)

            _press_log(
                f"ring_pruned call_id={call_id} "
                f"send_k={send_key_shape} send_v={send_value_shape} "
                f"send_numel={send_key.numel() + send_value.numel()} "
                f"keeps={meta['segment_keeps']}"
            )

            # Flush all pending GPU ops from scoring/selection before NCCL.
            # Without this, async CUDA ops from topk/gather may still be in-flight
            # on the compute stream when the NCCL all_gather allocates its output
            # buffer, which can lead to illegal memory access errors.
            torch.cuda.synchronize()

            sdpa_merger = _SDPAMerger(_cp_options.convert_to_f32, seq_dim=seq_dim)
            rotater = _create_rotater(pg, 2)
            rest = []

            for i in range(size):
                # ---- Receive remote KV (steps i>0) ----
                if i > 0:
                    next_kv = rotater.next_buffer()
                    _press_log(
                        f"ring_recv call_id={call_id} iter={i} recv_numel={next_kv.numel()}"
                    )
                    curr_key = next_kv[:send_key_numel].reshape(send_key_shape)
                    curr_value = next_kv[send_key_numel:].reshape(send_value_shape)
                else:
                    # i=0: use FULL local KV so is_causal=True works correctly.
                    # The bottom-right causal mask with halved KV would zero out
                    # the first seq_len//2 queries and freeze their LSE at +inf,
                    # making all subsequent SDPAMerger updates ineffective.
                    curr_key = key
                    curr_value = value

                # ---- Send KV into the ring ----
                if i < (size - 1):
                    # At i=0: send pruned KV (communication reduction).
                    # At i>0: forward the received pruned KV to the next rank.
                    kv_to_send = (
                        torch.cat([send_key.flatten(), send_value.flatten()])
                        if i == 0
                        else torch.cat([curr_key.flatten(), curr_value.flatten()])
                    )
                    _press_log(
                        f"ring_send call_id={call_id} iter={i} send_numel={kv_to_send.numel()} "
                        f"local_full={'yes' if i == 0 else 'no'}"
                    )
                    rotater.exchange_buffers(kv_to_send)

                # ---- Determine causal behavior ----
                is_causal_behavior = _is_causal_behavior(
                    rank=rank, world_size=size, i=i, is_causal=is_causal
                )
                if is_causal_behavior == _CausalBehavior.SKIP:
                    _press_log(f"ring_skip call_id={call_id} iter={i}")
                    continue

                # ---- Select q, k, v for this SDPA call ----
                # At i=0: curr_key/curr_value are full local KV.
                # At i>0: curr_key/curr_value are pruned remote KV (seq_len//2 * (1-ratio)).
                # The load-balance chunk(2) branches are semantically correct:
                #   - i>0, i<=rank: take first half-chunk of remote pruned KV
                #   - i>0, i>rank:  take second half-chunk of local Q, use full remote pruned KV
                if i == 0 or (not _cp_options.enable_load_balance or not is_causal):
                    q, k, v, partial = query, curr_key, curr_value, False
                elif i <= rank:
                    q, k, v, partial = (
                        query,
                        curr_key.chunk(2, dim=2)[0],
                        curr_value.chunk(2, dim=2)[0],
                        False,
                    )
                else:
                    q, k, v, partial = query.chunk(2, dim=2)[1], curr_key, curr_value, True

                _press_log(
                    f"ring_attn call_id={call_id} iter={i} partial={partial} "
                    f"q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)} "
                    f"q_heads={q.size(1) if q.dim() > 1 else -1} "
                    f"kv_heads={k.size(1) if k.dim() > 1 else -1} "
                    f"causal={is_causal_behavior.value}"
                )

                k_attn, v_attn = _maybe_expand_kv_heads(q, k, v)
                if _press_log_enabled() and (k_attn.shape != k.shape or v_attn.shape != v.shape):
                    _press_log(
                        f"gqa_expand call_id={call_id} iter={i} "
                        f"k={tuple(k.shape)} -> {tuple(k_attn.shape)} "
                        f"v={tuple(v.shape)} -> {tuple(v_attn.shape)}"
                    )
                out, logsumexp, *rest = op(
                    q, k_attn, v_attn,
                    is_causal=is_causal_behavior.value,
                    **kwargs,
                )
                sdpa_merger.step(out, logsumexp, partial)

            return *sdpa_merger.results(), *rest
        finally:
            _PRESS_ACTIVE_CALL_ID = None
            _PRESS_RING_ATTENTION_CALL_COUNT += 1

    attention_module._templated_ring_attention = patched_ring_attention


def _restore_original_ring_attention():
    global _ORIGINAL_RING_ATTENTION
    if _ORIGINAL_RING_ATTENTION is None:
        return
    import torch.distributed.tensor.experimental._attention as attention_module
    attention_module._templated_ring_attention = _ORIGINAL_RING_ATTENTION


# ---------------------------------------------------------------------------
# Enable / disable for KnormPress
# ---------------------------------------------------------------------------

def enable_knorm_press(
    compression_ratio: float = 0.5,
    preserve_load_balance_chunks: bool = True,
):
    """Enable KnormPress CP ring eviction (keeps tokens with highest key L2 norm)."""
    global _PRESS_ENABLED
    _PRESS_CONFIG["scorer"] = "knorm"
    _PRESS_CONFIG["compression_ratio"] = float(compression_ratio)
    _PRESS_CONFIG["preserve_load_balance_chunks"] = bool(preserve_load_balance_chunks)
    _PRESS_ENABLED = True
    if _rank0():
        print(
            f"[KV-PRESS] KnormPress enabled: "
            f"compression_ratio={compression_ratio:.4f}, "
            f"preserve_lb_chunks={preserve_load_balance_chunks}",
            flush=True,
        )


def disable_knorm_press():
    global _PRESS_ENABLED
    _PRESS_ENABLED = False
    if _rank0():
        print("[KV-PRESS] KnormPress disabled", flush=True)


# ---------------------------------------------------------------------------
# Enable / disable for CURPress
# ---------------------------------------------------------------------------

def enable_cur_press(
    compression_ratio: float = 0.5,
    preserve_load_balance_chunks: bool = True,
    num_sinks: int = 128,
    leverage_type: Literal["key", "value", "kv_avg", "kv_product"] = "kv_product",
    use_random_leverage: bool = False,
    use_local_approximation: bool = True,
    local_window_size: int = 16,
):
    """Enable CURPress CP ring eviction (keeps tokens by CUR leverage scores)."""
    global _PRESS_ENABLED
    _PRESS_CONFIG.update({
        "scorer": "cur",
        "compression_ratio": float(compression_ratio),
        "preserve_load_balance_chunks": bool(preserve_load_balance_chunks),
        "num_sinks": int(num_sinks),
        "leverage_type": str(leverage_type),
        "use_random_leverage": bool(use_random_leverage),
        "use_local_approximation": bool(use_local_approximation),
        "local_window_size": int(local_window_size),
    })
    _PRESS_ENABLED = True
    if _rank0():
        print(
            f"[KV-PRESS] CURPress enabled: "
            f"compression_ratio={compression_ratio:.4f}, "
            f"leverage_type={leverage_type}, "
            f"num_sinks={num_sinks}, "
            f"use_local_approx={use_local_approximation}(w={local_window_size}), "
            f"preserve_lb_chunks={preserve_load_balance_chunks}",
            flush=True,
        )


def disable_cur_press():
    global _PRESS_ENABLED
    _PRESS_ENABLED = False
    if _rank0():
        print("[KV-PRESS] CURPress disabled", flush=True)


# ---------------------------------------------------------------------------
# Enable / disable for LagKVPress
# ---------------------------------------------------------------------------

def enable_lagkv_press(
    compression_ratio: float = 0.5,
    preserve_load_balance_chunks: bool = True,
    n_sink: int = 64,
    lag_size: int = 128,
):
    """
    Enable LagKVPress CP ring eviction.

    Tokens are scored by their lag-relative information: each partition is
    evaluated against the next partition as a reference.  Sink tokens
    (``n_sink``) and the tail (last reference partition + remainder) are
    always kept.

    Parameters
    ----------
    compression_ratio : float
        Fraction of KV tokens to remove before ring communication.
    preserve_load_balance_chunks : bool
        Apply scoring independently to each half-chunk so PyTorch CP's
        ``chunk(2, dim=2)`` load-balance logic remains valid.
    n_sink : int
        Number of initial tokens always preserved (attention sinks).
    lag_size : int
        Partition size for lag-relative scoring.  Each CP shard must be
        at least ``n_sink + 2 * lag_size`` tokens for compression to
        trigger; shorter shards are left uncompressed.
    """
    global _PRESS_ENABLED
    _PRESS_CONFIG.update({
        "scorer": "lagkv",
        "compression_ratio": float(compression_ratio),
        "preserve_load_balance_chunks": bool(preserve_load_balance_chunks),
        "lagkv_n_sink": int(n_sink),
        "lagkv_lag_size": int(lag_size),
    })
    _PRESS_ENABLED = True
    if _rank0():
        print(
            f"[KV-PRESS] LagKVPress enabled: "
            f"compression_ratio={compression_ratio:.4f}, "
            f"n_sink={n_sink}, lag_size={lag_size}, "
            f"preserve_lb_chunks={preserve_load_balance_chunks}",
            flush=True,
        )


def disable_lagkv_press():
    global _PRESS_ENABLED
    _PRESS_ENABLED = False
    if _rank0():
        print("[KV-PRESS] LagKVPress disabled", flush=True)


def press_enabled() -> bool:
    return _PRESS_ENABLED


# ---------------------------------------------------------------------------
# CommTransform wrappers (for hybrid / pipeline integration)
# ---------------------------------------------------------------------------

class KnormPressTransform(CommTransform):
    """
    CommTransform adapter for KnormPress CP ring eviction.

    Usage::

        t = KnormPressTransform(compression_ratio=0.5)
        t.setup()
        # ... run model ...
        t.cleanup()
    """

    def __init__(
        self,
        compression_ratio: float = 0.5,
        preserve_load_balance_chunks: bool = True,
    ):
        self.compression_ratio = float(compression_ratio)
        self.preserve_load_balance_chunks = bool(preserve_load_balance_chunks)
        self._runtime_active = False

    def setup(self):
        enable_knorm_press(
            compression_ratio=self.compression_ratio,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
        )
        _patch_ring_attention_for_press()
        _patch_alltoall_rotater_for_press()
        self._runtime_active = True
        if _rank0():
            print("✓ KnormPress CP ring eviction ready", flush=True)

    def cleanup(self):
        disable_knorm_press()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_press()
        self._runtime_active = False

    def ensure_active(self):
        if self._runtime_active:
            return
        enable_knorm_press(
            compression_ratio=self.compression_ratio,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
        )
        _patch_ring_attention_for_press()
        _patch_alltoall_rotater_for_press()
        self._runtime_active = True

    def suspend_for_decode(self):
        if not self._runtime_active:
            return
        disable_knorm_press()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_press()
        self._runtime_active = False

    def pre(self, op_name: str, args, kwargs, scope: dict):
        return args, kwargs, None

    def post(self, op_name: str, out, token, scope: dict):
        return out


class CURPressTransform(CommTransform):
    """
    CommTransform adapter for CURPress CP ring eviction.

    Usage::

        t = CURPressTransform(compression_ratio=0.5, leverage_type="kv_product")
        t.setup()
        # ... run model ...
        t.cleanup()
    """

    def __init__(
        self,
        compression_ratio: float = 0.5,
        preserve_load_balance_chunks: bool = True,
        num_sinks: int = 128,
        leverage_type: Literal["key", "value", "kv_avg", "kv_product"] = "kv_product",
        use_random_leverage: bool = False,
        use_local_approximation: bool = True,
        local_window_size: int = 16,
    ):
        self.compression_ratio = float(compression_ratio)
        self.preserve_load_balance_chunks = bool(preserve_load_balance_chunks)
        self.num_sinks = int(num_sinks)
        self.leverage_type = str(leverage_type)
        self.use_random_leverage = bool(use_random_leverage)
        self.use_local_approximation = bool(use_local_approximation)
        self.local_window_size = int(local_window_size)
        self._runtime_active = False

    def setup(self):
        enable_cur_press(
            compression_ratio=self.compression_ratio,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
            num_sinks=self.num_sinks,
            leverage_type=self.leverage_type,
            use_random_leverage=self.use_random_leverage,
            use_local_approximation=self.use_local_approximation,
            local_window_size=self.local_window_size,
        )
        _patch_ring_attention_for_press()
        _patch_alltoall_rotater_for_press()
        self._runtime_active = True
        if _rank0():
            print("✓ CURPress CP ring eviction ready", flush=True)

    def cleanup(self):
        disable_cur_press()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_press()
        self._runtime_active = False

    def ensure_active(self):
        if self._runtime_active:
            return
        enable_cur_press(
            compression_ratio=self.compression_ratio,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
            num_sinks=self.num_sinks,
            leverage_type=self.leverage_type,
            use_random_leverage=self.use_random_leverage,
            use_local_approximation=self.use_local_approximation,
            local_window_size=self.local_window_size,
        )
        _patch_ring_attention_for_press()
        _patch_alltoall_rotater_for_press()
        self._runtime_active = True

    def suspend_for_decode(self):
        if not self._runtime_active:
            return
        disable_cur_press()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_press()
        self._runtime_active = False

    def pre(self, op_name: str, args, kwargs, scope: dict):
        return args, kwargs, None

    def post(self, op_name: str, out, token, scope: dict):
        return out


class LagKVPressTransform(CommTransform):
    """
    CommTransform adapter for LagKVPress CP ring eviction.

    Usage::

        t = LagKVPressTransform(compression_ratio=0.5, n_sink=64, lag_size=128)
        t.setup()
        # ... run model ...
        t.cleanup()
    """

    def __init__(
        self,
        compression_ratio: float = 0.5,
        preserve_load_balance_chunks: bool = True,
        n_sink: int = 64,
        lag_size: int = 128,
    ):
        self.compression_ratio = float(compression_ratio)
        self.preserve_load_balance_chunks = bool(preserve_load_balance_chunks)
        self.n_sink = int(n_sink)
        self.lag_size = int(lag_size)
        self._runtime_active = False

    def setup(self):
        enable_lagkv_press(
            compression_ratio=self.compression_ratio,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
            n_sink=self.n_sink,
            lag_size=self.lag_size,
        )
        _patch_ring_attention_for_press()
        _patch_alltoall_rotater_for_press()
        self._runtime_active = True
        if _rank0():
            print("✓ LagKVPress CP ring eviction ready", flush=True)

    def cleanup(self):
        disable_lagkv_press()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_press()
        self._runtime_active = False

    def ensure_active(self):
        if self._runtime_active:
            return
        enable_lagkv_press(
            compression_ratio=self.compression_ratio,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
            n_sink=self.n_sink,
            lag_size=self.lag_size,
        )
        _patch_ring_attention_for_press()
        _patch_alltoall_rotater_for_press()
        self._runtime_active = True

    def suspend_for_decode(self):
        if not self._runtime_active:
            return
        disable_lagkv_press()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_press()
        self._runtime_active = False

    def pre(self, op_name: str, args, kwargs, scope: dict):
        return args, kwargs, None

    def post(self, op_name: str, out, token, scope: dict):
        return out


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def make_knorm_press_transform(
    compression_ratio: float = 0.5,
    preserve_load_balance_chunks: bool = True,
) -> KnormPressTransform:
    return KnormPressTransform(
        compression_ratio=compression_ratio,
        preserve_load_balance_chunks=preserve_load_balance_chunks,
    )


def make_cur_press_transform(
    compression_ratio: float = 0.5,
    preserve_load_balance_chunks: bool = True,
    num_sinks: int = 128,
    leverage_type: Literal["key", "value", "kv_avg", "kv_product"] = "kv_product",
    use_random_leverage: bool = False,
    use_local_approximation: bool = True,
    local_window_size: int = 16,
) -> CURPressTransform:
    return CURPressTransform(
        compression_ratio=compression_ratio,
        preserve_load_balance_chunks=preserve_load_balance_chunks,
        num_sinks=num_sinks,
        leverage_type=leverage_type,
        use_random_leverage=use_random_leverage,
        use_local_approximation=use_local_approximation,
        local_window_size=local_window_size,
    )


def make_lagkv_press_transform(
    compression_ratio: float = 0.5,
    preserve_load_balance_chunks: bool = True,
    n_sink: int = 64,
    lag_size: int = 128,
) -> LagKVPressTransform:
    return LagKVPressTransform(
        compression_ratio=compression_ratio,
        preserve_load_balance_chunks=preserve_load_balance_chunks,
        n_sink=n_sink,
        lag_size=lag_size,
    )
