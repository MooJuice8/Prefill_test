import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as fc
from torch.distributed.device_mesh import DeviceMesh

from .quant_dual import CommTransform


_SIMPLE_MERGE_CONFIG = {
    "preserve_load_balance_chunks": True,
}

_SIMPLE_MERGE_ENABLED = False
_ORIGINAL_RING_ATTENTION = None
_ORIGINAL_ALLTOALL_FUNCTIONS = {}
_SIMPLE_MERGE_RING_ATTENTION_CALL_COUNT = 0
_SIMPLE_MERGE_ACTIVE_CALL_ID = None


def _simple_merge_log_enabled() -> bool:
    return os.environ.get("LONGBENCH_LOG_KV_MERGE_SIMPLE", "0") == "1"


def _rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def _resolve_process_group(group):
    if group is None:
        return None
    if isinstance(group, DeviceMesh):
        return group.get_group()
    return group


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
        return k, v
    repeat_factor = q_heads // kv_heads
    return k.repeat_interleave(repeat_factor, dim=1), v.repeat_interleave(repeat_factor, dim=1)


def _simple_merge_log(msg: str) -> None:
    if not _simple_merge_log_enabled():
        return
    if dist.is_initialized():
        try:
            rank = dist.get_rank()
        except Exception:
            rank = 0
    else:
        rank = 0
    print(f"[KV-MERGE-SIMPLE][r{rank}] {msg}", flush=True)


def _get_current_layer_id() -> int:
    if _SIMPLE_MERGE_ACTIVE_CALL_ID is not None:
        return int(_SIMPLE_MERGE_ACTIVE_CALL_ID)
    return int(_SIMPLE_MERGE_RING_ATTENTION_CALL_COUNT)


def enable_simple_merge(
    preserve_load_balance_chunks: bool = True,
):
    global _SIMPLE_MERGE_ENABLED
    _SIMPLE_MERGE_CONFIG["preserve_load_balance_chunks"] = bool(
        preserve_load_balance_chunks
    )
    _SIMPLE_MERGE_ENABLED = True
    if _rank0():
        print(
            "[KV-MERGE-SIMPLE] Enabled: "
            f"preserve_lb_chunks={_SIMPLE_MERGE_CONFIG['preserve_load_balance_chunks']}",
            flush=True,
        )


def disable_simple_merge():
    global _SIMPLE_MERGE_ENABLED
    _SIMPLE_MERGE_ENABLED = False
    if _rank0():
        print("[KV-MERGE-SIMPLE] Disabled", flush=True)


def simple_merge_enabled() -> bool:
    return _SIMPLE_MERGE_ENABLED


@dataclass
class PairInfo:
    start: int
    end: int

    @property
    def size(self) -> int:
        return self.end - self.start


def _pairwise_merge_segment(
    k_seg: torch.Tensor,
    v_seg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
    seg_len = int(k_seg.size(0))
    if seg_len % 2 != 0:
        raise ValueError(f"Simple pairwise merge requires even segment length, got {seg_len}")

    pair_count = seg_len // 2
    pair_shape = (pair_count, 2) + tuple(k_seg.shape[1:])
    k_pairs = k_seg.contiguous().view(pair_shape)
    v_pairs = v_seg.contiguous().view(pair_shape)
    merged_k = k_pairs.float().mean(dim=1).to(k_seg.dtype).contiguous()
    merged_v = v_pairs.float().mean(dim=1).to(v_seg.dtype).contiguous()
    group_sizes = [2] * pair_count
    pivots = list(range(0, seg_len, 2))
    _simple_merge_log(
        f"segment_pairwise_merge seg_len={seg_len} pair_count={pair_count} "
        f"k_pair_shape={tuple(k_pairs.shape)} merged_shape={tuple(merged_k.shape)}"
    )
    return merged_k, merged_v, group_sizes, pivots


def simple_pairwise_merge_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    seq_dim: int,
    preserve_load_balance_chunks: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if key.shape != value.shape:
        raise ValueError(
            f"Key/value shape mismatch: {tuple(key.shape)} vs {tuple(value.shape)}"
        )
    if key.dim() not in (3, 4):
        raise ValueError(
            f"Expected rank-3 or rank-4 KV tensors, got shape={tuple(key.shape)}"
        )

    seq_len = int(key.size(seq_dim))
    if seq_len <= 0 or seq_len % 2 != 0:
        raise ValueError(
            f"Simple pairwise merge requires an even sequence length, got seq_len={seq_len}"
        )

    key_seq_first = key.movedim(seq_dim, 0).contiguous()
    value_seq_first = value.movedim(seq_dim, 0).contiguous()

    if preserve_load_balance_chunks:
        if seq_len % 4 != 0:
            raise ValueError(
                f"Simple pairwise merge with load-balance chunk preservation requires seq_len % 4 == 0, got {seq_len}"
            )
        segment_lengths = [seq_len // 2, seq_len // 2]
    else:
        segment_lengths = [seq_len]

    merged_key_segments = []
    merged_value_segments = []
    group_sizes = []
    pivots = []
    start = 0
    for segment_len in segment_lengths:
        end = start + segment_len
        merged_k_seg, merged_v_seg, seg_group_sizes, seg_pivots = _pairwise_merge_segment(
            key_seq_first[start:end],
            value_seq_first[start:end],
        )
        merged_key_segments.append(merged_k_seg)
        merged_value_segments.append(merged_v_seg)
        group_sizes.extend(seg_group_sizes)
        pivots.extend([start + pivot for pivot in seg_pivots])
        start = end

    merged_key = torch.cat(merged_key_segments, dim=0).movedim(0, seq_dim).contiguous()
    merged_value = torch.cat(merged_value_segments, dim=0).movedim(0, seq_dim).contiguous()

    meta = {
        "input_tokens": seq_len,
        "output_tokens": int(merged_key.size(seq_dim)),
        "target_tokens": seq_len // 2,
        "segment_lengths": segment_lengths,
        "segment_targets": [segment_len // 2 for segment_len in segment_lengths],
        "group_sizes": group_sizes,
        "pivot_indices": pivots,
    }
    _simple_merge_log(
        f"merge_complete seq_dim={seq_dim} input_shape={tuple(key.shape)} output_shape={tuple(merged_key.shape)} "
        f"segment_lengths={segment_lengths} group_count={len(group_sizes)}"
    )
    return merged_key, merged_value, meta


def _log_merge_event(
    group,
    seq_dim: int,
    original_key: torch.Tensor,
    merged_key: torch.Tensor,
    meta: dict,
):
    if not _simple_merge_log_enabled():
        return
    pg = _resolve_process_group(group)
    if dist.is_initialized():
        global_rank = dist.get_rank()
        cp_rank = dist.get_rank(pg) if pg is not None else global_rank
        cp_world_size = dist.get_world_size(pg) if pg is not None else dist.get_world_size()
    else:
        global_rank = 0
        cp_rank = 0
        cp_world_size = 1
    print(
        f"[KV-MERGE-SIMPLE] global_rank={global_rank} cp_rank={cp_rank}/{cp_world_size} "
        f"seq_dim={seq_dim} in_seq={meta['input_tokens']} out_seq={meta['output_tokens']} "
        f"group_count={len(meta['group_sizes'])} orig_shape={tuple(original_key.shape)} "
        f"merged_shape={tuple(merged_key.shape)}",
        flush=True,
    )


def _patch_alltoall_rotater_for_simple_merge():
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    if "_AllToAllRotater_exchange_buffers_simple_merge" not in _ORIGINAL_ALLTOALL_FUNCTIONS:
        _ORIGINAL_ALLTOALL_FUNCTIONS["_AllToAllRotater_exchange_buffers_simple_merge"] = (
            _AllToAllRotater.exchange_buffers
        )
    if "_AllToAllRotater_next_buffer_simple_merge" not in _ORIGINAL_ALLTOALL_FUNCTIONS:
        _ORIGINAL_ALLTOALL_FUNCTIONS["_AllToAllRotater_next_buffer_simple_merge"] = (
            _AllToAllRotater.next_buffer
        )

    def patched_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
        if not _SIMPLE_MERGE_ENABLED:
            return _ORIGINAL_ALLTOALL_FUNCTIONS[
                "_AllToAllRotater_exchange_buffers_simple_merge"
            ](self, curr_buffer)

        current_layer = _get_current_layer_id()
        if getattr(self, "_simple_merge_layer", None) != current_layer:
            self._simple_merge_layer = current_layer
            self._simple_merge_step = 0
            self._simple_merge_flat_buf = None

        step = getattr(self, "_simple_merge_step", 0)
        size = dist.get_world_size(self._pg)
        dsts = list(range(1, size)) + [0]

        if step == 0:
            send_flat = curr_buffer.contiguous().view(-1)
        else:
            send_flat = getattr(self, "_simple_merge_flat_buf", None)
            if send_flat is None:
                send_flat = curr_buffer.contiguous().view(-1)

        self._buffer = fc.permute_tensor(send_flat, dsts, self._pg)
        self._simple_merge_flat_buf = send_flat
        self._simple_merge_step = step + 1
        return None

    def patched_next_buffer(self) -> torch.Tensor:
        current_layer = _get_current_layer_id()
        if getattr(self, "_simple_merge_layer", None) != current_layer:
            return _ORIGINAL_ALLTOALL_FUNCTIONS[
                "_AllToAllRotater_next_buffer_simple_merge"
            ](self)

        assert self._buffer is not None
        recv = self._buffer.wait() if hasattr(self._buffer, "wait") else self._buffer
        self._simple_merge_flat_buf = recv.contiguous()
        return self._simple_merge_flat_buf

    _AllToAllRotater.exchange_buffers = patched_exchange_buffers
    _AllToAllRotater.next_buffer = patched_next_buffer


def _restore_alltoall_rotater_for_simple_merge():
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    orig_ex = _ORIGINAL_ALLTOALL_FUNCTIONS.get(
        "_AllToAllRotater_exchange_buffers_simple_merge"
    )
    orig_nb = _ORIGINAL_ALLTOALL_FUNCTIONS.get(
        "_AllToAllRotater_next_buffer_simple_merge"
    )
    if orig_ex is not None:
        _AllToAllRotater.exchange_buffers = orig_ex
        del _ORIGINAL_ALLTOALL_FUNCTIONS[
            "_AllToAllRotater_exchange_buffers_simple_merge"
        ]
    if orig_nb is not None:
        _AllToAllRotater.next_buffer = orig_nb
        del _ORIGINAL_ALLTOALL_FUNCTIONS[
            "_AllToAllRotater_next_buffer_simple_merge"
        ]


def _patch_ring_attention_for_simple_merge():
    global _ORIGINAL_RING_ATTENTION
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

    def patched_ring_attention(
        group,
        seq_dim,
        op,
        query,
        key,
        value,
        is_causal=False,
        **kwargs,
    ):
        global _SIMPLE_MERGE_ACTIVE_CALL_ID, _SIMPLE_MERGE_RING_ATTENTION_CALL_COUNT
        if not _SIMPLE_MERGE_ENABLED:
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
        assert isinstance(pg, dist.ProcessGroup), (
            "process group must be single dimension"
        )
        rank = dist.get_rank(pg)
        size = dist.get_world_size(pg)

        key = key.contiguous()
        value = value.contiguous()

        preserve_lb = bool(_SIMPLE_MERGE_CONFIG["preserve_load_balance_chunks"]) and bool(
            _cp_options.enable_load_balance
        )
        call_id = _SIMPLE_MERGE_RING_ATTENTION_CALL_COUNT
        _SIMPLE_MERGE_ACTIVE_CALL_ID = call_id
        try:
            _simple_merge_log(
                f"ring_enter call_id={call_id} rotate_method={_cp_options.rotate_method} "
                f"load_balance={_cp_options.enable_load_balance} seq_dim={seq_dim} "
                f"q_shape={tuple(query.shape)} k_shape={tuple(key.shape)} v_shape={tuple(value.shape)}"
            )
            send_key, send_value, merge_meta = simple_pairwise_merge_kv(
                key,
                value,
                seq_dim=seq_dim,
                preserve_load_balance_chunks=preserve_lb,
            )
            _log_merge_event(group, seq_dim, key, send_key, merge_meta)

            send_key_numel = send_key.numel()
            send_key_shape = tuple(send_key.shape)
            send_value_shape = tuple(send_value.shape)

            sdpa_merger = _SDPAMerger(_cp_options.convert_to_f32, seq_dim=seq_dim)
            rotater = _create_rotater(pg, 2)
            next_kv = None
            rest = []

            for i in range(size):
                if i > 0:
                    # Receive merged KV from the previous rank in the ring.
                    next_kv = rotater.next_buffer()
                    curr_key = next_kv[:send_key_numel].reshape(send_key_shape)
                    curr_value = next_kv[send_key_numel:].reshape(send_value_shape)
                else:
                    # i=0: use FULL local KV for the local SDPA so that is_causal=True
                    # works correctly.  With merged (half-length) KV the bottom-right
                    # causal mask zeros out the first seq_len//2 queries and fixes their
                    # LSE at +inf, making all subsequent SDPAMerger updates a no-op for
                    # those positions.  Only the buffer we *send* into the ring is merged.
                    curr_key = key
                    curr_value = value

                if i < (size - 1):
                    # At i=0 send the pre-merged KV; at i>0 forward what we received.
                    kv_to_send = (
                        torch.cat([send_key.flatten(), send_value.flatten()])
                        if i == 0
                        else torch.cat([curr_key.flatten(), curr_value.flatten()])
                    )
                    next_kv = rotater.exchange_buffers(kv_to_send)

                is_causal_behavior = _is_causal_behavior(
                    rank=rank, world_size=size, i=i, is_causal=is_causal
                )
                if is_causal_behavior == _CausalBehavior.SKIP:
                    continue

                if i == 0 or (not _cp_options.enable_load_balance or not is_causal):
                    q, k, v, partial = (query, curr_key, curr_value, False)
                elif i <= rank:
                    q, k, v, partial = (
                        query,
                        curr_key.chunk(2, dim=2)[0],
                        curr_value.chunk(2, dim=2)[0],
                        False,
                    )
                else:
                    q, k, v, partial = query.chunk(2, dim=2)[1], curr_key, curr_value, True

                k_attn, v_attn = _maybe_expand_kv_heads(q, k, v)
                out, logsumexp, *rest = op(
                    q,
                    k_attn,
                    v_attn,
                    is_causal=is_causal_behavior.value,
                    **kwargs,
                )
                sdpa_merger.step(out, logsumexp, partial)

            return *sdpa_merger.results(), *rest
        finally:
            _SIMPLE_MERGE_ACTIVE_CALL_ID = None
            _SIMPLE_MERGE_RING_ATTENTION_CALL_COUNT += 1

    attention_module._templated_ring_attention = patched_ring_attention


def _restore_original_ring_attention():
    global _ORIGINAL_RING_ATTENTION
    if _ORIGINAL_RING_ATTENTION is None:
        return
    import torch.distributed.tensor.experimental._attention as attention_module

    attention_module._templated_ring_attention = _ORIGINAL_RING_ATTENTION


class SimpleMergeTransform(CommTransform):
    def __init__(
        self,
        preserve_load_balance_chunks: bool = True,
    ):
        self.preserve_load_balance_chunks = bool(preserve_load_balance_chunks)
        self._runtime_active = False

    def setup(self):
        enable_simple_merge(
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
        )
        _patch_ring_attention_for_simple_merge()
        _patch_alltoall_rotater_for_simple_merge()
        self._runtime_active = True
        if _rank0():
            print("✓ Simple pairwise KV merge ready", flush=True)

    def cleanup(self):
        disable_simple_merge()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_simple_merge()
        self._runtime_active = False

    def ensure_active(self):
        if self._runtime_active:
            return
        enable_simple_merge(
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
        )
        _patch_ring_attention_for_simple_merge()
        _patch_alltoall_rotater_for_simple_merge()
        self._runtime_active = True

    def suspend_for_decode(self):
        if not self._runtime_active:
            return
        disable_simple_merge()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_simple_merge()
        self._runtime_active = False

    def pre(self, op_name: str, args, kwargs, scope: dict):
        return args, kwargs, None

    def post(self, op_name: str, out, token, scope: dict):
        return out


def make_simple_merge_transform(
    preserve_load_balance_chunks: bool = True,
) -> SimpleMergeTransform:
    return SimpleMergeTransform(
        preserve_load_balance_chunks=preserve_load_balance_chunks,
    )
