#!/usr/bin/env python3
"""
Monkey patch PyTorch CP ring attention so GQA K/V stay reduced during
communication and are expanded only for the local SDPA call.
"""
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist

_PATCHED = False
_ORIGINAL_RING_ATTENTION = None
_ORIGINAL_SDPA_ATTENTION = None
_ORIGINAL_CONTEXT_PARALLEL = None
_PATCH_LOGGED = False
_SDPA_PATCH_LOGGED = False
_LOG_COMM = os.environ.get("PREFILL_GQA_LOG_COMM", "0") == "1"
_GQA_PREFILL_ACTIVE = 0


def _repeat_kv_heads(tensor: torch.Tensor, repeat_factor: int) -> torch.Tensor:
    if repeat_factor <= 1:
        return tensor
    batch_size, kv_heads, seq_len, head_dim = tensor.shape
    tensor = tensor[:, :, None, :, :].expand(batch_size, kv_heads, repeat_factor, seq_len, head_dim)
    return tensor.reshape(batch_size, kv_heads * repeat_factor, seq_len, head_dim)


def _resolve_process_group(group):
    try:
        from torch.distributed.device_mesh import DeviceMesh

        if isinstance(group, DeviceMesh):
            return group.get_group()
    except Exception:
        pass
    return group


def _maybe_expand_for_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.dim() < 2 or k.dim() < 2 or v.dim() < 2:
        return k, v
    q_heads = q.size(1)
    kv_heads = k.size(1)
    if q_heads == kv_heads:
        return k, v
    if kv_heads <= 0 or q_heads % kv_heads != 0:
        raise RuntimeError(
            f"GQA CP patch cannot expand KV cleanly: q_heads={q_heads}, kv_heads={kv_heads}"
        )
    repeat_factor = q_heads // kv_heads
    return _repeat_kv_heads(k, repeat_factor), _repeat_kv_heads(v, repeat_factor)


def _set_gqa_prefill_active(enabled: bool) -> None:
    global _GQA_PREFILL_ACTIVE
    if enabled:
        _GQA_PREFILL_ACTIVE += 1
    else:
        _GQA_PREFILL_ACTIVE = max(0, _GQA_PREFILL_ACTIVE - 1)
    if _GQA_PREFILL_ACTIVE > 0:
        os.environ["PREFILL_GQA_ACTIVE"] = "1"
    else:
        os.environ.pop("PREFILL_GQA_ACTIVE", None)


def is_gqa_prefill_active() -> bool:
    return _GQA_PREFILL_ACTIVE > 0


def apply_gqa_context_parallel_patch() -> None:
    global _PATCHED, _ORIGINAL_RING_ATTENTION, _ORIGINAL_SDPA_ATTENTION, _ORIGINAL_CONTEXT_PARALLEL, _PATCH_LOGGED, _SDPA_PATCH_LOGGED
    if _PATCHED:
        return

    import torch.distributed.tensor.experimental._attention as attention_module
    import torch.distributed.tensor.experimental as experimental_module
    import transformers.integrations.sdpa_attention as sdpa_module
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if _ORIGINAL_RING_ATTENTION is None:
        _ORIGINAL_RING_ATTENTION = attention_module._templated_ring_attention
    if _ORIGINAL_SDPA_ATTENTION is None:
        _ORIGINAL_SDPA_ATTENTION = sdpa_module.sdpa_attention_forward
    if _ORIGINAL_CONTEXT_PARALLEL is None:
        _ORIGINAL_CONTEXT_PARALLEL = experimental_module.context_parallel

    @contextmanager
    def patched_context_parallel(*args, **kwargs):
        _set_gqa_prefill_active(True)
        try:
            with _ORIGINAL_CONTEXT_PARALLEL(*args, **kwargs):
                yield
        finally:
            _set_gqa_prefill_active(False)

    def patched_sdpa_attention_forward(
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask,
        dropout: float = 0.0,
        scaling=None,
        is_causal=None,
        **kwargs,
    ):
        global _SDPA_PATCH_LOGGED

        cp_active = is_gqa_prefill_active()
        if not cp_active:
            return _ORIGINAL_SDPA_ATTENTION(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout=dropout,
                scaling=scaling,
                is_causal=is_causal,
                **kwargs,
            )

        if (
            _LOG_COMM
            and not _SDPA_PATCH_LOGGED
            and dist.is_initialized()
            and dist.get_rank() == 0
        ):
            q_heads = query.size(1) if hasattr(query, "size") and query.dim() >= 2 else None
            kv_heads = key.size(1) if hasattr(key, "size") and key.dim() >= 2 else None
            print(
                f"[GQA-SDPA-PATCH] cp_active=True skip_repeat_kv=True "
                f"q_heads={q_heads} kv_heads={kv_heads}",
                flush=True,
            )
            _SDPA_PATCH_LOGGED = True

        q_heads = query.size(1) if hasattr(query, "size") and query.dim() >= 2 else None
        kv_heads = key.size(1) if hasattr(key, "size") and key.dim() >= 2 else None
        enable_gqa = (
            q_heads is not None
            and kv_heads is not None
            and kv_heads > 0
            and q_heads != kv_heads
            and q_heads % kv_heads == 0
        )

        if attention_mask is not None and attention_mask.ndim == 4:
            attention_mask = attention_mask[:, :, :, : key.shape[-2]]

        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()

        if is_causal is None:
            is_causal = query.shape[2] > 1 and attention_mask is None and getattr(module, "is_causal", True)

        if torch.jit.is_tracing() and isinstance(is_causal, torch.Tensor):
            is_causal = is_causal.item()

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, None

    def patched_ring_attention(group, seq_dim, op, query, key, value, is_causal=False, **kwargs):
        global _PATCH_LOGGED
        pg = _resolve_process_group(group)
        if not is_causal and attention_module._cp_options.enable_load_balance:
            raise RuntimeError("Load balancing requires `is_causal=True`.")

        rank = dist.get_rank(pg)
        size = dist.get_world_size(pg)
        next_kv = None

        key = key.contiguous()
        value = value.contiguous()

        sdpa_merger = attention_module._SDPAMerger(
            attention_module._cp_options.convert_to_f32,
            seq_dim=seq_dim,
        )
        rotater = attention_module._create_rotater(pg, 2)

        if (
            _LOG_COMM
            and not _PATCH_LOGGED
            and dist.is_initialized()
            and dist.get_rank() == 0
        ):
            q_heads = query.size(1) if query.dim() >= 2 else None
            kv_heads = key.size(1) if key.dim() >= 2 else None
            print(
                f"[GQA-CP-PATCH] enabled q_heads={q_heads} kv_heads={kv_heads} "
                f"comm_keeps_reduced_kv=True expand_before_sdpa=True",
                flush=True,
            )
            _PATCH_LOGGED = True

        rest = []
        for i in range(size):
            if i > 0:
                next_kv = rotater.next_buffer()
                key = next_kv[: key.numel()].reshape(key.shape)
                value = next_kv[key.numel() :].reshape(value.shape)

            if i < (size - 1):
                if _LOG_COMM:
                    q_heads = query.size(1) if query.dim() >= 2 else None
                    kv_heads = key.size(1) if key.dim() >= 2 else None
                    repeat_factor = None
                    if q_heads is not None and kv_heads not in (None, 0):
                        repeat_factor = q_heads / kv_heads
                    print(
                        f"[GQA-CP-QKV] global_rank={dist.get_rank()} cp_rank={rank}/{size} "
                        f"iter={i} q={tuple(query.shape)} k={tuple(key.shape)} v={tuple(value.shape)} "
                        f"q_heads={q_heads} kv_heads={kv_heads} repeat_factor={repeat_factor}",
                        flush=True,
                    )
                next_kv = torch.cat([key.flatten(), value.flatten()])
                if _LOG_COMM:
                    print(
                        f"[GQA-CP-SEND] global_rank={dist.get_rank()} cp_rank={rank}/{size} "
                        f"iter={i} send_numel={next_kv.numel()} "
                        f"key_numel={key.numel()} value_numel={value.numel()}",
                        flush=True,
                    )
                next_kv = rotater.exchange_buffers(next_kv)

            is_causal_behavior = attention_module._is_causal_behavior(
                rank=rank,
                world_size=size,
                i=i,
                is_causal=is_causal,
            )

            if is_causal_behavior == attention_module._CausalBehavior.SKIP:
                continue

            if i == 0 or (not attention_module._cp_options.enable_load_balance or not is_causal):
                q, k, v, partial = (query, key, value, False)
            elif i <= rank:
                round_robin_cycle = 2
                q, k, v, partial = (
                    query,
                    key.chunk(round_robin_cycle, dim=seq_dim)[0],
                    value.chunk(round_robin_cycle, dim=seq_dim)[0],
                    False,
                )
            else:
                q, k, v, partial = (
                    query.chunk(2, dim=seq_dim)[1],
                    key,
                    value,
                    True,
                )

            k_attn, v_attn = _maybe_expand_for_attention(q, k, v)
            if _LOG_COMM:
                print(
                    f"[GQA-CP-ATTN] global_rank={dist.get_rank()} cp_rank={rank}/{size} "
                    f"iter={i} q={tuple(q.shape)} k_attn={tuple(k_attn.shape)} v_attn={tuple(v_attn.shape)}",
                    flush=True,
                )
            out, logsumexp, *rest = op(
                q,
                k_attn,
                v_attn,
                is_causal=is_causal_behavior.value,
                **kwargs,
            )
            sdpa_merger.step(out, logsumexp, partial)

        return *sdpa_merger.results(), *rest

    sdpa_module.sdpa_attention_forward = patched_sdpa_attention_forward
    ALL_ATTENTION_FUNCTIONS["sdpa"] = patched_sdpa_attention_forward
    experimental_module.context_parallel = patched_context_parallel
    attention_module._templated_ring_attention = patched_ring_attention
    _PATCHED = True
