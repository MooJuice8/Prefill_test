"""
Alltoall ring quantization (Pass-KV) with single quantize, forward int8, and
late dequant on receive.

Design:
- Quantize only at step 0 per layer.
- Forward the int8 shard + its scale around the ring without re-quantizing.
- Dequantize only in next_buffer() before returning to attention.
- Scale travels with the shard (permute_tensor on a scalar tensor).

Usage:
- Call `patch_alltoall_rotater_for_quant_ring(scaling_mode="local"|"global")`
  after selecting rotate_method=alltoall and enabling quantization.
- Optional envs:
    QUANT_RING_DEBUG=1   → rank0 layer0 logs send/recv details per step
    QUANT_RING_ASSERT=1  → assert scale finite and dequant range sane
"""

import os
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as fc

from .quant_dual import (
    make_kv_int8_transform_local,
    make_kv_int8_transform_global,
    Int8QuantTransform,
)

_ORIGINAL_FUNCTIONS = {}


def _debug_enabled() -> bool:
    return os.environ.get("QUANT_RING_DEBUG", "0") == "1"


def _assert_enabled() -> bool:
    return os.environ.get("QUANT_RING_ASSERT", "0") == "1"


def _get_current_layer_id():
    # Reuse recomputation_dual helper if available
    try:
        from .recomputation_dual import _get_current_layer_id as _g
        return _g()
    except Exception:
        return 0


def _ensure_quant_transform(scaling_mode: str) -> Int8QuantTransform:
    if scaling_mode == "global":
        return make_kv_int8_transform_global()
    return make_kv_int8_transform_local()


def patch_alltoall_rotater_for_quant_ring(scaling_mode: str = "local"):
    """Monkey-patch _AllToAllRotater to keep int8 on the ring."""
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    if "_AllToAllRotater_exchange_buffers_quant_ring" not in _ORIGINAL_FUNCTIONS:
        _ORIGINAL_FUNCTIONS["_AllToAllRotater_exchange_buffers_quant_ring"] = _AllToAllRotater.exchange_buffers
    if "_AllToAllRotater_next_buffer_quant_ring" not in _ORIGINAL_FUNCTIONS:
        _ORIGINAL_FUNCTIONS["_AllToAllRotater_next_buffer_quant_ring"] = _AllToAllRotater.next_buffer

    quant_transform = _ensure_quant_transform(scaling_mode)

    def patched_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
        # If disabled, fall back immediately
        if os.environ.get("QUANT_RING_ENABLE", "1") != "1":
            return _ORIGINAL_FUNCTIONS["_AllToAllRotater_exchange_buffers_quant_ring"](self, curr_buffer)

        current_layer = _get_current_layer_id()

        # Reset per-layer forwarding state
        if getattr(self, "_q_layer", None) != current_layer:
            self._q_layer = current_layer
            self._q_step = 0
            self._q_int8_buf = None
            self._q_scale_buf = None
            self._q_shape = None
            self._q_dtype = None
            self._q_scale_dtype = None
            self._q_scale_shape = None

        step = getattr(self, "_q_step", 0)

        # Rotation destinations
        size = dist.get_world_size(self._pg)
        dsts = list(range(1, size)) + [0]

        if step == 0:
            # Quantize once
            orig = curr_buffer.contiguous()
            q_int8, scale = quant_transform._quantize_int8(
                orig,
                tensor_type="kv_cache",
                pg=self._pg,
            )

            q_int8_flat = q_int8.contiguous().view(-1)
            scale_flat = scale.contiguous().view(-1) if torch.is_tensor(scale) else torch.tensor([scale], device=orig.device, dtype=torch.float32)

            # Send int8 and scale
            self._buffer = fc.permute_tensor(q_int8_flat, dsts, self._pg)
            self._q_scale_handle = fc.permute_tensor(scale_flat, dsts, self._pg)

            # Cache meta and what we sent (for forwarding next step)
            self._q_int8_buf = q_int8_flat
            self._q_scale_buf = scale_flat
            self._q_shape = orig.shape
            self._q_dtype = orig.dtype
            self._q_scale_dtype = scale_flat.dtype
            self._q_scale_shape = scale_flat.shape
            self._q_expected_numel = int(orig.numel())
            self._q_expected_scale_numel = int(scale_flat.numel())

            if _debug_enabled() and dist.get_rank() == 0 and current_layer == 0:
                print(f"[QUANT-RING][send] layer={current_layer} step={step} src=cache int8_numel={q_int8_flat.numel()} scale={scale_flat.flatten().tolist()}")
        else:
            # Forward received int8 + scale without re-quant
            if self._q_int8_buf is None or self._q_scale_buf is None:
                raise RuntimeError("Quant ring forwarding missing int8/scale buffers")

            self._buffer = fc.permute_tensor(self._q_int8_buf, dsts, self._pg)
            self._q_scale_handle = fc.permute_tensor(self._q_scale_buf, dsts, self._pg)

            if _debug_enabled() and dist.get_rank() == 0 and current_layer == 0:
                print(f"[QUANT-RING][send] layer={current_layer} step={step} src=forward int8_numel={self._q_int8_buf.numel()} scale_shape={tuple(self._q_scale_buf.shape)}")

        # advance step counter
        self._q_step = step + 1
        return None

    def patched_next_buffer(self) -> torch.Tensor:
        current_layer = _get_current_layer_id()
        if getattr(self, "_q_layer", None) != current_layer:
            # Not in quant ring mode for this layer; fall back
            return _ORIGINAL_FUNCTIONS["_AllToAllRotater_next_buffer_quant_ring"](self)

        assert self._buffer is not None
        int8_buf = self._buffer.wait() if hasattr(self._buffer, "wait") else self._buffer
        scale_buf = getattr(self, "_q_scale_handle", None)
        if scale_buf is None:
            raise RuntimeError("Quant ring missing scale handle on recv")
        scale_buf = scale_buf.wait() if hasattr(scale_buf, "wait") else scale_buf

        # Stash for forwarding next step
        self._q_int8_buf = int8_buf.contiguous()
        self._q_scale_buf = scale_buf.contiguous()

        if self._q_shape is None or self._q_dtype is None:
            raise RuntimeError("Quant ring missing shape/dtype metadata")

        # Basic consistency checks
        expected_numel = getattr(self, "_q_expected_numel", None)
        if expected_numel is not None and self._q_int8_buf.numel() != expected_numel:
            raise RuntimeError(
                f"Quant ring int8 numel mismatch: got {self._q_int8_buf.numel()}, expected {expected_numel}"
            )
        expected_scale_numel = getattr(self, "_q_expected_scale_numel", None)
        if expected_scale_numel is not None and self._q_scale_buf.numel() != expected_scale_numel:
            raise RuntimeError(
                f"Quant ring scale numel mismatch: got {self._q_scale_buf.numel()}, expected {expected_scale_numel}"
            )

        # Dequantize only now
        dequant = quant_transform._dequantize_int8(
            self._q_int8_buf,
            self._q_scale_buf,
            self._q_dtype,
        )

        if dequant.numel() != int(torch.prod(torch.tensor(self._q_shape))):
            raise RuntimeError(f"Quant ring dequant numel mismatch: got {dequant.numel()}, expected {self._q_shape}")

        if _assert_enabled():
            if not torch.isfinite(self._q_scale_buf).all():
                raise RuntimeError("Quant ring scale is not finite")
            if not torch.isfinite(dequant).all():
                raise RuntimeError("Quant ring dequant produced inf/NaN")

        if _debug_enabled() and dist.get_rank() == 0 and current_layer == 0:
            dq_min = float(dequant.min().item())
            dq_max = float(dequant.max().item())
            s_list = self._q_scale_buf.flatten().tolist()
            cp_world_size = dist.get_world_size(self._pg) if hasattr(self, "_pg") else dist.get_world_size()
            cp_rank = dist.get_rank(self._pg) if hasattr(self, "_pg") else dist.get_rank()
            q_step = getattr(self, "_q_step", None)
            expected_sender = None
            if q_step is not None and cp_world_size > 0:
                expected_sender = (cp_rank - (q_step - 1)) % cp_world_size
            int8_mean = float(self._q_int8_buf.float().mean().item())
            int8_std = float(self._q_int8_buf.float().std().item())
            dq_mean = float(dequant.float().mean().item())
            dq_std = float(dequant.float().std().item())
            print(
                f"[QUANT-RING][recv] layer={current_layer} step={q_step} "
                f"rank={cp_rank}/{cp_world_size} expected_sender={expected_sender} "
                f"int8_numel={self._q_int8_buf.numel()} int8_mean={int8_mean:.4f} int8_std={int8_std:.4f} "
                f"scale={s_list} dq_range=({dq_min:.4f},{dq_max:.4f}) dq_mean={dq_mean:.4f} dq_std={dq_std:.4f} "
                f"expected_numel={expected_numel}"
            )

        return dequant.contiguous().view(self._q_shape)

    def bound_exchange_buffers(self, curr_buffer):
        return patched_exchange_buffers(self, curr_buffer)

    def bound_next_buffer(self):
        return patched_next_buffer(self)

    _AllToAllRotater.exchange_buffers = bound_exchange_buffers
    _AllToAllRotater.next_buffer = bound_next_buffer
    _AllToAllRotater._patched_for_quant_ring = True

    if _debug_enabled() and dist.is_initialized() and dist.get_rank() == 0:
        print(f"[QUANT-RING] Patched _AllToAllRotater (scaling_mode={scaling_mode})")


def unpatch_alltoall_rotater_for_quant_ring():
    """Restore original _AllToAllRotater methods if they were patched."""
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    # Restore original methods if we have them.
    orig_ex = _ORIGINAL_FUNCTIONS.get("_AllToAllRotater_exchange_buffers_quant_ring")
    orig_nb = _ORIGINAL_FUNCTIONS.get("_AllToAllRotater_next_buffer_quant_ring")
    if orig_ex is not None:
        _AllToAllRotater.exchange_buffers = orig_ex
        # Clean up dictionary to allow re-patching later
        del _ORIGINAL_FUNCTIONS["_AllToAllRotater_exchange_buffers_quant_ring"]
    if orig_nb is not None:
        _AllToAllRotater.next_buffer = orig_nb
        # Clean up dictionary to allow re-patching later
        del _ORIGINAL_FUNCTIONS["_AllToAllRotater_next_buffer_quant_ring"]

    # Clear marker if present.
    if hasattr(_AllToAllRotater, "_patched_for_quant_ring"):
        try:
            delattr(_AllToAllRotater, "_patched_for_quant_ring")
        except Exception:
            pass


__all__ = ["patch_alltoall_rotater_for_quant_ring", "unpatch_alltoall_rotater_for_quant_ring"]