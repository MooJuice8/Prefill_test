# Quantization plugin with configurable scaling modes
# 
# Two scaling modes available:
# - 'global': One-time global scaling (lower communication overhead, higher information loss)
# - 'local': Per-tensor local scaling (higher communication overhead, minimal information loss)
#
# Usage:
#   global_transform = make_kv_int8_transform_global()  # or make_kv_int8_transform(scaling_mode='global')
#   local_transform = make_kv_int8_transform_local()   # or make_kv_int8_transform(scaling_mode='local')
#
import os, time, torch, torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

_LOG_GQA_KV = os.environ.get("LONGBENCH_LOG_GQA_KV", "0") == "1"
_LOG_QUANT_SCALE = os.environ.get("LONGBENCH_LOG_QUANT_SCALE", "0") == "1"
_LAST_RING_QKV_META = {}
_ORIGINAL_RING_ATTENTION = None
_QUANT_RING_LOGGING_ENABLED = False

# Persistent, process-wide cache for global scales
_PERSISTENT_GLOBAL_SCALES = {
    'kv_cache': None,  # Only KV cache is quantized
}

# Module-level counter for dequantization tracking (used by static method)
_DEQUANT_LAYER_COUNTER = 0


def _ring_log_enabled() -> bool:
    return _LOG_GQA_KV


def _resolve_process_group(group):
    if group is None:
        return None
    if isinstance(group, DeviceMesh):
        return group.get_group()
    return group


def _capture_ring_qkv_meta(group, seq_dim, query, key, value, is_causal):
    if not _ring_log_enabled() or not dist.is_initialized():
        return
    try:
        pg = _resolve_process_group(group)
        global_rank = dist.get_rank()
        cp_rank = dist.get_rank(pg) if pg is not None else global_rank
        cp_world_size = dist.get_world_size(pg) if pg is not None else dist.get_world_size()
        q_heads = query.size(1) if query.dim() >= 2 else None
        kv_heads = key.size(1) if key.dim() >= 2 else None
        repeat_factor = None
        if q_heads is not None and kv_heads not in (None, 0):
            repeat_factor = q_heads / kv_heads
        meta = {
            "global_rank": global_rank,
            "cp_rank": cp_rank,
            "cp_world_size": cp_world_size,
            "seq_dim": seq_dim,
            "is_causal": is_causal,
            "query_shape": tuple(query.shape),
            "key_shape": tuple(key.shape),
            "value_shape": tuple(value.shape),
            "q_heads": q_heads,
            "kv_heads": kv_heads,
            "repeat_factor": repeat_factor,
            "key_numel": key.numel(),
            "value_numel": value.numel(),
            "kv_buffer_numel": key.numel() + value.numel(),
        }
        _LAST_RING_QKV_META[global_rank] = meta
        print(
            f"[QUANT-RING-QKV] global_rank={global_rank} cp_rank={cp_rank}/{cp_world_size} "
            f"q={meta['query_shape']} k={meta['key_shape']} v={meta['value_shape']} "
            f"q_heads={q_heads} kv_heads={kv_heads} repeat_factor={repeat_factor} "
            f"kv_buffer_numel={meta['kv_buffer_numel']} seq_dim={seq_dim} is_causal={is_causal}",
            flush=True,
        )
    except Exception as exc:
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            print(f"[QUANT-RING-QKV-ERROR] capture failed: {exc}", flush=True)


def _log_quant_kv_send(op_name: str, tensor: torch.Tensor):
    if not _ring_log_enabled() or not dist.is_initialized() or not torch.is_tensor(tensor):
        return
    try:
        rank = dist.get_rank()
        meta = _LAST_RING_QKV_META.get(rank, {})
        print(
            f"[QUANT-RING-SEND] rank={rank} op={op_name} "
            f"send_shape={tuple(tensor.shape)} send_numel={tensor.numel()} "
            f"expected_kv_numel={meta.get('kv_buffer_numel')} "
            f"q={meta.get('query_shape')} k={meta.get('key_shape')} v={meta.get('value_shape')} "
            f"q_heads={meta.get('q_heads')} kv_heads={meta.get('kv_heads')}",
            flush=True,
        )
    except Exception as exc:
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            print(f"[QUANT-RING-QKV-ERROR] send failed: {exc}", flush=True)


def enable_quant_ring_qkv_logging():
    global _ORIGINAL_RING_ATTENTION, _QUANT_RING_LOGGING_ENABLED
    if _QUANT_RING_LOGGING_ENABLED or not _ring_log_enabled():
        return
    try:
        from torch.distributed.tensor.experimental._attention import _templated_ring_attention
        import torch.distributed.tensor.experimental._attention as attention_module

        if _ORIGINAL_RING_ATTENTION is None:
            _ORIGINAL_RING_ATTENTION = _templated_ring_attention

        def logged_ring_attention(group, seq_dim, op, query, key, value, is_causal=False, **kwargs):
            _capture_ring_qkv_meta(group, seq_dim, query, key, value, is_causal)
            return _ORIGINAL_RING_ATTENTION(group, seq_dim, op, query, key, value, is_causal, **kwargs)

        attention_module._templated_ring_attention = logged_ring_attention
        _QUANT_RING_LOGGING_ENABLED = True
    except Exception as exc:
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            print(f"[QUANT-RING-QKV-ERROR] enable failed: {exc}", flush=True)

### plugin interface for quantization
class CommTransform:
    # pre():  (args, kwargs) -> (new_args, new_kwargs, token)
    # post(): (out, token)   -> new_out
    # e.g., pre: In8quant, post: dequent
    def pre(self, op_name: str, args, kwargs, scope: dict):
        return args, kwargs, None
    def post(self, op_name: str, out, token, scope: dict):
        return out

### No transform
class NullTransform(CommTransform):
    pass

### Int8 quantization with pre-computed global scales
class Int8QuantTransform(CommTransform):
    #    - 대상 텐서 선택 정책: 첫 번째 fp16/bf16/fp32 텐서
    #    - AsyncCollectiveTensor면 .wait()에 복원 주입
    #    - Pre-computed global scales for better performance (NO dynamic fallback)
    def __init__(self, enable_pred=None, scaling_mode='global', min_local_scale=1e-8):
        # enable_pred(op_name, scope) -> bool
        self.enable_pred = enable_pred or (lambda op, scope: True)
        
        # Scaling mode: 'global' (one-time) or 'local' (per-tensor)
        self.scaling_mode = scaling_mode
        
        # Minimum scale threshold for local mode (effective minimum, but no clamping applied)
        # Set to 1e-8 (essentially 0) - no clamping to avoid massive quantization errors
        self.min_local_scale = min_local_scale
        
        # Pre-computed global scales (like cp_quant_int8.py)
        # Instance view of scales; seeded from persistent cache if available
        # 
        # CRITICAL: For global mode with CP ring attention:
        # - Call initialize_global_scales() BEFORE entering CP context
        # - Otherwise lazy initialization during CP will cause early samples to miss quantization
        # - Local mode doesn't have this issue (computes scales per-tensor)
        self.global_scales = {
            'kv_cache': _PERSISTENT_GLOBAL_SCALES['kv_cache'],
        }

    def _compute_global_scale_once(
        self,
        tensor_type: str,
        sample_tensor: torch.Tensor = None,
        pg: dist.ProcessGroup | None = None,
    ):
        """Compute global scale factor once during initialization from actual data.
        
        WARNING: This function contains an all_reduce and MUST be called synchronously
        by all ranks BEFORE any ring communication starts to avoid deadlocks.
        """
        # Normalize to only supported tensor type
        if tensor_type != 'kv_cache':
            tensor_type = 'kv_cache'

        # Prefer persistent cache if already set
        if _PERSISTENT_GLOBAL_SCALES.get(tensor_type) is not None:
            self.global_scales[tensor_type] = _PERSISTENT_GLOBAL_SCALES[tensor_type]
            return _PERSISTENT_GLOBAL_SCALES[tensor_type]
        if self.global_scales.get(tensor_type) is not None:
            return self.global_scales.get(tensor_type)
        
        rank = dist.get_rank(group=pg) if dist.is_initialized() else 0
        
        if sample_tensor is not None:
            # Use actual tensor data for scale computation
            local_max = sample_tensor.abs().max().item()
            if rank == 0:
                print(f"[SCALE] Computing {tensor_type} scale from actual tensor data (local_max={local_max:.6f})")
        else:
            # Fallback: use conservative estimates based on typical ranges
            if tensor_type == 'kv_cache':
                local_max = 2.0  # Typical range for attention values
            elif tensor_type == 'attention':
                local_max = 1.0  # Attention scores typically smaller
            elif tensor_type == 'hidden_states':
                local_max = 3.0  # Hidden states can be larger
            else:
                local_max = 2.0  # Default conservative estimate
            
            if rank == 0:
                print(f"[SCALE] Using conservative estimate for {tensor_type}: {local_max}")
        
        # CRITICAL: This all_reduce must be called synchronously by all ranks
        # If called during ring attention communication, it will cause deadlocks!
        if pg is None:
            raise RuntimeError("Quantization KV global scale requires a CP process group (pg is None)")
        tensor_device = sample_tensor.device if sample_tensor is not None else torch.device("cuda")
        global_max_tensor = torch.tensor([local_max], device=tensor_device, dtype=torch.float32)
        if dist.is_initialized():
            dist.all_reduce(
                global_max_tensor,
                op=dist.ReduceOp.MAX,
                group=pg,
            )
        global_max = global_max_tensor.item()
        
        # Compute scale factor with safety margin
        scale = (global_max / 127.0) + 1e-12
        
        # Store for reuse (instance + persistent cache)
        self.global_scales[tensor_type] = scale
        _PERSISTENT_GLOBAL_SCALES[tensor_type] = scale
        
        if rank == 0:
            print(f"[SCALE] {tensor_type}: global_max={global_max:.6f}, scale={scale:.6f}")
        
        return scale

    def _compute_local_scale(
        self,
        x: torch.Tensor,
        tensor_type: str = 'default',
        use_global_max: bool = True,
        pg: dist.ProcessGroup | None = None,
    ):
        """Compute local scale factor for current tensor (minimizes information loss).
        
        Args:
            x: Tensor to compute scale for
            tensor_type: Type of tensor (for logging)
            use_global_max: If True, use all_reduce to get global max (accurate but can deadlock).
                           If False, use rank-local max only (safe but less accurate).
            pg: Optional process group aligned with the collective being quantized.
        
        NOTE: "Different tensors" in local mode refer to:
            - Different TRANSFORMER LAYERS (main source of variation)
              - Early layers typically have larger activations → larger scales
              - Late layers typically have smaller activations → smaller scales
            - NOT different ranks (ranks process same layer, just different sequence chunks)
            This is why we see scale variation (e.g., 0.12 to 1.38) across tensors.
        
        WARNING: When use_global_max=True, this contains an all_reduce that can cause
        deadlocks during ring attention if not all ranks call this simultaneously!
        """
        rank = dist.get_rank(group=pg) if dist.is_initialized() else 0
        
        # DEBUG: Print quantization action (only first time)
        if not hasattr(self, '_debug_quant_printed'):
            self._debug_quant_printed = True
            if rank == 0:
                print(f"[DEBUG-QUANT] Quantizing to INT8 (scaling_mode={self.scaling_mode})")
                if not use_global_max:
                    print(f"[DEBUG-QUANT] ⚠️  Using rank-local max (no all_reduce) to avoid deadlocks")
        
        # Validate input tensor
        if not torch.is_tensor(x) or x.numel() == 0:
            if rank == 0:
                print(f"[WARNING] Invalid tensor for quantization: {type(x)}, numel={x.numel() if torch.is_tensor(x) else 'N/A'}")
            return torch.tensor(1.0, device=x.device if torch.is_tensor(x) else 'cuda')
        
        # Compute local max (reverted from quantile due to large tensor limitations)
        local_max = x.abs().max().item()
        
        # Handle edge cases
        if local_max == 0.0 or local_max < 1e-10:
            if rank == 0:
                print(f"[WARNING] Zero/near-zero tensor detected for {tensor_type}, using default scale")
            return torch.tensor(1.0, device=x.device)
        
        if use_global_max and dist.is_initialized():
            # Compute global max across all ranks (all-reduce)
            # CRITICAL: This can cause deadlocks in ring attention!
            if pg is None:
                raise RuntimeError("Quantization global-max computation requires a CP process group (pg is None)")
            global_max_tensor = torch.tensor(
                [local_max],
                device=x.device,
                dtype=torch.float32,
            )
            dist.all_reduce(
                global_max_tensor,
                op=dist.ReduceOp.MAX,
                group=pg,
            )
            global_max = global_max_tensor.item()
            
            # Compute scale factor with safety margin
            scale = (global_max / 127.0) + 1e-12
            
            if rank == 0:
                print(f"[LOCAL_SCALE] {tensor_type}: local_max={local_max:.6f}, global_max={global_max:.6f}, scale={scale:.6f}")
        else:
            # Use rank-local percentile only (no synchronization, safer for ring attention)
            # No clamping - allow small scales to avoid massive quantization errors
            scale = (local_max / 127.0) + 1e-12
            
            if rank == 0:
                # Track scale variations to verify per-tensor scaling
                if not hasattr(self, '_local_scale_count'):
                    self._local_scale_count = {}
                if tensor_type not in self._local_scale_count:
                    self._local_scale_count[tensor_type] = []
                
                self._local_scale_count[tensor_type].append((local_max, scale))
                
                # Only print detailed info first few times, then summary
                if len(self._local_scale_count[tensor_type]) <= 3:
                    print(f"[LOCAL_SCALE] {tensor_type}: Using rank-local max={local_max:.6f}, scale={scale:.6f}")
                    if len(self._local_scale_count[tensor_type]) == 1:
                        print(f"   (No global synchronization - safer but may reduce accuracy)")
                elif len(self._local_scale_count[tensor_type]) == 10:
                    # Print summary after 10 scales
                    scales = [s for _, s in self._local_scale_count[tensor_type]]
                    max_scales = [m for m, _ in self._local_scale_count[tensor_type]]
                    min_scale = min(scales)
                    max_scale = max(scales)
                    avg_scale = sum(scales) / len(scales)
                    scale_ratio = max_scale / min_scale if min_scale > 0 else float('inf')
                    
                    print(f"[LOCAL_SCALE] {tensor_type}: Computed {len(self._local_scale_count[tensor_type])} per-tensor scales, "
                          f"range=[{min_scale:.6f}, {max_scale:.6f}], avg={avg_scale:.6f}, ratio={scale_ratio:.2f}x")
                    
                    # Warn if scale variation is very high
                    if scale_ratio > 5.0:
                        print(f"[LOCAL_SCALE] ⚠️  High scale variation detected ({scale_ratio:.1f}x). "
                              f"This is normal for local mode but may indicate:")
                        print(f"   - Different tensor types/layers have different magnitude distributions")
                        print(f"   - Very small scales ({min_scale:.6f}) may have higher quantization error")
                    
                    # Warn if any scale is very small
                    if min_scale < 0.2:
                        small_count = sum(1 for s in scales if s < 0.2)
                        print(f"[LOCAL_SCALE] ⚠️  {small_count} scales < 0.2 detected (smallest: {min_scale:.6f}). "
                              f"These tensors have very small values and may lose precision.")
        
        return torch.tensor(scale, device=x.device, dtype=torch.float32)

    def _quantize_int8(
        self,
        x: torch.Tensor,
        tensor_type: str = 'default',
        pg: dist.ProcessGroup | None = None,
    ):
        """Quantize using either global or local scale factors.
        
        For global mode: If scales are not pre-computed, they will be computed lazily
        from the actual tensor x (using all_reduce). This gives appropriate scale values
        matching actual KV cache magnitudes. In CP ring attention, all ranks execute
        this simultaneously, so the all_reduce is safe.
        """
        # Normalize to kv_cache only to avoid divergent scale keys
        if tensor_type != 'kv_cache':
            tensor_type = 'kv_cache'

        if self.scaling_mode == 'local':
            # Use local scaling (minimizes information loss, higher communication overhead)
            # Use rank-local max to avoid synchronization during ring attention.
            scale = self._compute_local_scale(x, tensor_type, use_global_max=False, pg=pg)
            # Optionally enforce a lower bound if configured
            try:
                if self.min_local_scale is not None:
                    if torch.is_tensor(scale):
                        scale = torch.maximum(scale, torch.tensor(self.min_local_scale, device=x.device, dtype=torch.float32))
                    else:
                        scale = max(float(scale), float(self.min_local_scale))
            except Exception:
                pass
        else:
            # Use pre-computed global scales; lazily compute once (with all_reduce) on first use
            # Try instance cache first, then persistent, else compute once and persist
            scale = self.global_scales.get(tensor_type)
            if scale is None:
                scale = _PERSISTENT_GLOBAL_SCALES.get(tensor_type)
                # One-time print when using cached persistent scale
                if scale is not None and not hasattr(self, "_printed_cached_scale"):
                    rank = dist.get_rank() if dist.is_initialized() else 0
                    if rank == 0:
                        val = scale.item() if torch.is_tensor(scale) else float(scale)
                        print(f"[SCALE] Using cached {tensor_type} scale={val:.6f}", flush=True)
                    self._printed_cached_scale = True
            if scale is None:
                scale = self._compute_global_scale_once(tensor_type, sample_tensor=x, pg=pg)

        # One-time print of the resolved scale (covers both instance and persistent caches)
        if not hasattr(self, "_printed_resolved_scale_once"):
            rank = dist.get_rank() if dist.is_initialized() else 0
            if rank == 0:
                val = scale.item() if torch.is_tensor(scale) else float(scale)
                print(f"[SCALE] Resolved {tensor_type} scale={val:.6f}", flush=True)
            self._printed_resolved_scale_once = True
        
        # Ensure scale is a tensor for consistent handling
        if not torch.is_tensor(scale):
            scale = torch.tensor(scale, device=x.device, dtype=torch.float32)
        
        # Track layer ID for verification (use a simple counter)
        if not hasattr(self, "_quant_layer_counter"):
            self._quant_layer_counter = 0
        layer_id = self._quant_layer_counter
        self._quant_layer_counter += 1
        
        # Quantization with scale verification
        q = torch.clamp(torch.round((x.float() / scale)), -127, 127).to(torch.int8)
        
        # Log quantization details for verification (first few layers only)
        if layer_id < 3:
            rank = dist.get_rank() if dist.is_initialized() else 0
            if rank == 0:
                scale_val = scale.item() if torch.is_tensor(scale) else float(scale)
                x_min, x_max = x.float().min().item(), x.float().max().item()
                q_min, q_max = q.float().min().item(), q.float().max().item()
                # Verify quantization formula: q should be approximately x/scale
                sample_idx = min(100, x.numel() - 1)
                x_sample = x.flatten()[sample_idx].item()
                q_sample = q.flatten()[sample_idx].item()
                expected_q = round(x_sample / scale_val)
                print(f"[QUANT-VERIFY] layer={layer_id}, scale={scale_val:.6f}, "
                      f"x_range=[{x_min:.3f}, {x_max:.3f}], q_range=[{q_min:.0f}, {q_max:.0f}], "
                      f"sample: x={x_sample:.3f}, q={q_sample}, expected_q≈{expected_q:.0f}", flush=True)
        
        return q, scale

    @staticmethod
    def _dequantize_int8(q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype):
        global _DEQUANT_LAYER_COUNTER
        # Reduce peak memory by keeping math in target dtype when possible.
        if out_dtype in (torch.float16, torch.bfloat16):
            s = scale if torch.is_tensor(scale) else torch.tensor(scale, device=q.device, dtype=out_dtype)
            if torch.is_tensor(s) and s.dtype != out_dtype:
                s = s.to(dtype=out_dtype)
            dequantized = q.to(dtype=out_dtype) * s
        else:
            dequantized = (q.float() * scale).to(out_dtype)
        
        # Track dequantization for verification
        layer_id = _DEQUANT_LAYER_COUNTER
        _DEQUANT_LAYER_COUNTER += 1
        
        # Log dequantization details for verification (first few layers only)
        if layer_id < 3:
            rank = dist.get_rank() if dist.is_initialized() else 0
            if rank == 0:
                scale_val = scale.item() if torch.is_tensor(scale) else float(scale)
                q_min, q_max = q.float().min().item(), q.float().max().item()
                deq_min, deq_max = dequantized.float().min().item(), dequantized.float().max().item()
                # Verify dequantization formula: deq should be q * scale
                sample_idx = min(100, q.numel() - 1)
                q_sample = q.flatten()[sample_idx].item()
                deq_sample = dequantized.flatten()[sample_idx].item()
                expected_deq = q_sample * scale_val
                print(f"[DEQUANT-VERIFY] layer={layer_id}, scale={scale_val:.6f}, "
                      f"q_range=[{q_min:.0f}, {q_max:.0f}], deq_range=[{deq_min:.3f}, {deq_max:.3f}], "
                      f"sample: q={q_sample:.0f}, deq={deq_sample:.3f}, expected_deq≈{expected_deq:.3f}", flush=True)
        
        return dequantized

    def pre(self, op_name: str, args, kwargs, scope: dict):
        if not self.enable_pred(op_name, scope):
            return args, kwargs, None

        q_args = list(args)

        if scope.get("pg") is None:
            pg_candidate: dist.ProcessGroup | None = None

            candidate_objs = list(kwargs.values()) + list(reversed(args))
            if "group" in kwargs:
                candidate_objs.insert(0, kwargs["group"])

            for obj in candidate_objs:
                if isinstance(obj, dist.ProcessGroup):
                    pg_candidate = obj
                    break
                if isinstance(obj, DeviceMesh):
                    pg_candidate = obj.get_group()
                    break

            scope["pg"] = pg_candidate

        # In KV path we must have a CP-aligned process group; otherwise all_reduce would hit WORLD and hang.
        if scope.get("in_kv", False) and scope.get("pg") is None:
            raise RuntimeError("Quantization KV path requires a CP process group (scope['pg'] is None)")

        # Quantize ONLY the first eligible tensor to match stable backup behavior
        tgt_idx, tgt_tensor = None, None
        for i, a in enumerate(q_args):
            if torch.is_tensor(a) and a.dtype in (torch.float16, torch.bfloat16, torch.float32):
                tgt_idx, tgt_tensor = i, a
                break
        if tgt_idx is None:
            return args, kwargs, None

        # Runtime guard: only quantize during KV comms
        if not scope.get('in_kv', False):
            return args, kwargs, None

        _log_quant_kv_send(op_name, tgt_tensor)

        # Extract split sizes for all-to-all operations (needed for local scaling dequantization)
        if 'all_to_all' in op_name.lower() or 'alltoall' in op_name.lower():
            # all_to_all_single signature: (output, input, output_split_sizes=None, input_split_sizes=None, group=None)
            # Try to extract from kwargs first, then args
            output_split_sizes = kwargs.get('output_split_sizes', None)
            input_split_sizes = kwargs.get('input_split_sizes', None)
            
            # If not in kwargs, check args (positional arguments after output and input tensors)
            if output_split_sizes is None and len(args) > 2:
                # args[0] = output tensor, args[1] = input tensor, args[2] = output_split_sizes (optional)
                if len(args) > 2 and args[2] is not None:
                    output_split_sizes = args[2]
                if len(args) > 3 and args[3] is not None:
                    input_split_sizes = args[3]
            
            # Store in scope for use during dequantization
            # Convert tensor to list if needed
            if output_split_sizes is not None:
                if torch.is_tensor(output_split_sizes):
                    output_split_sizes = output_split_sizes.tolist()
                scope['output_split_sizes'] = output_split_sizes
                if dist.get_rank() == 0 and not hasattr(self, "_logged_split_sizes"):
                    print(f"[QUANT-INFO] all-to-all: extracted output_split_sizes={output_split_sizes}", flush=True)
                    self._logged_split_sizes = True
            if input_split_sizes is not None:
                if torch.is_tensor(input_split_sizes):
                    input_split_sizes = input_split_sizes.tolist()
                scope['input_split_sizes'] = input_split_sizes

        # One-time confirmation that quantization is applied
        if not hasattr(self, "_printed_quant_hit"):
            rank = dist.get_rank() if dist.is_initialized() else 0
            if rank == 0:
                print(f"[QUANT-HIT] Applying INT8 to KV cache communication ({op_name}): shape={tuple(tgt_tensor.shape)}, dtype={tgt_tensor.dtype}", flush=True)
            self._printed_quant_hit = True

        tensor_type = 'kv_cache'
        pg = scope.get("pg")
        q, s = self._quantize_int8(tgt_tensor, tensor_type, pg=pg)
        q_args[tgt_idx] = q

        # Track scale usage per quantization call (for global mode verification)
        if not hasattr(self, "_scale_usage_tracker"):
            self._scale_usage_tracker = []
        
        scale_val = s.item() if torch.is_tensor(s) else float(s)
        layer_id = getattr(self, "_quant_layer_counter", 0) - 1  # Already incremented in _quantize_int8
        self._scale_usage_tracker.append({
            'layer': layer_id,
            'scale': scale_val,
            'tensor_shape': tuple(tgt_tensor.shape),
            'tensor_numel': tgt_tensor.numel(),
        })
        
        # Print scale usage summary (first 5 layers, then every 10 layers)
        if _LOG_QUANT_SCALE and (
            len(self._scale_usage_tracker) <= 5 or len(self._scale_usage_tracker) % 10 == 0
        ):
            rank = dist.get_rank() if dist.is_initialized() else 0
            if rank == 0:
                latest = self._scale_usage_tracker[-1]
                print(f"[QUANT-SCALE] layer={latest['layer']}, scale={latest['scale']:.6f}, "
                      f"shape={latest['tensor_shape']}, numel={latest['tensor_numel']}", flush=True)
                if len(self._scale_usage_tracker) == 5:
                    # Show scale consistency across first 5 layers
                    scales_used = [e['scale'] for e in self._scale_usage_tracker]
                    if len(set(scales_used)) == 1:
                        print(f"[QUANT-SCALE] ✓ First 5 layers using consistent scale={scales_used[0]:.6f}", flush=True)
                    else:
                        print(f"[QUANT-SCALE] ⚠️  First 5 layers using different scales: {scales_used}", flush=True)

        # One-time debug: dtype after quant, before send
        if not hasattr(self, "_printed_q_dtype_once"):
            rank = dist.get_rank() if dist.is_initialized() else 0
            if rank == 0:
                val = s.item() if torch.is_tensor(s) else float(s)
                print(f"[QUANT-DTYPE] Before send: q.dtype={q.dtype}, scale={val:.6f}", flush=True)
            self._printed_q_dtype_once = True

        token = ("int8_single", tgt_idx, tgt_tensor.dtype, s)
        return tuple(q_args), kwargs, token

    def post(self, op_name: str, out, token, scope: dict):
        if token is None:
            return out
        kind = token[0]
        if kind != "int8_single":
            return out
        _, idx, orig_dtype, scale = token

        # Helper to gather per-rank scales when in local mode
        def _gather_scales_local_mode(my_scale_tensor: torch.Tensor, pg: dist.ProcessGroup | None):
            if not dist.is_initialized():
                return [my_scale_tensor]
            try:
                world_size = dist.get_world_size(group=pg) if pg is not None else dist.get_world_size()
            except Exception:
                world_size = 1
            if world_size <= 1:
                return [my_scale_tensor]
            # Use dist.all_gather on a list of tensors (small, safe)
            gathered = [torch.empty_like(my_scale_tensor) for _ in range(world_size)]
            dist.all_gather(gathered, my_scale_tensor, group=pg if pg is not None else dist.group.WORLD)
            return gathered

        # Dequantization using per-shard scales for local mode
        def _dequantize_with_per_rank_scales(gathered_int8: torch.Tensor, my_scale: torch.Tensor, pg: dist.ProcessGroup | None):
            # If not local mode, fall back to single-scale path
            if getattr(self, 'scaling_mode', 'global') != 'local':
                # Verify scale matches (for global mode)
                scale_val = my_scale.item() if torch.is_tensor(my_scale) else float(my_scale)
                global _DEQUANT_LAYER_COUNTER
                dequant_layer_id = _DEQUANT_LAYER_COUNTER
                if dequant_layer_id < 3:
                    rank = dist.get_rank() if dist.is_initialized() else 0
                    if rank == 0:
                        print(f"[DEQUANT-SCALE] layer={dequant_layer_id}, using scale={scale_val:.6f} for dequantization", flush=True)
                return self._dequantize_int8(gathered_int8, my_scale, orig_dtype)
            # Build my scale tensor on correct device/dtype
            my_scale_tensor = my_scale if torch.is_tensor(my_scale) else torch.tensor(my_scale, device=gathered_int8.device, dtype=torch.float32)
            all_scales = _gather_scales_local_mode(my_scale_tensor, pg)
            if len(all_scales) == 1:
                return self._dequantize_int8(gathered_int8, all_scales[0], orig_dtype)
            
            # Detect operation type from op_name (available in closure scope)
            is_all_to_all = 'all_to_all' in op_name.lower() or 'alltoall' in op_name.lower()
            
            if is_all_to_all:
                # CRITICAL: For all-to-all with local scaling, we need to know the split/gather configuration
                # to correctly map chunks to sender ranks. Extract this from scope if available.
                output_split_sizes = scope.get('output_split_sizes', None)
                input_split_sizes = scope.get('input_split_sizes', None)
                
                # Try to extract from the original operation args/kwargs if not in scope
                # This is a fallback - ideally this should be set in pre() during quantization
                if output_split_sizes is None:
                    # For all-to-all, if split sizes are not provided, assume equal splits
                    # This is the most common case in CP ring attention
                    world_size = len(all_scales)
                    total = gathered_int8.shape[0]
                    if total % world_size == 0:
                        # Equal splits: each rank sends equal chunks to all ranks
                        chunk_size = total // world_size
                        output_split_sizes = [chunk_size] * world_size
                        if dist.get_rank() == 0 and not hasattr(self, "_warned_alltoall_equal_splits"):
                            print(f"[DEQUANT-INFO] all-to-all: assuming equal splits (chunk_size={chunk_size} per rank)", flush=True)
                            self._warned_alltoall_equal_splits = True
                    else:
                        # Non-equal splits: cannot determine without explicit split_sizes
                        rank = dist.get_rank() if dist.is_initialized() else 0
                        if rank == 0 and not hasattr(self, "_warned_alltoall_no_splits"):
                            print(f"[DEQUANT-ERROR] all-to-all with local scaling: cannot determine split sizes. "
                                  f"Output shape {gathered_int8.shape} not divisible by world_size {world_size}. "
                                  f"Using single scale fallback (may cause accuracy loss).", flush=True)
                            self._warned_alltoall_no_splits = True
                        # Fallback to single scale (do NOT exit() - that hangs other ranks)
                        return self._dequantize_int8(gathered_int8, my_scale_tensor, orig_dtype)
                
                # Dequantize using split sizes to map chunks to sender ranks
                try:
                    # Validate split sizes match output tensor
                    total_split_size = sum(output_split_sizes)
                    if total_split_size != gathered_int8.shape[0]:
                        rank = dist.get_rank() if dist.is_initialized() else 0
                        if rank == 0 and not hasattr(self, "_warned_split_size_mismatch"):
                            print(f"[DEQUANT-ERROR] all-to-all: split sizes sum ({total_split_size}) doesn't match "
                                  f"output tensor size ({gathered_int8.shape[0]}). Using single scale fallback.", flush=True)
                            self._warned_split_size_mismatch = True
                        return self._dequantize_int8(gathered_int8, my_scale_tensor, orig_dtype)
                    
                    out_dtype = orig_dtype
                    result = torch.empty_like(gathered_int8, dtype=out_dtype)
                    offset = 0
                    for sender_rank, split_size in enumerate(output_split_sizes):
                        if split_size == 0:
                            continue
                        chunk = gathered_int8[offset:offset + split_size]
                        sender_scale = all_scales[sender_rank]
                        s_t = sender_scale if torch.is_tensor(sender_scale) else torch.tensor(sender_scale, device=chunk.device, dtype=torch.float32)
                        result[offset:offset + split_size] = self._dequantize_int8(chunk, s_t, out_dtype)
                        offset += split_size
                    
                    # Log operation type for debugging
                    if not hasattr(self, "_logged_dequant_alltoall"):
                        rank = dist.get_rank() if dist.is_initialized() else 0
                        if rank == 0:
                            print(f"[DEQUANT-OP] Using split-based dequantization for all-to-all "
                                  f"(split_sizes={output_split_sizes})", flush=True)
                        self._logged_dequant_alltoall = True
                    
                    return result
                except Exception as e:
                    rank = dist.get_rank() if dist.is_initialized() else 0
                    if rank == 0 and not hasattr(self, "_warned_dequant_alltoall_fallback"):
                        print(f"[DEQUANT-ERROR] all-to-all dequantization failed: {e}. Using single scale fallback.", flush=True)
                        self._warned_dequant_alltoall_fallback = True
                    return self._dequantize_int8(gathered_int8, my_scale_tensor, orig_dtype)
            else:
                # All-gather path: data is concatenated along dim=0, chunk i = rank i's data
                try:
                    world_size = len(all_scales)
                    total = gathered_int8.shape[0]
                    chunk = total // world_size
                    
                    # Safety for non-divisible shapes
                    if chunk * world_size != total:
                        return self._dequantize_int8(gathered_int8, my_scale_tensor, orig_dtype)
                    
                    # Split into equal chunks along dim=0
                    result = torch.empty_like(gathered_int8, dtype=orig_dtype)
                    chunks = torch.split(gathered_int8, chunk, dim=0)
                    offset = 0
                    for c, s in zip(chunks, all_scales):
                        s_t = s if torch.is_tensor(s) else torch.tensor(s, device=c.device, dtype=torch.float32)
                        result[offset:offset + c.shape[0]] = self._dequantize_int8(c, s_t, orig_dtype)
                        offset += c.shape[0]
                    
                    # Log operation type for debugging
                    if not hasattr(self, "_logged_dequant_op"):
                        rank = dist.get_rank() if dist.is_initialized() else 0
                        if rank == 0:
                            print(f"[DEQUANT-OP] Using concatenation-based dequantization for {op_name} "
                                  f"(assumes chunk i = rank i's data)", flush=True)
                        self._logged_dequant_op = True
                    
                    return result
                except Exception as e:
                    # Fallback: use single scale if chunking fails
                    rank = dist.get_rank() if dist.is_initialized() else 0
                    if rank == 0 and not hasattr(self, "_warned_dequant_fallback"):
                        print(f"[DEQUANT-WARN] Chunk-based dequantization failed: {e}. Using single scale fallback.", flush=True)
                        self._warned_dequant_fallback = True
                    return self._dequantize_int8(gathered_int8, my_scale_tensor, orig_dtype)

        if torch.is_tensor(out) and hasattr(out, "wait"):
            original_wait = out.wait
            def wait_with_dequant():
                raw = original_wait()
                # One-time debug: dtype after receive, before dequant (async path)
                if not hasattr(self, "_printed_recv_dtype_once"):
                    rank = dist.get_rank() if dist.is_initialized() else 0
                    if rank == 0:
                        print(f"[QUANT-DTYPE] After recv (raw async): dtype={raw.dtype}", flush=True)
                    self._printed_recv_dtype_once = True
                pg = scope.get("pg")
                return _dequantize_with_per_rank_scales(raw, scale, pg)
            out.wait = wait_with_dequant
            return out

        if torch.is_tensor(out):
            # One-time debug: dtype after receive, before dequant (sync path)
            if not hasattr(self, "_printed_recv_dtype_once"):
                rank = dist.get_rank() if dist.is_initialized() else 0
                if rank == 0:
                    print(f"[QUANT-DTYPE] After recv (raw sync): dtype={out.dtype}", flush=True)
                self._printed_recv_dtype_once = True
            pg = scope.get("pg")
            return _dequantize_with_per_rank_scales(out, scale, pg)
        return out

    def _determine_tensor_type(self, tensor: torch.Tensor, scope: dict, op_name: str) -> str:
        """Determine tensor type based on context and tensor characteristics."""
        # Check scope flags first
        if scope.get('in_kv', False):
            return 'kv_cache'
        
        # Infer from tensor shape and operation
        if len(tensor.shape) >= 3:
            # Likely attention-related tensor
            if 'attention' in op_name.lower():
                return 'attention'
            elif len(tensor.shape) == 4 and tensor.shape[2] > tensor.shape[3]:
                # [batch, heads, seq_len, head_dim] - likely KV cache
                return 'kv_cache'
        
        # Check for hidden states (typically [batch, seq_len, hidden_dim])
        if len(tensor.shape) == 3 and tensor.shape[2] > 1000:
            return 'hidden_states'
        
        return 'default'
    
    def _dequantize_with_communicated_scale(self, quantized_tensor: torch.Tensor, quantized_tensors_info: list):
        """Dequantize using scales that were communicated with the tensor."""
        if not quantized_tensors_info:
            return quantized_tensor
            
        # For single tensor case (most common)
        if len(quantized_tensors_info) == 1:
            scale = quantized_tensors_info[0]['scale']
            orig_dtype = quantized_tensors_info[0]['original_dtype']
            return self._dequantize_int8(quantized_tensor, scale, orig_dtype)
        
        # For multi-tensor case, we need to handle this more carefully
        # This is a limitation of the current design - scales should be communicated separately
        # For now, use the first scale as a fallback
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            print(f"[WARNING] Multi-tensor dequantization detected, using first scale as fallback")
        
        scale = quantized_tensors_info[0]['scale']
        orig_dtype = quantized_tensors_info[0]['original_dtype']
        return self._dequantize_int8(quantized_tensor, scale, orig_dtype)
    
    def initialize_global_scales(self, sample_tensors: dict = None):
        """
        Initialize global scales BEFORE entering CP context to avoid deadlocks.
        
        Args:
            sample_tensors: Optional dict mapping tensor_type -> sample tensor
                          If not provided, uses conservative estimates
        
        CRITICAL: This must be called BEFORE any ring communication starts!
        It contains all_reduce operations that must be synchronized across all ranks.
        """
        rank = dist.get_rank() if dist.is_initialized() else 0
        
        if sample_tensors:
            # Initialize from actual sample tensors (best accuracy)
            kv_sample = sample_tensors.get('kv_cache')
            if kv_sample is not None:
                self._compute_global_scale_once('kv_cache', kv_sample)
                if rank == 0:
                    print(f"[INIT] Initialized kv_cache scale from sample tensor")
        else:
            # Initialize all scales with conservative estimates (safe fallback)
            if rank == 0:
                print("[INIT] Initializing global scales with conservative estimates")
            
            self._compute_global_scale_once('kv_cache', sample_tensor=None)
        
        if rank == 0:
            print(f"[INIT] ✓ All global scales initialized: {list(self.global_scales.keys())}")
    
    def reset_global_scales(self):
        """
        Reset global scales for a new prefill (e.g., when processing a new sample).
        
        After calling this, scales will be computed lazily from actual KV cache tensors
        during the first quantization call in CP context. This gives appropriate scale
        values matching actual KV cache magnitudes.
        
        This clears both instance and persistent caches, forcing recalculation for each prefill.
        """
        # Clear both instance and persistent caches so the next prefill recomputes fresh scales
        self.global_scales = {
            'kv_cache': None,
        }
        for key in list(_PERSISTENT_GLOBAL_SCALES.keys()):
            _PERSISTENT_GLOBAL_SCALES[key] = None
        
        # Reset layer counters for new prefill
        if hasattr(self, "_quant_layer_counter"):
            self._quant_layer_counter = 0
        if hasattr(self, "_scale_usage_tracker"):
            self._scale_usage_tracker = []
        global _DEQUANT_LAYER_COUNTER
        _DEQUANT_LAYER_COUNTER = 0

_CURRENT: CommTransform = NullTransform()
_STACK: list[CommTransform] = []

def current_transform() -> CommTransform:
    return _CURRENT

class apply_transform:
    """with apply_transform(Int8QuantTransform(...)):"""
    def __init__(self, t: CommTransform):
        self.t = t
    def __enter__(self):
        global _CURRENT
        _STACK.append(_CURRENT)
        _CURRENT = self.t
    def __exit__(self, exc_type, exc, tb):
        global _CURRENT
        _CURRENT = _STACK.pop() if _STACK else NullTransform()

def make_kv_int8_transform(kv_ops=None, scaling_mode='global'):
    """Create KV INT8 transform with configurable scaling mode."""
    enable_quant_ring_qkv_logging()

    # Recognize collective op names used by CP ring attention across builds
    # Match the wrapper set in fc.enable_comm_patch()
    default_kv_ops = {
        "all_gather_tensor",
        # "reduce_scatter_tensor",
        "all_to_all_single",  # Enabled for all-to-all communication support
        # "broadcast_tensor",
        # "all_reduce_tensor",
        # "permute_tensor",
        # "all_gather_inplace",
        # "all_gather_tensor_autograd",
        # "all_gather_into_tensor",
        # "all_gather_into_tensor_autograd",
    }
    kv_ops = set(kv_ops) if kv_ops is not None else default_kv_ops

    # Optional wildcard: trust in_kv only (to help discover actual op names)
    # Enable by setting environment variable: LONGBENCH_QUANT_OP_WILDCARD=1
    wildcard = os.environ.get("LONGBENCH_QUANT_OP_WILDCARD", "0") == "1"

    if wildcard:
        pred = lambda op, scope: scope.get("in_kv", False)
    else:
        pred = lambda op, scope: scope.get("in_kv", False) and op in kv_ops
    if dist.is_initialized() and dist.get_rank() == 0:
        print(f"[QUANT] make_kv_int8_transform with scaling_mode={scaling_mode}")
    elif not dist.is_initialized():
        print(f"[QUANT] make_kv_int8_transform with scaling_mode={scaling_mode}")

    return Int8QuantTransform(enable_pred=pred, scaling_mode=scaling_mode)

def make_kv_int8_transform_global(kv_ops=None):
    """Create KV INT8 transform with one-time global scaling (lower communication overhead)."""
    return make_kv_int8_transform(kv_ops, scaling_mode='global')

def make_kv_int8_transform_local(kv_ops=None):
    """Create KV INT8 transform with local scaling (minimizes information loss)."""
    return make_kv_int8_transform(kv_ops, scaling_mode='local')

def validate_quantization_accuracy(original_tensor: torch.Tensor, quantized_tensor: torch.Tensor, 
                                  scale: torch.Tensor, tolerance: float = 1e-2) -> bool:
    """
    Validate quantization accuracy by comparing original and dequantized tensors.
    
    Args:
        original_tensor: Original FP16/BF16 tensor
        quantized_tensor: Quantized INT8 tensor
        scale: Scale factor used for quantization
        tolerance: Maximum allowed relative error
    
    Returns:
        bool: True if quantization is accurate within tolerance
    """
    if not torch.is_tensor(original_tensor) or not torch.is_tensor(quantized_tensor):
        return False
    
    # Dequantize
    dequantized = Int8QuantTransform._dequantize_int8(quantized_tensor, scale, original_tensor.dtype)
    
    # Compute relative error
    abs_error = torch.abs(original_tensor - dequantized)
    rel_error = abs_error / (torch.abs(original_tensor) + 1e-8)
    max_rel_error = rel_error.max().item()
    
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        print(f"[VALIDATION] Max relative error: {max_rel_error:.6f}, tolerance: {tolerance}")
    
    return max_rel_error <= tolerance
