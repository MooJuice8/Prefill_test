# Hybrid optimization methods combining quantization, eviction, and recomputation
#
# Four hybrid modes:
# 1. quant-evict: Eviction (input truncation) + Quantization (K/V)
# 2. quant-recomp: Quantization (hidden states) + Recomputation (K/V)
# 3. evict-recomp: Eviction (input truncation) + Recomputation (hidden states)
# 4. all-three: Eviction + Quantization (hidden states) + Recomputation
#
import os
from dataclasses import dataclass
import torch
import torch.distributed as dist
from typing import Optional

from .quant import (
    CommTransform,
    Int8QuantTransform,
    make_kv_int8_transform_local,
    make_kv_int8_transform_global,
)
from .recomputation import (
    RecomputationTransform,
    _HIDDEN_STATES_CACHE,
    _COMMUNICATION_REPLACEMENT,
    _RING_ATTENTION_CALL_COUNT,
    _ORIGINAL_FUNCTIONS,
    _MODEL_INSTANCE,
    get_model_instance,
    _get_current_layer_id,
    _increment_ring_attention_call_count,
    _recompute_kv_from_hidden_states,
    _maybe_wait,
    _hook_attention_layers,
    _remove_attention_hooks,
    process_layer_streaming,
    get_cp_size,
    get_tp_size,
    set_cp_tp_sizes,
    reset_debug_logs,
    _get_tp_local_num_heads,
    _infer_local_query_heads_from_buffer,
)

# Lightweight opt-in debug logging (set HYBRID_DEBUG=1 or LONGBENCH_DEBUG=1)
def _log_debug(msg: str):
    if os.environ.get("HYBRID_DEBUG", "0") == "1" or os.environ.get("LONGBENCH_DEBUG", "0") == "1":
        try:
            rank = dist.get_rank() if dist.is_initialized() else 0
        except Exception:
            rank = 0
        print(f"[HYBRID-DEBUG][r{rank}] {msg}")

# ====================== Hybrid Mode 1: Quant + Evict ======================

class QuantEvictTransform(CommTransform):
    """
    Hybrid mode 1: Quantization + Eviction
    
    - Eviction: Input-level truncation (handled externally in eval script)
    - Quantization: Applied to K/V tensors during communication
    
    This is essentially just the quantization transform, as eviction
    is handled at the input level before CP sharding.
    """
    
    def __init__(self, quant_transform: Int8QuantTransform):
        """
        Args:
            quant_transform: Pre-configured quantization transform
        """
        self.quant_transform = quant_transform
    
    def pre(self, op_name: str, args, kwargs, scope: dict):
        """Apply quantization pre-processing."""
        return self.quant_transform.pre(op_name, args, kwargs, scope)
    
    def post(self, op_name: str, out, token, scope: dict):
        """Apply quantization post-processing."""
        return self.quant_transform.post(op_name, out, token, scope)
    
    def initialize_global_scales(self, sample_tensors: dict = None):
        """Initialize global scales for quantization."""
        if hasattr(self.quant_transform, 'initialize_global_scales'):
            self.quant_transform.initialize_global_scales(sample_tensors)
    
    def reset_global_scales(self):
        """Reset global scales for new sample."""
        if hasattr(self.quant_transform, 'reset_global_scales'):
            self.quant_transform.reset_global_scales()


# ====================== Hybrid Mode 2: Quant + Recomp ======================

def _monkey_patch_cp_rotaters_for_quant_recomp(quant_transform: Int8QuantTransform):
    """
    Monkey-patch CP rotaters for quantized recomputation.
    
    This intercepts hidden state communication and applies quantization.
    Updated to match recomputation.py structure with variable-size chunk handling.
    """
    from torch.distributed.tensor.experimental._attention import _AllGatherRotater
    
    if '_AllGatherRotater_exchange_buffers_quant_recomp' not in _ORIGINAL_FUNCTIONS:
        if '_AllGatherRotater_exchange_buffers' in _ORIGINAL_FUNCTIONS:
            _ORIGINAL_FUNCTIONS['_AllGatherRotater_exchange_buffers_quant_recomp'] = \
                _ORIGINAL_FUNCTIONS['_AllGatherRotater_exchange_buffers']
        else:
            _ORIGINAL_FUNCTIONS['_AllGatherRotater_exchange_buffers_quant_recomp'] = \
                _AllGatherRotater.exchange_buffers
    
    if '_AllGatherRotater_next_buffer_quant_recomp' not in _ORIGINAL_FUNCTIONS:
        if '_AllGatherRotater_next_buffer' in _ORIGINAL_FUNCTIONS:
            _ORIGINAL_FUNCTIONS['_AllGatherRotater_next_buffer_quant_recomp'] = \
                _ORIGINAL_FUNCTIONS['_AllGatherRotater_next_buffer']
        else:
            _ORIGINAL_FUNCTIONS['_AllGatherRotater_next_buffer_quant_recomp'] = \
                _AllGatherRotater.next_buffer
    
    def patched_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
        """Replace K/V with quantized hidden states."""
        current_layer = _get_current_layer_id()
        
        prev_layer = getattr(self, "_current_layer_tracking", None)
        if current_layer != prev_layer:
            self._current_layer_tracking = current_layer
            self._exch_called = 0
        
        use_recomp = current_layer in _HIDDEN_STATES_CACHE and len(curr_buffer.shape) == 1
        
        if use_recomp:
            # Only compute baseline_buffer for debugging (saves ~50% memory)
            baseline_buffer = None
            # Check if debugging is enabled (import from recomputation if available)
            try:
                from .recomputation import _debug_enabled, _VERBOSE_RECOMP
                debug_enabled = _debug_enabled() or _VERBOSE_RECOMP
            except ImportError:
                debug_enabled = os.environ.get("LONGBENCH_DEBUG", "0") == "1" or os.environ.get("LONGBENCH_DEBUG_VERBOSE", "0") == "1"
            
            if debug_enabled:
                # Advance baseline state (_idx, etc.) only when debugging
                _ORIGINAL_FUNCTIONS['_AllGatherRotater_exchange_buffers_quant_recomp'](self, curr_buffer)
                baseline_buffer = _maybe_wait(self._aggregated_buffer) if torch.is_tensor(getattr(self, "_aggregated_buffer", None)) else None
                self._exch_called = getattr(self, "_exch_called", 0) + 1
            else:
                # Skip baseline path entirely when not debugging
                self._exch_called = getattr(self, "_exch_called", 0) + 1
            
            cached_data = _HIDDEN_STATES_CACHE[current_layer]
            hidden_states = cached_data['hidden_states']
            position_ids = cached_data.get('position_ids')
            
            batch_size, seq_len, hidden_dim = hidden_states.shape
            
            # Infer num_heads from cached metadata or buffer shape
            from .recomputation import _get_tp_local_num_heads, _infer_local_query_heads_from_buffer
            num_heads = _get_tp_local_num_heads(cached_data.get('num_heads_total'))
            if num_heads is None:
                num_heads = _infer_local_query_heads_from_buffer(
                    curr_buffer, batch_size, seq_len, cached_data.get('head_dim')
                )
            
            # Convert DTensor to local
            if hasattr(hidden_states, 'to_local'):
                prepared = hidden_states.to_local()
            else:
                prepared = hidden_states
            _log_debug(
                f"[quant-recomp] L{current_layer} capture hidden shape={tuple(prepared.shape)} "
                f"dtype={prepared.dtype} pos_shape={tuple(position_ids.shape) if position_ids is not None else None}"
            )
            
            # QUANTIZE hidden states
            prepared_flat = prepared.flatten().contiguous()
            quantized, scale = quant_transform._quantize_int8(
                prepared_flat, 
                tensor_type='kv_cache',  # Normalized to kv_cache by quant.py
                pg=self._pg
            )
            _log_debug(
                f"[quant-recomp] L{current_layer} pre-send hidden dtype={prepared.dtype} "
                f"shape={tuple(prepared.shape)} -> quantized dtype={quantized.dtype} "
                f"min={prepared.min().item():.4f} max={prepared.max().item():.4f} scale={float(scale):.6f}"
            )
            
            rank = dist.get_rank() if dist.is_initialized() else 0
            if current_layer == 0 and rank == 0:
                print(f"[QUANT-RECOMP] Layer {current_layer}: Quantized hidden_states, "
                      f"scale={scale.item() if torch.is_tensor(scale) else scale:.6f}")
            
            # All-gather quantized hidden states
            import torch.distributed._functional_collectives as fc
            self._aggregated_buffer = fc.all_gather_tensor(
                quantized, gather_dim=0, group=self._pg
            )
            # All-gather per-rank scales so we can dequantize each chunk with its own scale
            if not torch.is_tensor(scale):
                scale_tensor = torch.tensor(scale, device=prepared.device, dtype=torch.float32)
            else:
                scale_tensor = scale.to(prepared.device, dtype=torch.float32)
            aggregated_hidden_scales = fc.all_gather_tensor(
                scale_tensor.view(1), gather_dim=0, group=self._pg
            )
            
            world_size = dist.get_world_size(group=self._pg)
            
            # All-gather hidden_states sizes and shapes for variable-size handling
            hidden_states_size = prepared.numel()
            size_tensor = torch.tensor([hidden_states_size], dtype=torch.long, device=prepared.device)
            aggregated_hidden_sizes = fc.all_gather_tensor(size_tensor, gather_dim=0, group=self._pg)
            
            hs_shape_tensor = torch.tensor([batch_size, seq_len, hidden_dim], dtype=torch.long, device=prepared.device)
            aggregated_hidden_shapes = fc.all_gather_tensor(hs_shape_tensor, gather_dim=0, group=self._pg)
            aggregated_hidden_shapes = aggregated_hidden_shapes.view(world_size, -1)
            
            # All-gather position_ids with size/shape tracking
            if position_ids is not None:
                position_ids_flat = position_ids.flatten().contiguous()
                position_ids_size = position_ids_flat.numel()
                position_ids_shape = list(position_ids.shape)
                
                size_tensor = torch.tensor([position_ids_size], dtype=torch.long, device=position_ids_flat.device)
                aggregated_sizes = fc.all_gather_tensor(size_tensor, gather_dim=0, group=self._pg)
                
                aggregated_position_ids = fc.all_gather_tensor(
                    position_ids_flat, gather_dim=0, group=self._pg
                )
                
                shape_tensor = torch.tensor(position_ids_shape, dtype=torch.long, device=position_ids_flat.device)
                aggregated_shapes = fc.all_gather_tensor(shape_tensor, gather_dim=0, group=self._pg)
                aggregated_shapes = aggregated_shapes.view(world_size, -1)
                
                stored_position_ids = aggregated_position_ids
                stored_position_ids_sizes = aggregated_sizes.cpu().tolist()
                stored_position_ids_shapes = aggregated_shapes.cpu().tolist()
            else:
                stored_position_ids = None
                stored_position_ids_sizes = None
                stored_position_ids_shapes = None
            
            # Store metadata including quantization info
            _COMMUNICATION_REPLACEMENT[f"allgather_{current_layer}"] = {
                'hidden_states_shape': (batch_size, seq_len, hidden_dim),
                'hidden_states_sizes': aggregated_hidden_sizes.cpu().tolist(),
                'hidden_states_shapes': aggregated_hidden_shapes.cpu().tolist(),
                'hidden_states_scales': aggregated_hidden_scales.cpu().tolist(),
                'num_heads': num_heads,
                'layer_id': current_layer,
                'original_shape': curr_buffer.shape,
                'usage_count': 0,
                'max_usage': world_size,
                'position_ids': stored_position_ids,
                'position_ids_sizes': stored_position_ids_sizes,
                'position_ids_shapes': stored_position_ids_shapes,
                'quantized': True,
                'scale': scale,
                'original_dtype': prepared.dtype,
                'baseline_buffer': baseline_buffer,  # Only set when debugging (saves memory)
            }
            return
        
        # Fall back to original
        return _ORIGINAL_FUNCTIONS['_AllGatherRotater_exchange_buffers_quant_recomp'](self, curr_buffer)
    
    def patched_next_buffer(self) -> torch.Tensor:
        """Dequantize and reconstruct K/V from received hidden states."""
        current_layer = _get_current_layer_id()
        replacement_key = f"allgather_{current_layer}"
        
        if replacement_key in _COMMUNICATION_REPLACEMENT:
            replacement_info = _COMMUNICATION_REPLACEMENT[replacement_key]
            
            try:
                assert self._aggregated_buffer is not None
                received_buffer = _maybe_wait(self._aggregated_buffer)
                
                hidden_states_shape = replacement_info['hidden_states_shape']
                hidden_states_sizes = replacement_info.get('hidden_states_sizes')
                hidden_states_shapes = replacement_info.get('hidden_states_shapes')
                hidden_states_scales = replacement_info.get('hidden_states_scales')
                num_heads = replacement_info['num_heads']
                layer_id = replacement_info['layer_id']
                
                cp_world_size = dist.get_world_size(self._pg)
                cp_rank = dist.get_rank(self._pg)
                
                # CRITICAL FIX: Use rotating index, not static cp_rank!
                idx = cp_rank - self._idx
                if idx < 0:
                    idx = idx % cp_world_size
                
                # Extract our chunk using offsets for variable-size handling
                if hidden_states_sizes is not None and hidden_states_shapes is not None:
                    # Handle variable shapes: split using actual sizes
                    offsets = [0]
                    for size in hidden_states_sizes:
                        offsets.append(offsets[-1] + size)
                    start_idx = offsets[idx]
                    end_idx = offsets[idx + 1]
                    our_chunk_flat = received_buffer[start_idx:end_idx]
                    
                    # Dequantize this chunk only (each rank has its own scale)
                    if replacement_info.get('quantized', False):
                        orig_dtype = replacement_info['original_dtype']
                        if hidden_states_scales is not None and len(hidden_states_scales) > idx:
                            scale_val = hidden_states_scales[idx]
                        else:
                            scale_val = replacement_info.get('scale')
                        scale_tensor = scale_val
                        if not torch.is_tensor(scale_tensor):
                            scale_tensor = torch.tensor(scale_val, device=our_chunk_flat.device, dtype=torch.float32)
                        our_chunk_flat = quant_transform._dequantize_int8(
                            our_chunk_flat, scale_tensor, orig_dtype
                        )
                        _log_debug(
                            f"[quant-recomp] L{layer_id} dequant chunk idx={idx} "
                            f"scale={float(scale_tensor):.6f} len={our_chunk_flat.numel()}"
                        )
                    
                    # Determine shape for this rotating chunk
                    our_shape = hidden_states_shapes[idx]
                    if len(our_shape) >= 3:
                        batch_size, seq_len, hidden_dim = our_shape[:3]
                    elif len(our_shape) == 2:
                        batch_size, seq_len = our_shape
                        hidden_dim = hidden_states_shape[2]
                    else:
                        batch_size, seq_len, hidden_dim = hidden_states_shape
                    
                    received_hidden_states = our_chunk_flat.contiguous().view(batch_size, seq_len, hidden_dim)
                else:
                    # Fallback: equal-size chunks
                    hidden_states_chunks = received_buffer.chunk(cp_world_size)
                    our_chunk = hidden_states_chunks[idx]
                    
                    if replacement_info.get('quantized', False):
                        orig_dtype = replacement_info['original_dtype']
                        if hidden_states_scales is not None and len(hidden_states_scales) > idx:
                            scale_val = hidden_states_scales[idx]
                        else:
                            scale_val = replacement_info.get('scale')
                        scale_tensor = scale_val
                        if not torch.is_tensor(scale_tensor):
                            scale_tensor = torch.tensor(scale_val, device=our_chunk.device, dtype=torch.float32)
                        our_chunk = quant_transform._dequantize_int8(
                            our_chunk, scale_tensor, orig_dtype
                        )
                        _log_debug(
                            f"[quant-recomp] L{layer_id} dequant equal chunk idx={idx} "
                            f"scale={float(scale_tensor):.6f} shape={tuple(our_chunk.shape)}"
                        )
                    
                    batch_size, seq_len, hidden_dim = hidden_states_shape
                    received_hidden_states = our_chunk.contiguous().view(batch_size, seq_len, hidden_dim)
                
                # Extract position_ids chunk matching the rotating idx
                aggregated_position_ids = replacement_info.get('position_ids')
                position_ids_sizes = replacement_info.get('position_ids_sizes')
                position_ids_shapes = replacement_info.get('position_ids_shapes')
                
                if aggregated_position_ids is not None:
                    if position_ids_sizes is not None and position_ids_shapes is not None:
                        # Handle variable shapes
                        offsets = [0]
                        for size in position_ids_sizes:
                            offsets.append(offsets[-1] + size)
                        
                        start_idx = offsets[idx]
                        end_idx = offsets[idx + 1]
                        our_position_chunk_flat = aggregated_position_ids[start_idx:end_idx]
                        
                        our_position_ids_shape = tuple(position_ids_shapes[idx])
                        our_position_ids_seq_len = our_position_ids_shape[1] if len(our_position_ids_shape) >= 2 else our_position_ids_shape[0]
                        
                        # Verify sequence length matches
                        if our_position_ids_seq_len != seq_len:
                            rank = dist.get_rank() if dist.is_initialized() else 0
                            if rank == 0:
                                print(f"[QUANT-RECOMP] ⚠️  Layer {layer_id}, idx={idx}: Position IDs seq_len ({our_position_ids_seq_len}) != hidden_states seq_len ({seq_len})")
                            our_position_ids_shape = (batch_size, seq_len) if len(our_position_ids_shape) >= 2 else (seq_len,)
                        
                        stored_position_ids = our_position_chunk_flat.contiguous().view(our_position_ids_shape)
                    else:
                        # Fallback: assume equal sizes
                        position_ids_chunks = aggregated_position_ids.chunk(cp_world_size)
                        our_position_chunk = position_ids_chunks[idx]
                        stored_position_ids = our_position_chunk.contiguous().view(batch_size, seq_len)
                else:
                    # Fallback: synthesize contiguous position_ids when none were provided
                    # This guards eviction paths where position_ids might be dropped.
                    stored_position_ids = torch.arange(seq_len, device=received_hidden_states.device, dtype=torch.long)
                    stored_position_ids = stored_position_ids.unsqueeze(0).expand(batch_size, -1)
                
                # Recompute K/V using the recomputation module's function
                recomputed_k = _recompute_kv_from_hidden_states(
                    received_hidden_states, layer_id, 'key', num_heads, stored_position_ids
                )
                recomputed_v = _recompute_kv_from_hidden_states(
                    received_hidden_states, layer_id, 'value', num_heads, stored_position_ids
                )
                if _log_debug:
                    k_min, k_max = recomputed_k.min().item(), recomputed_k.max().item()
                    v_min, v_max = recomputed_v.min().item(), recomputed_v.max().item()
                    _log_debug(
                        f"[quant-recomp] L{layer_id} recomputed KV "
                        f"k_shape={tuple(recomputed_k.shape)} v_shape={tuple(recomputed_v.shape)} "
                        f"k_min={k_min:.4f} k_max={k_max:.4f} v_min={v_min:.4f} v_max={v_max:.4f}"
                    )
                
                # Align layout to baseline: contiguous K/V then flatten and concatenate
                k_layout = recomputed_k.contiguous()
                v_layout = recomputed_v.contiguous()
                k_flat = k_layout.reshape(-1)
                v_flat = v_layout.reshape(-1)
                kv_combined = torch.cat([k_flat, v_flat], dim=0)
                
                # Increment usage
                _COMMUNICATION_REPLACEMENT[replacement_key]['usage_count'] += 1
                if _COMMUNICATION_REPLACEMENT[replacement_key]['usage_count'] >= _COMMUNICATION_REPLACEMENT[replacement_key]['max_usage']:
                    del _COMMUNICATION_REPLACEMENT[replacement_key]
                
                return kv_combined
            except Exception as e:
                raise e
        
        # Fall back to original
        rank = dist.get_rank(self._pg)
        idx = rank - self._idx
        if idx < 0:
            idx = idx % dist.get_world_size(self._pg)
        assert self._aggregated_buffer is not None
        self._aggregated_buffer = _maybe_wait(self._aggregated_buffer)
        return self._aggregated_buffer.chunk(dist.get_world_size(self._pg))[idx]
    
    # Apply patches
    def bound_exchange_buffers(self, curr_buffer):
        return patched_exchange_buffers(self, curr_buffer)
    
    def bound_next_buffer(self):
        return patched_next_buffer(self)
    
    _AllGatherRotater.exchange_buffers = bound_exchange_buffers
    _AllGatherRotater.next_buffer = bound_next_buffer
    _AllGatherRotater._patched_for_quant_recomp = True


class QuantRecompTransform(CommTransform):
    """
    Hybrid mode 2: Quantization + Recomputation
    
    - Recomputation: Send hidden states instead of K/V
    - Quantization: Applied to hidden states (INT8)
    - Reconstruction: Dequantize then reconstruct K/V
    
    This reduces communication by:
    1. Sending smaller hidden states (vs K+V)
    2. Further reducing via INT8 quantization (~2x)
    """
    
    def __init__(self, model=None, quant_transform: Int8QuantTransform = None, 
                 enable_hooks: bool = True):
        """
        Args:
            model: Model instance for weight access
            quant_transform: Pre-configured quantization transform
            enable_hooks: Whether to set up attention layer hooks
        """
        self.model = model
        self.quant_transform = quant_transform
        self.enable_hooks = enable_hooks
        self._setup_complete = False
    
    def setup(self, model: torch.nn.Module, enable_streaming: bool = False, 
              cp_size: int = None, tp_size: int = None):
        """Set up quantized recomputation."""
        global _MODEL_INSTANCE, _RING_ATTENTION_CALL_COUNT
        
        _MODEL_INSTANCE = model
        _RING_ATTENTION_CALL_COUNT = 0
        self.model = model
        
        rank = dist.get_rank() if dist.is_initialized() else 0
        
        # Set CP/TP sizes
        if cp_size is not None or tp_size is not None:
            set_cp_tp_sizes(cp_size, tp_size)
        else:
            get_cp_size()
            get_tp_size()
        
        # Enable streaming if requested
        if enable_streaming:
            from .recomputation import enable_streaming_mode
            enable_streaming_mode()
        
        # Apply hooks
        if self.enable_hooks:
            _hook_attention_layers(model, recomputation_mode="recompute")
        
        # Apply quantized recomputation patches
        _monkey_patch_cp_rotaters_for_quant_recomp(self.quant_transform)
        
        # Patch ring attention for layer tracking
        from .recomputation import _monkey_patch_ring_attention_for_recomputation
        _monkey_patch_ring_attention_for_recomputation()
        
        self._setup_complete = True
        
        if rank == 0:
            print(f"✓ Quantized recomputation ready (quant-recomp mode)")
    
    def cleanup(self):
        """Clean up hooks and restore original functions."""
        global _MODEL_INSTANCE, _HIDDEN_STATES_CACHE, _COMMUNICATION_REPLACEMENT
        
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            print("[QUANT-RECOMP] Cleaning up...")
        
        _remove_attention_hooks()
        
        # Restore original functions
        from torch.distributed.tensor.experimental._attention import _AllGatherRotater
        if hasattr(_AllGatherRotater, '_patched_for_quant_recomp'):
            delattr(_AllGatherRotater, '_patched_for_quant_recomp')
        
        if '_AllGatherRotater_exchange_buffers_quant_recomp' in _ORIGINAL_FUNCTIONS:
            _AllGatherRotater.exchange_buffers = _ORIGINAL_FUNCTIONS['_AllGatherRotater_exchange_buffers_quant_recomp']
        if '_AllGatherRotater_next_buffer_quant_recomp' in _ORIGINAL_FUNCTIONS:
            _AllGatherRotater.next_buffer = _ORIGINAL_FUNCTIONS['_AllGatherRotater_next_buffer_quant_recomp']
        
        _MODEL_INSTANCE = None
        _HIDDEN_STATES_CACHE.clear()
        _COMMUNICATION_REPLACEMENT.clear()
        self._setup_complete = False
    
    def reset_layer_counter(self):
        """Reset layer counter and caches (call before each forward pass)."""
        global _RING_ATTENTION_CALL_COUNT, _HIDDEN_STATES_CACHE, _COMMUNICATION_REPLACEMENT
        from .recomputation import reset_ring_attention_counter
        reset_ring_attention_counter()
        # CRITICAL: Clear hidden states cache to avoid using stale data from previous sample
        _HIDDEN_STATES_CACHE.clear()
        # CRITICAL: Clear communication replacement dict to avoid using stale metadata
        _COMMUNICATION_REPLACEMENT.clear()
        reset_debug_logs()
    
    def initialize_global_scales(self, sample_tensors: dict = None):
        """Initialize global scales for quantization."""
        if self.quant_transform and hasattr(self.quant_transform, 'initialize_global_scales'):
            self.quant_transform.initialize_global_scales(sample_tensors)
    
    def reset_global_scales(self):
        """Reset global scales for new sample."""
        if self.quant_transform and hasattr(self.quant_transform, 'reset_global_scales'):
            self.quant_transform.reset_global_scales()
    
    def pre(self, op_name: str, args, kwargs, scope: dict):
        """No FC-level pre-processing needed."""
        return args, kwargs, None
    
    def post(self, op_name: str, out, token, scope: dict):
        """No FC-level post-processing needed."""
        return out


# ====================== Hybrid Mode 3: Evict + Recomp ======================

class EvictRecompTransform(CommTransform):
    """
    Hybrid mode 3: Eviction + Recomputation
    
    - Eviction: Input-level truncation (handled externally in eval script)
    - Recomputation: Send hidden states instead of K/V
    
    This is essentially just the recomputation transform, as eviction
    is handled at the input level before CP sharding.
    """
    
    def __init__(self, recomp_transform: RecomputationTransform):
        """
        Args:
            recomp_transform: Pre-configured recomputation transform
        """
        self.recomp_transform = recomp_transform
    
    def setup(self, model: torch.nn.Module, enable_streaming: bool = False,
              cp_size: int = None, tp_size: int = None):
        """Set up recomputation."""
        self.recomp_transform.setup(model, enable_streaming, cp_size, tp_size)
        
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            print(f"✓ Eviction + Recomputation ready (evict-recomp mode)")
    
    def cleanup(self):
        """Clean up recomputation."""
        self.recomp_transform.cleanup()
    
    def reset_layer_counter(self):
        """Reset layer counter."""
        self.recomp_transform.reset_layer_counter()
    
    def pre(self, op_name: str, args, kwargs, scope: dict):
        """No FC-level pre-processing needed."""
        return args, kwargs, None
    
    def post(self, op_name: str, out, token, scope: dict):
        """No FC-level post-processing needed."""
        return out


# ====================== Hybrid Mode 4: All Three ======================

class AllThreeTransform(CommTransform):
    """
    Hybrid mode 4: Eviction + Quantization + Recomputation
    
    - Eviction: Input-level truncation (handled externally in eval script)
    - Recomputation: Send hidden states instead of K/V
    - Quantization: Applied to hidden states (INT8)
    
    This combines all three optimizations for maximum communication reduction.
    """
    
    def __init__(self, model=None, quant_transform: Int8QuantTransform = None,
                 enable_hooks: bool = True):
        """
        Args:
            model: Model instance for weight access
            quant_transform: Pre-configured quantization transform
            enable_hooks: Whether to set up attention layer hooks
        """
        # Internally, this is the same as QuantRecompTransform
        # Eviction is handled externally at input level
        self.quant_recomp = QuantRecompTransform(model, quant_transform, enable_hooks)
    
    def setup(self, model: torch.nn.Module, enable_streaming: bool = False,
              cp_size: int = None, tp_size: int = None):
        """Set up all three optimizations."""
        self.quant_recomp.setup(model, enable_streaming, cp_size, tp_size)
        
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            print(f"✓ All three optimizations ready (evict + quant + recomp mode)")
    
    def cleanup(self):
        """Clean up."""
        self.quant_recomp.cleanup()
    
    def reset_layer_counter(self):
        """Reset layer counter."""
        self.quant_recomp.reset_layer_counter()
    
    def initialize_global_scales(self, sample_tensors: dict = None):
        """Initialize global scales."""
        self.quant_recomp.initialize_global_scales(sample_tensors)
    
    def reset_global_scales(self):
        """Reset global scales."""
        self.quant_recomp.reset_global_scales()
    
    def pre(self, op_name: str, args, kwargs, scope: dict):
        """No FC-level pre-processing needed."""
        return args, kwargs, None
    
    def post(self, op_name: str, out, token, scope: dict):
        """No FC-level post-processing needed."""
        return out


# ====================== Factory Functions ======================

def make_quant_evict_transform(quant_transform: Int8QuantTransform) -> QuantEvictTransform:
    """Create quant-evict hybrid transform."""
    return QuantEvictTransform(quant_transform)


def make_quant_recomp_transform(model, quant_transform: Int8QuantTransform,
                                enable_hooks: bool = True) -> QuantRecompTransform:
    """Create quant-recomp hybrid transform."""
    return QuantRecompTransform(model, quant_transform, enable_hooks)


def make_evict_recomp_transform(recomp_transform: RecomputationTransform) -> EvictRecompTransform:
    """Create evict-recomp hybrid transform."""
    return EvictRecompTransform(recomp_transform)


def make_all_three_transform(model, quant_transform: Int8QuantTransform,
                             enable_hooks: bool = True) -> AllThreeTransform:
    """Create all-three hybrid transform."""
    return AllThreeTransform(model, quant_transform, enable_hooks)


# ====================== Lightweight Hybrid Orchestration ======================

# Default knobs for hybrid experiments
DEFAULT_KEEP_RATIO = 0.8
DEFAULT_SCALING_MODE = "local"


@dataclass
class HybridConfig:
    """Configuration for hybrid CP communication optimizations."""

    mode: str  # quant-evict | quant-recomp | evict-recomp | all-three
    keep_ratio: float = DEFAULT_KEEP_RATIO
    scaling_mode: str = DEFAULT_SCALING_MODE  # quantization scaling
    enable_hooks: bool = True


def build_hybrid_plan(
    config: HybridConfig,
    model: Optional[torch.nn.Module] = None,
) -> dict:
    """
    Compose the required transforms for a given hybrid mode without touching
    baseline/single-method code paths.

    Returns a dict with keys:
      - config
      - quant_transform (when quant is needed)
      - recomputation_transform (when recomp is needed)
      - hybrid_transform (quant+recomp / all-three)
    """
    mode = config.mode
    plan: dict = {
        "config": config,
        "quant_transform": None,
        "recomputation_transform": None,
        "hybrid_transform": None,
    }

    def _make_quant():
        if config.scaling_mode == "local":
            return make_kv_int8_transform_local()
        return make_kv_int8_transform_global()

    if mode == "quant-evict":
        plan["quant_transform"] = _make_quant()
    elif mode == "quant-recomp":
        qt = _make_quant()
        plan["quant_transform"] = qt
        plan["hybrid_transform"] = make_quant_recomp_transform(
            model, qt, enable_hooks=config.enable_hooks
        )
    elif mode == "evict-recomp":
        from .recomputation import make_recomputation_transform

        plan["recomputation_transform"] = make_recomputation_transform(
            model=model, enable_hooks=config.enable_hooks
        )
    elif mode == "all-three":
        qt = _make_quant()
        plan["quant_transform"] = qt
        plan["hybrid_transform"] = make_all_three_transform(
            model, qt, enable_hooks=config.enable_hooks
        )
    else:
        raise ValueError(f"Unsupported hybrid mode: {mode}")

    return plan


def setup_hybrid_plan(
    plan: dict,
    model: torch.nn.Module,
    cp_size: Optional[int] = None,
    tp_size: Optional[int] = None,
    enable_streaming: bool = False,
):
    """
    Initialize any runtime patches/hooks required by the plan.
    This keeps setup out of the baseline code paths.
    """
    cfg: HybridConfig = plan.get("config")
    if cfg is None:
        raise ValueError("Hybrid plan missing config")

    if plan.get("hybrid_transform") is not None:
        plan["hybrid_transform"].setup(
            model, enable_streaming=enable_streaming, cp_size=cp_size, tp_size=tp_size
        )
    if plan.get("recomputation_transform") is not None:
        plan["recomputation_transform"].setup(
            model, enable_streaming=enable_streaming, cp_size=cp_size, tp_size=tp_size
        )


def reset_hybrid_plan(plan: dict):
    """Reset per-sample state (scales, layer counters) safely."""
    if plan.get("hybrid_transform") is not None and hasattr(
        plan["hybrid_transform"], "reset_layer_counter"
    ):
        plan["hybrid_transform"].reset_layer_counter()
    if plan.get("recomputation_transform") is not None and hasattr(
        plan["recomputation_transform"], "reset_layer_counter"
    ):
        plan["recomputation_transform"].reset_layer_counter()
    qt = plan.get("quant_transform")
    if qt is not None and hasattr(qt, "reset_global_scales"):
        qt.reset_global_scales()


def cleanup_hybrid_plan(plan: dict):
    """Tear down patches/hooks without touching baseline paths."""
    if plan.get("hybrid_transform") is not None and hasattr(
        plan["hybrid_transform"], "cleanup"
    ):
        plan["hybrid_transform"].cleanup()
    if plan.get("recomputation_transform") is not None and hasattr(
        plan["recomputation_transform"], "cleanup"
    ):
        plan["recomputation_transform"].cleanup()


def pre_send_transform(
    tensor: torch.Tensor,
    plan: dict,
    scope: dict | None = None,
    *,
    pg: dist.ProcessGroup | None = None,
):
    """
    Explicit send-side hook for CP collectives.

    Only quantizes when the chosen hybrid plan requires quantization.
    Ensures the provided process group is propagated to avoid WORLD fallbacks.
    """
    scope = scope or {}
    qt = plan.get("quant_transform")
    if qt is None:
        return tensor, None

    if pg is not None:
        scope = {**scope, "pg": pg}

    orig_dtype = tensor.dtype
    args, kwargs, token = qt.pre("all_gather_tensor", (tensor,), {}, scope)
    new_tensor = args[0] if isinstance(args, (list, tuple)) else args

    _log_debug(
        f"[quant-send] op=all_gather_tensor orig_dtype={orig_dtype} "
        f"new_dtype={new_tensor.dtype} shape={tuple(new_tensor.shape)}"
    )
    return new_tensor, token


def post_recv_transform(
    tensor: torch.Tensor,
    token,
    plan: dict,
    scope: dict | None = None,
    *,
    pg: dist.ProcessGroup | None = None,
):
    """
    Explicit recv-side hook for CP collectives.

    Mirrors pre_send_transform and uses the same process group to dequantize.
    """
    scope = scope or {}
    qt = plan.get("quant_transform")
    if qt is None or token is None:
        return tensor

    if pg is not None:
        scope = {**scope, "pg": pg}

    out = qt.post("all_gather_tensor", tensor, token, scope)
    _log_debug(
        f"[quant-recv] op=all_gather_tensor in_dtype={tensor.dtype} "
        f"out_dtype={out.dtype} shape={tuple(out.shape)}"
    )
    return out

