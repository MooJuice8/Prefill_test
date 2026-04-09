# Recomputation (Activation Checkpointing) plugin for communication optimization
#
# Round-Robin Load Balancing Support:
# - This module automatically detects distribution pattern (contiguous vs round-robin)
# - Debug logging enabled to verify position_ids match expected pattern
# - If round-robin is detected, verifies position_ids are absolute positions (not local indices)
# - Critical: Position IDs must match actual token positions for correct RoPE application
#
import json
import os
import torch
import torch.distributed as dist
import torch.cuda.nvtx as nvtx
from typing import Optional, Tuple, Union

from .quant import CommTransform

# Global variables for layer tracking and weight access
_MODEL_INSTANCE = None
_HIDDEN_STATES_CACHE = {}  # Cache: {layer_id: {'hidden_states': ..., 'position_ids': ...}}
_ATTENTION_HOOKS = []

# Streaming processing mode
_STREAMING_MODE = False  # If True, process and discard immediately
_STREAMING_CURRENT_LAYER = 0

# Communication replacement tracking
_COMMUNICATION_REPLACEMENT = {}  # Track tensor replacements during communication
_RING_ATTENTION_CALL_COUNT = 0  # Track layer ID

# Store original functions for restoration
_ORIGINAL_FUNCTIONS = {}

# CP size detection (dynamically computed)
_CP_SIZE = None
_TP_SIZE = None

_DEBUG_LAYER_LOGS = set()
_BASELINE_ROTATER_LOGGING = False
_KV_DEBUG_FILE_BASE = os.environ.get("LONGBENCH_KV_DEBUG_FILE")
_SKIP_RECOMP_ROPE = os.environ.get("LONGBENCH_SKIP_RECOMP_ROPE", "0") == "1"
_VERBOSE_RECOMP = os.environ.get("LONGBENCH_DEBUG_VERBOSE", "0") == "1"
_LOG_GQA_DEBUG = os.environ.get("LONGBENCH_LOG_GQA_DEBUG", "0") == "1"
_LOG_RING_QKV = os.environ.get("LONGBENCH_LOG_RING_QKV", "0") == "1"
_KV_BASELINE_FILE = None
_KV_BASELINE_STATS = None
_KV_FILE_CLEARED = False
_LAST_RING_QKV_META = {}


def _prefill_gqa_active() -> bool:
    return os.environ.get("PREFILL_GQA_ACTIVE", "0") == "1"


def _debug_enabled() -> bool:
    return os.environ.get("LONGBENCH_DEBUG", "0") == "1"


def _is_rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def _debug_print(msg: str) -> None:
    if _debug_enabled() and _is_rank0():
        print(msg)


def _ring_qkv_log_enabled() -> bool:
    return _LOG_RING_QKV or _debug_enabled()


def _capture_ring_qkv_meta(
    group,
    seq_dim: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    is_causal: bool,
) -> None:
    if not _ring_qkv_log_enabled() or not dist.is_initialized():
        return
    try:
        global_rank = dist.get_rank()
        cp_rank = dist.get_rank(group) if group is not None else global_rank
        cp_world_size = dist.get_world_size(group) if group is not None else dist.get_world_size()
        layer_id = _get_current_layer_id()
        q_heads = query.size(1) if query.dim() >= 2 else None
        kv_heads = key.size(1) if key.dim() >= 2 else None
        repeat_factor = None
        if q_heads is not None and kv_heads not in (None, 0):
            repeat_factor = q_heads / kv_heads
        meta = {
            "layer_id": layer_id,
            "rank": global_rank,
            "global_rank": global_rank,
            "cp_rank": cp_rank,
            "world_size": cp_world_size,
            "cp_world_size": cp_world_size,
            "seq_dim": seq_dim,
            "is_causal": is_causal,
            "query_shape": tuple(query.shape),
            "key_shape": tuple(key.shape),
            "value_shape": tuple(value.shape),
            "query_dtype": str(query.dtype),
            "key_dtype": str(key.dtype),
            "value_dtype": str(value.dtype),
            "q_heads": q_heads,
            "kv_heads": kv_heads,
            "repeat_factor": repeat_factor,
            "key_numel": key.numel(),
            "value_numel": value.numel(),
            "kv_buffer_numel": key.numel() + value.numel(),
        }
        _LAST_RING_QKV_META[global_rank] = meta
        print(
            f"[RING-QKV] layer={layer_id} global_rank={global_rank} cp_rank={cp_rank}/{cp_world_size} "
            f"q={meta['query_shape']} k={meta['key_shape']} v={meta['value_shape']} "
            f"q_heads={q_heads} kv_heads={kv_heads} repeat_factor={repeat_factor} "
            f"kv_buffer_numel={meta['kv_buffer_numel']} is_causal={is_causal}",
            flush=True,
        )
    except Exception as exc:
        if _debug_enabled() and _is_rank0():
            print(f"[RING-QKV-LOG-ERROR] capture failed: {exc}", flush=True)


def _log_ring_send_buffer(method: str, curr_buffer: torch.Tensor, extra: str = "") -> None:
    if not _ring_qkv_log_enabled() or not dist.is_initialized() or not torch.is_tensor(curr_buffer):
        return
    try:
        rank = dist.get_rank()
        meta = _LAST_RING_QKV_META.get(rank, {})
        layer_id = meta.get("layer_id", _get_current_layer_id())
        expected = meta.get("kv_buffer_numel")
        q_shape = meta.get("query_shape")
        k_shape = meta.get("key_shape")
        v_shape = meta.get("value_shape")
        q_heads = meta.get("q_heads")
        kv_heads = meta.get("kv_heads")
        print(
            f"[RING-SEND-{method}] layer={layer_id} rank={rank} "
            f"send_shape={tuple(curr_buffer.shape)} send_numel={curr_buffer.numel()} "
            f"expected_kv_numel={expected} q={q_shape} k={k_shape} v={v_shape} "
            f"q_heads={q_heads} kv_heads={kv_heads}{extra}",
            flush=True,
        )
    except Exception as exc:
        if _debug_enabled() and _is_rank0():
            print(f"[RING-QKV-LOG-ERROR] send failed: {exc}", flush=True)

# Hybrid-focused debug (honors either HYBRID_DEBUG or LONGBENCH_DEBUG)
def _hybrid_debug_enabled() -> bool:
    return os.environ.get("HYBRID_DEBUG", "0") == "1" or _debug_enabled()

def _hybrid_log(msg: str) -> None:
    if _hybrid_debug_enabled() and _is_rank0():
        print(msg)

def _detect_cp_tp_sizes():
    """Detect CP and TP sizes dynamically."""
    global _CP_SIZE, _TP_SIZE
    
    if not dist.is_initialized():
        return None, None
    
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    
    # Try to detect from environment or process group
    # Check common patterns: 2×4, 4×2, 8×1, etc.
    
    # Method 1: Check environment variables
    cp_size = os.environ.get('CP_SIZE', None)
    tp_size = os.environ.get('TP_SIZE', None)
    
    if cp_size and tp_size:
        return int(cp_size), int(tp_size)
    
    # Method 2: Try to infer from standard configurations
    # Common configurations: (cp_size, tp_size)
    common_configs = [
        (4, 2),   # 8 GPUs
        (2, 4),   # 8 GPUs
        (8, 1),   # 8 GPUs
        (2, 2),   # 4 GPUs
        (1, 8),   # 8 GPUs
    ]
    
    for cp, tp in common_configs:
        if cp * tp == world_size:
            if dist.get_rank() == 0:
                print(f"[CP-TP-DETECT] Inferred CP={cp}, TP={tp} from world_size={world_size}")
            return cp, tp
    
    # Method 3: Conservative estimate
    # Assume equal split if not detected
    tp_size_est = 2 if world_size % 2 == 0 else 1
    cp_size_est = world_size // tp_size_est
    
    if dist.get_rank() == 0:
        print(f"[CP-TP-DETECT] Using conservative estimate: CP={cp_size_est}, TP={tp_size_est}")
    
    return cp_size_est, tp_size_est

def get_cp_size():
    """Get CP size, detecting if not set."""
    global _CP_SIZE
    if _CP_SIZE is None:
        _CP_SIZE, _ = _detect_cp_tp_sizes()
    return _CP_SIZE

def get_tp_size():
    """Get TP size, detecting if not set."""
    global _TP_SIZE
    if _TP_SIZE is None:
        _, _TP_SIZE = _detect_cp_tp_sizes()
    return _TP_SIZE

def set_cp_tp_sizes(cp_size: int = None, tp_size: int = None):
    """Manually set CP and TP sizes."""
    global _CP_SIZE, _TP_SIZE
    if cp_size is not None:
        _CP_SIZE = cp_size
    if tp_size is not None:
        _TP_SIZE = tp_size
    if dist.is_initialized() and dist.get_rank() == 0:
        print(f"[CP-TP-SET] CP={_CP_SIZE}, TP={_TP_SIZE}")

def set_model_instance(model):
    """Set the global model instance for weight access."""
    global _MODEL_INSTANCE
    _MODEL_INSTANCE = model

def get_model_instance():
    """Get the global model instance."""
    return _MODEL_INSTANCE

def _get_tp_local_num_heads(total_heads: Optional[int]) -> Optional[int]:
    """Return TP-local query head count from a global head count."""
    if total_heads is None:
        return None
    tp_size = get_tp_size()
    if tp_size is None or tp_size <= 0:
        tp_size = 1
    return max(1, total_heads // tp_size) if total_heads > 0 else None

def _infer_local_query_heads_from_buffer(buffer: torch.Tensor, batch_size: int, seq_len: int, head_dim_hint: Optional[int]) -> int:
    """Fallback estimation of query heads using the communicated KV buffer."""
    if buffer is None or buffer.numel() == 0:
        return 1
    head_dim = head_dim_hint or 128
    denom = 2 * batch_size * seq_len * head_dim
    if denom <= 0:
        return 1
    inferred = buffer.numel() // denom
    return max(1, inferred)

def clear_hidden_states_cache():
    """Clear the hidden states cache."""
    global _HIDDEN_STATES_CACHE
    _HIDDEN_STATES_CACHE.clear()


def reset_debug_logs():
    """Clear per-layer debug tracking (call once per sample)."""
    _DEBUG_LAYER_LOGS.clear()


def _get_rank():
    return dist.get_rank() if dist.is_initialized() else 0


def _get_kv_stats_file() -> Optional[str]:
    if not _KV_DEBUG_FILE_BASE:
        return None
    return f"{_KV_DEBUG_FILE_BASE}.rank{_get_rank()}"


def _maybe_clear_kv_stats_file():
    global _KV_FILE_CLEARED
    if _KV_FILE_CLEARED:
        return
    stats_file = _get_kv_stats_file()
    if stats_file:
        dir_name = os.path.dirname(stats_file)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        try:
            with open(stats_file, "w", encoding="utf-8"):
                pass
        except Exception:
            pass
    _KV_FILE_CLEARED = True


def reset_ring_attention_counter():
    """Reset ring attention call counter."""
    global _RING_ATTENTION_CALL_COUNT
    _RING_ATTENTION_CALL_COUNT = 0


def _record_baseline_kv_stat(layer_id: int, rot_idx: int, tensor: torch.Tensor):
    stats_file = _get_kv_stats_file()
    if not stats_file:
        return
    _maybe_clear_kv_stats_file()
    tensor_fp32 = tensor.detach().float()
    stat = {
        "layer": layer_id,
        "idx": rot_idx,
        "mean": float(tensor_fp32.mean().item()),
        "max_abs": float(tensor_fp32.abs().max().item()),
        "shape": tuple(tensor.shape),
    }
    try:
        with open(stats_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(stat) + "\n")
    except Exception:
        pass


def _load_baseline_kv_stats():
    global _KV_BASELINE_STATS
    if _KV_BASELINE_STATS is not None:
        return _KV_BASELINE_STATS
    stats_file = _get_kv_stats_file()
    stats = {}
    if stats_file and os.path.exists(stats_file):
        try:
            with open(stats_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        key = (int(data.get("layer", -1)), int(data.get("idx", -1)))
                        stats[key] = data
                    except Exception:
                        continue
        except Exception:
            stats = {}
    _KV_BASELINE_STATS = stats
    return stats


def _compare_with_baseline_kv(layer_id: int, rot_idx: int, tensor: torch.Tensor):
    if not _KV_DEBUG_FILE_BASE:
        return
    stats = _load_baseline_kv_stats()
    reference = stats.get((layer_id, rot_idx))
    tensor_fp32 = tensor.detach().float()
    mean_val = float(tensor_fp32.mean().item())
    max_abs_val = float(tensor_fp32.abs().max().item())
    if reference is None:
        if _debug_enabled():
            _debug_print(f"[RECOMP-KV-COMPARE] Layer {layer_id} idx {rot_idx}: baseline stats missing")
        return
    delta_mean = abs(mean_val - reference.get("mean", 0.0))
    delta_max = abs(max_abs_val - reference.get("max_abs", 0.0))
    if _debug_enabled():
        _debug_print(
            f"[RECOMP-KV-COMPARE] Layer {layer_id} idx {rot_idx}: "
            f"mean={mean_val:.6f} (Δ{delta_mean:.6e}), max_abs={max_abs_val:.6f} (Δ{delta_max:.6e})"
        )


def _log_attention_snapshot(layer_idx: int, hidden_states: torch.Tensor, position_ids: Optional[torch.Tensor],
                            sort_indices: Optional[torch.Tensor], unsort_indices: Optional[torch.Tensor],
                            prefix: str) -> None:
    """Log representative values for debugging (rank0 only)."""
    if not _debug_enabled() or not _is_rank0():
        return
    key = (prefix, layer_idx)
    if key in _DEBUG_LAYER_LOGS:
        return
    snapshot = []
    snapshot.append(f"[{prefix.upper()}-SNAPSHOT] Layer {layer_idx}")
    if hidden_states is not None:
        hidden_mean = float(hidden_states.detach().float().mean().item())
        snapshot.append(f"  hidden_mean={hidden_mean:.6f}, shape={tuple(hidden_states.shape)}")
    if position_ids is not None and torch.is_tensor(position_ids):
        sample = position_ids[0, :min(10, position_ids.size(1))].detach().cpu().tolist()
        snapshot.append(f"  position_ids[:10]={sample}")
    if sort_indices is not None and torch.is_tensor(sort_indices):
        sort_sample = sort_indices[0, :min(8, sort_indices.size(1))].detach().cpu().tolist()
        monotonic = bool(torch.all(sort_indices[:, 1:] >= sort_indices[:, :-1]))
        snapshot.append(f"  sort_indices[:8]={sort_sample}, monotonic={monotonic}")
    if unsort_indices is not None and torch.is_tensor(unsort_indices):
        unsort_sample = unsort_indices[0, :min(8, unsort_indices.size(1))].detach().cpu().tolist()
        monotonic_unsort = bool(torch.all(unsort_indices[:, 1:] >= unsort_indices[:, :-1]))
        snapshot.append(f"  unsort_indices[:8]={unsort_sample}, monotonic={monotonic_unsort}")
    _debug_print("\n".join(snapshot))
    _DEBUG_LAYER_LOGS.add(key)

def enable_streaming_mode():
    """Enable streaming processing mode for memory optimization."""
    global _STREAMING_MODE
    _STREAMING_MODE = True
    if dist.is_initialized() and dist.get_rank() == 0:
        print("[STREAMING] Enabled: processing and discarding layers immediately")

def disable_streaming_mode():
    """Disable streaming processing mode."""
    global _STREAMING_MODE
    _STREAMING_MODE = False
    if dist.is_initialized() and dist.get_rank() == 0:
        print("[STREAMING] Disabled: caching all layers")

def process_layer_streaming(layer_id: int):
    """
    Process a single layer and discard immediately (streaming mode).
    
    This reduces memory footprint by not caching all layers at once.
    
    Args:
        layer_id: Current layer ID to process
    """
    global _STREAMING_CURRENT_LAYER
    
    if not _STREAMING_MODE:
        return
    
    _STREAMING_CURRENT_LAYER = layer_id
    
    # In streaming mode, we only keep the current layer's data
    # Discard all previous layers
    keys_to_delete = [k for k in _HIDDEN_STATES_CACHE.keys() if k < layer_id]
    for k in keys_to_delete:
        del _HIDDEN_STATES_CACHE[k]
    
    if dist.is_initialized() and dist.get_rank() == 0:
        print(f"[STREAMING] Processing layer {layer_id}, discarded {len(keys_to_delete)} previous layers")

def _apply_rope_to_k(k_tensor: torch.Tensor, position_ids: torch.Tensor, layer_id: int, model) -> torch.Tensor:
    """Apply RoPE to K tensor using provided position_ids.
    
    Handles multiple transformers versions:
    - Old: rotary_emb on attention layer
    - New (4.38+): rotary_emb on model.model (shared across layers)
    """
    try:
        # Get the attention layer and model backbone
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            layer = model.model.layers[layer_id]
            model_backbone = model.model
        elif hasattr(model, 'layers'):
            layer = model.layers[layer_id]
            model_backbone = model
        else:
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[ROPE-WARN] Could not find layers in model")
            return k_tensor
        
        attention = layer.self_attn if hasattr(layer, 'self_attn') else layer.attention
        
        # Try to find rotary_emb in multiple locations (in order of preference)
        rotary_emb = None
        rotary_emb_source = None
        
        # 1. Check attention layer (old transformers)
        if hasattr(attention, 'rotary_emb'):
            rotary_emb = attention.rotary_emb
            rotary_emb_source = "attention"
        # 2. Check model backbone (new transformers 4.38+)
        elif hasattr(model_backbone, 'rotary_emb'):
            rotary_emb = model_backbone.rotary_emb
            rotary_emb_source = "model_backbone"
        # 3. Check layer (some architectures)
        elif hasattr(layer, 'rotary_emb'):
            rotary_emb = layer.rotary_emb
            rotary_emb_source = "layer"
        
        if rotary_emb is None:
            # Fallback: Compute RoPE embeddings directly using config
            if hasattr(model, 'config'):
                config = model.config
                rope_theta = getattr(config, 'rope_theta', 10000.0)
                head_dim = k_tensor.shape[-1]  # [batch, heads, seq, head_dim]
                max_seq_len = k_tensor.shape[2]
                
                # Compute inverse frequencies
                inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=k_tensor.device, dtype=torch.float32) / head_dim))
                
                # Compute position embeddings
                seq_positions = position_ids.float()  # [batch, seq_len]
                freqs = torch.einsum('bi,j->bij', seq_positions, inv_freq)  # [batch, seq_len, head_dim/2]
                
                # Create cos and sin (expand to full head_dim)
                cos = torch.cos(freqs)
                sin = torch.sin(freqs)
                cos = torch.cat([cos, cos], dim=-1).unsqueeze(1)  # [batch, 1, seq_len, head_dim]
                sin = torch.cat([sin, sin], dim=-1).unsqueeze(1)  # [batch, 1, seq_len, head_dim]
                
                # Apply rotary embedding
                k_tensor_float = k_tensor.float()
                # Rotate half: [x1, x2] -> [-x2, x1] for second half
                k_rotate = torch.cat([-k_tensor_float[..., head_dim//2:], k_tensor_float[..., :head_dim//2]], dim=-1)
                k_with_rope = (k_tensor_float * cos.to(k_tensor.device)) + (k_rotate * sin.to(k_tensor.device))
                
                if layer_id == 0 and dist.is_initialized() and dist.get_rank() == 0:
                    print(f"[ROPE-COMPUTED] Applied RoPE using config (rope_theta={rope_theta})")
                
                return k_with_rope.to(k_tensor.dtype)
            else:
                if dist.is_initialized() and dist.get_rank() == 0:
                    print(f"[ROPE-WARN] Layer {layer_id}: No rotary_emb found and no config for fallback")
                return k_tensor
        
        # Use found rotary_emb
        if layer_id == 0 and dist.is_initialized() and dist.get_rank() == 0:
            print(f"[ROPE-FOUND] Using rotary_emb from {rotary_emb_source}")
        
        # Get cos, sin from rotary embedding
        # Handle different rotary_emb signatures
        try:
            cos, sin = rotary_emb(k_tensor, position_ids)
        except TypeError:
            # Some versions take (value_states, position_ids)
            cos, sin = rotary_emb(k_tensor, position_ids)
        
        # Apply RoPE using transformers utility
        try:
            from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        except ImportError:
            from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        
        _, k_with_rope = apply_rotary_pos_emb(k_tensor, k_tensor, cos, sin)
        
        return k_with_rope
    except Exception as e:
        if dist.is_initialized() and dist.get_rank() == 0:
            print(f"[ROPE-ERROR] Layer {layer_id}: RoPE application failed: {e}")
            import traceback
            traceback.print_exc()
        return k_tensor

def _get_attention_weights(model, layer_id: int, weight_type: str):
    """Get attention weights for specific layer and type."""
    if model is None:
        return None
    
    try:
        # Handle different model architectures
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            layer = model.model.layers[layer_id]
        elif hasattr(model, 'layers'):
            layer = model.layers[layer_id]
        else:
            return None
            
        # Handle different attention layer structures
        if hasattr(layer, 'self_attn'):
            attention = layer.self_attn
        elif hasattr(layer, 'attention'):
            attention = layer.attention
        else:
            return None
        
        if weight_type == 'key':
            return attention.k_proj.weight
        elif weight_type == 'value':
            return attention.v_proj.weight
        elif weight_type == 'query':
            return attention.q_proj.weight
        elif weight_type == 'output':
            return attention.o_proj.weight
        else:
            return None
    except (IndexError, AttributeError):
        return None

def _recompute_kv_from_hidden_states(
    stored_hidden_states: torch.Tensor, 
    layer_id: int,
    weight_type: str,
    num_heads: int,
    position_ids: Optional[torch.Tensor] = None,  # ← Add position_ids for RoPE
    return_debug: bool = False,
    debug_idx: Optional[int] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]:
    """
    Recompute KV tensor from stored hidden states using attention weights.
    This is the core of activation checkpointing.
    
    Includes:
    - Linear projection with bias (TP-sharded support)
    - RoPE application for K (not V) using PROVIDED position_ids
    - GQA expansion
    
    Args:
        stored_hidden_states: Hidden states [batch, seq_len, hidden_dim]
        layer_id: Which layer to get weights from
        weight_type: 'key' or 'value'
        num_heads: Number of heads (for reshaping)
        position_ids: Position IDs for RoPE [batch, seq_len] - CRITICAL for K!
    """
    # Debug logging removed
    
    model = get_model_instance()
    if model is None:
        raise RuntimeError("Model instance is None - cannot recompute K/V")
    
    current_shape = stored_hidden_states.shape
    
    if stored_hidden_states.numel() == 0:
        raise ValueError("stored_hidden_states tensor is empty")
    
    if len(current_shape) != 3:
        raise RuntimeError(f"Invalid hidden states shape: {current_shape}")
    
    batch_size, seq_len, stored_hidden_dim = current_shape
    original_dtype = stored_hidden_states.dtype
    
    # DEBUG: Log hidden state statistics at recomputation time
    if os.environ.get("LONGBENCH_LOG_HIDDEN_STATS", "0") == "1":
        import torch.distributed as dist
        if dist.is_initialized() and dist.get_rank() == 0 and layer_id < 3:
            hidden_mean = stored_hidden_states.mean().item()
            hidden_std = stored_hidden_states.std().item()
            hidden_min = stored_hidden_states.min().item()
            hidden_max = stored_hidden_states.max().item()
            print(f"[RECOMP-HIDDEN-STATS] Layer {layer_id} ({weight_type}): mean={hidden_mean:.6f}, std={hidden_std:.6f}, min={hidden_min:.6f}, max={hidden_max:.6f}")
    
    # Get projection layer (not just weights, to access bias too)
    try:
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            layer = model.model.layers[layer_id]
        elif hasattr(model, 'layers'):
            layer = model.layers[layer_id]
        else:
            raise RuntimeError("Cannot access model layers")
        
        if hasattr(layer, 'self_attn'):
            attention = layer.self_attn
        elif hasattr(layer, 'attention'):
            attention = layer.attention
        else:
            raise RuntimeError(f"Layer {layer_id} has no attention module")
        
        # Get the projection module
        if weight_type == 'key':
            proj_module = attention.k_proj
        elif weight_type == 'value':
            proj_module = attention.v_proj
        else:
            raise ValueError(f"Unsupported weight_type: {weight_type}")
        
    except Exception as e:
        raise RuntimeError(f"Failed to get projection module for layer {layer_id}: {e}")
    
    try:
        # Apply linear projection WITH BIAS
        # Convert TP-sharded weights/bias to local tensors
        weights = proj_module.weight
        bias = proj_module.bias
        
        if hasattr(weights, 'to_local'):
            weights_local = weights.to_local()
        else:
            weights_local = weights
        
        if bias is not None:
            if hasattr(bias, 'to_local'):
                bias_local = bias.to_local()
            else:
                bias_local = bias
        else:
            bias_local = None

        # Debug weight stats (rank0) to ensure correct modules
        if _debug_enabled() and _is_rank0():
            try:
                w_mean = float(weights_local.float().mean().item())
                w_norm = float(weights_local.float().norm().item())
                tag = "K" if weight_type == "key" else "V"
                print(f"[RECOMP-{tag}-WEIGHT] Layer {layer_id}: mean={w_mean:.6f} norm={w_norm:.6f}")
            except Exception:
                pass
        
        # Project: hidden @ W^T + b using original dtype (match baseline path)
        # Keep computation in the original dtype to mirror baseline behavior
        hidden_states_cast = stored_hidden_states.to(weights_local.dtype)
        projected = torch.matmul(hidden_states_cast, weights_local.T)
        if bias_local is not None:
            projected = projected + bias_local
        
        output_dim = projected.shape[-1]
        
        # Handle GQA/MQA for K/V
        # With TP sharding, output_dim is TP-local (already sharded)
        # Compute head_dim dynamically from output_dim and number of KV heads
        try:
            # Get number of KV heads (TP-local if TP is used)
            if hasattr(attention, 'num_key_value_heads'):
                # For GQA models: use actual KV head count
                kv_heads = attention.num_key_value_heads
                # With TP: kv_heads might be TP-local, so head_dim = output_dim / (kv_heads // tp_size)
                # But output_dim is already TP-local, so: head_dim = output_dim / (kv_heads per TP rank)
                tp_size = get_tp_size()
                kv_heads_per_tp = kv_heads // tp_size if tp_size > 1 else kv_heads
                head_dim = output_dim // kv_heads_per_tp
            else:
                # Standard MHA: use num_heads
                num_heads = attention.num_heads
                tp_size = get_tp_size()
                heads_per_tp = num_heads // tp_size if tp_size > 1 else num_heads
                head_dim = output_dim // heads_per_tp
        except Exception as e:
            # Fallback: infer from output_dim assuming we can divide evenly
            # For Qwen2.5-7B: typically head_dim=128, so try that first
            if output_dim % 128 == 0:
                head_dim = 128
            else:
                # Try common head_dim values
                for test_dim in [64, 96, 128, 192, 256]:
                    if output_dim % test_dim == 0:
                        head_dim = test_dim
                        break
                else:
                    # Last resort: compute from output_dim assuming single head
                    head_dim = output_dim
        
        actual_kv_heads = output_dim // head_dim
        kv_tensor = projected.view(batch_size, seq_len, actual_kv_heads, head_dim).transpose(1, 2)
        # Shape: [batch, actual_kv_heads, seq_len, head_dim]
        
        k_pre_rope = None
        k_post_rope = None
        k_pre_rep = None
        k_post_rep = None

        # Apply RoPE for K (not V!) using PROVIDED position_ids
        # CRITICAL: Keep the original _apply_rope_to_k function from recomputation.py
        if weight_type == 'key' and position_ids is not None and not _SKIP_RECOMP_ROPE:
            if return_debug:
                k_pre_rope = kv_tensor.detach().clone()
            if _debug_enabled() and _is_rank0():
                pos_sample = position_ids[0, :min(10, position_ids.size(1))].detach().cpu().tolist()
                _debug_print(f"[RECOMP-ROPE] Layer {layer_id}: applying RoPE with position_ids[:10]={pos_sample}")
            kv_tensor = _apply_rope_to_k(kv_tensor, position_ids, layer_id, model)
            if return_debug:
                k_post_rope = kv_tensor.detach().clone()
        elif weight_type == 'key' and position_ids is not None and _SKIP_RECOMP_ROPE:
            if _debug_enabled() and _is_rank0():
                _debug_print(f"[RECOMP-ROPE] Layer {layer_id}: SKIPPING RoPE per LONGBENCH_SKIP_RECOMP_ROPE")
        elif weight_type == 'key' and position_ids is None:
            # DEBUG: Print missing RoPE (only first time per layer)
            pass
        
        # In GQA prefill mode we keep reduced KV through communication and let
        # the ring-attention patch expand only for the local SDPA call.
        # Outside that mode, preserve the original recomputation behavior.
        repeat_factor = 1
        should_expand_for_ring = (actual_kv_heads < num_heads) and (not _prefill_gqa_active())
        if should_expand_for_ring:
            repeat_factor = max(1, num_heads // actual_kv_heads)
            if return_debug:
                if k_pre_rope is not None:
                    k_pre_rep = _repeat_kv(k_pre_rope, repeat_factor)
                if k_post_rope is not None:
                    k_post_rep = _repeat_kv(k_post_rope, repeat_factor)
            kv_tensor = _repeat_kv(kv_tensor, repeat_factor)
        else:
            k_pre_rep = k_pre_rope
            k_post_rep = k_post_rope

        kv_tensor = kv_tensor.to(original_dtype)

        # Unconditional local norms for first few layers on rank0 to ensure we see values
        try:
            if dist.is_initialized() and dist.get_rank() == 0 and weight_type == 'key' and return_debug:
                pre_norm = float(k_pre_rope.float().norm().item()) if k_pre_rope is not None else float('nan')
                post_norm = float(k_post_rope.float().norm().item()) if k_post_rope is not None else float('nan')
                pre_shape = tuple(k_pre_rope.shape) if k_pre_rope is not None else None
                post_shape = tuple(k_post_rope.shape) if k_post_rope is not None else None
                pre_rep_shape = tuple(k_pre_rep.shape) if k_pre_rep is not None else None
                post_rep_shape = tuple(k_post_rep.shape) if k_post_rep is not None else None
                print(f"[RECOMP-K-NORMS-LOCAL] layer={layer_id} k_pre_norm={pre_norm:.6f} k_post_norm={post_norm:.6f} "
                      f"shape_pre={pre_shape} shape_post={post_shape} shape_pre_rep={pre_rep_shape} shape_post_rep={post_rep_shape} "
                      f"repeat_factor={repeat_factor} gqa_prefill_active={_prefill_gqa_active()}")
        except Exception:
            pass

        # Optional self-check: compare recompute path against direct baseline-like computation
        try:
            if (
                os.environ.get("LONGBENCH_DEBUG_K_CHECK", "0") == "1"
                and weight_type == "key"
                and dist.is_initialized()
            ):
                rank0 = dist.get_rank() == 0
                # Reference using same module/dtype/reshape/repeat/rope
                ref = proj_module(stored_hidden_states.to(weights_local.dtype))
                ref = ref.view(batch_size, seq_len, actual_kv_heads, head_dim).transpose(1, 2)
                ref_pre = ref
                if should_expand_for_ring:
                    repeat_factor = max(1, num_heads // actual_kv_heads)
                    ref_pre = _repeat_kv(ref_pre, repeat_factor)
                ref_post = ref_pre
                if position_ids is not None and not _SKIP_RECOMP_ROPE:
                    ref_post = _apply_rope_to_k(ref_pre, position_ids, layer_id, model)
                ref_post = ref_post.to(original_dtype)
                # Diffs
                try:
                    pre_max = float((k_pre_rep - ref_pre).abs().max().item()) if k_pre_rep is not None else float("nan")
                    post_max = float((k_post_rep - ref_post).abs().max().item()) if k_post_rep is not None else float("nan")
                    flat_max = float((kv_tensor.reshape(-1) - ref_post.reshape(-1)).abs().max().item())
                    if rank0:
                        print(f"[RECOMP-K-CHECK] layer={layer_id} idx={debug_idx} pre_rope_max_abs={pre_max:.6f} post_rope_max_abs={post_max:.6f} final_flat_max_abs={flat_max:.6f}")
                except Exception:
                    pass
        except Exception:
            pass

        if return_debug and weight_type == 'key':
            return kv_tensor, k_pre_rep, k_post_rep
        return kv_tensor
    except Exception as e:
        raise e

def _hook_attention_layers(model, recomputation_mode: str = "recompute", track_hooks: bool = True):
    """
    Hook into attention layers to capture hidden states before K/V projection.
    This is the core of true activation checkpointing.
    """
    global _ATTENTION_HOOKS, _MODEL_INSTANCE
    _MODEL_INSTANCE = model
    
    hooks = []
    
    # Find all transformer layers
    layers = []
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        layers = model.model.layers
    elif hasattr(model, 'layers'):
        layers = model.layers
    else:
        return hooks
    
    for layer_id, layer in enumerate(layers):
        # Hook into the attention module
        if hasattr(layer, 'self_attn'):
            attention = layer.self_attn
        elif hasattr(layer, 'attention'):
            attention = layer.attention
        else:
            continue
        
        # DEBUG: Check if layer has normalization and log its presence
        if os.environ.get("LONGBENCH_LOG_HIDDEN_STATS", "0") == "1":
            import torch.distributed as dist
            if dist.is_initialized() and dist.get_rank() == 0 and layer_id < 3:
                has_input_layernorm = hasattr(layer, 'input_layernorm') or hasattr(layer, 'pre_attn_norm')
                has_lnorm = hasattr(layer, 'ln_1') or hasattr(layer, 'norm1')
                print(f"[HOOK-LAYER-STRUCT] Layer {layer_id}: has_input_layernorm={has_input_layernorm}, has_lnorm={has_lnorm}, layer_type={type(layer).__name__}")
        
        # Option to hook layer forward (after normalization) instead of attention forward
        # This allows capturing normalized hidden states directly
        hook_at_layer_level = os.environ.get("LONGBENCH_HOOK_AT_LAYER", "0") == "1"
        
        if hook_at_layer_level and hasattr(layer, 'forward'):
            # Hook the layer's forward to capture hidden states after normalization
            def make_layer_hook(layer_idx):
                def layer_pre_hook(module, args, kwargs):
                    """Pre-hook on layer to capture hidden_states after normalization."""
                    hidden_states = kwargs.get('hidden_states', None) or (args[0] if len(args) > 0 and torch.is_tensor(args[0]) else None)
                    position_ids = kwargs.get('position_ids', None)
                    
                    if hidden_states is not None and torch.is_tensor(hidden_states):
                        stored_hidden = hidden_states.detach()
                        stored_positions = position_ids.detach() if position_ids is not None and torch.is_tensor(position_ids) else None
                        
                        # DEBUG: Log hidden state statistics
                        if os.environ.get("LONGBENCH_LOG_HIDDEN_STATS", "0") == "1":
                            import torch.distributed as dist
                            if dist.is_initialized() and dist.get_rank() == 0 and layer_idx < 3:
                                hidden_mean = stored_hidden.mean().item()
                                hidden_std = stored_hidden.std().item()
                                print(f"[HOOK-LAYER-HIDDEN-STATS] Layer {layer_idx} (layer-level): mean={hidden_mean:.6f}, std={hidden_std:.6f}")
                        
                        if recomputation_mode != "recompute":
                            return
                        
                        metadata = {
                            'hidden_states': stored_hidden,
                            'position_ids': stored_positions,
                            'sort_indices': None,
                            'unsort_indices': None,
                        }
                        
                        # Get attention metadata from the attention module
                        if hasattr(module, 'self_attn'):
                            attn = module.self_attn
                        elif hasattr(module, 'attention'):
                            attn = module.attention
                        else:
                            attn = None
                        
                        if attn:
                            num_heads_total = getattr(attn, 'num_heads', None)
                            num_kv_heads = getattr(attn, 'num_key_value_heads', None)
                            head_dim_attr = getattr(attn, 'head_dim', None)
                            hidden_size_attr = getattr(attn, 'hidden_size', None)
                            if head_dim_attr is None and num_heads_total and hidden_size_attr:
                                try:
                                    head_dim_attr = hidden_size_attr // num_heads_total
                                except Exception:
                                    head_dim_attr = None
                            metadata.update({
                                'num_heads_total': num_heads_total,
                                'num_key_value_heads': num_kv_heads,
                                'head_dim': head_dim_attr,
                            })
                            if num_heads_total is not None and num_kv_heads is not None:
                                if not hasattr(attn, "_gqa_debug_logged"):
                                    attn._gqa_debug_logged = True
                                    rank_dbg = dist.get_rank() if dist.is_initialized() else 0
                                    gqa_on = num_heads_total != num_kv_heads
                                    print(
                                        f"[GQA-DEBUG][r{rank_dbg}] layer={layer_idx} "
                                        f"num_heads={num_heads_total} num_kv_heads={num_kv_heads} "
                                        f"head_dim={head_dim_attr} gqa_active={gqa_on}",
                                        flush=True,
                                    )
                        
                        _HIDDEN_STATES_CACHE[layer_idx] = metadata
                
                return layer_pre_hook
            
            hook_fn = layer.register_forward_pre_hook(make_layer_hook(layer_id), with_kwargs=True)
            hooks.append(hook_fn)
            continue  # Skip attention-level hook if using layer-level hook
        
        # Hook into the K projection layer
        # Hook the attention forward to capture both hidden_states and position_ids
        if hasattr(attention, 'forward'):
            def make_attn_hook(layer_idx):
                def attn_pre_hook(module, args, kwargs):
                    """Pre-hook to capture hidden_states and position_ids."""
                    
                    # DEBUG: Always print hook activation (first few layers)
                    # if layer_idx < 3 and dist.is_initialized() and dist.get_rank() == 0:
                    #     print(f"[DEBUG-HOOK-FIRED] Layer {layer_idx}: Hook activated!")
                    #     position_ids = kwargs.get('position_ids', None)
                    #     if position_ids is not None and torch.is_tensor(position_ids):
                    #         pos_sample = position_ids[0, :10].tolist() if position_ids.numel() > 10 else position_ids.flatten().tolist()
                    #         print(f"[DEBUG-BASELINE-POSITIONS] Layer {layer_idx}: position_ids shape={position_ids.shape}, sample={pos_sample}")
                    #     else:
                    #         print(f"[DEBUG-BASELINE-POSITIONS] Layer {layer_idx}: position_ids=None")
                    
                    # DEBUG: Print hook activation (only first layer)
                    # if layer_idx == 0 and dist.is_initialized() and dist.get_rank() == 0:
                    #     print(f"[DEBUG-HOOK-ACTIVATED] Layer {layer_idx}: Attention hook activated!")
                    
                    # BOTH hidden_states AND position_ids are in kwargs for Qwen2Attention!
                    hidden_states = kwargs.get('hidden_states', None)
                    position_ids = kwargs.get('position_ids', None)
                    
                    # If hidden_states not in kwargs, try args[0]
                    if hidden_states is None and len(args) > 0 and torch.is_tensor(args[0]):
                        hidden_states = args[0]
                    
                    if hidden_states is not None and torch.is_tensor(hidden_states):
                        stored_hidden = hidden_states.detach()
                        stored_positions = position_ids.detach() if position_ids is not None and torch.is_tensor(position_ids) else None

                        # DEBUG: Log hidden state statistics to check normalization timing
                        if os.environ.get("LONGBENCH_LOG_HIDDEN_STATS", "0") == "1":
                            import torch.distributed as dist
                            if dist.is_initialized() and dist.get_rank() == 0 and layer_idx < 3:
                                hidden_mean = stored_hidden.mean().item()
                                hidden_std = stored_hidden.std().item()
                                hidden_min = stored_hidden.min().item()
                                hidden_max = stored_hidden.max().item()
                                prefix = "recomp" if recomputation_mode == "recompute" else "baseline"
                                print(f"[HOOK-HIDDEN-STATS] Layer {layer_idx} ({prefix}): mean={hidden_mean:.6f}, std={hidden_std:.6f}, min={hidden_min:.6f}, max={hidden_max:.6f}")

                        prefix = "recomp" if recomputation_mode == "recompute" else "baseline"
                        _log_attention_snapshot(layer_idx, stored_hidden, stored_positions, None, None, prefix=prefix)
                        if _hybrid_debug_enabled():
                            pos_shape = tuple(stored_positions.shape) if stored_positions is not None else None
                            _hybrid_log(
                                f"[HYBRID-RECOMP] capture layer={layer_idx} "
                                f"hidden_shape={tuple(stored_hidden.shape)} pos_shape={pos_shape} "
                                f"dtype={stored_hidden.dtype} min={float(stored_hidden.min()):.4f} "
                                f"max={float(stored_hidden.max()):.4f}"
                            )

                        if recomputation_mode != "recompute":
                            return

                        metadata = {
                            'hidden_states': stored_hidden,
                            'position_ids': stored_positions,
                            'sort_indices': None,
                            'unsort_indices': None,
                        }

                        # Capture attention metadata for later recomputation (GQA expansion, head dims, etc.)
                        num_heads_total = getattr(module, 'num_heads', None)
                        num_kv_heads = getattr(module, 'num_key_value_heads', None)
                        head_dim_attr = getattr(module, 'head_dim', None)
                        hidden_size_attr = getattr(module, 'hidden_size', None)
                        if head_dim_attr is None and num_heads_total and hidden_size_attr:
                            try:
                                head_dim_attr = hidden_size_attr // num_heads_total
                            except Exception:
                                head_dim_attr = None
                        metadata.update({
                            'num_heads_total': num_heads_total,
                            'num_key_value_heads': num_kv_heads,
                            'head_dim': head_dim_attr,
                        })
                        if num_heads_total is not None and num_kv_heads is not None:
                            if not hasattr(module, "_gqa_debug_logged"):
                                module._gqa_debug_logged = True
                                rank_dbg = dist.get_rank() if dist.is_initialized() else 0
                                gqa_on = num_heads_total != num_kv_heads
                                print(
                                    f"[GQA-DEBUG][r{rank_dbg}] layer={layer_idx} "
                                    f"num_heads={num_heads_total} num_kv_heads={num_kv_heads} "
                                    f"head_dim={head_dim_attr} gqa_active={gqa_on}",
                                    flush=True,
                                )

                        # Store BOTH hidden_states and metadata (position_ids included)
                        _HIDDEN_STATES_CACHE[layer_idx] = metadata
                        
                    # Debug logging removed - position IDs are verified to be absolute positions
                
                return attn_pre_hook
            
            # Register pre-hook on attention layer (before any processing)
            hook_fn = attention.register_forward_pre_hook(make_attn_hook(layer_id), with_kwargs=True)
            hooks.append(hook_fn)
            
            # DEBUG: Confirm hook registration (only first layer)
            # if layer_id == 0 and dist.is_initialized() and dist.get_rank() == 0:
            #     print(f"[DEBUG-HOOK-REGISTERED] Layer {layer_id}: Attention hook registered on {type(attention).__name__}")
    
    if track_hooks:
        _ATTENTION_HOOKS = hooks
    return hooks

def _remove_attention_hooks():
    """Remove all attention hooks."""
    global _ATTENTION_HOOKS
    for hook in _ATTENTION_HOOKS:
        hook.remove()
    _ATTENTION_HOOKS = []


def register_debug_attention_logging(model):
    """Register lightweight hooks for baseline logging without caching."""
    return _hook_attention_layers(model, recomputation_mode="baseline", track_hooks=False)


def remove_debug_attention_logging(hooks):
    """Remove hooks created by register_debug_attention_logging."""
    if not hooks:
        return
    for hook in hooks:
        hook.remove()


def enable_baseline_rotater_logging():
    """Enable passive logging for baseline ring attention."""
    global _BASELINE_ROTATER_LOGGING
    if _BASELINE_ROTATER_LOGGING:
        return
    
    from torch.distributed.tensor.experimental._attention import _AllGatherRotater, _templated_ring_attention
    import torch.distributed.tensor.experimental._attention as attention_module
    
    if '_baseline_ring_attention' not in _ORIGINAL_FUNCTIONS:
        _ORIGINAL_FUNCTIONS['_baseline_ring_attention'] = _templated_ring_attention
    
    def baseline_ring_attention(group, seq_dim, op, query, key, value, is_causal=False, **kwargs):
        _capture_ring_qkv_meta(group, seq_dim, query, key, value, is_causal)
        result = _ORIGINAL_FUNCTIONS['_baseline_ring_attention'](group, seq_dim, op, query, key, value, is_causal, **kwargs)
        _increment_ring_attention_call_count()
        return result
    
    attention_module._templated_ring_attention = baseline_ring_attention
    
    if '_baseline_exchange_buffers' not in _ORIGINAL_FUNCTIONS:
        _ORIGINAL_FUNCTIONS['_baseline_exchange_buffers'] = _AllGatherRotater.exchange_buffers
    if '_baseline_next_buffer' not in _ORIGINAL_FUNCTIONS:
        _ORIGINAL_FUNCTIONS['_baseline_next_buffer'] = _AllGatherRotater.next_buffer
    
    def logged_exchange_buffers(self, curr_buffer):
        _log_ring_send_buffer("ALLGATHER", curr_buffer, extra=f", idx={self._idx + 1}")
        if _debug_enabled() and _is_rank0() and torch.is_tensor(curr_buffer):
            current_layer = _get_current_layer_id()
            _debug_print(f"[BASELINE-SEND] Layer {current_layer}: buffer_shape={tuple(curr_buffer.shape)}, idx={self._idx + 1}")
        return _ORIGINAL_FUNCTIONS['_baseline_exchange_buffers'](self, curr_buffer)
    
    def logged_next_buffer(self):
        result = _ORIGINAL_FUNCTIONS['_baseline_next_buffer'](self)
        if torch.is_tensor(result):
            current_layer = max(0, _get_current_layer_id() - 1)
            if hasattr(self, "_pg") and self._pg is not None:
                cp_world_size = dist.get_world_size(self._pg)
                cp_rank = dist.get_rank(self._pg)
            else:
                cp_world_size = dist.get_world_size()
                cp_rank = dist.get_rank()
            idx = cp_rank - self._idx
            if idx < 0:
                idx = idx % cp_world_size
            _record_baseline_kv_stat(current_layer, idx, result)
            if _debug_enabled() and _is_rank0():
                chunk_mean = float(result.detach().float().mean().item())
                chunk_max = float(result.detach().float().abs().max().item())
                _debug_print(
                    f"[BASELINE-RECV] Layer {current_layer}: chunk_shape={tuple(result.shape)}, "
                    f"mean={chunk_mean:.6f}, max_abs={chunk_max:.6f}"
                )
        return result
    
    _AllGatherRotater.exchange_buffers = logged_exchange_buffers
    _AllGatherRotater.next_buffer = logged_next_buffer
    
    _BASELINE_ROTATER_LOGGING = True


def disable_baseline_rotater_logging():
    """Restore original rotater functions after baseline logging."""
    global _BASELINE_ROTATER_LOGGING
    if not _BASELINE_ROTATER_LOGGING:
        return
    
    from torch.distributed.tensor.experimental._attention import _AllGatherRotater
    import torch.distributed.tensor.experimental._attention as attention_module
    
    if '_baseline_ring_attention' in _ORIGINAL_FUNCTIONS:
        attention_module._templated_ring_attention = _ORIGINAL_FUNCTIONS['_baseline_ring_attention']
    
    if '_baseline_exchange_buffers' in _ORIGINAL_FUNCTIONS:
        _AllGatherRotater.exchange_buffers = _ORIGINAL_FUNCTIONS['_baseline_exchange_buffers']
    if '_baseline_next_buffer' in _ORIGINAL_FUNCTIONS:
        _AllGatherRotater.next_buffer = _ORIGINAL_FUNCTIONS['_baseline_next_buffer']
    
    _BASELINE_ROTATER_LOGGING = False


class RecomputationTransform(CommTransform):
    """
    Recomputation (Activation Checkpointing) transform for reducing communication.
    
    Instead of communicating K/V tensors, this transform:
    1. Captures hidden states before K/V projection (via hooks)
    2. Communicates smaller hidden states instead
    3. Recomputes K/V tensors on the receiver side using weights
    
    For GQA models (like Qwen2.5-Coder-3B):
    - Hidden states: [batch, seq_len, 1536]
    - K/V tensors: [batch, 2, seq_len, 128] (2 heads for GQA)
    - Communication: Hidden states are 3x larger but computation is redistributed
    
    For MHA models:
    - Hidden states: [batch, seq_len, hidden_dim]
    - K/V tensors: [batch, num_heads, seq_len, head_dim]
    - Communication: Hidden states are 2x-3x smaller (big win!)
    
    This is a complete standalone implementation with communication patching.
    """
    
    def __init__(self, model=None, enable_hooks: bool = True):
        """
        Args:
            model: Model instance for weight access
            enable_hooks: Whether to set up attention layer hooks
        """
        self.model = model
        self.enable_hooks = enable_hooks
        self._setup_complete = False
        self._runtime_active = False
    
    def setup(self, model: torch.nn.Module, enable_streaming: bool = False, cp_size: int = None, tp_size: int = None):
        """
        Set up recomputation by applying monkey-patches and hooks.
        
        Args:
            model: The model instance
            enable_streaming: Enable streaming mode for memory optimization
            cp_size: CP size (will auto-detect if None)
            tp_size: TP size (will auto-detect if None)
        """
        global _MODEL_INSTANCE, _RING_ATTENTION_CALL_COUNT
        
        _MODEL_INSTANCE = model
        _RING_ATTENTION_CALL_COUNT = 0
        
        self.model = model
        
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            try:
                cfg = getattr(model, "config", None)
                q_heads = getattr(cfg, "num_attention_heads", None)
                kv_heads = getattr(cfg, "num_key_value_heads", None)
                gqa_on = (q_heads is not None and kv_heads is not None and q_heads != kv_heads)
                print(
                    f"[GQA-DEBUG][config] num_heads={q_heads} num_kv_heads={kv_heads} gqa_active={gqa_on}",
                    flush=True,
                )
            except Exception:
                pass
        
        # Set CP/TP sizes
        if cp_size is not None or tp_size is not None:
            set_cp_tp_sizes(cp_size, tp_size)
        else:
            # Auto-detect
            get_cp_size()
            get_tp_size()
        
        # Enable streaming mode if requested
        if enable_streaming:
            enable_streaming_mode()
        
        # DEBUG: Print setup confirmation
        # if rank == 0:
        #     print(f"[DEBUG-RECOMP-STANDALONE] Setting up standalone recomputation")
        #     if enable_streaming:
        #         print(f"[DEBUG-RECOMP-STANDALONE] Streaming mode enabled for memory optimization")
        
        # Apply patches
        if self.enable_hooks:
            _hook_attention_layers(model, recomputation_mode="recompute")
        
        _monkey_patch_cp_rotaters_for_recomputation()
        _monkey_patch_ring_attention_for_recomputation()
        
        self._setup_complete = True
        self._runtime_active = True
        
        if rank == 0:
            print(f"✓ Standalone recomputation ready")
    
    def recompute_kv(self, hidden_states: torch.Tensor, layer_id: int, 
                     weight_type: str, num_heads: int) -> torch.Tensor:
        """Recompute K or V tensor from hidden states."""
        return _recompute_kv_from_hidden_states(hidden_states, layer_id, weight_type, num_heads)
    
    def get_cached_hidden_states(self, layer_id: int) -> torch.Tensor:
        """Get cached hidden states for a specific layer."""
        return _HIDDEN_STATES_CACHE.get(layer_id, None)
    
    def cleanup(self):
        """Clean up hooks and restore original functions."""
        global _MODEL_INSTANCE, _HIDDEN_STATES_CACHE, _COMMUNICATION_REPLACEMENT
        
        rank = dist.get_rank() if dist.is_initialized() else 0
        
        if rank == 0:
            print("[RECOMP-STANDALONE] Cleaning up...")
        
        _remove_attention_hooks()
        _restore_original_functions()
        
        _MODEL_INSTANCE = None
        _HIDDEN_STATES_CACHE.clear()
        _COMMUNICATION_REPLACEMENT.clear()
        self._setup_complete = False
        self._runtime_active = False
    
    def reset_layer_counter(self):
        """Reset the ring attention call counter and clear cache (call before each forward pass)."""
        global _HIDDEN_STATES_CACHE, _COMMUNICATION_REPLACEMENT
        reset_ring_attention_counter()
        # CRITICAL: Clear hidden states cache to avoid using stale data from previous sample
        _HIDDEN_STATES_CACHE.clear()
        # CRITICAL: Clear communication replacement dict to avoid using stale metadata
        _COMMUNICATION_REPLACEMENT.clear()
        reset_debug_logs()
        reset_ring_attention_counter()

    def ensure_active(self):
        """Ensure recomputation patches/hooks are active (for CP prefill)."""
        if self._runtime_active:
            return
        if self.enable_hooks and self.model is not None:
            _hook_attention_layers(self.model, recomputation_mode="recompute")
        _monkey_patch_cp_rotaters_for_recomputation()
        _monkey_patch_ring_attention_for_recomputation()
        self._runtime_active = True

    def suspend_for_decode(self):
        """Temporarily disable recomputation patches for TP decode."""
        if not self._runtime_active:
            return
        _remove_attention_hooks()
        _restore_original_functions()
        _COMMUNICATION_REPLACEMENT.clear()
        self._runtime_active = False
    
    def pre(self, op_name: str, args, kwargs, scope: dict):
        """
        Recomputation is typically not applied at the FC level.
        It's applied at the ring attention level where we have access to
        both K/V tensors and hidden states.
        
        This method is here for interface compatibility.
        """
        return args, kwargs, None
    
    def post(self, op_name: str, out, token, scope: dict):
        """No post-processing needed at FC level."""
        return out

def make_recomputation_transform(model=None, enable_hooks: bool = True):
    """
    Create a recomputation transform.
    
    Args:
        model: Model instance for weight access
        enable_hooks: Whether to set up attention layer hooks
    
    Returns:
        RecomputationTransform instance
    """
    return RecomputationTransform(model=model, enable_hooks=enable_hooks)

# Convenience functions for direct use
def setup_recomputation(model):
    """Set up recomputation by hooking attention layers and applying patches."""
    transform = RecomputationTransform(model=model, enable_hooks=True)
    transform.setup(model)
    return transform

def cleanup_recomputation():
    """Clean up recomputation hooks and caches."""
    _remove_attention_hooks()
    _restore_original_functions()
    clear_hidden_states_cache()

def recompute_kv(hidden_states: torch.Tensor, layer_id: int, 
                weight_type: str, num_heads: int) -> torch.Tensor:
    """Recompute K or V tensor from hidden states."""
    return _recompute_kv_from_hidden_states(hidden_states, layer_id, weight_type, num_heads)

# ====================== Helper Functions ======================

def _maybe_wait(tensor):
    """Wait for tensor if it's a future, otherwise return as-is."""
    if hasattr(tensor, 'wait'):
        return tensor.wait()
    return tensor

def _repeat_kv(tensor: torch.Tensor, repeat: int) -> torch.Tensor:
    """Repeat KV heads to match baseline GQA expansion order."""
    if repeat <= 1:
        return tensor
    if _LOG_GQA_DEBUG and _debug_enabled() and _is_rank0():
        sample = tensor[0, :min(2, tensor.size(1)), 0, :4].detach().cpu().tolist()
        _debug_print(f"[RECOMP-GQA] Before repeat (heads={tensor.size(1)}): sample={sample}")
    batch_size, kv_heads, seq_len, head_dim = tensor.shape
    tensor = tensor[:, :, None, :, :].expand(batch_size, kv_heads, repeat, seq_len, head_dim)
    tensor = tensor.reshape(batch_size, kv_heads * repeat, seq_len, head_dim)
    if _LOG_GQA_DEBUG and _debug_enabled() and _is_rank0():
        sample_after = tensor[0, :min(4, tensor.size(1)), 0, :4].detach().cpu().tolist()
        _debug_print(f"[RECOMP-GQA] After repeat (heads={tensor.size(1)}): sample={sample_after}")
    return tensor

def _get_current_layer_id():
    """Get current layer ID based on ring attention call count."""
    return _RING_ATTENTION_CALL_COUNT

def _increment_ring_attention_call_count():
    """Increment the call count after each ring attention call."""
    global _RING_ATTENTION_CALL_COUNT
    _RING_ATTENTION_CALL_COUNT += 1

# ====================== Communication Patching ======================

def _monkey_patch_cp_rotaters_for_recomputation():
    """Monkey-patch CP rotaters for recomputation modes."""
    from torch.distributed.tensor.experimental._attention import _AllGatherRotater
    
    if '_AllGatherRotater_exchange_buffers' not in _ORIGINAL_FUNCTIONS:
        _ORIGINAL_FUNCTIONS['_AllGatherRotater_exchange_buffers'] = _AllGatherRotater.exchange_buffers
    if '_AllGatherRotater_next_buffer' not in _ORIGINAL_FUNCTIONS:
        _ORIGINAL_FUNCTIONS['_AllGatherRotater_next_buffer'] = _AllGatherRotater.next_buffer
    
    def patched_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
        """Replace K/V communication with hidden state + position_ids communication."""
        current_layer = _get_current_layer_id()
        _log_ring_send_buffer("ALLGATHER", curr_buffer, extra=f", use_recomp={current_layer in _HIDDEN_STATES_CACHE and len(curr_buffer.shape) == 1}")

        prev_layer = getattr(self, "_current_layer_tracking", None)
        if current_layer != prev_layer:
            self._current_layer_tracking = current_layer
            self._exch_called = 0

        use_recomp = current_layer in _HIDDEN_STATES_CACHE and len(curr_buffer.shape) == 1

        if use_recomp:
            if getattr(self, "_recomp_layer", None) != current_layer:
                self._recomp_layer = current_layer
                self._recomp_meta_ready = False
                self._aggregated_buffer = None

            # Mirror official rotater: advance rotation index every call
            self._idx = getattr(self, "_idx", 0) + 1
            if not hasattr(self, "_gqa_debug_logged"):
                self._gqa_debug_logged = True
                cached_data_dbg = _HIDDEN_STATES_CACHE.get(current_layer, {})
                q_heads = cached_data_dbg.get('num_heads_total')
                kv_heads = cached_data_dbg.get('num_key_value_heads')
                head_dim_dbg = cached_data_dbg.get('head_dim')
                rank_dbg = dist.get_rank(self._pg) if hasattr(self, "_pg") and self._pg is not None else dist.get_rank()
                if q_heads is not None and kv_heads is not None:
                    gqa_on = q_heads != kv_heads
                    print(
                        f"[GQA-DEBUG][r{rank_dbg}] layer={current_layer} "
                        f"num_heads={q_heads} num_kv_heads={kv_heads} head_dim={head_dim_dbg} "
                        f"gqa_active={gqa_on}",
                        flush=True,
                    )
            # Only compute baseline_buffer for debugging (saves ~50% memory)
            baseline_buffer = None
            if _debug_enabled() or _VERBOSE_RECOMP:
                # Advance baseline state (_idx, etc.) only when debugging
                _ORIGINAL_FUNCTIONS['_AllGatherRotater_exchange_buffers'](self, curr_buffer)
                baseline_buffer = _maybe_wait(self._aggregated_buffer) if torch.is_tensor(getattr(self, "_aggregated_buffer", None)) else None
                self._exch_called = getattr(self, "_exch_called", 0) + 1
            else:
                # Skip baseline path entirely when not debugging
                self._exch_called = getattr(self, "_exch_called", 0) + 1

            cached_data = _HIDDEN_STATES_CACHE[current_layer]
            hidden_states = cached_data['hidden_states']
            position_ids = cached_data.get('position_ids')

            if hasattr(self, "_pg") and self._pg is not None:
                cp_rank = dist.get_rank(self._pg)
            else:
                cp_rank = dist.get_rank()
            # _log_position_ids("RECOMP-POS-SEND", current_layer, cp_rank, getattr(self, "_idx", None), position_ids)

            batch_size, seq_len, hidden_dim = hidden_states.shape
            num_heads = _get_tp_local_num_heads(cached_data.get('num_heads_total'))
            if num_heads is None:
                num_heads = _infer_local_query_heads_from_buffer(
                    curr_buffer,
                    batch_size,
                    seq_len,
                    cached_data.get('head_dim'),
                )

            if not getattr(self, "_recomp_meta_ready", False):
                import torch.distributed._functional_collectives as fc
                if hasattr(hidden_states, 'to_local'):
                    prepared_flat = hidden_states.to_local().flatten().contiguous()
                else:
                    prepared_flat = hidden_states.flatten().contiguous()
                self._aggregated_buffer = fc.all_gather_tensor(prepared_flat, gather_dim=0, group=self._pg)

                world_size = dist.get_world_size(group=self._pg)

                if position_ids is not None:
                    position_ids_flat = position_ids.flatten().contiguous()
                    position_ids_numel = position_ids_flat.numel()
                    position_ids_shape = list(position_ids.shape)
                else:
                    position_ids_flat = None
                    position_ids_numel = 0
                    position_ids_shape = [0, 0]

                meta = torch.tensor(
                    [
                        hidden_states.numel(),
                        batch_size,
                        seq_len,
                        hidden_dim,
                        position_ids_numel,
                        position_ids_shape[0] if len(position_ids_shape) > 0 else 0,
                        position_ids_shape[1] if len(position_ids_shape) > 1 else 0,
                    ],
                    dtype=torch.long,
                    device=hidden_states.device,
                )
                meta_all = fc.all_gather_tensor(meta, gather_dim=0, group=self._pg).view(world_size, -1)

                if position_ids_flat is not None:
                    aggregated_position_ids = fc.all_gather_tensor(
                        position_ids_flat, gather_dim=0, group=self._pg
                    )
                    stored_position_ids = aggregated_position_ids
                else:
                    stored_position_ids = None

                stored_position_ids_sizes = meta_all[:, 4].cpu().tolist()
                stored_position_ids_shapes = meta_all[:, 5:7].cpu().tolist()

                aggregated_unsort = None
                aggregated_unsort_sizes = None
                aggregated_unsort_shapes = None

                aggregated_hidden_sizes = meta_all[:, 0].cpu().tolist()
                aggregated_hidden_shapes = meta_all[:, 1:4].cpu().tolist()

                _COMMUNICATION_REPLACEMENT[f"allgather_{current_layer}"] = {
                    'hidden_states_shape': (batch_size, seq_len, hidden_dim),
                    'hidden_states_sizes': aggregated_hidden_sizes,
                    'hidden_states_shapes': aggregated_hidden_shapes,
                    'num_heads': num_heads,
                    'layer_id': current_layer,
                    'original_shape': curr_buffer.shape,
                    'usage_count': 0,
                    'max_usage': world_size,
                    'position_ids': stored_position_ids,
                    'position_ids_sizes': stored_position_ids_sizes,
                    'position_ids_shapes': stored_position_ids_shapes,
                    'unsort_indices': aggregated_unsort,
                    'unsort_indices_sizes': aggregated_unsort_sizes,
                    'unsort_indices_shapes': aggregated_unsort_shapes,
                    'baseline_buffer': baseline_buffer,  # Only set when debugging (saves memory)
                }
                self._recomp_meta_ready = True
            return

        return _ORIGINAL_FUNCTIONS['_AllGatherRotater_exchange_buffers'](self, curr_buffer)
    
    def patched_next_buffer(self) -> torch.Tensor:
        """Reconstruct K/V from received hidden states."""
        current_layer = _get_current_layer_id()
        replacement_key = f"allgather_{current_layer}"
        
        if replacement_key in _COMMUNICATION_REPLACEMENT:
            nvtx.range_push("COMM_REPLACEMENT")
            try:
                replacement_info = _COMMUNICATION_REPLACEMENT[replacement_key]
                
                try:
                    assert self._aggregated_buffer is not None
                    received_buffer = _maybe_wait(self._aggregated_buffer)
                    
                    hidden_states_shape = replacement_info['hidden_states_shape']
                    hidden_states_sizes = replacement_info.get('hidden_states_sizes')
                    hidden_states_shapes = replacement_info.get('hidden_states_shapes')
                    baseline_buffer = replacement_info.get('baseline_buffer')
                    
                    # Get metadata for recomputation (needed for debug checks)
                    num_heads = replacement_info['num_heads']
                    layer_id = replacement_info['layer_id']
                    
                    # Extract our chunk (use .chunk() like reference implementation)
                    # CRITICAL: Use CP process group size, not global world size (which includes TP)
                    cp_world_size = dist.get_world_size(self._pg)
                    cp_rank = dist.get_rank(self._pg)

                    # CRITICAL FIX: Use rotating index, not static cp_rank!
                    # In ring attention, chunks rotate: idx = rank - self._idx
                    # This matches the reference _AllGatherRotater.next_buffer() implementation
                    idx = cp_rank - self._idx

                    # CRITICAL: Normalize negative indices to positive (wrap around)
                    # Python list indexing allows negative indices, but we need positive for offsets
                    # Example: cp_rank=0, self._idx=1 => idx=-1 => normalize to idx=3 (for cp_size=4)
                    if idx < 0:
                        idx = idx % cp_world_size

                    # Log rotation state (all ranks)
                    if _VERBOSE_RECOMP:
                        try:
                            print(f"[RECOMP-ROT] layer={layer_id} rank={cp_rank} _idx={getattr(self,'_idx',None)} eff_idx={idx}")
                        except Exception:
                            pass

                    if hidden_states_sizes is not None and hidden_states_shapes is not None:
                        # Slice using exact per-rank sizes (handles load-balanced, uneven chunks)
                        offsets = [0]
                        for size in hidden_states_sizes:
                            offsets.append(offsets[-1] + size)
                        start_idx = offsets[idx]
                        end_idx = offsets[idx + 1]
                        our_chunk_flat = received_buffer[start_idx:end_idx]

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
                        if _VERBOSE_RECOMP:
                            print(f"[RECOMP-OFFSETS] layer={layer_id} rank={cp_rank} _idx={getattr(self,'_idx',None)} eff_idx={idx} start={start_idx} end={end_idx} chunk_numel={our_chunk_flat.numel()}")
                    else:
                        hidden_states_chunks = received_buffer.chunk(cp_world_size)
                        our_chunk = hidden_states_chunks[idx]
                    
                        # Reshape to hidden states (fallback)
                        batch_size, seq_len, hidden_dim = hidden_states_shape
                        received_hidden_states = our_chunk.contiguous().view(batch_size, seq_len, hidden_dim)
                    
                    if _debug_enabled() and _is_rank0():
                        _debug_print(
                            f"[RECOMP-RECV] Layer {layer_id}: chunk_shape={tuple(received_hidden_states.shape)}, idx={idx}"
                        )
                    
                    # Extract position_ids chunk matching the rotating idx
                    aggregated_position_ids = replacement_info.get('position_ids')
                    position_ids_sizes = replacement_info.get('position_ids_sizes')
                    position_ids_shapes = replacement_info.get('position_ids_shapes')
                    aggregated_unsort = replacement_info.get('unsort_indices')
                    unsort_sizes = replacement_info.get('unsort_indices_sizes')
                    unsort_shapes = replacement_info.get('unsort_indices_shapes')

                    if aggregated_position_ids is not None:
                        if position_ids_sizes is not None and position_ids_shapes is not None:
                            # Handle variable shapes: split using actual sizes, not equal chunk()
                            # position_ids_sizes is a list of sizes per rank: [size0, size1, size2, ...]
                            # position_ids_shapes is a list of shapes per rank: [[batch0, seq0], [batch1, seq1], ...]
                            # Calculate cumulative offsets
                            offsets = [0]
                            for size in position_ids_sizes:
                                offsets.append(offsets[-1] + size)

                            # CRITICAL: Use idx (rotating index), not cp_rank!
                            # Extract chunk for the rotating idx using actual boundaries
                            start_idx = offsets[idx]
                            end_idx = offsets[idx + 1]
                            our_position_chunk_flat = aggregated_position_ids[start_idx:end_idx]

                            # CRITICAL: Use the shape for the rotating idx, not cp_rank!
                            # Get shape for the rotating rank from the all_gathered shapes
                            our_position_ids_shape = tuple(position_ids_shapes[idx])
                            our_position_ids_seq_len = our_position_ids_shape[1] if len(our_position_ids_shape) >= 2 else our_position_ids_shape[0]
                            
                            # CRITICAL: Verify sequence length matches hidden_states
                            # If they don't match, it indicates a serious alignment issue
                            if our_position_ids_seq_len != seq_len:
                                # This is a critical error - log it but try to continue
                                print(f"[DEBUG-RECOMP-NEXT] ⚠️  CRITICAL: Layer {layer_id}, cp_rank={cp_rank}, idx={idx}: Position IDs seq_len ({our_position_ids_seq_len}) != hidden_states seq_len ({seq_len})")
                                print(f"[DEBUG-RECOMP-NEXT] ⚠️  This will cause incorrect RoPE application!")
                                # Use hidden_states seq_len as fallback (better than wrong shape)
                                # But this might still be wrong if padding differs
                                our_position_ids_shape = (batch_size, seq_len) if len(our_position_ids_shape) >= 2 else (seq_len,)
                                print(f"[DEBUG-RECOMP-NEXT] ⚠️  Using fallback shape: {our_position_ids_shape}")

                            # Reshape to original position_ids shape for this rotating rank
                            # CRITICAL: Ensure contiguous before view
                            stored_position_ids = our_position_chunk_flat.contiguous().view(our_position_ids_shape)
                        else:
                            # Fallback: assume equal sizes (original logic)
                            # Split the aggregated position_ids into chunks (one per rank)
                            position_ids_chunks = aggregated_position_ids.chunk(cp_world_size)
                            # CRITICAL: Use idx (rotating index), not cp_rank!
                            our_position_chunk = position_ids_chunks[idx]
                            # For equal sizes, assume same shape as hidden_states (batch_size, seq_len)
                            stored_position_ids = our_position_chunk.contiguous().view(batch_size, seq_len)
                    else:
                        stored_position_ids = None
                    
                    if _debug_enabled() and _is_rank0():
                        pos_sample = stored_position_ids[0, :min(10, stored_position_ids.size(1))].detach().cpu().tolist()
                        _debug_print(f"[RECOMP-POSITIONS] Layer {layer_id}: restored positions[:10]={pos_sample}")
                    # Chunk identity for recompute
                    if _VERBOSE_RECOMP:
                        try:
                            pos_log = stored_position_ids[0, :min(8, stored_position_ids.size(1))].detach().cpu().tolist() if stored_position_ids is not None else None
                        except Exception:
                            pos_log = None
                        h_mean = float(received_hidden_states.mean().item())
                        print(f"[RECOMP-CHUNK] layer={layer_id} rank={cp_rank} _idx={getattr(self,'_idx',None)} eff_idx={idx} pos_ids={pos_log} hidden_mean={h_mean:.6f}")
                    unsort_chunk = None
                    if aggregated_unsort is not None:
                        if unsort_sizes is not None and unsort_shapes is not None:
                            offsets = [0]
                            for size in unsort_sizes:
                                offsets.append(offsets[-1] + size)
                            start_idx = offsets[idx]
                            end_idx = offsets[idx + 1]
                            our_unsort_flat = aggregated_unsort[start_idx:end_idx]
                            our_unsort_shape = tuple(unsort_shapes[idx])
                            unsort_chunk = our_unsort_flat.contiguous().view(our_unsort_shape)
                        else:
                            unsort_chunks = aggregated_unsort.chunk(cp_world_size)
                            unsort_chunk = unsort_chunks[idx].contiguous().view(received_hidden_states.size(0), received_hidden_states.size(1))

                    if unsort_chunk is not None:
                        gather_idx = unsort_chunk.unsqueeze(-1).expand(-1, -1, received_hidden_states.size(-1))
                        received_hidden_states = torch.gather(received_hidden_states, 1, gather_idx)
                        if stored_position_ids is not None:
                            stored_position_ids = torch.gather(stored_position_ids, 1, unsort_chunk)
                        if _debug_enabled() and _is_rank0():
                            unsort_sample = unsort_chunk[0, :min(8, unsort_chunk.size(1))].detach().cpu().tolist()
                            _debug_print(f"[RECOMP-UNSORT] Layer {layer_id}: unsort_head={unsort_sample}")
                    
                    
                    # Recompute K/V
                    
                    recompute_key_result = _recompute_kv_from_hidden_states(
                        received_hidden_states, layer_id, 'key', num_heads, stored_position_ids, return_debug=True, debug_idx=idx
                    )
                    if isinstance(recompute_key_result, tuple) and len(recompute_key_result) == 3:
                        recomputed_k, k_pre_rope, k_post_rope = recompute_key_result
                    else:
                        print(f"[RECOMP-K-DEBUG-ERROR] Layer {layer_id} idx={idx}: unexpected return type {type(recompute_key_result)}")
                        recomputed_k, k_pre_rope, k_post_rope = recompute_key_result, None, None
                    recomputed_v = _recompute_kv_from_hidden_states(
                        received_hidden_states, layer_id, 'value', num_heads, stored_position_ids
                    )
                    
                    # Align layout to baseline: baseline flattens contiguous K/V in their native shape
                    k_layout = recomputed_k.contiguous()
                    v_layout = recomputed_v.contiguous()
                    k_flat = k_layout.reshape(-1)
                    v_flat = v_layout.reshape(-1)
                    kv_combined = torch.cat([k_flat, v_flat], dim=0)
                    if _debug_enabled() and _is_rank0():
                        _debug_print(f"[RECOMP-KV-SHAPE] Layer {layer_id} idx={idx} combined_numel={kv_combined.numel()} k_shape={tuple(k_layout.shape)} layout_order=BHSD")
                    
                    _compare_with_baseline_kv(layer_id, idx, kv_combined)

                    # Detailed K/V diff vs baseline buffer if available
                    if baseline_buffer is not None:
                        try:
                            # baseline_buffer is aggregated; split using idx (same rotation)
                            base_chunk = baseline_buffer.chunk(cp_world_size)[idx]
                            if _debug_enabled() and _is_rank0():
                                _debug_print(
                                    f"[RECOMP-BASELINE-SLICE] Layer {layer_id} idx={idx} "
                                    f"combined_shape={tuple(base_chunk.shape)} combined_numel={base_chunk.numel()} "
                                    f"k_numel_recomp={k_flat.numel()} v_numel_recomp={v_flat.numel()}"
                                )
                            base_k_flat = base_chunk[:k_flat.numel()]
                            base_v_flat = base_chunk[k_flat.numel():]
                            if _debug_enabled() and _is_rank0():
                                _debug_print(
                                    f"[RECOMP-BASELINE-SHAPES] Layer {layer_id} idx={idx} "
                                    f"base_k_shape={tuple(base_k_flat.shape)} base_v_shape={tuple(base_v_flat.shape)} "
                                    f"recomp_k_shape={tuple(k_flat.shape)} recomp_v_shape={tuple(v_flat.shape)}"
                                )
                            # Baseline offsets/logging (equal chunks assumption)
                            base_chunk_size = base_chunk.numel()
                            base_start = idx * base_chunk_size
                            base_end = base_start + base_chunk_size
                            try:
                                base_pos_sample = None
                                if position_ids_sizes is not None and position_ids_shapes is not None and aggregated_position_ids is not None:
                                    poffsets = [0]
                                    for size in position_ids_sizes:
                                        poffsets.append(poffsets[-1] + size)
                                    pstart = poffsets[idx]
                                    pend = poffsets[idx + 1]
                                    pchunk = aggregated_position_ids[pstart:pend]
                                    pshape = tuple(position_ids_shapes[idx])
                                    pview = pchunk.contiguous().view(pshape)
                                    base_pos_sample = pview[0, :min(8, pview.size(1))].detach().cpu().tolist()
                            except Exception:
                                base_pos_sample = None
                            if _VERBOSE_RECOMP:
                                print(f"[BASELINE-CHUNK] layer={layer_id} rank={cp_rank} self_idx={getattr(self,'_idx',None)} eff_idx={idx} "
                                      f"start={base_start} end={base_end} chunk_numel={base_chunk_size} pos_ids={base_pos_sample}")
                            # Baseline layout probing
                            if _debug_enabled() and _is_rank0() and _VERBOSE_RECOMP:
                                try:
                                    bshd = base_k_flat.view_as(k_layout)
                                    bhsd = base_k_flat.view_as(recomputed_k)
                                    _debug_print(f"[BASELINE-K-LAYOUT] Layer {layer_id} idx={idx} layout=BSHD norm={float(bshd.float().norm().item()):.6f}")
                                    _debug_print(f"[BASELINE-K-LAYOUT] Layer {layer_id} idx={idx} layout=BHSD norm={float(bhsd.float().norm().item()):.6f}")
                                except Exception as exc:
                                    _debug_print(f"[BASELINE-K-LAYOUT-ERR] Layer {layer_id} idx={idx} err={exc}")

                            base_k = base_k_flat.view_as(k_layout)
                            base_v = base_v_flat.view_as(v_layout)
                            diff_k = k_layout - base_k
                            diff_v = v_layout - base_v
                            dk_mean = float(diff_k.mean().item())
                            dk_max = float(diff_k.abs().max().item())
                            dv_mean = float(diff_v.mean().item())
                            dv_max = float(diff_v.abs().max().item())
                            if _VERBOSE_RECOMP:
                                print(f"[RECOMP-K-DIFF] Layer {layer_id} idx={idx} mean={dk_mean:.6e} max_abs={dk_max:.6e}")
                                print(f"[RECOMP-V-DIFF] Layer {layer_id} idx={idx} mean={dv_mean:.6e} max_abs={dv_max:.6e}")

                            # Semantic diffs
                            try:
                                B, S, H, D = k_layout.shape
                                base_k_view = base_k_flat.view(B, S, H, D)
                                base_v_view = base_v_flat.view(B, S, H, D)
                                sem_k = (k_layout.float() - base_k_view.float())
                                sem_v = (v_layout.float() - base_v_view.float())
                                if _VERBOSE_RECOMP:
                                    print(f"[RECOMP-K-SEM-DIFF] Layer {layer_id} idx={idx} mean={float(sem_k.mean().item()):.6e} max_abs={float(sem_k.abs().max().item()):.6e}")
                                    print(f"[RECOMP-V-SEM-DIFF] Layer {layer_id} idx={idx} mean={float(sem_v.mean().item()):.6e} max_abs={float(sem_v.abs().max().item()):.6e}")

                                # Relational stats between baseline K and recompute K
                                rk = k_layout.float()
                                bk = base_k_view.float()
                                rk_flat = rk.reshape(-1)
                                bk_flat = bk.reshape(-1)
                                dot = torch.dot(rk_flat, bk_flat)
                                rk_norm = rk_flat.norm()
                                bk_norm = bk_flat.norm()
                                scale = dot / (rk_norm * rk_norm + 1e-6)
                                cos = dot / (rk_norm * bk_norm + 1e-6)
                                resid = bk_flat - scale * rk_flat
                                resid_max = resid.abs().max()
                                resid_mean = resid.abs().mean()
                                if _VERBOSE_RECOMP:
                                    print(
                                        f"[RECOMP-K-REL] layer={layer_id} idx={idx} "
                                        f"scale={float(scale.item()):.6e} cos={float(cos.item()):.6e} "
                                        f"resid_mean={float(resid_mean.item()):.6e} resid_max={float(resid_max.item()):.6e}"
                                    )
                                # Per-head sample (head 0)
                                if H > 0:
                                    head_r = rk[0, :, 0, :].reshape(-1)
                                    head_b = bk[0, :, 0, :].reshape(-1)
                                    dot_h = torch.dot(head_r, head_b)
                                    nr_h = head_r.norm()
                                    nb_h = head_b.norm()
                                    scale_h = dot_h / (nr_h * nr_h + 1e-6)
                                    cos_h = dot_h / (nr_h * nb_h + 1e-6)
                                    if _VERBOSE_RECOMP:
                                        print(
                                            f"[RECOMP-K-REL-HEAD] layer={layer_id} idx={idx} head=0 "
                                            f"scale={float(scale_h.item()):.6e} cos={float(cos_h.item()):.6e}"
                                        )
                            except Exception:
                                pass

                            # Additional K comparisons: before vs after RoPE
                            try:
                                if k_pre_rope is not None:
                                    base_k_pre = base_k_flat.view_as(k_pre_rope)
                                    diff_k_pre = k_pre_rope - base_k_pre
                                    dk_pre_mean = float(diff_k_pre.mean().item())
                                    dk_pre_max = float(diff_k_pre.abs().max().item())
                                    if _VERBOSE_RECOMP:
                                        print(f"[RECOMP-K-DIFF-PRE] Layer {layer_id} idx={idx} mean={dk_pre_mean:.6e} max_abs={dk_pre_max:.6e}")
                                else:
                                    if _VERBOSE_RECOMP:
                                        print(f"[RECOMP-K-DIFF-PRE] Layer {layer_id} idx={idx} skipped (k_pre_rope=None)")
                                if k_post_rope is not None:
                                    base_k_post = base_k_flat.view_as(k_post_rope)
                                    diff_k_post = k_post_rope - base_k_post
                                    dk_post_mean = float(diff_k_post.mean().item())
                                    dk_post_max = float(diff_k_post.abs().max().item())
                                    if _VERBOSE_RECOMP:
                                        print(f"[RECOMP-K-DIFF-POST] Layer {layer_id} idx={idx} mean={dk_post_mean:.6e} max_abs={dk_post_max:.6e}")
                                else:
                                    if _VERBOSE_RECOMP:
                                        print(f"[RECOMP-K-DIFF-POST] Layer {layer_id} idx={idx} skipped (k_post_rope=None)")
                                if _debug_enabled() and _is_rank0() and k_pre_rope is not None and k_post_rope is not None:
                                    try:
                                        pre_norm = float(k_pre_rope.float().norm().item())
                                        post_norm = float(k_post_rope.float().norm().item())
                                        _debug_print(f"[RECOMP-K-NORMS] Layer {layer_id} idx={idx} pre_rope_norm={pre_norm:.6f} post_rope_norm={post_norm:.6f}")
                                    except Exception:
                                        pass
                            except Exception as exc:
                                if _VERBOSE_RECOMP:
                                    print(f"[RECOMP-K-DIFF-EXC] Layer {layer_id} idx={idx} err={exc}")
                        except Exception as exc:
                            if _VERBOSE_RECOMP:
                                print(f"[RECOMP-K-DIFF-EXC] Layer {layer_id} idx={idx} err={exc}")
                    
                    # Increment usage
                    _COMMUNICATION_REPLACEMENT[replacement_key]['usage_count'] += 1
                    if _COMMUNICATION_REPLACEMENT[replacement_key]['usage_count'] >= _COMMUNICATION_REPLACEMENT[replacement_key]['max_usage']:
                        del _COMMUNICATION_REPLACEMENT[replacement_key]
                    
                    return kv_combined
                except Exception as e:
                    raise e
            except Exception as e:
                raise e
            finally:
                nvtx.range_pop()
        
        # No replacement, use original
        rank = dist.get_rank(self._pg)
        idx = rank - self._idx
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
    _AllGatherRotater._patched_for_recomputation = True
    
    # Also patch AllToAllRotater for alltoall rotation method
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
        
        if '_AllToAllRotater_exchange_buffers' not in _ORIGINAL_FUNCTIONS:
            _ORIGINAL_FUNCTIONS['_AllToAllRotater_exchange_buffers'] = _AllToAllRotater.exchange_buffers
        if '_AllToAllRotater_next_buffer' not in _ORIGINAL_FUNCTIONS:
            _ORIGINAL_FUNCTIONS['_AllToAllRotater_next_buffer'] = _AllToAllRotater.next_buffer
        
        def patched_alltoall_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
            """Replace K/V communication with hidden state communication (alltoall version)."""
            current_layer = _get_current_layer_id()
            _log_ring_send_buffer("ALLTOALL", curr_buffer, extra=f", use_recomp={current_layer in _HIDDEN_STATES_CACHE and len(curr_buffer.shape) == 1}")
            
            use_recomp = current_layer in _HIDDEN_STATES_CACHE and len(curr_buffer.shape) == 1
            
            # Debug logging
            import os
            debug_enabled = os.environ.get('RECOMP_DEBUG', '0') == '1'
            rank = dist.get_rank() if dist.is_initialized() else 0
            
            # Reset per-layer forward state if rotater is reused across layers
            if getattr(self, "_recomp_layer", None) != current_layer:
                self._recomp_layer = current_layer
                self._recomp_step = 0
                self._recomp_hidden_buf = None
                self._recomp_pos_buf = None
                self._recomp_pos_shape = None
                self._recomp_pos_meta = None
                self._recomp_hidden_shape = None
                self._recomp_idx = 0

            # Track rotation index separately (do not touch baseline _idx)
            self._recomp_idx = getattr(self, "_recomp_idx", 0) + 1

            if use_recomp:
                cached_data = _HIDDEN_STATES_CACHE[current_layer]
                hidden_states = cached_data['hidden_states']
                position_ids = cached_data.get('position_ids')
                batch_size, seq_len, hidden_dim = hidden_states.shape
                num_heads = _get_tp_local_num_heads(cached_data.get('num_heads_total'))
                if num_heads is None:
                    num_heads = _infer_local_query_heads_from_buffer(
                        curr_buffer, batch_size, seq_len, cached_data.get('head_dim')
                    )

                # Rotation pattern
                size = dist.get_world_size(self._pg)
                dsts = list(range(1, size)) + [0]
                import torch.distributed._functional_collectives as fc

                step = getattr(self, "_recomp_step", 0)
                send_from_cache = step == 0

                # Choose payload: initial cache on step 0, otherwise forward what we received last step
                if send_from_cache:
                    if hasattr(hidden_states, 'to_local'):
                        hidden_flat = hidden_states.to_local().flatten().contiguous()
                    else:
                        hidden_flat = hidden_states.flatten().contiguous()
                    pos_flat = position_ids.flatten().contiguous() if (position_ids is not None and torch.is_tensor(position_ids)) else None
                    pos_shape = position_ids.shape if pos_flat is not None else None
                    pos_meta = None
                    if pos_flat is not None:
                        pos_meta = {
                            'min': position_ids.min().item(),
                            'max': position_ids.max().item(),
                            'unique': int(torch.unique(position_ids).numel()),
                        }
                    # Cache shapes for subsequent steps
                    self._recomp_hidden_shape = (batch_size, seq_len, hidden_dim)
                    self._recomp_pos_shape = pos_shape
                else:
                    # Forward the previously received shard
                    if not hasattr(self, "_recomp_hidden_buf"):
                        raise RuntimeError("Recomp alltoall forward path missing _recomp_hidden_buf")
                    hidden_flat = self._recomp_hidden_buf
                    pos_flat = getattr(self, "_recomp_pos_buf", None)
                    pos_shape = getattr(self, "_recomp_pos_shape", None)
                    pos_meta = getattr(self, "_recomp_pos_meta", None)
                    # Ensure shapes exist from previous step
                    if not hasattr(self, "_recomp_hidden_shape"):
                        self._recomp_hidden_shape = (batch_size, seq_len, hidden_dim)
                    if pos_flat is not None and self._recomp_pos_shape is None:
                        self._recomp_pos_shape = pos_shape

                # Send position_ids separately (native dtype) if available
                if pos_flat is not None:
                    has_position_ids = True
                    position_ids_size = pos_flat.numel()
                    position_ids_shape = pos_shape
                    # Attach shape meta for correct reshaping on receive
                    position_ids_meta = torch.tensor(
                        [
                            position_ids_size,
                            position_ids_shape[0] if position_ids_shape is not None and len(position_ids_shape) > 0 else 0,
                            position_ids_shape[1] if position_ids_shape is not None and len(position_ids_shape) > 1 else 0,
                        ],
                        dtype=torch.long,
                        device=pos_flat.device,
                    )
                    position_ids_buffer = fc.permute_tensor(pos_flat, dsts, self._pg)
                    position_ids_meta_buffer = fc.permute_tensor(position_ids_meta, dsts, self._pg)
                else:
                    has_position_ids = False
                    position_ids_size = 0
                    position_ids_shape = None
                    position_ids_meta = None
                    position_ids_buffer = None
                    position_ids_meta_buffer = None

                # Send hidden shard
                self._buffer = fc.permute_tensor(hidden_flat, dsts, self._pg)

                # Store metadata for reconstruction and forwarding
                _COMMUNICATION_REPLACEMENT[f"alltoall_{current_layer}"] = {
                    'hidden_states_shape': self._recomp_hidden_shape,
                    'num_heads': num_heads,
                    'layer_id': current_layer,
                    'original_shape': curr_buffer.shape,
                    'has_position_ids': has_position_ids,
                    'position_ids_size': position_ids_size,
                    'position_ids_shape': position_ids_shape,
                    'position_ids_meta': position_ids_meta,
                    'position_ids_buffer': position_ids_buffer,
                    'position_ids_meta_buffer': position_ids_meta_buffer,
                }

                # Remember what we sent so we can log/debug
                self._recomp_last_send_from_cache = send_from_cache

                # Advance step counter
                self._recomp_step = step + 1

                if debug_enabled and rank == 0 and current_layer == 0:
                    src = "cache" if send_from_cache else "forwarded"
                    print(f"[ALLTOALL-SEND] Layer {current_layer} step={step} src={src}")
                    print(f"  hidden_flat.shape={tuple(hidden_flat.shape)}, numel={hidden_flat.numel()}, dtype={hidden_flat.dtype}")
                    print(f"  has_position_ids={has_position_ids} pos_shape={position_ids_shape}")
                    if has_position_ids:
                        print(f"  pos_meta={position_ids_meta}")
                    print(f"  dsts={dsts}, world_size={size}")
                return
            
            # Fall back to original (baseline path)
            if debug_enabled and rank == 0 and current_layer == 0:
                # Log baseline alltoall path
                print(f"[BASELINE-ALLTOALL-SEND] Layer {current_layer}")
                print(f"  curr_buffer.shape={tuple(curr_buffer.shape)} (K/V tensors)")
                # Try to get position_ids from cache if available
                if current_layer in _HIDDEN_STATES_CACHE:
                    cached_data = _HIDDEN_STATES_CACHE[current_layer]
                    position_ids = cached_data.get('position_ids')
                    if position_ids is not None and torch.is_tensor(position_ids):
                        pid_flat = position_ids.flatten()
                        print(f"  position_ids (from cache): shape={tuple(position_ids.shape)}")
                        print(f"  position_ids range: [{position_ids.min().item()}, {position_ids.max().item()}]")
                        print(f"  position_ids first 10: {pid_flat[:10].tolist()}")
                        print(f"  position_ids last 10: {pid_flat[-10:].tolist()}")
                        mid_idx = len(pid_flat) // 2
                        print(f"  position_ids middle [index {mid_idx-5}:{mid_idx+5}]: {pid_flat[mid_idx-5:mid_idx+5].tolist()}")
                    else:
                        print(f"  ⚠️  position_ids not available in cache")
                else:
                    print(f"  ⚠️  Layer {current_layer} not in cache (position_ids unknown)")
            return _ORIGINAL_FUNCTIONS['_AllToAllRotater_exchange_buffers'](self, curr_buffer)
        
        def patched_alltoall_next_buffer(self) -> torch.Tensor:
            """Reconstruct K/V from received hidden states (alltoall version)."""
            current_layer = _get_current_layer_id()
            replacement_key = f"alltoall_{current_layer}"
            
            # Debug logging
            import os
            debug_enabled = os.environ.get('RECOMP_DEBUG', '0') == '1'
            rank = dist.get_rank() if dist.is_initialized() else 0
            
            if replacement_key in _COMMUNICATION_REPLACEMENT:
                nvtx.range_push("COMM_REPLACEMENT")
                try:
                    replacement_info = _COMMUNICATION_REPLACEMENT[replacement_key]
                    
                    try:
                        assert self._buffer is not None
                        received_buffer = _maybe_wait(self._buffer)
                        
                        hidden_states_shape = replacement_info['hidden_states_shape']
                        num_heads = replacement_info['num_heads']
                        layer_id = replacement_info['layer_id']
                        
                        if debug_enabled and rank == 0 and current_layer == 0:
                            print(f"[ALLTOALL-RECV] Layer {current_layer}")
                            print(f"  received_buffer.shape={tuple(received_buffer.shape)}, numel={received_buffer.numel()}")
                            print(f"  received_buffer dtype={received_buffer.dtype}")
                            print(f"  hidden_states_shape from metadata={hidden_states_shape}")
                            print(f"  num_heads={num_heads}, layer_id={layer_id}")
                            print(f"  original_shape={replacement_info.get('original_shape')}")
                        
                        # Extract position_ids from received buffer if they were sent
                        batch_size, seq_len, hidden_dim = hidden_states_shape
                        has_position_ids = replacement_info.get('has_position_ids', False)
                        position_ids_size = replacement_info.get('position_ids_size', 0)
                        position_ids_shape = replacement_info.get('position_ids_shape')
                        stored_position_ids = None  # default if not available

                        # Determine rotating index (same as allgather path)
                        cp_world_size = dist.get_world_size(self._pg)
                        cp_rank = dist.get_rank(self._pg)
                        # Rotation index for recomp path: rank - recomp_idx (mod world_size)
                        idx = cp_rank - getattr(self, "_recomp_idx", 0)
                        if idx < 0 and cp_world_size > 0:
                            idx = idx % cp_world_size

                        # Interpret the received buffer.
                        # For _AllToAllRotater, permute_tensor returns only the local chunk (same numel as send).
                        # Simply reshape to local hidden_states.
                        chunk_elems = batch_size * seq_len * hidden_dim
                        numel = received_buffer.numel()
                        if numel != chunk_elems:
                            raise RuntimeError(
                                f"Unexpected hidden buffer size for alltoall: got {numel}, expected {chunk_elems}"
                            )
                        received_hidden_states = received_buffer.contiguous().view(batch_size, seq_len, hidden_dim)
                        # Stash for forwarding on next rotation step
                        self._recomp_hidden_buf = received_buffer.contiguous()
                        self._recomp_hidden_shape = (batch_size, seq_len, hidden_dim)

                        # Retrieve position_ids from separate buffer (if available)
                        if has_position_ids and position_ids_size > 0:
                            position_ids_buffer = replacement_info.get('position_ids_buffer')
                            position_ids_meta_buffer = replacement_info.get('position_ids_meta_buffer')
                            if position_ids_buffer is not None:
                                received_position_ids_flat = _maybe_wait(position_ids_buffer)
                                if position_ids_meta_buffer is not None:
                                    meta = _maybe_wait(position_ids_meta_buffer).flatten().tolist()
                                    pos_numel = int(meta[0]) if len(meta) > 0 else received_position_ids_flat.numel()
                                    pos_shape0 = int(meta[1]) if len(meta) > 1 else 0
                                    pos_shape1 = int(meta[2]) if len(meta) > 2 else 0
                                    if pos_shape0 > 0 and pos_shape1 > 0:
                                        position_ids_shape = (pos_shape0, pos_shape1)
                                    elif pos_shape0 > 0:
                                        position_ids_shape = (pos_shape0,)
                                    else:
                                        position_ids_shape = (pos_numel,)
                                    received_position_ids = received_position_ids_flat[:pos_numel].contiguous().view(position_ids_shape)
                                else:
                                    if received_position_ids_flat.numel() != position_ids_size:
                                        raise RuntimeError(
                                            f"Unexpected position_ids buffer size for alltoall: "
                                            f"got {received_position_ids_flat.numel()}, expected {position_ids_size}"
                                        )
                                    received_position_ids = received_position_ids_flat.contiguous().view(position_ids_shape)
                                stored_position_ids = received_position_ids
                                # Stash for forwarding on next rotation step
                                self._recomp_pos_buf = received_position_ids_flat.contiguous()
                                self._recomp_pos_shape = position_ids_shape

                                # Record received stats for debugging/forwarding
                                recv_min = received_position_ids.min().item()
                                recv_max = received_position_ids.max().item()
                                recv_unique = int(torch.unique(received_position_ids).numel())
                                self._recomp_pos_meta = {
                                    'min': recv_min,
                                    'max': recv_max,
                                    'unique': recv_unique,
                                }

                                if debug_enabled and rank == 0 and current_layer == 0:
                                    print(f"  Extracted hidden_states: {tuple(received_hidden_states.shape)}, dtype={received_hidden_states.dtype}")
                                    print(f"  Extracted position_ids: {tuple(received_position_ids.shape)}, dtype={received_position_ids.dtype} (from separate alltoall, native dtype)")
                            else:
                                if debug_enabled and rank == 0 and current_layer == 0:
                                    print(f"  ⚠️  position_ids_buffer is None!")
                        else:
                            if debug_enabled and rank == 0 and current_layer == 0:
                                print(f"  Reshaped to hidden_states: {tuple(received_hidden_states.shape)}")
                                print(f"  ⚠️  No position_ids sent")
                        
                        if debug_enabled and rank == 0 and current_layer == 0:  # Only log layer 0 to reduce output
                            if stored_position_ids is None:
                                print(f"  ⚠️  position_ids=None (NOT STORED!)")
                            else:
                                print(f"  position_ids shape={tuple(stored_position_ids.shape)}")
                                if stored_position_ids.numel() > 0:
                                    pid_flat = stored_position_ids.flatten()
                                    print(f"  position_ids range: [{stored_position_ids.min().item()}, {stored_position_ids.max().item()}]")
                                    print(f"  position_ids first 10: {pid_flat[:10].tolist()}")
                                    print(f"  position_ids last 10: {pid_flat[-10:].tolist()}")
                                    mid_idx = len(pid_flat) // 2
                                    print(f"  position_ids middle [index {mid_idx-5}:{mid_idx+5}]: {pid_flat[mid_idx-5:mid_idx+5].tolist()}")
                                    # Count unique values
                                    unique_vals = torch.unique(pid_flat).cpu().tolist()
                                print(f"  position_ids unique count: {len(unique_vals)} out of {len(pid_flat)} total")
                                if len(unique_vals) <= 20:
                                    print(f"  position_ids all unique values: {unique_vals}")

                    
                        # Recompute K/V
                        if debug_enabled and rank == 0:
                            print(f"  Recomputing K/V with layer_id={layer_id}, num_heads={num_heads}")
                        
                        recomputed_k = _recompute_kv_from_hidden_states(
                            received_hidden_states, layer_id, 'key', num_heads, stored_position_ids
                        )
                        recomputed_v = _recompute_kv_from_hidden_states(
                            received_hidden_states, layer_id, 'value', num_heads, stored_position_ids
                        )
                        
                        if debug_enabled and rank == 0:
                            print(f"  recomputed_k.shape={tuple(recomputed_k.shape)}")
                            print(f"  recomputed_v.shape={tuple(recomputed_v.shape)}")
                        
                        # Align layout to baseline
                        k_layout = recomputed_k.contiguous()
                        v_layout = recomputed_v.contiguous()
                        k_flat = k_layout.reshape(-1)
                        v_flat = v_layout.reshape(-1)
                        kv_combined = torch.cat([k_flat, v_flat], dim=0)
                        
                        if debug_enabled and rank == 0:
                            print(f"  kv_combined.shape={tuple(kv_combined.shape)}")
                            print(f"  Expected original_shape={replacement_info.get('original_shape')}")
                            if kv_combined.shape != replacement_info.get('original_shape'):
                                print(f"  ⚠️⚠️  SHAPE MISMATCH! ⚠️⚠️")
                        
                        # Clean up metadata
                        del _COMMUNICATION_REPLACEMENT[replacement_key]
                        
                        return kv_combined
                    except Exception as e:
                        raise e
                finally:
                    nvtx.range_pop()
            
            # Fall back to original (baseline path)
            import os
            debug_enabled = os.environ.get('RECOMP_DEBUG', '0') == '1'
            rank = dist.get_rank() if dist.is_initialized() else 0
            
            if debug_enabled and rank == 0 and current_layer == 0:
                print(f"[BASELINE-ALLTOALL-RECV] Layer {current_layer}")
                print(f"  Receiving K/V tensors via baseline alltoall")
                # Get position_ids from cache to show what this rank expects
                if current_layer in _HIDDEN_STATES_CACHE:
                    cached_data = _HIDDEN_STATES_CACHE[current_layer]
                    position_ids = cached_data.get('position_ids')
                    if position_ids is not None and torch.is_tensor(position_ids):
                        pid_flat = position_ids.flatten()
                        print(f"  Local position_ids (what this rank expects): shape={tuple(position_ids.shape)}")
                        print(f"  Local position_ids range: [{position_ids.min().item()}, {position_ids.max().item()}]")
                        print(f"  Local position_ids first 10: {pid_flat[:10].tolist()}")
                        print(f"  Local position_ids last 10: {pid_flat[-10:].tolist()}")
                        mid_idx = len(pid_flat) // 2
                        print(f"  Local position_ids middle [index {mid_idx-5}:{mid_idx+5}]: {pid_flat[mid_idx-5:mid_idx+5].tolist()}")
            
            result = _ORIGINAL_FUNCTIONS['_AllToAllRotater_next_buffer'](self)
            
            if debug_enabled and rank == 0 and current_layer == 0:
                print(f"  Received buffer shape: {tuple(result.shape)}")
            
            return result
        
        def bound_alltoall_exchange_buffers(self, curr_buffer):
            return patched_alltoall_exchange_buffers(self, curr_buffer)
        
        def bound_alltoall_next_buffer(self):
            return patched_alltoall_next_buffer(self)
        
        _AllToAllRotater.exchange_buffers = bound_alltoall_exchange_buffers
        _AllToAllRotater.next_buffer = bound_alltoall_next_buffer
        _AllToAllRotater._patched_for_recomputation = True
        
    except ImportError:
        # AllToAllRotater might not be available in older PyTorch versions
        pass


def _monkey_patch_ring_attention_for_recomputation():
    """Monkey-patch ring attention for recomputation modes."""
    from torch.distributed.tensor.experimental._attention import _templated_ring_attention
    
    if '_templated_ring_attention' not in _ORIGINAL_FUNCTIONS:
        _ORIGINAL_FUNCTIONS['_templated_ring_attention'] = _templated_ring_attention
    
    def patched_ring_attention_recomp(group, seq_dim, op, query, key, value, is_causal=False, **kwargs):
        """Patched ring attention with recomputation."""
        current_layer_id = _get_current_layer_id()
        _capture_ring_qkv_meta(group, seq_dim, query, key, value, is_causal)
        
        # Process layer in streaming mode if enabled
        process_layer_streaming(current_layer_id)
        
        # Call original with potential hidden state replacement
        result = _ORIGINAL_FUNCTIONS['_templated_ring_attention'](
            group, seq_dim, op, query, key, value, is_causal, **kwargs
        )
        
        # Increment layer counter
        _increment_ring_attention_call_count()
        
        return result
    
    import torch.distributed.tensor.experimental._attention as attention_module
    attention_module._templated_ring_attention = patched_ring_attention_recomp

def _restore_original_functions():
    """Restore all original functions."""
    try:
        # Restore ring attention
        if '_templated_ring_attention' in _ORIGINAL_FUNCTIONS:
            import torch.distributed.tensor.experimental._attention as attention_module
            attention_module._templated_ring_attention = _ORIGINAL_FUNCTIONS['_templated_ring_attention']
        
        # Restore AllGatherRotater methods
        from torch.distributed.tensor.experimental._attention import _AllGatherRotater
        if hasattr(_AllGatherRotater, '_patched_for_recomputation'):
            delattr(_AllGatherRotater, '_patched_for_recomputation')
        
        if '_AllGatherRotater_exchange_buffers' in _ORIGINAL_FUNCTIONS:
            _AllGatherRotater.exchange_buffers = _ORIGINAL_FUNCTIONS['_AllGatherRotater_exchange_buffers']
        if '_AllGatherRotater_next_buffer' in _ORIGINAL_FUNCTIONS:
            _AllGatherRotater.next_buffer = _ORIGINAL_FUNCTIONS['_AllGatherRotater_next_buffer']
        
        # Restore AllToAllRotater methods
        try:
            from torch.distributed.tensor.experimental._attention import _AllToAllRotater
            if hasattr(_AllToAllRotater, '_patched_for_recomputation'):
                delattr(_AllToAllRotater, '_patched_for_recomputation')
            
            if '_AllToAllRotater_exchange_buffers' in _ORIGINAL_FUNCTIONS:
                _AllToAllRotater.exchange_buffers = _ORIGINAL_FUNCTIONS['_AllToAllRotater_exchange_buffers']
            if '_AllToAllRotater_next_buffer' in _ORIGINAL_FUNCTIONS:
                _AllToAllRotater.next_buffer = _ORIGINAL_FUNCTIONS['_AllToAllRotater_next_buffer']
        except ImportError:
            pass
    except Exception as e:
        print(f"Warning: Error restoring original functions: {e}")


def _install_position_ids_capture_hooks(model):
    """Install minimal hooks to capture position_ids only (for debug logging)."""
    global _ATTENTION_HOOKS, _HIDDEN_STATES_CACHE
    
    print("[DEBUG] Installing minimal hooks to capture position_ids")
    
    # Find all transformer layers
    try:
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            layers = model.model.layers
        elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
            layers = model.transformer.h
        else:
            print("[DEBUG] Could not find transformer layers")
            return
    except Exception as e:
        print(f"[DEBUG] Error finding layers: {e}")
        return
    
    hooks = []
    for layer_id, layer in enumerate(layers):
        def make_layer_hook(lid):
            def position_ids_hook(module, args, kwargs):
                """Minimal hook - only capture position_ids, not hidden_states."""
                position_ids = kwargs.get('position_ids')
                if position_ids is not None and torch.is_tensor(position_ids):
                    # Only store position_ids, not hidden_states
                    _HIDDEN_STATES_CACHE[lid] = {
                        'position_ids': position_ids.detach(),
                        'hidden_states': None,  # Not captured in baseline
                    }
            return position_ids_hook
        
        try:
            hook_fn = layer.register_forward_pre_hook(make_layer_hook(layer_id), with_kwargs=True)
            hooks.append(hook_fn)
        except Exception as e:
            print(f"[DEBUG] Failed to install hook on layer {layer_id}: {e}")
    
    _ATTENTION_HOOKS.extend(hooks)
    print(f"[DEBUG] Installed {len(hooks)} position_ids capture hooks")


def enable_debug_position_ids_logging(model=None):
    """
    Enable debug logging for position_ids in baseline mode.
    This patches PyTorch CP rotaters INDEPENDENTLY of recomputation hooks.
    Use: Call this in inference script when POSITION_DEBUG=1 environment variable is set.
    
    Args:
        model: The model instance to install hooks on (required for position_ids capture)
    """
    debug_enabled = os.environ.get('POSITION_DEBUG', '0') == '1'
    if not debug_enabled:
        return
    
    print("[DEBUG] Enabling position_ids debug logging for baseline alltoall")
    
    # Add minimal hooks to capture position_ids (even in baseline mode)
    if model is not None:
        global _MODEL_INSTANCE
        _MODEL_INSTANCE = model
        _install_position_ids_capture_hooks(model)
    
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
        
        # Save original if not already saved
        if '_AllToAllRotater_exchange_buffers_debug' not in _ORIGINAL_FUNCTIONS:
            _ORIGINAL_FUNCTIONS['_AllToAllRotater_exchange_buffers_debug'] = _AllToAllRotater.exchange_buffers
        if '_AllToAllRotater_next_buffer_debug' not in _ORIGINAL_FUNCTIONS:
            _ORIGINAL_FUNCTIONS['_AllToAllRotater_next_buffer_debug'] = _AllToAllRotater.next_buffer
        
        original_exchange = _ORIGINAL_FUNCTIONS['_AllToAllRotater_exchange_buffers_debug']
        original_next = _ORIGINAL_FUNCTIONS['_AllToAllRotater_next_buffer_debug']
        
        def debug_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
            """Debug wrapper for exchange_buffers - logs position_ids from cache."""
            current_layer = _get_current_layer_id()
            rank = dist.get_rank() if dist.is_initialized() else 0
            _log_ring_send_buffer("ALLTOALL", curr_buffer)
            
            if rank == 0 and current_layer == 0:
                print(f"[BASELINE-ALLTOALL-EXCHANGE] Layer {current_layer}")
                print(f"  curr_buffer.shape={tuple(curr_buffer.shape)}")
                
                # Try to get position_ids from cache (if recomp hooks captured them)
                if current_layer in _HIDDEN_STATES_CACHE:
                    cached_data = _HIDDEN_STATES_CACHE[current_layer]
                    position_ids = cached_data.get('position_ids')
                    if position_ids is not None and torch.is_tensor(position_ids):
                        pid_flat = position_ids.flatten()
                        print(f"  position_ids from cache: shape={tuple(position_ids.shape)}, dtype={position_ids.dtype}")
                        print(f"  position_ids range: [{position_ids.min().item()}, {position_ids.max().item()}]")
                        print(f"  position_ids first 10: {pid_flat[:10].tolist()}")
                        print(f"  position_ids last 10: {pid_flat[-10:].tolist()}")
                        mid_idx = len(pid_flat) // 2
                        print(f"  position_ids middle [index {mid_idx-5}:{mid_idx+5}]: {pid_flat[mid_idx-5:mid_idx+5].tolist()}")
                        unique_count = len(torch.unique(pid_flat))
                        print(f"  position_ids unique count: {unique_count} out of {len(pid_flat)} total")
                    else:
                        print(f"  ⚠️  position_ids not in cache (baseline mode - no hooks)")
                else:
                    print(f"  ⚠️  Layer {current_layer} not in cache")
            
            return original_exchange(self, curr_buffer)
        
        def debug_next_buffer(self) -> torch.Tensor:
            """Debug wrapper for next_buffer - logs after receiving."""
            current_layer = _get_current_layer_id()
            rank = dist.get_rank() if dist.is_initialized() else 0
            
            result = original_next(self)
            
            if rank == 0 and current_layer == 0:
                print(f"[BASELINE-ALLTOALL-NEXT] Layer {current_layer}")
                print(f"  received buffer.shape={tuple(result.shape)}")
                
                # In baseline, position_ids are implicit in K/V (via RoPE already applied)
                # We can't extract them, but we can log what we'd expect based on rotation
                if hasattr(self, '_idx'):
                    print(f"  rotation index (_idx): {self._idx}")
                
                # Try to show what position_ids the receiver would have locally
                if current_layer in _HIDDEN_STATES_CACHE:
                    cached_data = _HIDDEN_STATES_CACHE[current_layer]
                    position_ids = cached_data.get('position_ids')
                    if position_ids is not None and torch.is_tensor(position_ids):
                        pid_flat = position_ids.flatten()
                        print(f"  LOCAL position_ids (receiver's own): shape={tuple(position_ids.shape)}")
                        print(f"  LOCAL position_ids range: [{position_ids.min().item()}, {position_ids.max().item()}]")
                        mid_idx = len(pid_flat) // 2
                        print(f"  LOCAL position_ids middle: {pid_flat[mid_idx-5:mid_idx+5].tolist()}")
                        print(f"  Note: Baseline K/V has sender's RoPE baked in, not receiver's local positions")
            
            return result
        
        # Apply debug wrappers
        _AllToAllRotater.exchange_buffers = debug_exchange_buffers
        _AllToAllRotater.next_buffer = debug_next_buffer
        
        print("[DEBUG] Position IDs debug logging enabled for _AllToAllRotater")
        
    except ImportError:
        print("[DEBUG] _AllToAllRotater not available, skipping debug logging")
    except Exception as e:
        print(f"[DEBUG] Error enabling position_ids debug logging: {e}")
