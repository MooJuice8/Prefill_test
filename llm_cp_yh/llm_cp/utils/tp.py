import sys

import torch
import torch.distributed as dist
from transformers.cache_utils import Cache, DynamicCache
try:
    from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel
    _TP_PARALLEL_AVAILABLE = True
except Exception:
    _TP_PARALLEL_AVAILABLE = False

def _wrap_legacy_as_cache(legacy):
    if 'DynamicCache' in globals() and hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(legacy)
    if 'Cache' in globals() and hasattr(Cache, "from_legacy_cache"):
        return Cache.from_legacy_cache(legacy)
    raise RuntimeError("Neither DynamicCache.from_legacy_cache nor Cache.from_legacy_cache is available "
                       "(please upgrade transformers).")

def apply_qwen2_tp(model, tp_mesh):
    try:
        n_layers = len(model.model.layers)
    except Exception as e:
        raise RuntimeError(f"Failed to get number of layers in Qwen2: {e}")
    spec = {}
    for i in range(n_layers):
        base = f"model.layers.{i}"
        # Self-attention
        for name in ("q_proj", "k_proj", "v_proj"):
            spec[f"{base}.self_attn.{name}"] = ColwiseParallel()

        # Out proj
        attn = model.model.layers[i].self_attn
        if hasattr(attn, "o_proj"):
            spec[f"{base}.self_attn.o_proj"] = RowwiseParallel()
        elif hasattr(attn, "out_proj"):
            spec[f"{base}.self_attn.out_proj"] = RowwiseParallel()
        else:
            raise RuntimeError(f"Layer {i}: No o_proj/out_proj in self_attn")

        # MLP
        mlp = model.model.layers[i].mlp
        if hasattr(mlp, "gate_proj"):
            spec[f"{base}.mlp.gate_proj"] = ColwiseParallel()
        if hasattr(mlp, "up_proj"):
            spec[f"{base}.mlp.up_proj"] = ColwiseParallel()
        # down
        if hasattr(mlp, "down_proj"):
            spec[f"{base}.mlp.down_proj"] = RowwiseParallel()
    model = parallelize_module(model, tp_mesh, spec)
    return model

def _infer_concat_dim_for_kv(k: torch.Tensor, cp_size: int, seq_len: int | None) -> int:
    """
    Try to infer which dimension is the sequence axis that was split by CP.
    Heuristics:
      1) If seq_len is provided and a dim 'd' satisfies k.shape[d] * cp_size == seq_len -> choose d.
      2) Else for 4D K/V (common: [B,H,T,D] or [B,T,H,D]): prefer dim=2 if that grows to plausible T.
      3) Fallback to dim=2 with an explicit warning.
    """
    if seq_len is not None:
        for d, sz in enumerate(k.shape):
            if sz * cp_size == seq_len:
                return d
    # Common layouts: [B,H,T,D] or [B,T,H,D] → T is often dim 2 or 1
    if k.ndim >= 3:
        # try dim=2 if exists
        if k.ndim > 2:
            return 2
        # else dim=1
        return 1
    # fallback
    return max(0, k.ndim - 1)

def rotate_kv_cache_from_cp_to_tp(past_kv, cp_mesh, tp_mesh, method: str = "allgather", seq_len: int | None = None,):
    ### To use the KV generated in CP prefill in TP decoding.
    ### Supports allgather and alltoall
    ### past_kv: past_key_values of HF model (tuple/list of each layer)
    if past_kv is None:
        return
    input_was_cache = False
    if hasattr(past_kv, "to_legacy_cache"):
        try:
            legacy = past_kv.to_legacy_cache()
            input_was_cache = True
        except Exception:
            legacy = past_kv
    else:
        legacy = past_kv

    if cp_mesh.mesh.shape[0] == 1:
        return past_kv if input_was_cache else _wrap_legacy_as_cache(legacy)
    try:
        cp_pg = cp_mesh.get_group()
    except Exception:
        cp_pg = None
    ### For now, allgater is only supported.
    ### TODO: alltoall
    ### constraints: 
    ###     - all tensor should have the same dtype/device
    ###     - All KV tensor shape in each rank is same
    if method != "allgather" or cp_pg is None:
        return _wrap_legacy_as_cache(legacy)

    cp_size = cp_mesh.mesh.shape[0]

    new_legacy = []
    for lv in legacy:
        if isinstance(lv, (list, tuple)) and len(lv) >= 2 and torch.is_tensor(lv[0]) and torch.is_tensor(lv[1]):
            k, v = lv[0], lv[1]
            # infer concat dim more robustly
            try:
                concat_dim_k = _infer_concat_dim_for_kv(k, cp_size, seq_len)
                concat_dim_v = _infer_concat_dim_for_kv(v, cp_size, seq_len)
                if concat_dim_k != concat_dim_v:
                    # fall back to k's decision but warn once
                    if dist.get_rank() == 0:
                        print(f"[rotate_kv] Warning: concat_dim differs (k={concat_dim_k}, v={concat_dim_v}); using k's dim.", file=sys.stderr)
                concat_dim = concat_dim_k
            except Exception as e:
                concat_dim = 2  # old default
                if dist.get_rank() == 0:
                    print(f"[rotate_kv] Fallback to dim=2 due to error inferring concat dim: {e}", file=sys.stderr)
            k_g = [torch.empty_like(k) for _ in range(cp_size)]
            v_g = [torch.empty_like(v) for _ in range(cp_size)]
            dist.all_gather(k_g, k, group=cp_pg)
            dist.all_gather(v_g, v, group=cp_pg)
            k_cat = torch.cat(k_g, dim=concat_dim)
            v_cat = torch.cat(v_g, dim=concat_dim)
            if len(lv) == 2:
                new_legacy.append((k_cat, v_cat))
            else:
                tmp = list(lv); tmp[0] = k_cat; tmp[1] = v_cat; new_legacy.append(tuple(tmp))
        else:
            new_legacy.append(lv)
    return _wrap_legacy_as_cache(new_legacy)