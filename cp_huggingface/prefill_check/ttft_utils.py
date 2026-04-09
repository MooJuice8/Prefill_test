#!/usr/bin/env python3
from typing import Optional

import torch
import torch.distributed as dist


def _wrap_legacy_as_cache(legacy):
    try:
        from transformers.cache_utils import Cache, DynamicCache
    except Exception:
        return legacy
    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(legacy)
    if hasattr(Cache, "from_legacy_cache"):
        return Cache.from_legacy_cache(legacy)
    return legacy


def _infer_concat_dim_for_kv(k: torch.Tensor, cp_size: int, seq_len: Optional[int]) -> int:
    if k.ndim >= 3:
        if seq_len is not None and k.shape[2] * cp_size == seq_len:
            return 2
        return 2
    return max(0, k.ndim - 1)


def rotate_kv_cache_from_cp_to_tp(past_kv, cp_mesh, method: str = "allgather", *, seq_len: Optional[int] = None):
    if past_kv is None:
        return None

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

    if cp_pg is None:
        return _wrap_legacy_as_cache(legacy)

    if method not in ["allgather", "alltoall"]:
        return _wrap_legacy_as_cache(legacy)

    cp_size = cp_mesh.mesh.shape[0]

    new_legacy = []
    for lv in legacy:
        if isinstance(lv, (list, tuple)) and len(lv) >= 2 and torch.is_tensor(lv[0]) and torch.is_tensor(lv[1]):
            k, v = lv[0], lv[1]
            if hasattr(k, "to_local"):
                k = k.to_local()
            if hasattr(v, "to_local"):
                v = v.to_local()
            if not k.is_contiguous():
                k = k.contiguous()
            if not v.is_contiguous():
                v = v.contiguous()

            concat_dim = _infer_concat_dim_for_kv(k, cp_size, seq_len)
            k_g = [torch.empty_like(k) for _ in range(cp_size)]
            v_g = [torch.empty_like(v) for _ in range(cp_size)]
            dist.all_gather(k_g, k, group=cp_pg)
            dist.all_gather(v_g, v, group=cp_pg)
            k_cat = torch.cat(k_g, dim=concat_dim)
            v_cat = torch.cat(v_g, dim=concat_dim)
            if hasattr(k_cat, "to_local"):
                k_cat = k_cat.to_local()
            if hasattr(v_cat, "to_local"):
                v_cat = v_cat.to_local()

            if len(lv) == 2:
                new_legacy.append((k_cat, v_cat))
            else:
                tmp = list(lv)
                tmp[0] = k_cat
                tmp[1] = v_cat
                new_legacy.append(tuple(tmp))
        else:
            new_legacy.append(lv)

    return _wrap_legacy_as_cache(new_legacy)
