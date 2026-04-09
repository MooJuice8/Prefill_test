import os
import time, torch
import torch.distributed._functional_collectives as fc
import torch.cuda.nvtx as nvtx
from . import comm_metrics as cm
from .nvtx import _mk_nvtx_name
from .quant_dual import current_transform

_LOG_FC_DEBUG = os.environ.get("LONGBENCH_LOG_FC_DEBUG", "0") == "1"

def _wrap_fc(name: str):
    if not hasattr(fc, name):
        return
    orig = getattr(fc, name)

    def wrapper(*args, **kwargs):
        # 변환 pre
        t = current_transform()
        scope = {"in_kv": cm._IN_KV, "prefill_t0": cm._PREFILL_START_TIME}
        nvtx.range_push("TRANSFORM_PRE")
        new_args, new_kwargs, token = t.pre(name, args, kwargs, scope)
        nvtx.range_pop()
        if _LOG_FC_DEBUG and not hasattr(wrapper, "_quant_debug_logged"):
            wrapper._quant_debug_logged = True
            first_tensor = None
            for a in new_args:
                if torch.is_tensor(a):
                    first_tensor = a
                    break
            if first_tensor is not None:
                applied = token is not None
                print(
                    f"[QUANT-DEBUG] op={name} applied={applied} dtype={first_tensor.dtype} "
                    f"shape={tuple(first_tensor.shape)}",
                    flush=True,
                )

        nbytes = cm._sum_bytes_from_args(new_args)
        if cm._PREFILL_START_TIME is not None:
            elapsed_ms = (time.time() - cm._PREFILL_START_TIME) * 1000.0
            nvtx.range_push(f"{_mk_nvtx_name(name, nbytes)} @{elapsed_ms:.1f}ms")
        else:
            nvtx.range_push(_mk_nvtx_name(name, nbytes))

        st = time.time()
        if "all_gather" in name:
            nvtx.range_push("CP_COMM_ALLGATHER")
            try:
                out = orig(*new_args, **new_kwargs)
            finally:
                nvtx.range_pop()
        elif "all_to_all" in name or "alltoall" in name:
            nvtx.range_push("CP_COMM_ALLTOALL")
            try:
                out = orig(*new_args, **new_kwargs)
            finally:
                nvtx.range_pop()
        else:
            out = orig(*new_args, **new_kwargs)
        el = (time.time() - st) * 1_000

        # 변환 post
        nvtx.range_push("TRANSFORM_POST")
        out = t.post(name, out, token, scope)
        nvtx.range_pop()

        cm._COMM["tot_bytes"] += nbytes
        cm._COMM["tot_ms"]    += el
        if cm._IN_KV:
            cm._COMM["kv_bytes"] += nbytes
            cm._COMM["kv_ms"]    += el

        nvtx.range_pop()
        return out

    setattr(fc, name, wrapper)

def enable_comm_patch():
    for fn in ["all_gather_tensor","reduce_scatter_tensor","all_to_all_single",
               "broadcast_tensor","all_reduce_tensor",
               "permute_tensor","all_gather_inplace","all_gather_tensor_autograd"]:
        _wrap_fc(fn)
