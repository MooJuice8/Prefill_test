#!/usr/bin/env python3
"""
prefill_check2.py

"Paper-style" CP-only prefill timing harness (NO decode) with:
  - input reuse (tokenization/padding done once per (seq_len, method))
  - CUDA event timing (GPU-side)
  - minimal barriers (1 barrier before each timed iteration; per-iter all_reduce(MAX) acts as sync)
  - reports median / p95 / mean (across iterations, using per-iter MAX across ranks)

Covers:
  rotations: allgather, alltoall
  methods: baseline, quant, evict0.7/0.8/0.9, recomp,
           quant_evict0.8, quant_recomp, evict_recomp0.8
  seq lens: configurable
  cp sizes: assumes WORLD_SIZE == cp_size (one launch per cp_size)

Notes:
- "evict*" is approximated by shortening the prompt to keep_ratio * seq_len
  (no eviction hooks needed).
- quant uses your quant_dual transform (local/global selectable).
- recomp uses your recomputation_dual hooks (hidden-states comm).
- All runs are CP-only: TP not used.

Example:
  torchrun --standalone --nproc_per_node=4 \
    llm_cp_yh/llm_cp/utils/prefill_check2.py \
      --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
      --rotations allgather alltoall \
      --seq_lens 4096 8192 16384 32768 \
      --methods baseline quant recomp \
      --warmup 3 --iters 10 \
      --csv_out prefill_results2.csv
"""

import argparse
import gc
import math
import os
import time
import csv
import datetime
from typing import List, Tuple, Optional, Dict, Set

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import set_rotate_method, _cp_options
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_cp.utils import quant_dual as quant_mod
from llm_cp.utils import recomputation_dual as recomp_mod

# Optional: quant alltoall ring monkey-patch (must be explicitly unpatched between methods if used).
try:
    from llm_cp.utils import quant_ring_alltoall as quant_ring_alltoall
except Exception:
    quant_ring_alltoall = None

# Optional: hybrid patching module (quant+recomp combined). Not used directly by this harness,
# but we defensively clean up in case some transform enabled it.
try:
    from llm_cp.utils import hybrid_dual as hybrid_dual_mod
except Exception:
    hybrid_dual_mod = None


# -------------------------
# Helpers
# -------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, required=True)

    p.add_argument("--rotations", type=str, nargs="+",
                   default=["allgather", "alltoall"],
                   choices=["allgather", "alltoall"])
    p.add_argument("--seq_lens", type=int, nargs="+",
                   default=[4096, 8192, 16384, 32768, 65536, 131072])

    p.add_argument("--methods", type=str, nargs="+", default=["all"],
                   help=("all or subset of: baseline, quant, evict0.7, evict0.8, "
                         "recomp, quant_evict0.8, quant_recomp, evict_recomp0.8, all_three"))
    p.add_argument("--scaling_mode", type=str, default="local", choices=["local", "global"])

    p.add_argument("--prompt_token", type=str, default="Hello, world! ")

    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)

    p.add_argument("--csv_out", type=str, default="prefill_results2.csv",
                   help="Path to write aggregated CSV (rank0 only).")
    p.add_argument("--enable_load_balance", action="store_true", default=True)
    p.add_argument("--disable_load_balance", dest="enable_load_balance", action="store_false")
    p.add_argument("--no_lb_fallback", action="store_true", default=False,
                   help=("If set, do not retry with load_balance=OFF when the backend "
                         "doesn't support the coalesced allgather used by load-balance."))

    p.add_argument("--oom_skip_larger", action="store_true", default=True,
                   help="If OOM at seq_len for (rotation, method), skip larger seq_lens for that pair.")
    return p.parse_args()


def _make_quant_transform(scaling_mode: str):
    if scaling_mode == "global":
        return quant_mod.make_kv_int8_transform_global()
    return quant_mod.make_kv_int8_transform_local()


def _setup_recomp(model, enable_hooks: bool = True):
    rt = recomp_mod.make_recomputation_transform(model=model, enable_hooks=enable_hooks)
    rt.setup(model)
    return rt


def _cleanup_quant():
    """
    Hard reset quant-related global state so it can't pollute later methods
    within the same torchrun process.

    This mirrors the idea of recomp_mod.cleanup_recomputation().
    """
    # 1) Undo any quant-ring alltoall monkey-patch (if enabled elsewhere)
    if quant_ring_alltoall is not None:
        try:
            quant_ring_alltoall.unpatch_alltoall_rotater_for_quant_ring()
        except Exception:
            pass

    # 2) Reset quant transform stack (defensive; should already restore via context manager)
    try:
        quant_mod._STACK.clear()  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        quant_mod._CURRENT = quant_mod.NullTransform()  # type: ignore[attr-defined]
    except Exception:
        pass

    # 3) Clear persistent scales + counters (important if mixing global/local across tasks)
    try:
        if hasattr(quant_mod, "_PERSISTENT_GLOBAL_SCALES"):
            quant_mod._PERSISTENT_GLOBAL_SCALES["kv_cache"] = None  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        if hasattr(quant_mod, "_DEQUANT_LAYER_COUNTER"):
            quant_mod._DEQUANT_LAYER_COUNTER = 0  # type: ignore[attr-defined]
    except Exception:
        pass


def _cleanup_hybrid():
    """
    Defensive cleanup for hybrid (quant+recomp) monkey-patches in llm_cp.utils.hybrid_dual/hybrid.
    This harness doesn't intentionally enable them, but other codepaths may.
    """
    if hybrid_dual_mod is None:
        return
    # hybrid_dual.py provides a plan-based cleanup; we don't have a plan here, so we just
    # make sure recomputation patches are torn down and any alltoall quant ring patch is removed.
    try:
        # hybrid transforms ultimately rely on recomputation_dual's restore path.
        recomp_mod.cleanup_recomputation()
    except Exception:
        pass
    try:
        # Also remove the quant-ring alltoall patch if present.
        if quant_ring_alltoall is not None:
            quant_ring_alltoall.unpatch_alltoall_rotater_for_quant_ring()
    except Exception:
        pass
    try:
        # If someone enabled baseline rotater logging, undo it.
        if hasattr(recomp_mod, "disable_baseline_rotater_logging"):
            recomp_mod.disable_baseline_rotater_logging()
    except Exception:
        pass


def _build_prompt_ids(tokenizer, target_len: int, token: str) -> List[int]:
    # Build a prompt of (roughly) target_len tokens by repetition.
    tok_per_piece = max(1, len(tokenizer.tokenize(token)))
    reps = math.ceil(target_len / tok_per_piece)
    txt = (token * reps).strip()
    ids = tokenizer.encode(txt)
    ids = ids[:target_len]
    if len(ids) == 0:
        ids = tokenizer.encode("Hello")
    return ids


def _make_input_tensors_once(
    tokenizer,
    device: torch.device,
    cp_size: int,
    seq_len: int,
    prompt_token: str,
    keep_ratio: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create input_ids/position_ids ONCE on GPU, already padded for CP requirement.
    Returned tensors are [B=1, T] contiguous.
    """
    eff_len = int(seq_len * keep_ratio) if keep_ratio is not None else seq_len
    eff_len = max(1, eff_len)

    ids = _build_prompt_ids(tokenizer, eff_len, prompt_token)
    input_ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)  # [1, T]
    position_ids = torch.arange(0, input_ids.size(1), dtype=torch.long, device=device).unsqueeze(0)

    # CP padding requirement: T % (cp_size*2) == 0
    B, T = input_ids.size()
    rem = T % (cp_size * 2)
    if rem != 0:
        pad_left = (cp_size * 2) - rem
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        pad_ids = torch.full((B, pad_left), pad_id, dtype=input_ids.dtype, device=device)
        pad_pos = torch.zeros((B, pad_left), dtype=position_ids.dtype, device=device)

        # Offset real positions so padding positions (0..pad_left-1) don't overlap
        position_ids = position_ids + pad_left

        input_ids = torch.cat([pad_ids, input_ids], dim=1).contiguous()
        position_ids = torch.cat([pad_pos, position_ids], dim=1).contiguous()

    return input_ids.contiguous(), position_ids.contiguous()


def _percentile(sorted_vals: List[float], q: float) -> float:
    """
    q in [0, 1]. Uses linear interpolation.
    """
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    w = pos - lo
    return sorted_vals[lo] * (1 - w) + sorted_vals[hi] * w


def _stats(vals: List[float]) -> Dict[str, float]:
    sv = sorted(vals)
    mean = sum(vals) / max(1, len(vals))
    med = _percentile(sv, 0.5)
    p95 = _percentile(sv, 0.95)
    p99 = _percentile(sv, 0.99)
    vmin = sv[0] if sv else float("nan")
    vmax = sv[-1] if sv else float("nan")
    return {"mean": mean, "median": med, "p95": p95, "p99": p99, "min": vmin, "max": vmax}


# -------------------------
# Benchmark core
# -------------------------

def run_one(
    model,
    tokenizer,
    device: torch.device,
    cp_mesh,
    method: str,
    rotation: str,
    seq_len: int,
    scaling_mode: str,
    prompt_token: str,
    keep_ratio: Optional[float],
    enable_load_balance: bool,
    warmup: int,
    iters: int,
    rank: int,
) -> List[float]:
    """
    Returns list of per-iter *global prefill latency seconds*,
    where each iter latency is MAX(elapsed_rank_i) across ranks.
    """
    # Configure CP rotation & load-balance
    set_rotate_method(rotation)
    _cp_options.enable_load_balance = enable_load_balance

    # Ensure quant/recomp patches do not leak between methods
    _cleanup_quant()

    # Ensure recomputation patches do not leak between methods
    recomp_mod.cleanup_recomputation()
    # Defensive: also undo any hybrid/baseline-logging patches if they were enabled.
    _cleanup_hybrid()

    use_quant = ("quant" in method) or (method == "all_three")
    use_recomp = ("recomp" in method) or (method == "all_three")

    quant_transform = None
    recomp_transform = None

    if use_quant:
        quant_transform = _make_quant_transform(scaling_mode)

    if use_recomp:
        recomp_transform = _setup_recomp(model, enable_hooks=True)
    else:
        # Hard cleanup to be safe
        recomp_mod.cleanup_recomputation()

    # Build and reuse inputs ONCE for this (seq_len, keep_ratio)
    cp_size = cp_mesh.mesh.shape[0]
    input_ids, position_ids = _make_input_tensors_once(
        tokenizer=tokenizer,
        device=device,
        cp_size=cp_size,
        seq_len=seq_len,
        prompt_token=prompt_token,
        keep_ratio=keep_ratio,
    )

    # Forward function (no allocations except model internals)
    def _forward_once():
        with torch.no_grad():
            with context_parallel(
                cp_mesh,
                buffers=(input_ids, position_ids),
                buffer_seq_dims=(1, 1),
            ):
                if use_quant and quant_transform is not None:
                    with quant_mod.apply_transform(quant_transform):
                        _ = model(input_ids, position_ids=position_ids, use_cache=True)
                else:
                    _ = model(input_ids, position_ids=position_ids, use_cache=True)

    try:
        # Warmup (not timed)
        for _ in range(warmup):
            dist.barrier()
            _forward_once()
            torch.cuda.synchronize()  # ensure warmup completes

        # Timed iters: CUDA event timing per rank, then take MAX across ranks
        times_s: List[float] = []

        # Create events once to reduce overhead
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        for _ in range(iters):
            dist.barrier()  # fairness: align iteration start
            torch.cuda.synchronize()

            start_ev.record()
            _forward_once()
            end_ev.record()
            end_ev.synchronize()  # wait for GPU completion of this iteration

            elapsed_ms = start_ev.elapsed_time(end_ev)
            elapsed_s = float(elapsed_ms) / 1000.0

            # Convert to global iteration latency: max across ranks
            t = torch.tensor([elapsed_s], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            times_s.append(float(t.item()))

        return times_s

    finally:
        # Defensive cleanup so the next task in the same process starts from a known-good state.
        _cleanup_quant()
        _cleanup_hybrid()
        if recomp_transform is not None:
            try:
                recomp_transform.cleanup()
            except Exception:
                pass


# -------------------------
# Main loop + CSV
# -------------------------

def main():
    args = parse_args()

    # Dist init
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # Explicitly set device_id to avoid NCCL rank↔GPU mapping ambiguity warnings
    # (and potential hangs when the mapping is wrong).
    dist.init_process_group(
        "nccl",
        device_id=device,
        timeout=datetime.timedelta(minutes=30),
    )
    rank = dist.get_rank()
    world = dist.get_world_size()

    # Seed / determinism (note: determinism may reduce perf; keep consistent across methods)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Load model/tokenizer once
    if rank == 0:
        print(f"[SETUP] Loading model: {args.model_name_or_path}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # CP mesh (assumes WORLD_SIZE == CP size)
    mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
    cp_mesh = mesh["cp"]
    _cp_options.enable_load_balance = args.enable_load_balance

    # Expand method list
    default_methods = [
        "baseline",
        "quant",
        "evict0.7",
        "evict0.8",
        # "evict0.9",
        "recomp",
        "quant_evict0.8",
        "quant_recomp",
        "evict_recomp0.8",
        "all_three",
    ]
    methods = default_methods if args.methods == ["all"] else args.methods

    # Small helper: decode keep_ratio from method name
    def keep_ratio_for_method(m: str) -> Optional[float]:
        if "evict" not in m and m != "all_three":
            return None
        if "0.7" in m:
            return 0.7
        if "0.8" in m:
            return 0.8
        if "0.9" in m:
            return 0.9
        if m == "all_three":
            return 0.8
        # fallback if someone passes "evict"
        return 0.8

    # Plan tasks (rotation x method x seq_len)
    tasks: List[Tuple[str, str, int]] = []
    for rot in args.rotations:
        for m in methods:
            for slen in args.seq_lens:
                tasks.append((rot, m, slen))

    if rank == 0:
        print(f"[PLAN] tasks={len(tasks)} world(cp_size)={world} "
              f"rotations={args.rotations} methods={methods} seq_lens={args.seq_lens} "
              f"warmup={args.warmup} iters={args.iters} scaling={args.scaling_mode} "
              f"load_balance={'ON' if args.enable_load_balance else 'OFF'}",
              flush=True)

    def norm_keep(v):
        return "" if v is None else str(v)

    def make_key(rot, meth, slen, cp, keep, scaling, warmup, iters):
        return (
            rot,
            meth,
            int(slen),
            int(cp),
            norm_keep(keep),
            scaling,
            int(warmup),
            int(iters),
        )

    done_keys: Set[Tuple[str, str, int, int, str, str, int, int]] = set()
    status_rows: Set[Tuple[str, str, int, int, str, str, int, int]] = set()

    # Track baseline medians/means for delta
    baseline_median: Dict[Tuple[str, int, int, str, int, int], float] = {}  # (rot, seq_len, cp_size, scaling, warmup, iters) -> median_s
    baseline_mean: Dict[Tuple[str, int, int, str, int, int], float] = {}
    
    # Track OOM cutoffs: (rot, method) -> min seq_len that caused OOM
    oom_cutoff: Dict[Tuple[str, str], int] = {}

    # CSV header + resume
    if rank == 0:
        out_path = args.csv_out
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        write_header = not (os.path.exists(out_path) and os.path.getsize(out_path) > 0)
        if write_header:
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "rotation", "method", "seq_len", "cp_size", "keep_ratio",
                    "scaling_mode", "warmup", "iters",
                    "median_s", "p95_s", "mean_s", "min_s", "max_s",
                    "vs_baseline_median", "vs_baseline_mean",
                    "status",
                ])
        else:
            try:
                with open(out_path, "r", encoding="utf-8") as f:
                    rdr = csv.reader(f)
                    header = next(rdr, None)
                    for row in rdr:
                        if len(row) < 8:
                            continue
                        rot, meth, seq_s, cp_s, keep_s, scaling, warmup_s, iters_s = row[:8]
                        try:
                            key = make_key(rot, meth, int(seq_s), int(cp_s), keep_s if keep_s != "" else None, scaling, int(warmup_s), int(iters_s))
                        except Exception:
                            continue
                        done_keys.add(key)
                        status = row[14] if len(row) > 14 else ""
                        if status and status != "OK":
                            status_rows.add(key)
                        if meth == "baseline" and status == "OK":
                            try:
                                med_val = float(row[8])
                                mean_val = float(row[10]) if len(row) > 10 and row[10] not in ("", None) else None
                                base_key = (rot, int(seq_s), int(cp_s), scaling, int(warmup_s), int(iters_s))
                                baseline_median[base_key] = med_val
                                if mean_val is not None:
                                    baseline_mean[base_key] = mean_val
                            except Exception:
                                pass
            except Exception:
                pass
        
        # Extract oom_cutoff from CSV: find minimum seq_len per (rot, method) where status=OOM
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                rdr = csv.reader(f)
                header = next(rdr, None)
                for row in rdr:
                    if len(row) < 15:
                        continue
                    rot, meth, seq_s, cp_s = row[0], row[1], row[2], row[3]
                    status = row[14] if len(row) > 14 else ""
                    if status == "OOM":
                        try:
                            seq_val = int(seq_s)
                            cp_val = int(cp_s)
                            if cp_val == world:  # Only consider OOMs for current cp_size
                                key_rm = (rot, meth)
                                prev = oom_cutoff.get(key_rm)
                                if prev is None or seq_val < prev:
                                    oom_cutoff[key_rm] = seq_val
                        except Exception:
                            pass
        except Exception:
            pass

    # CRITICAL: Broadcast resume state to all ranks to prevent rank divergence
    # Only rank0 has done_keys/status_rows/baseline_median/baseline_mean/oom_cutoff from CSV
    # All ranks must have the same state to skip the same tasks
    obj_list = [
        list(done_keys),
        list(status_rows),
        baseline_median,
        baseline_mean,
        oom_cutoff,
    ]
    dist.broadcast_object_list(obj_list, src=0)
    done_keys = set(tuple(x) for x in obj_list[0])
    status_rows = set(tuple(x) for x in obj_list[1])
    baseline_median = obj_list[2]
    baseline_mean = obj_list[3]
    oom_cutoff = obj_list[4]

    # OOM cutoff: if OOM at some seq_len, skip larger for that (rot, method)

    for rot, method, slen in tasks:
        keep_ratio = keep_ratio_for_method(method)
        keep_out = "" if keep_ratio is None else keep_ratio
        key_done = make_key(rot, method, slen, world, keep_out, args.scaling_mode, args.warmup, args.iters)

        key_rm = (rot, method)
        if args.oom_skip_larger and key_rm in oom_cutoff and slen >= oom_cutoff[key_rm]:
            if rank == 0 and key_done not in done_keys:
                with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow([
                        rot, method, slen, world, keep_out, args.scaling_mode,
                        args.warmup, args.iters,
                        "", "", "", "", "",
                        "", "SKIP-OOM"
                    ])
                print(f"[SKIP-OOM] rot={rot} method={method} seq_len={slen} >= prev OOM {oom_cutoff[key_rm]}",
                      flush=True)
                done_keys.add(key_done)
                status_rows.add(key_done)
            # CRITICAL: All ranks must skip, not just rank0
            # (rank0 writes CSV, but all ranks need to continue to next task)
            continue

        if key_done in done_keys:
            if rank == 0:
                print(f"[RESUME] Skip completed rot={rot} method={method} seq_len={slen} keep_ratio={keep_ratio} scaling={args.scaling_mode} warmup={args.warmup} iters={args.iters}",
                      flush=True)
            continue

        if rank == 0:
            print(f"[RUN] rot={rot} method={method} seq_len={slen} keep_ratio={keep_ratio} scaling={args.scaling_mode} warmup={args.warmup} iters={args.iters}",
                  flush=True)

        status_ok = "OK"
        try:
            # Some torch builds (including NV's) may not support the coalesced
            # allgather variant used by CP load-balance for certain shapes.
            # If we hit that limitation, fall back to load_balance=OFF for that task.
            try:
                per_iter_times = run_one(
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    cp_mesh=cp_mesh,
                    method=method,
                    rotation=rot,
                    seq_len=slen,
                    scaling_mode=args.scaling_mode,
                    prompt_token=args.prompt_token,
                    keep_ratio=keep_ratio,
                    enable_load_balance=args.enable_load_balance,
                    warmup=args.warmup,
                    iters=args.iters,
                    rank=rank,
                )
            except RuntimeError as e:
                msg = str(e)
                if (not args.no_lb_fallback) and args.enable_load_balance and "allgather_into_tensor_coalesced" in msg:
                    if rank == 0:
                        print(
                            f"[FALLBACK] rot={rot} method={method} seq_len={slen}: "
                            f"{msg.replace(chr(10), ' ')[:160]} -> retry with load_balance=OFF",
                            flush=True,
                        )
                    per_iter_times = run_one(
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        cp_mesh=cp_mesh,
                        method=method,
                        rotation=rot,
                        seq_len=slen,
                        scaling_mode=args.scaling_mode,
                        prompt_token=args.prompt_token,
                        keep_ratio=keep_ratio,
                        enable_load_balance=False,
                        warmup=args.warmup,
                        iters=args.iters,
                        rank=rank,
                    )
                    status_ok = "OK_LB_OFF"
                else:
                    raise
        except RuntimeError as e:
            msg = str(e)
            is_oom = "out of memory" in msg.lower()
            if is_oom:
                # CRITICAL: Recover GPU state after OOM to prevent hangs in subsequent tasks
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
                torch.cuda.empty_cache()
                gc.collect()
                # Also run cleanup to remove any partial quant/recomp state
                _cleanup_quant()
                _cleanup_hybrid()
                recomp_mod.cleanup_recomputation()
                # Give NCCL a moment to recover
                time.sleep(0.5)
                # Sync all ranks after error recovery before proceeding
                try:
                    dist.barrier()
                except Exception:
                    pass  # If barrier fails, continue anyway - wrapper will restart
                
                if rank == 0:
                    # record cutoff
                    prev = oom_cutoff.get(key_rm)
                    if prev is None or slen < prev:
                        oom_cutoff[key_rm] = slen

                    with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow([
                            rot, method, slen, world, keep_out, args.scaling_mode,
                            args.warmup, args.iters,
                            "", "", "", "", "",
                            "", "OOM"
                        ])
                    print(f"[OOM] rot={rot} method={method} seq_len={slen} (record cutoff; skip larger)",
                          flush=True)
                    done_keys.add(key_done)
                    status_rows.add(key_done)
                
                # CRITICAL: Broadcast updated oom_cutoff to all ranks so they all skip larger seq_lens
                oom_cutoff_list = [oom_cutoff]
                dist.broadcast_object_list(oom_cutoff_list, src=0)
                oom_cutoff = oom_cutoff_list[0]
                
                # CRITICAL: continue must be OUTSIDE the if-rank-0 block to avoid rank divergence
                continue
            else:
                # Cleanup state after any runtime error
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
                torch.cuda.empty_cache()
                gc.collect()
                _cleanup_quant()
                _cleanup_hybrid()
                recomp_mod.cleanup_recomputation()
                time.sleep(0.5)
                # Sync all ranks after error recovery before proceeding
                try:
                    dist.barrier()
                except Exception:
                    pass
                
                if rank == 0:
                    short = msg.replace("\n", " ")[:160]
                    with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow([
                            rot, method, slen, world, keep_out, args.scaling_mode,
                            args.warmup, args.iters,
                            "", "", "", "", "",
                            "", f"ERROR: {short}"
                        ])
                    print(f"[ERROR] rot={rot} method={method} seq_len={slen}: {short}", flush=True)
                    done_keys.add(key_done)
                    status_rows.add(key_done)
                # CRITICAL: continue must be OUTSIDE the if-rank-0 block to avoid rank divergence
                continue

        # Rank0 computes stats (per_iter_times are already global MAX across ranks)
        if rank == 0:
            st = _stats(per_iter_times)
            key_base = (rot, slen, world, args.scaling_mode, args.warmup, args.iters)

            if method == "baseline":
                baseline_median[key_base] = st["median"]
                baseline_mean[key_base] = st["mean"]

            base = baseline_median.get(key_base, None)
            base_mean = baseline_mean.get(key_base, None)
            delta = ""
            delta_mean = ""
            if base is not None and base > 0:
                pct = (st["median"] - base) / base * 100.0
                sign = "-" if pct < 0 else "+"
                delta = f"{sign}{abs(pct):.1f}%"
            if base_mean is not None and base_mean > 0:
                pctm = (st["mean"] - base_mean) / base_mean * 100.0
                signm = "-" if pctm < 0 else "+"
                delta_mean = f"{signm}{abs(pctm):.1f}%"

            print(
                f"[RESULT] rot={rot} method={method} seq_len={slen} cp={world} "
                f"median={st['median']:.6f}s p95={st['p95']:.6f}s mean={st['mean']:.6f}s "
                f"min={st['min']:.6f}s max={st['max']:.6f}s vs_baseline={delta}",
                flush=True
            )

            with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    rot, method, slen, world, keep_out,
                    args.scaling_mode, args.warmup, args.iters,
                    f"{st['median']:.6f}",
                    f"{st['p95']:.6f}",
                    f"{st['mean']:.6f}",
                    f"{st['min']:.6f}",
                    f"{st['max']:.6f}",
                    delta,
                    delta_mean,
                    status_ok,
                ])

    dist.destroy_process_group()


if __name__ == "__main__":
    main()