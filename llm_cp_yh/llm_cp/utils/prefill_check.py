#!/usr/bin/env python3
"""
prefill_check.py

Lightweight CP-only prefill timing harness (no decode) for:
  rotations: allgather, alltoall
  methods: baseline, quant(local), evict (keep_ratio 0.7/0.8/0.9),
           recomp, quant-evict(local, keep_ratio=0.8),
           quant-recomp(local), evict-recomp(keep_ratio=0.8)
  cp sizes: 2, 4, 8 (configurable)
  seq lens: 4K, 8K, 16K, 32K, 64K, 128K (configurable)

Notes:
- This measures prefill latency only (no decode), similar to quant_dual_runner.
- Eviction is approximated by shortening the prompt to keep_ratio * seq_len
  (no eviction hooks needed).
- Quant uses per-shard local scaling (INT8).
- Recomputation uses recomputation_dual hooks to send hidden states instead of KV.
- All runs assume WORLD_SIZE == cp_size (TP is not used here).

Example:
  torchrun --standalone --nproc_per_node=4 \
    llm_cp_yh/llm_cp/utils/prefill_check.py \
    --model_name_or_path /path/to/model \
    --cp_sizes 2 4 8 \
    --seq_lens 4096 8192 \
    --rotations allgather alltoall
"""

import argparse
import math
import os
import time
import csv
from typing import List, Tuple

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import set_rotate_method, _cp_options
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_cp.utils import quant_dual as quant_mod
from llm_cp.utils import recomputation_dual as recomp_mod


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--rotations", type=str, nargs="+", default=["allgather", "alltoall"],
                   choices=["allgather", "alltoall"])
    p.add_argument("--cp_sizes", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--seq_lens", type=int, nargs="+",
                   default=[4096, 8192, 16384, 32768, 65536, 131072])
    p.add_argument("--methods", type=str, nargs="+", default=["all"],
                   help="all or subset of: baseline, quant, evict0.7, evict0.8, "
                        "recomp, quant_evict0.8, quant_recomp, evict_recomp0.8, all_three")
    p.add_argument("--scaling_mode", type=str, default="local", choices=["local", "global"])
    p.add_argument("--keep_ratios", type=float, nargs="*", default=None,
                   help="Override default keep ratios for evict modes; else use 0.7/0.8/0.9")
    p.add_argument("--prompt_token", type=str, default="Hello, world! ")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--iters", type=int, default=1)
    p.add_argument("--csv_out", type=str, default="prefill_results.csv",
                   help="Path to write aggregated CSV (rank0 only).")
    return p.parse_args()


def _build_prompt(tokenizer, target_len: int, token: str) -> Tuple[torch.Tensor, torch.Tensor]:
    # Build a prompt of (roughly) target_len tokens by repetition
    txt = (token * math.ceil(target_len / max(1, len(tokenizer.tokenize(token))))).strip()
    ids = tokenizer.encode(txt)
    ids = ids[:target_len]
    if len(ids) == 0:
        ids = tokenizer.encode("Hello")
    input_ids = torch.tensor(ids, dtype=torch.long)
    position_ids = torch.arange(0, input_ids.size(0), dtype=torch.long)
    return input_ids, position_ids


def _make_quant_transform(scaling_mode: str):
    if scaling_mode == "global":
        return quant_mod.make_kv_int8_transform_global()
    return quant_mod.make_kv_int8_transform_local()


def _setup_recomp(model, enable_hooks=True):
    rt = recomp_mod.make_recomputation_transform(model=model, enable_hooks=enable_hooks)
    rt.setup(model)
    return rt


def run_one(model, tokenizer, device, cp_mesh, method: str, rotation: str,
            seq_len: int, scaling_mode: str, prompt_token: str, keep_ratio: float | None,
            warmup: int, iters: int, rank: int):
    # Configure rotation
    set_rotate_method(rotation)
    _cp_options.enable_load_balance = True

    # Hard reset recomputation patches to ensure isolation across methods
    recomp_mod.cleanup_recomputation()

    # Effective length for eviction-style modes
    eff_len = int(seq_len * keep_ratio) if keep_ratio is not None else seq_len

    # Prepare transforms
    quant_transform = None
    recomp_transform = None
    use_quant = ("quant" in method) or (method == "all_three")
    use_recomp = ("recomp" in method) or (method == "all_three")
    if rank == 0:
        print(f"[CONFIG] rot={rotation} method={method} use_quant={use_quant} use_recomp={use_recomp} scaling={scaling_mode}")

    if use_quant:
        quant_transform = _make_quant_transform(scaling_mode)
    if use_recomp:
        recomp_transform = _setup_recomp(model, enable_hooks=True)
        # Sanity: confirm rotaters are patched
        try:
            from torch.distributed.tensor.experimental._attention import _AllToAllRotater, _AllGatherRotater
            patched = (
                hasattr(_AllToAllRotater, "_patched_for_recomputation")
                or hasattr(_AllGatherRotater, "_patched_for_recomputation")
            )
            if rank == 0 and not patched:
                print("[WARN] Recomp requested but rotater not patched.")
        except Exception:
            if rank == 0:
                print("[WARN] Could not verify recomp rotater patch status.")
    else:
        # Ensure any residual recomputation patches are removed for non-recomp paths
        recomp_mod.cleanup_recomputation()

    def _forward_once():
        input_ids_cpu, pos_cpu = _build_prompt(tokenizer, eff_len, prompt_token)
        input_ids = input_ids_cpu.unsqueeze(0).to(device)
        position_ids = pos_cpu.unsqueeze(0).to(device)

        # Ensure CP padding requirement: T % (cp_size*2) == 0
        cp_size = cp_mesh.mesh.shape[0]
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

        with torch.no_grad():
            with context_parallel(
                cp_mesh,
                buffers=(input_ids.contiguous(), position_ids.contiguous()),
                buffer_seq_dims=(1, 1),
            ):
                if use_quant and quant_transform is not None:
                    with quant_mod.apply_transform(quant_transform):
                        out = model(input_ids, position_ids=position_ids, use_cache=True)
                else:
                    out = model(input_ids, position_ids=position_ids, use_cache=True)
        return out

    try:
        # Warmup
        for _ in range(warmup):
            _forward_once()
            torch.cuda.synchronize()
            dist.barrier()

        times = []
        for _ in range(iters):
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.time()
            _forward_once()
            torch.cuda.synchronize()
            dist.barrier()
            dur = time.time() - t0
            times.append(dur)
    finally:
        if recomp_transform is not None:
            recomp_transform.cleanup()

    # Use the second measured run after warmup if available; else the last measured run
    if len(times) >= 2:
        chosen = times[1]
    else:
        chosen = times[-1]
    return chosen


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()

    # The script assumes one cp_size per launch (WORLD_SIZE == cp_size).
    # Validate that the current WORLD_SIZE fits at least one cp_size requested.
    if world not in args.cp_sizes:
        if rank == 0:
            print(f"[WARN] WORLD_SIZE={world} not in requested cp_sizes={args.cp_sizes}. "
                  f"Proceeding with cp_size={world} only.")
        args.cp_sizes = [world]

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if rank == 0:
        print(f"[SETUP] Loading model: {args.model_name_or_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # If methods == ["all"], expand default set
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

    keep_ratios_override = args.keep_ratios if args.keep_ratios else None

    # Build tasks list (rotation, method, seq_len)
    tasks: List[Tuple[str, str, int]] = []
    for rot in args.rotations:
        for m in methods:
            for slen in args.seq_lens:
                tasks.append((rot, m, slen))

    if rank == 0:
        print(f"[PLAN] tasks={len(tasks)} rotations={args.rotations} methods={methods} seq_lens={args.seq_lens} "
              f"cp_size={world} scaling={args.scaling_mode}")

    # Device mesh for current WORLD_SIZE
    mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
    cp_mesh = mesh["cp"]

    results = []
    # Track highest seq_len that OOMed per (rotation, method) to skip larger ones
    oom_cutoff = {}
    baseline_map = {}
    done_keys = set()
    # Track non-success status rows (OOM/skip/error) to avoid duplicates
    status_rows = set()

    # Prepare / resume CSV file (rank0)
    if rank == 0:
        out_path = args.csv_out
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            try:
                with open(out_path, "r", encoding="utf-8") as f:
                    rdr = csv.reader(f)
                    header = next(rdr, None)
                    for row in rdr:
                        if len(row) < 7:
                            continue
                        rot, meth, seq_s, cp_s, keep_s, scaling, time_s = row[:7]
                        try:
                            key = (rot, meth, int(seq_s), int(cp_s))
                        except Exception:
                            continue
                        done_keys.add(key)
                        if meth == "baseline":
                            # Only use numeric times for baselines
                            try:
                                baseline_map[(rot, int(seq_s), int(cp_s))] = float(time_s)
                            except Exception:
                                pass
                        # Track non-success rows to avoid duplicating (e.g., OOM, SKIP, ERROR)
                        if len(row) >= 7:
                            status = row[6]
                            if not status.replace(".", "", 1).isdigit():
                                status_rows.add(key)
            except Exception:
                pass
        else:
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "rotation", "method", "seq_len", "cp_size", "keep_ratio",
                    "scaling_mode", "time_s", "vs_baseline"
                ])

    # Broadcast resume info to all ranks
    obj = [list(done_keys), baseline_map, list(status_rows)]
    dist.broadcast_object_list(obj, src=0)
    done_keys = set(tuple(x) for x in obj[0])
    baseline_map = obj[1]
    status_rows = set(tuple(x) for x in obj[2])

    # Run tasks
    for rot, method, slen in tasks:
        # Skip if already completed (resume)
        key_done = (rot, method, slen, world)
        if key_done in done_keys:
            if rank == 0:
                print(f"[RESUME] Skip completed rot={rot} method={method} seq_len={slen}")
            continue

        # Skip if we already OOMed on a smaller seq_len for this rotation/method
        key_rm = (rot, method)
        if key_rm in oom_cutoff and slen >= oom_cutoff[key_rm]:
            if rank == 0:
                print(f"[SKIP-OOM] rot={rot} method={method} seq_len={slen} >= prev OOM {oom_cutoff[key_rm]}")
                if key_done not in done_keys and key_done not in status_rows:
                    with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            rot,
                            method,
                            slen,
                            world,
                            keep_ratio,
                            args.scaling_mode,
                            "SKIP-OOM",
                            "SKIP-OOM",
                        ])
                    done_keys.add(key_done)
                    status_rows.add(key_done)
            continue

        # Determine keep_ratio from method label
        keep_ratio = None
        if "evict" in method or method == "all_three":
            if "0.7" in method:
                keep_ratio = 0.7
            elif "0.8" in method:
                keep_ratio = 0.8
            # elif "0.9" in method:
            #     keep_ratio = 0.9
            elif method == "all_three":
                keep_ratio = 0.8
            if keep_ratios_override:
                # Use first override for all evict modes if provided
                keep_ratio = keep_ratios_override[0]

        if rank == 0:
            print(f"[RUN] rot={rot} method={method} seq_len={slen} keep_ratio={keep_ratio} "
                  f"scaling={args.scaling_mode}")
        try:
            chosen = run_one(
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
                warmup=args.warmup,
                iters=args.iters,
                rank=rank,
            )
        except RuntimeError as e:
            msg = str(e)
            is_oom = "out of memory" in msg.lower()
            if is_oom:
                if rank == 0:
                    print(f"[OOM] rot={rot} method={method} seq_len={slen} keep_ratio={keep_ratio} skipped due to OOM")
                # Record cutoff to skip larger seq_lens for this rotation+method
                prev = oom_cutoff.get(key_rm, None)
                if prev is None or slen < prev:
                    oom_cutoff[key_rm] = slen
                # Write OOM row if not already present
                if rank == 0 and key_done not in status_rows:
                    with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            rot,
                            method,
                            slen,
                            world,
                            keep_ratio,
                            args.scaling_mode,
                            "OOM",
                            "OOM",
                        ])
                    done_keys.add(key_done)
                    status_rows.add(key_done)
                # Skip this task and continue
                continue
            else:
                if rank == 0:
                    short_msg = msg.replace("\n", " ")[:120]
                    print(f"[ERROR] rot={rot} method={method} seq_len={slen} keep_ratio={keep_ratio} error={short_msg}")
                    if key_done not in status_rows:
                        with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                rot,
                                method,
                                slen,
                                world,
                                keep_ratio,
                                args.scaling_mode,
                                f"ERROR: {short_msg}",
                                f"ERROR: {short_msg}",
                            ])
                        done_keys.add(key_done)
                        status_rows.add(key_done)
                continue

        # Aggregate chosen run across ranks (mean)
        t = torch.tensor([chosen], device=device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        world = dist.get_world_size()
        mean_time = float(t.item() / world)

        if rank == 0:
            # Update baseline map if this is baseline
            key_base = (rot, slen, world)
            if method == "baseline":
                baseline_map[key_base] = mean_time

            def fmt_delta(avg_s, base):
                if base is None or base <= 0:
                    return ""
                pct = (avg_s - base) / base * 100.0
                sign = "-" if pct < 0 else "+"
                return f"{sign}{abs(pct):.1f}%"

            base_val = baseline_map.get(key_base)
            delta = fmt_delta(mean_time, base_val)

            print(f"[RESULT] rot={rot} method={method} seq_len={slen} "
                  f"keep_ratio={keep_ratio} scaling={args.scaling_mode} "
                  f"time_s={mean_time:.4f} (2nd run post-warmup if available) delta_vs_baseline={delta}")

            # Append row to CSV
            with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    rot,
                    method,
                    slen,
                    world,
                    keep_ratio,
                    args.scaling_mode,
                    f"{mean_time:.6f}",
                    delta,
                ])

    dist.destroy_process_group()


if __name__ == "__main__":
    main()


prefill_check.py

Lightweight CP-only prefill timing harness (no decode) for:
  rotations: allgather, alltoall
  methods: baseline, quant(local), evict (keep_ratio 0.7/0.8/0.9),
           recomp, quant-evict(local, keep_ratio=0.8),
           quant-recomp(local), evict-recomp(keep_ratio=0.8)
  cp sizes: 2, 4, 8 (configurable)
  seq lens: 4K, 8K, 16K, 32K, 64K, 128K (configurable)

Notes:
- This measures prefill latency only (no decode), similar to quant_dual_runner.
- Eviction is approximated by shortening the prompt to keep_ratio * seq_len
  (no eviction hooks needed).
- Quant uses per-shard local scaling (INT8).
- Recomputation uses recomputation_dual hooks to send hidden states instead of KV.
- All runs assume WORLD_SIZE == cp_size (TP is not used here).

Example:
  torchrun --standalone --nproc_per_node=4 \
    llm_cp_yh/llm_cp/utils/prefill_check.py \
    --model_name_or_path /path/to/model \
    --cp_sizes 2 4 8 \
    --seq_lens 4096 8192 \
    --rotations allgather alltoall
"""

import argparse
import math
import os
import time
import csv
from typing import List, Tuple

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import set_rotate_method, _cp_options
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_cp.utils import quant_dual as quant_mod
from llm_cp.utils import recomputation_dual as recomp_mod


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--rotations", type=str, nargs="+", default=["allgather", "alltoall"],
                   choices=["allgather", "alltoall"])
    p.add_argument("--cp_sizes", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--seq_lens", type=int, nargs="+",
                   default=[4096, 8192, 16384, 32768, 65536, 131072])
    p.add_argument("--methods", type=str, nargs="+", default=["all"],
                   help="all or subset of: baseline, quant, evict0.7, evict0.8, "
                        "recomp, quant_evict0.8, quant_recomp, evict_recomp0.8, all_three")
    p.add_argument("--scaling_mode", type=str, default="local", choices=["local", "global"])
    p.add_argument("--keep_ratios", type=float, nargs="*", default=None,
                   help="Override default keep ratios for evict modes; else use 0.7/0.8/0.9")
    p.add_argument("--prompt_token", type=str, default="Hello, world! ")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--iters", type=int, default=1)
    p.add_argument("--csv_out", type=str, default="prefill_results.csv",
                   help="Path to write aggregated CSV (rank0 only).")
    return p.parse_args()


def _build_prompt(tokenizer, target_len: int, token: str) -> Tuple[torch.Tensor, torch.Tensor]:
    # Build a prompt of (roughly) target_len tokens by repetition
    txt = (token * math.ceil(target_len / max(1, len(tokenizer.tokenize(token))))).strip()
    ids = tokenizer.encode(txt)
    ids = ids[:target_len]
    if len(ids) == 0:
        ids = tokenizer.encode("Hello")
    input_ids = torch.tensor(ids, dtype=torch.long)
    position_ids = torch.arange(0, input_ids.size(0), dtype=torch.long)
    return input_ids, position_ids


def _make_quant_transform(scaling_mode: str):
    if scaling_mode == "global":
        return quant_mod.make_kv_int8_transform_global()
    return quant_mod.make_kv_int8_transform_local()


def _setup_recomp(model, enable_hooks=True):
    rt = recomp_mod.make_recomputation_transform(model=model, enable_hooks=enable_hooks)
    rt.setup(model)
    return rt


def run_one(model, tokenizer, device, cp_mesh, method: str, rotation: str,
            seq_len: int, scaling_mode: str, prompt_token: str, keep_ratio: float | None,
            warmup: int, iters: int, rank: int):
    # Configure rotation
    set_rotate_method(rotation)
    _cp_options.enable_load_balance = True

    # Hard reset recomputation patches to ensure isolation across methods
    recomp_mod.cleanup_recomputation()

    # Effective length for eviction-style modes
    eff_len = int(seq_len * keep_ratio) if keep_ratio is not None else seq_len

    # Prepare transforms
    quant_transform = None
    recomp_transform = None
    use_quant = ("quant" in method) or (method == "all_three")
    use_recomp = ("recomp" in method) or (method == "all_three")
    if rank == 0:
        print(f"[CONFIG] rot={rotation} method={method} use_quant={use_quant} use_recomp={use_recomp} scaling={scaling_mode}")

    if use_quant:
        quant_transform = _make_quant_transform(scaling_mode)
    if use_recomp:
        recomp_transform = _setup_recomp(model, enable_hooks=True)
        # Sanity: confirm rotaters are patched
        try:
            from torch.distributed.tensor.experimental._attention import _AllToAllRotater, _AllGatherRotater
            patched = (
                hasattr(_AllToAllRotater, "_patched_for_recomputation")
                or hasattr(_AllGatherRotater, "_patched_for_recomputation")
            )
            if rank == 0 and not patched:
                print("[WARN] Recomp requested but rotater not patched.")
        except Exception:
            if rank == 0:
                print("[WARN] Could not verify recomp rotater patch status.")
    else:
        # Ensure any residual recomputation patches are removed for non-recomp paths
        recomp_mod.cleanup_recomputation()

    def _forward_once():
        input_ids_cpu, pos_cpu = _build_prompt(tokenizer, eff_len, prompt_token)
        input_ids = input_ids_cpu.unsqueeze(0).to(device)
        position_ids = pos_cpu.unsqueeze(0).to(device)

        # Ensure CP padding requirement: T % (cp_size*2) == 0
        cp_size = cp_mesh.mesh.shape[0]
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

        with torch.no_grad():
            with context_parallel(
                cp_mesh,
                buffers=(input_ids.contiguous(), position_ids.contiguous()),
                buffer_seq_dims=(1, 1),
            ):
                if use_quant and quant_transform is not None:
                    with quant_mod.apply_transform(quant_transform):
                        out = model(input_ids, position_ids=position_ids, use_cache=True)
                else:
                    out = model(input_ids, position_ids=position_ids, use_cache=True)
        return out

    try:
        # Warmup
        for _ in range(warmup):
            _forward_once()
            torch.cuda.synchronize()
            dist.barrier()

        times = []
        for _ in range(iters):
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.time()
            _forward_once()
            torch.cuda.synchronize()
            dist.barrier()
            dur = time.time() - t0
            times.append(dur)
    finally:
        if recomp_transform is not None:
            recomp_transform.cleanup()

    # Use the second measured run after warmup if available; else the last measured run
    if len(times) >= 2:
        chosen = times[1]
    else:
        chosen = times[-1]
    return chosen


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()

    # The script assumes one cp_size per launch (WORLD_SIZE == cp_size).
    # Validate that the current WORLD_SIZE fits at least one cp_size requested.
    if world not in args.cp_sizes:
        if rank == 0:
            print(f"[WARN] WORLD_SIZE={world} not in requested cp_sizes={args.cp_sizes}. "
                  f"Proceeding with cp_size={world} only.")
        args.cp_sizes = [world]

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if rank == 0:
        print(f"[SETUP] Loading model: {args.model_name_or_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # If methods == ["all"], expand default set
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

    keep_ratios_override = args.keep_ratios if args.keep_ratios else None

    # Build tasks list (rotation, method, seq_len)
    tasks: List[Tuple[str, str, int]] = []
    for rot in args.rotations:
        for m in methods:
            for slen in args.seq_lens:
                tasks.append((rot, m, slen))

    if rank == 0:
        print(f"[PLAN] tasks={len(tasks)} rotations={args.rotations} methods={methods} seq_lens={args.seq_lens} "
              f"cp_size={world} scaling={args.scaling_mode}")

    # Device mesh for current WORLD_SIZE
    mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
    cp_mesh = mesh["cp"]

    results = []
    # Track highest seq_len that OOMed per (rotation, method) to skip larger ones
    oom_cutoff = {}
    baseline_map = {}
    done_keys = set()
    # Track non-success status rows (OOM/skip/error) to avoid duplicates
    status_rows = set()

    # Prepare / resume CSV file (rank0)
    if rank == 0:
        out_path = args.csv_out
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            try:
                with open(out_path, "r", encoding="utf-8") as f:
                    rdr = csv.reader(f)
                    header = next(rdr, None)
                    for row in rdr:
                        if len(row) < 7:
                            continue
                        rot, meth, seq_s, cp_s, keep_s, scaling, time_s = row[:7]
                        try:
                            key = (rot, meth, int(seq_s), int(cp_s))
                        except Exception:
                            continue
                        done_keys.add(key)
                        if meth == "baseline":
                            # Only use numeric times for baselines
                            try:
                                baseline_map[(rot, int(seq_s), int(cp_s))] = float(time_s)
                            except Exception:
                                pass
                        # Track non-success rows to avoid duplicating (e.g., OOM, SKIP, ERROR)
                        if len(row) >= 7:
                            status = row[6]
                            if not status.replace(".", "", 1).isdigit():
                                status_rows.add(key)
            except Exception:
                pass
        else:
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "rotation", "method", "seq_len", "cp_size", "keep_ratio",
                    "scaling_mode", "time_s", "vs_baseline"
                ])

    # Broadcast resume info to all ranks
    obj = [list(done_keys), baseline_map, list(status_rows)]
    dist.broadcast_object_list(obj, src=0)
    done_keys = set(tuple(x) for x in obj[0])
    baseline_map = obj[1]
    status_rows = set(tuple(x) for x in obj[2])

    # Run tasks
    for rot, method, slen in tasks:
        # Skip if already completed (resume)
        key_done = (rot, method, slen, world)
        if key_done in done_keys:
            if rank == 0:
                print(f"[RESUME] Skip completed rot={rot} method={method} seq_len={slen}")
            continue

        # Skip if we already OOMed on a smaller seq_len for this rotation/method
        key_rm = (rot, method)
        if key_rm in oom_cutoff and slen >= oom_cutoff[key_rm]:
            if rank == 0:
                print(f"[SKIP-OOM] rot={rot} method={method} seq_len={slen} >= prev OOM {oom_cutoff[key_rm]}")
                if key_done not in done_keys and key_done not in status_rows:
                    with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            rot,
                            method,
                            slen,
                            world,
                            keep_ratio,
                            args.scaling_mode,
                            "SKIP-OOM",
                            "SKIP-OOM",
                        ])
                    done_keys.add(key_done)
                    status_rows.add(key_done)
            continue

        # Determine keep_ratio from method label
        keep_ratio = None
        if "evict" in method or method == "all_three":
            if "0.7" in method:
                keep_ratio = 0.7
            elif "0.8" in method:
                keep_ratio = 0.8
            # elif "0.9" in method:
            #     keep_ratio = 0.9
            elif method == "all_three":
                keep_ratio = 0.8
            if keep_ratios_override:
                # Use first override for all evict modes if provided
                keep_ratio = keep_ratios_override[0]

        if rank == 0:
            print(f"[RUN] rot={rot} method={method} seq_len={slen} keep_ratio={keep_ratio} "
                  f"scaling={args.scaling_mode}")
        try:
            chosen = run_one(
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
                warmup=args.warmup,
                iters=args.iters,
                rank=rank,
            )
        except RuntimeError as e:
            msg = str(e)
            is_oom = "out of memory" in msg.lower()
            if is_oom:
                if rank == 0:
                    print(f"[OOM] rot={rot} method={method} seq_len={slen} keep_ratio={keep_ratio} skipped due to OOM")
                # Record cutoff to skip larger seq_lens for this rotation+method
                prev = oom_cutoff.get(key_rm, None)
                if prev is None or slen < prev:
                    oom_cutoff[key_rm] = slen
                # Write OOM row if not already present
                if rank == 0 and key_done not in status_rows:
                    with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            rot,
                            method,
                            slen,
                            world,
                            keep_ratio,
                            args.scaling_mode,
                            "OOM",
                            "OOM",
                        ])
                    done_keys.add(key_done)
                    status_rows.add(key_done)
                # Skip this task and continue
                continue
            else:
                if rank == 0:
                    short_msg = msg.replace("\n", " ")[:120]
                    print(f"[ERROR] rot={rot} method={method} seq_len={slen} keep_ratio={keep_ratio} error={short_msg}")
                    if key_done not in status_rows:
                        with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                rot,
                                method,
                                slen,
                                world,
                                keep_ratio,
                                args.scaling_mode,
                                f"ERROR: {short_msg}",
                                f"ERROR: {short_msg}",
                            ])
                        done_keys.add(key_done)
                        status_rows.add(key_done)
                continue

        # Aggregate chosen run across ranks (mean)
        t = torch.tensor([chosen], device=device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        world = dist.get_world_size()
        mean_time = float(t.item() / world)

        if rank == 0:
            # Update baseline map if this is baseline
            key_base = (rot, slen, world)
            if method == "baseline":
                baseline_map[key_base] = mean_time

            def fmt_delta(avg_s, base):
                if base is None or base <= 0:
                    return ""
                pct = (avg_s - base) / base * 100.0
                sign = "-" if pct < 0 else "+"
                return f"{sign}{abs(pct):.1f}%"

            base_val = baseline_map.get(key_base)
            delta = fmt_delta(mean_time, base_val)

            print(f"[RESULT] rot={rot} method={method} seq_len={slen} "
                  f"keep_ratio={keep_ratio} scaling={args.scaling_mode} "
                  f"time_s={mean_time:.4f} (2nd run post-warmup if available) delta_vs_baseline={delta}")

            # Append row to CSV
            with open(args.csv_out, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    rot,
                    method,
                    slen,
                    world,
                    keep_ratio,
                    args.scaling_mode,
                    f"{mean_time:.6f}",
                    delta,
                ])

    dist.destroy_process_group()


if __name__ == "__main__":
    main()

