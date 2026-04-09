#!/usr/bin/env python3
"""
KnormPress / CURPress prefill latency test.

Reduces CP ring-communication payload by scoring each rank's local KV tokens
and sending only the top-(1 - compression_ratio) fraction around the ring.
The local step (i=0) always uses the full unmerged KV with is_causal=True;
only the buffer sent to remote ranks is pruned.

Select scorer via --scorer {knorm,cur}.
"""
import time, argparse, sys, os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.cuda.nvtx as nvtx

from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import _cp_options, set_rotate_method
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoModelForCausalLM

LLM_CP_ROOT = Path(__file__).resolve().parents[2] / "llm_cp_yh"
sys.path.insert(0, str(LLM_CP_ROOT))
PREFILL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PREFILL_ROOT))

from llm_cp.utils.press_dual import (
    KnormPressTransform,
    CURPressTransform,
    LagKVPressTransform,
)
from llm_cp.utils import fc as fcwrap
from ttft_utils import rotate_kv_cache_from_cp_to_tp

fcwrap.enable_comm_patch()


def run_prefill(
    seq_len,
    batch,
    model,
    device,
    cp_mesh,
    sdpa_backend,
    press_transform,
    warmup_count: int = 3,
    rotate_method: str = "allgather",
    prefill_only: bool = False,
):
    rank = dist.get_rank()
    cp_size = cp_mesh.mesh.shape[0]

    def _pad(input_ids, position_ids):
        B, T = input_ids.size()
        rem = T % (cp_size * 2)
        if rem != 0:
            pad = (cp_size * 2) - rem
            input_ids = torch.cat(
                [torch.zeros(B, pad, dtype=input_ids.dtype, device=device), input_ids], dim=1
            ).contiguous()
            position_ids = torch.cat(
                [torch.zeros(B, pad, dtype=position_ids.dtype, device=device),
                 position_ids + pad], dim=1
            ).contiguous()
        return input_ids, position_ids

    def _decode_inputs(input_ids, position_ids):
        return input_ids[:, -1:].contiguous(), (position_ids[:, -1:] + 1).contiguous()

    # Warmup
    for i in range(warmup_count):
        iw = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
        pw = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
        iw, pw = _pad(iw, pw)
        with torch.no_grad():
            with sdpa_kernel(sdpa_backend):
                with context_parallel(cp_mesh, buffers=(iw, pw), buffer_seq_dims=(1, 1)):
                    _ = model(iw, position_ids=pw, use_cache=True)
        dist.barrier()
        if rank == 0:
            print(f"Warmup {i+1}/{warmup_count} completed")

    # Timed run
    dist.barrier()
    input_ids = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
    position_ids = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
    input_ids, position_ids = _pad(input_ids, position_ids)

    if rank == 0:
        print(f"Starting timed prefill: seq_len={input_ids.size(1)}, batch={batch}")

    nvtx.range_push("TTFT_E2E")
    ttft_start = time.perf_counter()

    nvtx.range_push("PREFILL_E2E")
    prefill_start = time.perf_counter()
    with torch.no_grad():
        with sdpa_kernel(sdpa_backend):
            with context_parallel(cp_mesh, buffers=(input_ids, position_ids), buffer_seq_dims=(1, 1)):
                nvtx.range_push("PREFILL_FWD")
                outputs = model(input_ids, position_ids=position_ids, use_cache=True)
                nvtx.range_pop()
    prefill_end = time.perf_counter()
    nvtx.range_pop()

    if prefill_only:
        dist.barrier()
        ttft_end = time.perf_counter()
        nvtx.range_pop()
        prefill_ms = (prefill_end - prefill_start) * 1000
        if rank == 0:
            print(f"Prefill completed in {prefill_ms:.2f} ms")
            print("Prefill-only mode: skipped CP->TP rotation and decode")
        return prefill_ms, prefill_ms, 0.0

    # Suspend press during decode (decode uses standard TP KV, not CP ring)
    press_transform.suspend_for_decode()

    rotated_past = rotate_kv_cache_from_cp_to_tp(
        outputs.past_key_values, cp_mesh, method=rotate_method,
        seq_len=input_ids.size(1),
    )
    dec_in, dec_pos = _decode_inputs(input_ids, position_ids)

    decode_start = time.perf_counter()
    with torch.no_grad():
        with sdpa_kernel(sdpa_backend):
            nvtx.range_push("DECODE_FWD")
            _ = model(dec_in, position_ids=dec_pos,
                      past_key_values=rotated_past, use_cache=True)
            nvtx.range_pop()
    decode_end = time.perf_counter()

    dist.barrier()
    ttft_end = time.perf_counter()
    nvtx.range_pop()

    prefill_ms = (prefill_end - prefill_start) * 1000
    decode_ms = (decode_end - decode_start) * 1000
    ttft_ms = (ttft_end - ttft_start) * 1000

    if rank == 0:
        print(f"Prefill completed in {prefill_ms:.2f} ms")
        print(f"First token (decode) in {decode_ms:.2f} ms")
        print(f"TTFT (prefill+first token) {ttft_ms:.2f} ms")

    return prefill_ms, ttft_ms, decode_ms


def parse_args():
    p = argparse.ArgumentParser(description="KnormPress / CURPress CP prefill benchmark")
    default_prefill_only = os.environ.get("PREFILL_ONLY", "0") == "1"
    p.add_argument("--repo", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--seq_len", type=int, required=True)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--scorer", default="knorm", choices=["knorm", "cur", "lagkv"],
                   help="Scoring method: 'knorm' (key L2 norm), 'cur' (CUR leverage scores), or 'lagkv' (lag-relative information)")
    p.add_argument("--compression_ratio", type=float, default=0.5,
                   help="Fraction of KV tokens to drop per ring step (default 0.5 = keep 50%%)")
    # CURPress options
    p.add_argument("--num_sinks", type=int, default=4,
                   help="[CUR] Number of initial attention-sink tokens to always keep")
    p.add_argument("--leverage_type", default="kv_product",
                   choices=["key", "value", "kv_avg", "kv_product"],
                   help="[CUR] Which leverage score to use")
    p.add_argument("--no_local_approx", action="store_true",
                   help="[CUR] Disable local-window normalization of leverage scores")
    p.add_argument("--local_window_size", type=int, default=16,
                   help="[CUR] Window size for local leverage score normalization")
    p.add_argument("--use_random_leverage", action="store_true",
                   help="[CUR] Project KV via random matrix before scoring")
    # LagKVPress options
    p.add_argument("--lagkv_n_sink", type=int, default=64,
                   help="[LagKV] Number of initial sink tokens to always keep (default 64)")
    p.add_argument("--lagkv_lag_size", type=int, default=128,
                   help="[LagKV] Partition size for lag-relative scoring (default 128)")
    lb_group = p.add_mutually_exclusive_group()
    lb_group.add_argument("--load_balance", dest="load_balance", action="store_true")
    lb_group.add_argument("--no-load_balance", dest="load_balance", action="store_false")
    p.set_defaults(load_balance=True)
    p.add_argument("--rotate", default="allgather", choices=["allgather", "alltoall"])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--prefill_only", action="store_true", default=default_prefill_only)
    p.add_argument("--output", default=None)
    return p.parse_args()


def main():
    args = parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)

    set_rotate_method(args.rotate)

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    if rank == 0:
        print("=" * 80)
        label = {"knorm": "KNORM", "cur": "CUR", "lagkv": "LAGKV"}.get(args.scorer, args.scorer.upper())
        print(f"{label}PRESS CP PREFILL LATENCY TEST")
        print("=" * 80)
        print(f"Model             : {args.repo}")
        print(f"Seq length        : {args.seq_len}")
        print(f"Batch size        : {args.batch}")
        print(f"CP size           : {world}")
        print(f"Scorer            : {args.scorer}")
        print(f"Compression ratio : {args.compression_ratio:.3f}  (keep {100*(1-args.compression_ratio):.0f}%)")
        if args.scorer == "cur":
            print(f"  leverage_type   : {args.leverage_type}")
            print(f"  num_sinks       : {args.num_sinks}")
            print(f"  local_approx    : {not args.no_local_approx} (window={args.local_window_size})")
            print(f"  random_leverage : {args.use_random_leverage}")
        if args.scorer == "lagkv":
            print(f"  n_sink          : {args.lagkv_n_sink}")
            print(f"  lag_size        : {args.lagkv_lag_size}")
        print(f"Load balance      : {'ON' if args.load_balance else 'OFF'}")
        print(f"Rotate method     : {args.rotate}")
        print(f"Warmup            : {args.warmup}")
        print(f"Prefill only      : {'ON' if args.prefill_only else 'OFF'}")
        print("=" * 80)

    if rank == 0:
        print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.repo, torch_dtype=dtype, device_map=None
    ).to(device).eval()

    # Build and activate the press transform
    preserve_lb = args.load_balance  # only meaningful when load_balance is on
    if args.scorer == "knorm":
        transform = KnormPressTransform(
            compression_ratio=args.compression_ratio,
            preserve_load_balance_chunks=preserve_lb,
        )
    elif args.scorer == "cur":
        transform = CURPressTransform(
            compression_ratio=args.compression_ratio,
            preserve_load_balance_chunks=preserve_lb,
            num_sinks=args.num_sinks,
            leverage_type=args.leverage_type,
            use_local_approximation=not args.no_local_approx,
            local_window_size=args.local_window_size,
            use_random_leverage=args.use_random_leverage,
        )
    else:  # lagkv
        transform = LagKVPressTransform(
            compression_ratio=args.compression_ratio,
            preserve_load_balance_chunks=preserve_lb,
            n_sink=args.lagkv_n_sink,
            lag_size=args.lagkv_lag_size,
        )
    transform.setup()

    cp_mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
    _cp_options.enable_load_balance = args.load_balance

    sdpa_backend = SDPBackend.FLASH_ATTENTION

    prefill_ms, ttft_ms, decode_ms = run_prefill(
        args.seq_len, args.batch, model, device, cp_mesh, sdpa_backend,
        transform, args.warmup, args.rotate, args.prefill_only,
    )

    transform.cleanup()

    if rank == 0 and args.output:
        import json
        result = {
            "method": f"{args.scorer}_press",
            "scorer": args.scorer,
            "model": args.repo,
            "compression_ratio": args.compression_ratio,
            "seq_len": args.seq_len,
            "batch": args.batch,
            "cp_size": world,
            "prefill_latency_ms": prefill_ms,
            "decode_latency_ms": decode_ms,
            "ttft_ms": ttft_ms,
            "rotate_method": args.rotate,
            "load_balance": args.load_balance,
            "prefill_only": args.prefill_only,
        }
        if args.scorer == "cur":
            result.update({
                "leverage_type": args.leverage_type,
                "num_sinks": args.num_sinks,
                "use_local_approximation": not args.no_local_approx,
                "local_window_size": args.local_window_size,
                "use_random_leverage": args.use_random_leverage,
            })
        if args.scorer == "lagkv":
            result.update({
                "lagkv_n_sink": args.lagkv_n_sink,
                "lagkv_lag_size": args.lagkv_lag_size,
            })
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {args.output}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
