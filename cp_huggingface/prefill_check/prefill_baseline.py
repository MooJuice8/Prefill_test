#!/usr/bin/env python3
"""
Baseline prefill latency test (no optimizations)
Tests both with and without load balancing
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
from transformers import AutoModelForCausalLM, AutoTokenizer

PREFILL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PREFILL_ROOT))
from ttft_utils import rotate_kv_cache_from_cp_to_tp

_BASELINE_RING_LOG_ENABLED = False
_ORIGINAL_RING_ATTENTION = None


def _resolve_process_group(group):
    try:
        from torch.distributed.device_mesh import DeviceMesh

        if isinstance(group, DeviceMesh):
            return group.get_group()
    except Exception:
        pass
    return group


def _baseline_ring_logging_enabled() -> bool:
    return os.environ.get("BASELINE_LOG_RING_QKV", "0") == "1" or os.environ.get("LONGBENCH_LOG_RING_QKV", "0") == "1"


def enable_baseline_ring_qkv_logging() -> None:
    """Log Q/K/V head counts at ring-attention entry (before ring send)."""
    global _BASELINE_RING_LOG_ENABLED, _ORIGINAL_RING_ATTENTION
    if _BASELINE_RING_LOG_ENABLED or not _baseline_ring_logging_enabled():
        return
    try:
        import torch.distributed.tensor.experimental._attention as attention_module

        if _ORIGINAL_RING_ATTENTION is None:
            _ORIGINAL_RING_ATTENTION = attention_module._templated_ring_attention

        def logged_ring_attention(group, seq_dim, op, query, key, value, is_causal=False, **kwargs):
            pg = _resolve_process_group(group)
            cp_rank = dist.get_rank(pg)
            cp_world = dist.get_world_size(pg)
            global_rank = dist.get_rank()
            q_heads = query.size(1) if query.dim() >= 2 else None
            kv_heads = key.size(1) if key.dim() >= 2 else None
            q_shape = tuple(query.shape)
            k_shape = tuple(key.shape)
            v_shape = tuple(value.shape)
            print(
                f"[BASELINE-RING-QKV] global_rank={global_rank} cp_rank={cp_rank}/{cp_world} "
                f"q={q_shape} k={k_shape} v={v_shape} q_heads={q_heads} kv_heads={kv_heads}",
                flush=True,
            )
            return _ORIGINAL_RING_ATTENTION(group, seq_dim, op, query, key, value, is_causal, **kwargs)

        attention_module._templated_ring_attention = logged_ring_attention
        _BASELINE_RING_LOG_ENABLED = True
    except Exception as exc:
        if dist.is_initialized():
            rank = dist.get_rank()
        else:
            rank = -1
        if rank in (-1, 0):
            print(f"[BASELINE-RING-QKV-WARN] failed to enable logging: {exc}", flush=True)

def run_prefill(
    seq_len,
    batch,
    model,
    device,
    cp_mesh,
    sdpa_backend,
    warmup_count: int = 3,
    tokenizer=None,
    rotate_method: str = "allgather",
    prefill_only: bool = False,
):
    """Run a single prefill pass."""
    rank = dist.get_rank()
    world = dist.get_world_size()
    # CP size equals world size in context parallelism
    cp_size = world

    def _pad_to_cp_requirement(input_ids, position_ids):
        """Pad sequence to meet CP requirement: T % (cp_size * 2) == 0"""
        B, T = input_ids.size()
        rem = T % (cp_size * 2)
        if rem != 0:
            pad_left = (cp_size * 2) - rem
            # Use pad_token_id if available, otherwise use a default token ID
            pad_id = 0  # Default padding token ID
            if tokenizer is not None:
                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
            
            pad_ids = torch.full((B, pad_left), pad_id, dtype=input_ids.dtype, device=device)
            pad_pos = torch.zeros((B, pad_left), dtype=position_ids.dtype, device=device)
            # Offset real positions so padding positions (0..pad_left-1) don't overlap
            position_ids = position_ids + pad_left
            input_ids = torch.cat([pad_ids, input_ids], dim=1).contiguous()
            position_ids = torch.cat([pad_pos, position_ids], dim=1).contiguous()
            if rank == 0:
                print(f"Padded sequence: {T} -> {T + pad_left} tokens (cp_size={cp_size}, requirement={cp_size * 2})")
        return input_ids, position_ids

    def _make_decode_inputs(input_ids, position_ids):
        """Prepare inputs for single-token decode using cached KV."""
        decode_input_ids = input_ids[:, -1:].contiguous()
        decode_position_ids = position_ids[:, -1:].contiguous() + 1
        return decode_input_ids, decode_position_ids

    # Warmup runs
    if warmup_count > 0:
        input_ids_w = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
        position_ids_w = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
        input_ids_w, position_ids_w = _pad_to_cp_requirement(input_ids_w, position_ids_w)
        with torch.no_grad():
            for i in range(warmup_count):
                with sdpa_kernel(sdpa_backend):
                    with context_parallel(cp_mesh, buffers=(input_ids_w, position_ids_w), buffer_seq_dims=(1, 1)):
                        _ = model(input_ids_w, position_ids=position_ids_w, use_cache=True)
                dist.barrier()
                if rank == 0:
                    print(f"Warmup {i+1}/{warmup_count} completed")

    # Timed prefill execution
    dist.barrier()
    
    input_ids = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
    position_ids = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
    input_ids, position_ids = _pad_to_cp_requirement(input_ids, position_ids)

    if rank == 0:
        print(f"Starting timed prefill: seq_len={seq_len}, batch={batch}")
    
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
        decode_ms = 0.0
        ttft_ms = prefill_ms

        if rank == 0:
            print(f"Prefill completed in {prefill_ms:.2f} ms")
            print("Prefill-only mode: skipped CP->TP KV rotation and decode")

        return prefill_ms, ttft_ms, decode_ms

    rotated_past = rotate_kv_cache_from_cp_to_tp(
        outputs.past_key_values, cp_mesh, method=rotate_method, seq_len=input_ids.size(1)
    )
    decode_input_ids, decode_position_ids = _make_decode_inputs(input_ids, position_ids)

    decode_start = time.perf_counter()
    with torch.no_grad():
        with sdpa_kernel(sdpa_backend):
            nvtx.range_push("DECODE_FWD")
            _ = model(
                decode_input_ids,
                position_ids=decode_position_ids,
                past_key_values=rotated_past,
                use_cache=True,
            )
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
    p = argparse.ArgumentParser()
    default_prefill_only = os.environ.get("PREFILL_ONLY", "0") == "1"
    p.add_argument("--repo", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--seq_len", type=int, required=True, help="Sequence length to test")
    p.add_argument("--batch", type=int, default=1, help="Batch size")
    lb_group = p.add_mutually_exclusive_group()
    lb_group.add_argument("--load_balance", dest="load_balance", action="store_true", help="Enable load balancing")
    lb_group.add_argument("--no-load_balance", dest="load_balance", action="store_false", help="Disable load balancing")
    p.set_defaults(load_balance=True)
    p.add_argument("--rotate", type=str, default="allgather", choices=["allgather", "alltoall"])
    p.add_argument("--warmup", type=int, default=3, help="Number of warmup passes")
    p.add_argument("--prefill_only", action="store_true", default=default_prefill_only,
                   help="Skip decode/TTFT path and measure prefill only")
    p.add_argument("--output", type=str, default=None, help="Output file for results")
    return p.parse_args()

def main():
    args = parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    
    set_rotate_method(args.rotate)
    enable_baseline_ring_qkv_logging()
    
    # dtype
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    if rank == 0:
        print("="*80)
        print(f"BASELINE PREFILL LATENCY TEST")
        print("="*80)
        print(f"Model: {args.repo}")
        print(f"Sequence Length: {args.seq_len}")
        print(f"Batch Size: {args.batch}")
        print(f"CP Size: {world}")
        print(f"Load Balance: {'ON' if args.load_balance else 'OFF'}")
        print(f"Rotate Method: {args.rotate}")
        print(f"Warmup: {args.warmup}")
        print(f"Prefill Only: {'ON' if args.prefill_only else 'OFF'}")
        print("="*80)

    # Load model
    if rank == 0:
        print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.repo,
        torch_dtype=dtype,
        device_map=None
    ).to(device).eval()
    
    # Load tokenizer for padding token ID
    tokenizer_kwargs = {"trust_remote_code": True}
    if args.repo == "NousResearch/Yarn-Llama-2-7b-128k":
        tokenizer_kwargs["use_fast"] = False
    tokenizer = AutoTokenizer.from_pretrained(args.repo, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token

    # CP mesh + load balance option
    cp_mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
    _cp_options.enable_load_balance = args.load_balance

    sdpa_backend = SDPBackend.FLASH_ATTENTION
    
    # Run prefill test
    prefill_ms, ttft_ms, decode_ms = run_prefill(
        args.seq_len, args.batch, model, device, cp_mesh, sdpa_backend, args.warmup, tokenizer, args.rotate, args.prefill_only
    )
    
    # Save results
    if rank == 0 and args.output:
        import json
        result = {
            'method': 'baseline',
            'model': args.repo,
            'load_balance': args.load_balance,
            'seq_len': args.seq_len,
            'batch': args.batch,
            'cp_size': world,
            'prefill_latency_ms': prefill_ms,
            'decode_latency_ms': decode_ms,
            'ttft_ms': ttft_ms,
            'rotate_method': args.rotate,
            'prefill_only': args.prefill_only,
        }
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {args.output}")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
