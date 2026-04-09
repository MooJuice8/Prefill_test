#!/usr/bin/env python3
"""
KV Eviction prefill latency test
Tests different keep ratios (0.7, 0.8, 0.9, 0.95)
"""
import time, argparse, sys, os, math
from pathlib import Path

import torch
import torch.distributed as dist
import torch.cuda.nvtx as nvtx

from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import _cp_options, set_rotate_method
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoModelForCausalLM

# Add llm_cp repository to path (sibling of cp_huggingface)
LLM_CP_ROOT = Path(__file__).resolve().parents[2] / "llm_cp_yh"
sys.path.insert(0, str(LLM_CP_ROOT))
PREFILL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PREFILL_ROOT))

from llm_cp.utils import eviction
from llm_cp.utils import fc as fcwrap
from ttft_utils import rotate_kv_cache_from_cp_to_tp

# Enable communication patching
fcwrap.enable_comm_patch()

# Note: All metrics (latency, comm load, overlap) are extracted from NSys profiling

# Default eviction parameters
DEFAULT_EVICT_ANCHOR_TOKENS = 128

def compute_truncated_input(input_ids, position_ids, keep_ratio, anchor_tokens=128, min_keep=64):
    """Truncate input to anchor + window tokens before CP sharding."""
    T = input_ids.size(1)  # Original input length
    
    # Compute target total tokens to keep: keep_ratio * input_length
    target_total_keep = max(min_keep, int(round(T * keep_ratio)))
    target_total_keep = min(target_total_keep, T)  # Can't keep more than we have
    
    # Keep A fixed (anchors), adjust W to satisfy: A + W = target_total_keep
    A = min(anchor_tokens, target_total_keep)  # A cannot exceed target_total_keep
    W = max(0, target_total_keep - A)  # W is adjusted to make A+W = target_total_keep
    
    # Truncate if needed
    if T > target_total_keep:
        # Keep first A tokens (anchors) + last W tokens (window)
        anchor_slice = input_ids[:, :A]
        window_slice = input_ids[:, -W:] if W > 0 else anchor_slice[:, :0]
        
        input_ids_truncated = torch.cat([anchor_slice, window_slice], dim=1)
        
        # Same for position_ids
        anchor_pos = position_ids[:, :A]
        window_pos = position_ids[:, -W:] if W > 0 else anchor_pos[:, :0]
        position_ids_truncated = torch.cat([anchor_pos, window_pos], dim=1)
        
        return input_ids_truncated, position_ids_truncated, A, W
    else:
        # No truncation needed
        return input_ids, position_ids, A, W

def run_prefill(
    seq_len,
    batch,
    model,
    device,
    cp_mesh,
    sdpa_backend,
    keep_ratio,
    warmup_count: int = 3,
    rotate_method: str = "allgather",
    prefill_only: bool = False,
):
    """Run a single prefill pass with eviction."""
    rank = dist.get_rank()
    world = dist.get_world_size()

    def _make_decode_inputs(input_ids, position_ids):
        """Prepare inputs for single-token decode using cached KV."""
        decode_input_ids = input_ids[:, -1:].contiguous()
        decode_position_ids = position_ids[:, -1:].contiguous() + 1
        return decode_input_ids, decode_position_ids

    # Warmup runs
    if warmup_count > 0:
        for i in range(warmup_count):
            input_ids_w = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
            position_ids_w = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
            
            # Apply input truncation
            input_ids_w, position_ids_w, _, _ = compute_truncated_input(
                input_ids_w, position_ids_w, keep_ratio
            )
            
            # Pad to CP size * 2 if needed
            cp_size = cp_mesh.mesh.shape[0]
            B, T = input_ids_w.size()
            rem = T % (cp_size * 2)
            if rem != 0:
                pad_left = (cp_size * 2) - rem
                pad_id = 0  # Use 0 as pad token
                
                pad_ids = torch.full((B, pad_left), pad_id, dtype=input_ids_w.dtype, device=device)
                pad_pos = torch.zeros((B, pad_left), dtype=position_ids_w.dtype, device=device)
                
                input_ids_w = torch.cat([pad_ids, input_ids_w], dim=1).contiguous()
                position_ids_w = torch.cat([pad_pos, position_ids_w + pad_left], dim=1).contiguous()
            
            with torch.no_grad():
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
    
    nvtx.range_push("EVICT_PREPROCESS")
    # Apply input truncation
    input_ids_trunc, position_ids_trunc, A, W = compute_truncated_input(
        input_ids, position_ids, keep_ratio
    )
    
    if rank == 0:
        print(f"Input truncated: {seq_len} -> {input_ids_trunc.size(1)} tokens (A={A}, W={W})")
    
    # Pad to CP size * 2 if needed
    cp_size = cp_mesh.mesh.shape[0]
    B, T = input_ids_trunc.size()
    rem = T % (cp_size * 2)
    if rem != 0:
        pad_left = (cp_size * 2) - rem
        pad_id = 0
        
        pad_ids = torch.full((B, pad_left), pad_id, dtype=input_ids_trunc.dtype, device=device)
        pad_pos = torch.zeros((B, pad_left), dtype=position_ids_trunc.dtype, device=device)
        
        input_ids_trunc = torch.cat([pad_ids, input_ids_trunc], dim=1).contiguous()
        position_ids_trunc = torch.cat([pad_pos, position_ids_trunc + pad_left], dim=1).contiguous()
    nvtx.range_pop()

    if rank == 0:
        print(f"Starting timed prefill: seq_len={input_ids_trunc.size(1)}, batch={batch}")
    
    nvtx.range_push("TTFT_E2E")
    ttft_start = time.perf_counter()

    nvtx.range_push("PREFILL_E2E")
    prefill_start = time.perf_counter()
    
    with torch.no_grad():
        with sdpa_kernel(sdpa_backend):
            with context_parallel(cp_mesh, buffers=(input_ids_trunc, position_ids_trunc), buffer_seq_dims=(1, 1)):
                nvtx.range_push("PREFILL_FWD")
                outputs = model(input_ids_trunc, position_ids=position_ids_trunc, use_cache=True)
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
            print(f"Input reduction: {(1 - input_ids_trunc.size(1)/seq_len)*100:.1f}%")
            print(f"All metrics (comm load, overlap) will be extracted from NSys profiling")

        return prefill_ms, ttft_ms, decode_ms

    rotated_past = rotate_kv_cache_from_cp_to_tp(
        outputs.past_key_values, cp_mesh, method=rotate_method, seq_len=input_ids_trunc.size(1)
    )
    decode_input_ids, decode_position_ids = _make_decode_inputs(input_ids_trunc, position_ids_trunc)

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
        print(f"Input reduction: {(1 - input_ids_trunc.size(1)/seq_len)*100:.1f}%")
        print(f"All metrics (comm load, overlap) will be extracted from NSys profiling")
    
    return prefill_ms, ttft_ms, decode_ms

def parse_args():
    p = argparse.ArgumentParser()
    default_prefill_only = os.environ.get("PREFILL_ONLY", "0") == "1"
    p.add_argument("--repo", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--seq_len", type=int, required=True, help="Sequence length to test")
    p.add_argument("--batch", type=int, default=1, help="Batch size")
    p.add_argument("--keep_ratio", type=float, required=True, 
                   help="Keep ratio (0.7 = keep 70%, evict 30%)")
    p.add_argument("--anchor_tokens", type=int, default=128, 
                   help="Number of anchor tokens to preserve")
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
    
    # dtype
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    if rank == 0:
        print("="*80)
        print(f"EVICTION PREFILL LATENCY TEST")
        print("="*80)
        print(f"Model: {args.repo}")
        print(f"Sequence Length: {args.seq_len}")
        print(f"Batch Size: {args.batch}")
        print(f"CP Size: {world}")
        print(f"Keep Ratio: {args.keep_ratio}")
        print(f"Anchor Tokens: {args.anchor_tokens}")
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

    # Setup eviction config (though we handle truncation manually)
    eviction.enable_eviction(
        anchor_tokens=args.anchor_tokens,
        min_keep=64,
    )
    
    if rank == 0:
        print(f"✓ Eviction config ready (input-level truncation)")

    # CP mesh + load balance option
    cp_mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
    _cp_options.enable_load_balance = args.load_balance

    sdpa_backend = SDPBackend.FLASH_ATTENTION
    
    # Run prefill test
    prefill_ms, ttft_ms, decode_ms = run_prefill(
        args.seq_len, args.batch, model, device, cp_mesh, sdpa_backend,
        args.keep_ratio, args.warmup, args.rotate, args.prefill_only
    )
    
    # Save results (only latency - other metrics from NSys)
    if rank == 0 and args.output:
        import json
        result = {
            'method': 'eviction',
            'model': args.repo,
            'keep_ratio': args.keep_ratio,
            'seq_len': args.seq_len,
            'batch': args.batch,
            'cp_size': world,
            'prefill_latency_ms': prefill_ms,
            'decode_latency_ms': decode_ms,
            'ttft_ms': ttft_ms,
            'rotate_method': args.rotate,
            'load_balance': args.load_balance,
            'prefill_only': args.prefill_only,
            'anchor_tokens': args.anchor_tokens,
            'note': 'Comm load and overlap metrics extracted from NSys profiling'
        }
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {args.output}")
        print(f"Note: Run extract_all_metrics.py on SQLite DB for complete metrics")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
