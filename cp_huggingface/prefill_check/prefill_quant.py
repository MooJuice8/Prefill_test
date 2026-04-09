#!/usr/bin/env python3
"""
INT8 Quantization prefill latency test
Tests both global and local scaling modes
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

# Add llm_cp repository to path (sibling of cp_huggingface)
LLM_CP_ROOT = Path(__file__).resolve().parents[2] / "llm_cp_yh"
sys.path.insert(0, str(LLM_CP_ROOT))
PREFILL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PREFILL_ROOT))

from llm_cp.utils import quant_dual as quant
from llm_cp.utils import comm_metrics as cm
from llm_cp.utils import fc as fcwrap
from llm_cp.utils import quant_ring_alltoall
from ttft_utils import rotate_kv_cache_from_cp_to_tp

# Enable communication patching
fcwrap.enable_comm_patch()

# Note: All metrics (latency, comm load, overlap) are extracted from NSys profiling
# No need for in-script comm_metrics

def run_prefill(
    seq_len,
    batch,
    model,
    device,
    cp_mesh,
    sdpa_backend,
    quant_transform,
    warmup_count: int = 3,
    tokenizer=None,
    rotate_method: str = "allgather",
    prefill_only: bool = False,
):
    """Run a single prefill pass with quantization."""
    rank = dist.get_rank()
    world = dist.get_world_size()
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
                        nvtx.range_push("QUANT_SCOPE")
                        with quant.apply_transform(quant_transform):
                            with cm.kv_phase():
                                _ = model(input_ids_w, position_ids=position_ids_w, use_cache=True)
                        nvtx.range_pop()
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
                nvtx.range_push("QUANT_SCOPE")
                with quant.apply_transform(quant_transform):
                    nvtx.range_push("PREFILL_FWD")
                    with cm.kv_phase():
                        outputs = model(input_ids, position_ids=position_ids, use_cache=True)
                    nvtx.range_pop()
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
            print(f"All metrics (comm load, overlap) will be extracted from NSys profiling")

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
        print(f"All metrics (comm load, overlap) will be extracted from NSys profiling")
    
    return prefill_ms, ttft_ms, decode_ms

def parse_args():
    p = argparse.ArgumentParser()
    default_prefill_only = os.environ.get("PREFILL_ONLY", "0") == "1"
    p.add_argument("--repo", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--seq_len", type=int, required=True, help="Sequence length to test")
    p.add_argument("--batch", type=int, default=1, help="Batch size")
    p.add_argument("--scaling_mode", type=str, required=True, choices=["global", "local"], 
                   help="Quantization scaling mode")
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
        print(f"QUANTIZATION PREFILL LATENCY TEST")
        print("="*80)
        print(f"Model: {args.repo}")
        print(f"Sequence Length: {args.seq_len}")
        print(f"Batch Size: {args.batch}")
        print(f"CP Size: {world}")
        print(f"Scaling Mode: {args.scaling_mode.upper()}")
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

    # Setup quantization transform
    if args.scaling_mode == "global":
        quant_transform = quant.make_kv_int8_transform_global()
    else:
        quant_transform = quant.make_kv_int8_transform_local()
    
    # For alltoall rotation, patch the rotater for quant ring
    if args.rotate == "alltoall":
        quant_ring_alltoall.patch_alltoall_rotater_for_quant_ring(scaling_mode=args.scaling_mode)
        if rank == 0:
            print(f"✓ Patched alltoall rotater for quant ring (scaling_mode={args.scaling_mode})")
    
    if rank == 0:
        print(f"✓ Quantization transform ready (scaling_mode={args.scaling_mode}, rotate={args.rotate})")

    # CP mesh + load balance option
    cp_mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
    _cp_options.enable_load_balance = args.load_balance

    sdpa_backend = SDPBackend.FLASH_ATTENTION
    
    # Run prefill test
    prefill_ms, ttft_ms, decode_ms = run_prefill(
        args.seq_len, args.batch, model, device, cp_mesh, sdpa_backend, quant_transform, args.warmup, tokenizer, args.rotate, args.prefill_only
    )
    
    # Cleanup: unpatch alltoall rotater if needed
    if args.rotate == "alltoall":
        try:
            quant_ring_alltoall.unpatch_alltoall_rotater_for_quant_ring()
            if rank == 0:
                print("✓ Unpatched alltoall rotater")
        except Exception:
            pass
    
    # Save results (only latency - other metrics from NSys)
    if rank == 0 and args.output:
        import json
        result = {
            'method': 'quant',
            'model': args.repo,
            'scaling_mode': args.scaling_mode,
            'seq_len': args.seq_len,
            'batch': args.batch,
            'cp_size': world,
            'prefill_latency_ms': prefill_ms,
            'decode_latency_ms': decode_ms,
            'ttft_ms': ttft_ms,
            'rotate_method': args.rotate,
            'load_balance': args.load_balance,
            'prefill_only': args.prefill_only,
            'note': 'Comm load and overlap metrics extracted from NSys profiling'
        }
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {args.output}")
        print(f"Note: Run extract_all_metrics.py on SQLite DB for complete metrics")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
