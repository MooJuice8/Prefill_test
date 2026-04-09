#!/usr/bin/env python3
"""
Hybrid optimization prefill latency test
Tests 4 hybrid methods combining quant, evict, and recomp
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

from llm_cp.utils import hybrid_dual as hybrid
from llm_cp.utils import fc as fcwrap
from llm_cp.utils import quant_ring_alltoall
from llm_cp.utils import comm_metrics as cm
from ttft_utils import rotate_kv_cache_from_cp_to_tp

# Enable communication patching
fcwrap.enable_comm_patch()

# Note: All metrics (latency, comm load, overlap) are extracted from NSys profiling

# Default eviction parameters for hybrid methods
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

def run_prefill_hybrid(
    seq_len, batch, model, device, cp_mesh, sdpa_backend, 
    hybrid_method, keep_ratio, scaling_mode, warmup_count: int = 3,
    quant_transform=None, hybrid_transform=None, rotate_method: str = "allgather",
    prefill_only: bool = False,
):
    """Run a single prefill pass with hybrid optimization."""
    rank = dist.get_rank()
    world = dist.get_world_size()
    
    needs_truncation = hybrid_method in ["quant-evict", "evict-recomp", "all-three"]
    uses_quantization_context = hybrid_method == "quant-evict"
    uses_recomp_hooks = hybrid_method in ["quant-recomp", "evict-recomp", "all-three"]

    def _make_decode_inputs(input_ids, position_ids):
        """Prepare inputs for single-token decode using cached KV."""
        decode_input_ids = input_ids[:, -1:].contiguous()
        decode_position_ids = position_ids[:, -1:].contiguous() + 1
        return decode_input_ids, decode_position_ids

    # Warmup runs
    if warmup_count > 0:
        for i in range(warmup_count):
            # Reset layer counter for recomp-based methods
            if uses_recomp_hooks and hybrid_transform is not None:
                hybrid_transform.reset_layer_counter()
            
            input_ids_w = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
            position_ids_w = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
            
            # Apply input truncation if needed
            if needs_truncation:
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
            else:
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
                        if uses_quantization_context:
                            # quant-evict uses quantization context manager
                            from llm_cp.utils import quant_dual as quant
                            with quant.apply_transform(quant_transform):
                                with cm.kv_phase():
                                    _ = model(input_ids_w, position_ids=position_ids_w, use_cache=True)
                        else:
                            # recomp-based methods use hooks (already active)
                            _ = model(input_ids_w, position_ids=position_ids_w, use_cache=True)
            dist.barrier()
            if rank == 0:
                print(f"Warmup {i+1}/{warmup_count} completed")
    
    # Timed prefill execution
    dist.barrier()
    
    input_ids = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
    position_ids = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
    
    # Apply input truncation if needed
    if needs_truncation:
        nvtx.range_push("EVICT_PREPROCESS")
        input_ids, position_ids, A, W = compute_truncated_input(
            input_ids, position_ids, keep_ratio
        )
        if rank == 0:
            print(f"Input truncated: {seq_len} -> {input_ids.size(1)} tokens (A={A}, W={W})")
        
        # Pad to CP size * 2 if needed
        cp_size = cp_mesh.mesh.shape[0]
        B, T = input_ids.size()
        rem = T % (cp_size * 2)
        if rem != 0:
            pad_left = (cp_size * 2) - rem
            pad_id = 0
            
            pad_ids = torch.full((B, pad_left), pad_id, dtype=input_ids.dtype, device=device)
            pad_pos = torch.zeros((B, pad_left), dtype=position_ids.dtype, device=device)
            
            input_ids = torch.cat([pad_ids, input_ids], dim=1).contiguous()
            position_ids = torch.cat([pad_pos, position_ids + pad_left], dim=1).contiguous()
        nvtx.range_pop()
    else:
        # Pad to CP size * 2 if needed
        cp_size = cp_mesh.mesh.shape[0]
        B, T = input_ids.size()
        rem = T % (cp_size * 2)
        if rem != 0:
            pad_left = (cp_size * 2) - rem
            pad_id = 0
            
            pad_ids = torch.full((B, pad_left), pad_id, dtype=input_ids.dtype, device=device)
            pad_pos = torch.zeros((B, pad_left), dtype=position_ids.dtype, device=device)
            
            input_ids = torch.cat([pad_ids, input_ids], dim=1).contiguous()
            position_ids = torch.cat([pad_pos, position_ids + pad_left], dim=1).contiguous()

    if rank == 0:
        print(f"Starting timed prefill: seq_len={input_ids.size(1)}, batch={batch}")
    
    # Reset layer counter for recomp-based methods before timed run
    if uses_recomp_hooks and hybrid_transform is not None:
        nvtx.range_push("RECOMP_RESET")
        hybrid_transform.reset_layer_counter()
        nvtx.range_pop()
    
    nvtx.range_push("TTFT_E2E")
    ttft_start = time.perf_counter()

    nvtx.range_push("PREFILL_E2E")
    prefill_start = time.perf_counter()
    
    with torch.no_grad():
        with sdpa_kernel(sdpa_backend):
            with context_parallel(cp_mesh, buffers=(input_ids, position_ids), buffer_seq_dims=(1, 1)):
                if uses_quantization_context:
                    # quant-evict uses quantization context manager
                    from llm_cp.utils import quant_dual as quant
                    nvtx.range_push("QUANT_SCOPE")
                    with quant.apply_transform(quant_transform):
                        with cm.kv_phase():
                            nvtx.range_push("PREFILL_FWD")
                            outputs = model(input_ids, position_ids=position_ids, use_cache=True)
                            nvtx.range_pop()
                    nvtx.range_pop()
                else:
                    # recomp-based methods use hooks (already active)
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
            if needs_truncation:
                print(f"Input reduction: {(1 - input_ids.size(1)/seq_len)*100:.1f}%")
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
        if needs_truncation:
            print(f"Input reduction: {(1 - input_ids.size(1)/seq_len)*100:.1f}%")
        print(f"All metrics (comm load, overlap) will be extracted from NSys profiling")
    
    return prefill_ms, ttft_ms, decode_ms

def parse_args():
    p = argparse.ArgumentParser()
    default_prefill_only = os.environ.get("PREFILL_ONLY", "0") == "1"
    p.add_argument("--repo", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--seq_len", type=int, required=True, help="Sequence length to test")
    p.add_argument("--batch", type=int, default=1, help="Batch size")
    p.add_argument("--hybrid_method", type=str, required=True, 
                   choices=["quant-evict", "quant-recomp", "evict-recomp", "all-three"],
                   help="Hybrid optimization method")
    p.add_argument("--keep_ratio", type=float, default=0.8, 
                   help="Keep ratio for eviction (0.8 = keep 80%)")
    p.add_argument("--scaling_mode", type=str, default="local", 
                   choices=["global", "local"],
                   help="Quantization scaling mode")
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
        print(f"HYBRID OPTIMIZATION PREFILL LATENCY TEST")
        print("="*80)
        print(f"Model: {args.repo}")
        print(f"Sequence Length: {args.seq_len}")
        print(f"Batch Size: {args.batch}")
        print(f"CP Size: {world}")
        print(f"Hybrid Method: {args.hybrid_method.upper()}")
        print(f"Keep Ratio: {args.keep_ratio}")
        print(f"Scaling Mode: {args.scaling_mode.upper()}")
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

    # Setup hybrid transform
    if rank == 0:
        print(f"Setting up {args.hybrid_method} hybrid transform...")
    
    quant_transform = None
    hybrid_transform = None
    
    if args.hybrid_method == "quant-evict":
        # quant-evict: Create quant transform (use directly, not via wrapper)
        if args.scaling_mode == "global":
            from llm_cp.utils import quant_dual as quant
            quant_transform = quant.make_kv_int8_transform_global()
        else:
            from llm_cp.utils import quant_dual as quant
            quant_transform = quant.make_kv_int8_transform_local()
        
        # For alltoall rotation, apply quant ring patching
        if args.rotate == "alltoall":
            quant_ring_alltoall.patch_alltoall_rotater_for_quant_ring(scaling_mode=args.scaling_mode)
            if rank == 0:
                print(f"✓ Applied quant ring patching for alltoall rotation")
        
    elif args.hybrid_method == "quant-recomp":
        # quant-recomp: Create quant transform, then wrap in QuantRecompTransform
        if args.scaling_mode == "global":
            from llm_cp.utils import quant_dual as quant
            quant_transform = quant.make_kv_int8_transform_global()
        else:
            from llm_cp.utils import quant_dual as quant
            quant_transform = quant.make_kv_int8_transform_local()
        hybrid_transform = hybrid.QuantRecompTransform(
            model=model,
            quant_transform=quant_transform,
            enable_hooks=True
        )
        hybrid_transform.setup(model)
        
    elif args.hybrid_method == "evict-recomp":
        # evict-recomp: Create recomp transform, then wrap in EvictRecompTransform
        from llm_cp.utils import recomputation_dual as recomputation
        recomp_transform = recomputation.make_recomputation_transform(model=model, enable_hooks=True)
        recomp_transform.setup(model)
        hybrid_transform = hybrid.EvictRecompTransform(recomp_transform=recomp_transform)
        
    elif args.hybrid_method == "all-three":
        # all-three: Create quant transform, then wrap in AllThreeTransform
        if args.scaling_mode == "global":
            from llm_cp.utils import quant_dual as quant
            quant_transform = quant.make_kv_int8_transform_global()
        else:
            from llm_cp.utils import quant_dual as quant
            quant_transform = quant.make_kv_int8_transform_local()
        hybrid_transform = hybrid.AllThreeTransform(
            model=model,
            quant_transform=quant_transform,
            enable_hooks=True
        )
        hybrid_transform.setup(model)
        
    else:
        raise ValueError(f"Unknown hybrid method: {args.hybrid_method}")
    
    if rank == 0:
        print(f"✓ {args.hybrid_method} transform ready")

    # CP mesh + load balance option
    cp_mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
    _cp_options.enable_load_balance = args.load_balance

    sdpa_backend = SDPBackend.FLASH_ATTENTION
    
    # Run prefill test
    # For quant-evict, pass quant_transform; for recomp-based, pass hybrid_transform
    pass_quant_transform = quant_transform if args.hybrid_method == "quant-evict" else None
    pass_hybrid_transform = hybrid_transform if args.hybrid_method != "quant-evict" else None
    
    prefill_ms, ttft_ms, decode_ms = run_prefill_hybrid(
        args.seq_len, args.batch, model, device, cp_mesh, sdpa_backend,
        args.hybrid_method, args.keep_ratio, args.scaling_mode, args.warmup,
        quant_transform=pass_quant_transform,
        hybrid_transform=pass_hybrid_transform,
        rotate_method=args.rotate,
        prefill_only=args.prefill_only,
    )
    
    # Cleanup (only for transforms that have cleanup method)
    if hybrid_transform is not None and hasattr(hybrid_transform, 'cleanup'):
        hybrid_transform.cleanup()
        if rank == 0:
            print(f"[CLEANUP] Cleaned up {args.hybrid_method} transform")
    
    # Cleanup: unpatch alltoall rotater if needed
    if args.hybrid_method == "quant-evict" and args.rotate == "alltoall":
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
            'method': 'hybrid',
            'model': args.repo,
            'hybrid_method': args.hybrid_method,
            'keep_ratio': args.keep_ratio,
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
