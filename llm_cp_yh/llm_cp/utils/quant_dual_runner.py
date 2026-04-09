#!/usr/bin/env python3
import os
import argparse
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.distributed.tensor.experimental._attention import _cp_options, set_rotate_method
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_cp.utils import comm_metrics as cm
from llm_cp.utils import quant

def _compare_last_logits_rank0(
    baseline_last: torch.Tensor,
    quant_last: torch.Tensor,
    topk: int = 5,
):
    """
    baseline_last, quant_last: CPU float tensors of shape [V]
    Prints top-k indices, max_abs_diff, cosine similarity on rank0.
    """
    # Ensure float32 for stable metrics
    a = baseline_last.float()
    b = quant_last.float()

    diff = (a - b).abs()
    max_abs_diff = float(diff.max().item())
    mean_abs_diff = float(diff.mean().item())

    # cosine similarity
    denom = (a.norm() * b.norm()).clamp_min(1e-12)
    cos_sim = float((a @ b / denom).item())

    # top-k indices
    k = min(topk, a.numel())
    a_vals, a_idx = torch.topk(a, k)
    b_vals, b_idx = torch.topk(b, k)

    a_set = set(a_idx.tolist())
    b_set = set(b_idx.tolist())
    overlap = len(a_set & b_set)

    exact_same = (a_idx == b_idx).sum().item()

    print(f"[LOGITS] max_abs_diff={max_abs_diff:.6e}  mean_abs_diff={mean_abs_diff:.6e}  cosine={cos_sim:.6f}", flush=True)
    print(f"[LOGITS] top{k} baseline idx={a_idx.tolist()}", flush=True)
    print(f"[LOGITS] top{k} quant    idx={b_idx.tolist()}", flush=True)
    print(f"[LOGITS] top{k} overlap={overlap}/{k}  exact_same_positions={int(exact_same)}/{k}", flush=True)


def _gather_timing_stats(prefill_s: float, device: torch.device):
    """
    Return (min_s, avg_s, max_s) across all ranks.
    """
    t = torch.tensor([prefill_s], dtype=torch.float64, device=device)
    t_min = t.clone()
    t_max = t.clone()
    t_sum = t.clone()

    dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
    dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
    dist.all_reduce(t_sum, op=dist.ReduceOp.SUM)

    world = dist.get_world_size()
    return float(t_min.item()), float(t_sum.item() / world), float(t_max.item())


def _append_timing_log(path: str, line: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, required=True)

    p.add_argument("--cp_size", type=int, default=4)
    p.add_argument("--optimization", type=str, default="baseline", choices=["baseline", "quant"])
    p.add_argument("--scaling_mode", type=str, default="global", choices=["global", "local"])
    p.add_argument("--rotation", type=str, default="allgather", choices=["allgather", "alltoall"])

    p.add_argument("--max_seq_length", type=int, default=32768)
    p.add_argument("--prompt_repeat", type=int, default=5000)
    p.add_argument("--validate", action="store_true",
              help="Run baseline + quant (if selected) and compare outputs/comm.")
    p.add_argument("--iters", type=int, default=1, help="Timed iterations for each mode.")
    p.add_argument("--warmup", type=int, default=1, help="Warmup iterations for each mode.")
    p.add_argument("--profile", action="store_true",
                help="Enable torch.profiler and dump Chrome trace per rank.")
    p.add_argument("--profile_dir", type=str, default="./traces", help="Directory for profiler traces.")
    p.add_argument("--check_topk", type=int, default=5, help="Top-k logits diff summary.")

    p.add_argument("--time_log_file", type=str, default="./timing.tsv",
               help="If set, rank0 appends timing results to this file (tsv).")

    return p.parse_args()


def broadcast_prompt(prompt: str, device: torch.device) -> str:
    r = dist.get_rank()

    if r == 0:
        b = prompt.encode("utf-8")
        n = torch.tensor([len(b)], dtype=torch.int64, device=device)
    else:
        b = None
        n = torch.empty((1,), dtype=torch.int64, device=device)

    print(f"[rank{r}] broadcast(length) ENTER", flush=True)
    dist.broadcast(n, src=0)
    length = int(n.item())
    print(f"[rank{r}] broadcast(length) EXIT len={length}", flush=True)

    if r == 0:
        buf = torch.empty((length,), dtype=torch.uint8, device=device)
        buf_cpu = torch.from_numpy(np.frombuffer(b, dtype=np.uint8))
        buf.copy_(buf_cpu.to(device))
    else:
        buf = torch.empty((length,), dtype=torch.uint8, device=device)

    print(f"[rank{r}] broadcast(bytes) ENTER", flush=True)
    dist.broadcast(buf, src=0)
    print(f"[rank{r}] broadcast(bytes) EXIT", flush=True)

    out = buf.detach().cpu().numpy().tobytes().decode("utf-8")
    return out



def setup_quant(args, rank):
    if (args.optimization != "quant") and (not args.validate):
        return None
    if rank == 0:
        print(f"[SETUP] KV int8 quantization (scaling_mode={args.scaling_mode})")
    if args.scaling_mode == "global":
        return quant.make_kv_int8_transform_global()
    return quant.make_kv_int8_transform_local()


def prefill_only_cp(
    model,
    tokenizer,
    prompt: str,
    cp_mesh,
    device: torch.device,
    optimization: str,  # "baseline" or "quant"
    rank: int,
    quant_transform=None,
    max_length: int = 32768,
):
    # -----------------------
    # Tokenize + truncation
    # -----------------------
    input_ids_list = tokenizer.encode(prompt)
    if len(input_ids_list) > max_length:
        half = max_length // 2
        input_ids_list = input_ids_list[:half] + input_ids_list[-half:]
        prompt = tokenizer.decode(input_ids_list, skip_special_tokens=True)
        input_ids_list = tokenizer.encode(prompt)

    if len(input_ids_list) == 0:
        input_ids_list = tokenizer.encode("What is the answer?")

    input_ids = torch.tensor(input_ids_list, dtype=torch.long, device=device).unsqueeze(0)

    # -----------------------
    # Position IDs (RoPE-safe)
    # -----------------------
    position_ids = torch.arange(0, input_ids.size(1), dtype=torch.long, device=device).unsqueeze(0)

    # -----------------------
    # CP padding requirement: T % (cp_size*2) == 0
    # -----------------------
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

    # -----------------------
    # Comm metrics reset
    # -----------------------
    cm.reset_comm()

    # Quant global scale reset (only if quant+global)
    if optimization == "quant":
        if quant_transform is None:
            raise ValueError("quant_transform is required when optimization='quant'")
        if getattr(quant_transform, "scaling_mode", None) == "global":
            quant_transform.reset_global_scales()

    # -----------------------
    # CP Prefill only
    # -----------------------
    torch.cuda.synchronize()
    t0 = time.time()

    with torch.no_grad():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            print(f"[rank{rank}] before context_parallel", flush=True)
            with context_parallel(
                cp_mesh,
                buffers=(input_ids.contiguous(), position_ids.contiguous()),
                buffer_seq_dims=(1, 1),
            ):
                print(f"[rank{rank}] inside context_parallel", flush=True)
                if optimization == "baseline":
                    with cm.kv_phase():
                        outputs = model(input_ids, position_ids=position_ids, use_cache=True)
                else:
                    with cm.kv_phase(), quant.apply_transform(quant_transform):
                        outputs = model(input_ids, position_ids=position_ids, use_cache=True)
            print(f"[rank{rank}] after context_parallel", flush=True)

    torch.cuda.synchronize()
    prefill_s = time.time() - t0

    # -----------------------
    # Comm metrics aggregation (sum across ranks)
    # -----------------------
    local_comm = cm.get_comm_tensor(device)
    bytes_tensor = local_comm[[0, 2]].clone()  # [kv_bytes, total_comm_bytes]
    print(f"[rank{rank}] before all_reduce", flush=True)
    dist.all_reduce(bytes_tensor, op=dist.ReduceOp.SUM)
    print(f"[rank{rank}] after all_reduce", flush=True)
    kv_bytes_sum, comm_bytes_sum = bytes_tensor.tolist()

    if rank == 0:
        kv_shape = None
        if getattr(outputs, "past_key_values", None):
            kv_shape = outputs.past_key_values[0][0].shape
        print(f"[PREFILL] optimization={optimization}  seq_len={input_ids.size(1)}  time={prefill_s:.3f}s")
        if kv_shape is not None:
            print(f"[PREFILL] KV[0].K shape: {kv_shape}")
        print(f"[COMM] KV bytes: {kv_bytes_sum/1e6:.2f} MB  Total comm bytes: {comm_bytes_sum/1e6:.2f} MB")

    last_logits_cpu = None
    if rank == 0 and hasattr(outputs, "logits") and outputs.logits is not None:
        # logits: [B, T, V]
        last_logits = outputs.logits[0, -1, :].detach().float()
        last_logits_cpu = last_logits.cpu()

    return prefill_s, kv_bytes_sum / 1e6, comm_bytes_sum / 1e6, last_logits_cpu


def main():
    args = parse_args()

    # Distributed init
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    print(f"[rank{rank}] world_size={world} backend={dist.get_backend()} initialized={dist.is_initialized()}", flush=True)
    print(f"[rank{rank}] env RANK={os.environ.get('RANK')} WORLD_SIZE={os.environ.get('WORLD_SIZE')} "
      f"LOCAL_RANK={os.environ.get('LOCAL_RANK')} MASTER_ADDR={os.environ.get('MASTER_ADDR')} "
      f"MASTER_PORT={os.environ.get('MASTER_PORT')}", flush=True)

    

    # CP only: WORLD_SIZE must equal cp_size
    assert world == args.cp_size, "WORLD_SIZE must equal cp_size for CP-only prefill"

    # Reproducibility
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # CP rotate method (CP internal attention routing)
    set_rotate_method(args.rotation)

    if rank == 0:
        print(f"[CP] Loading model from {args.model_name_or_path}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Device mesh: (cp,)
    mesh = init_device_mesh("cuda", (args.cp_size,), mesh_dim_names=("cp",))
    cp_mesh = mesh["cp"]

    _cp_options.enable_load_balance = True

    model = model.to(device).eval()
    quant_transform = setup_quant(args, rank)

    # Single prompt test
    print(f"[rank{rank}] before broadcast", flush=True)
    prompt = ("Hello, how are you? " * args.prompt_repeat).strip() if rank == 0 else ""
    prompt = broadcast_prompt(prompt, device)
    print(f"[rank{rank}] after broadcast", flush=True)

    # -----------------------
    # Prefill timing (accurate)
    # -----------------------
    dist.barrier()                 
    torch.cuda.synchronize()
    start_wall = time.time()

    try:
        if args.validate:
            # 1) Baseline run
            dist.barrier()
            torch.cuda.synchronize()
            prefill_s_b, kv_mb_b, comm_mb_b, last_logits_b = prefill_only_cp(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                cp_mesh=cp_mesh,
                device=device,
                optimization="baseline",
                rank=rank,
                quant_transform=None,
                max_length=args.max_seq_length,
            )

            # 2) Quant run (uses args.scaling_mode/rotation already configured)
            if quant_transform is None:
                quant_transform = setup_quant(args, rank)
            if quant_transform is None:
                raise RuntimeError("--validate requires quant_transform, but optimization is not set to quant")

            dist.barrier()
            torch.cuda.synchronize()
            prefill_s_q, kv_mb_q, comm_mb_q, last_logits_q = prefill_only_cp(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                cp_mesh=cp_mesh,
                device=device,
                optimization="quant",
                rank=rank,
                quant_transform=quant_transform,
                max_length=args.max_seq_length,
            )

            # Compare logits on rank0
            if rank == 0:
                if last_logits_b is None or last_logits_q is None:
                    print("[LOGITS] WARNING: last_logits missing; cannot compare.", flush=True)
                else:
                    _compare_last_logits_rank0(last_logits_b, last_logits_q, topk=args.check_topk)

            # For timing aggregation below, choose quant or baseline (your choice).
            # Here we report quant as the "main" run:
            prefill_s_local, kv_mb, comm_mb = prefill_s_q, kv_mb_q, comm_mb_q

        else:
            prefill_s_local, kv_mb, comm_mb, _ = prefill_only_cp(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                cp_mesh=cp_mesh,
                device=device,
                optimization=args.optimization,
                rank=rank,
                quant_transform=quant_transform,
                max_length=args.max_seq_length,
            )
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        end_wall = time.time()

    wall_s_local = end_wall - start_wall

    min_s, avg_s, max_s = _gather_timing_stats(prefill_s_local, device)

    if rank == 0:
        print(
            f"[TIME] prefill_s_local min/avg/max = {min_s:.6f} / {avg_s:.6f} / {max_s:.6f} (s)",
            flush=True
        )
        print(
            f"[TIME] wall_s_local(rank0) = {wall_s_local:.6f} (s)  "
            f"opt={args.optimization} scale={args.scaling_mode} rot={args.rotation}",
            flush=True
        )

        if args.time_log_file is not None:
            write_header = not os.path.exists(args.time_log_file)
            if write_header:
                _append_timing_log(
                    args.time_log_file,
                    "\t".join([
                        "ts",
                        "model",
                        "cp_size",
                        "optimization",
                        "scaling_mode",
                        "rotation",
                        "prompt_repeat",
                        "max_seq_length",
                        "prefill_min_s",
                        "prefill_avg_s",
                        "prefill_max_s",
                        "kv_comm_mb",
                        "total_comm_mb",
                    ])
                )

            _append_timing_log(
                args.time_log_file,
                "\t".join([
                    str(int(time.time())),
                    args.model_name_or_path,
                    str(args.cp_size),
                    args.optimization,
                    args.scaling_mode,
                    args.rotation,
                    str(args.prompt_repeat),
                    str(args.max_seq_length),
                    f"{min_s:.6f}",
                    f"{avg_s:.6f}",
                    f"{max_s:.6f}",
                    f"{kv_mb:.6f}",
                    f"{comm_mb:.6f}",
                ])
            )

    dist.destroy_process_group()

if __name__ == "__main__":
    main()

