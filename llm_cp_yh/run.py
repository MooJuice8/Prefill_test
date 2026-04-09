import time, argparse, os, sys
from pathlib import Path
from typing import List, Tuple, Optional

import torch
import torch.distributed as dist
import torch.cuda.nvtx as nvtx

from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import _cp_options
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.distributed.tensor.experimental._attention import set_rotate_method
try:
    from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel
    _TP_PARALLEL_AVAILABLE = True
except Exception:
    _TP_PARALLEL_AVAILABLE = False

from transformers import AutoModelForCausalLM, AutoTokenizer


from .utils import comm_metrics as cm
from .utils import quant
from .utils import io
from .utils import fc as fcwrap
from .utils import tp as tpwrap
from .utils import tokenization as tok_util

fcwrap.enable_comm_patch()
int8_quant = quant.make_kv_int8_transform()

def build_2d_mesh(cp_size: int, tp_size: int):
    world = dist.get_world_size()
    assert cp_size * tp_size == world, f"cp_size*tp_size({cp_size*tp_size}) != world({world})"
    mesh = init_device_mesh("cuda", (cp_size, tp_size), mesh_dim_names=("cp", "tp"))
    return mesh, mesh["cp"], mesh["tp"]

def warmup(model, device, cp_mesh, sdpa_backend, warmup_count: int, seq_len, batch):
    if warmup_count > 0:
        nvtx.range_push("Warmup")
        input_ids_w = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
        position_ids_w = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
        with torch.no_grad():
            for _ in range(warmup_count):
                with sdpa_kernel(sdpa_backend):
                    with context_parallel(cp_mesh, buffers=(input_ids_w, position_ids_w), buffer_seq_dims=(1, 1)):
                        _ = model(input_ids_w, position_ids=position_ids_w, use_cache=True)
                dist.barrier()
        nvtx.range_pop()

def _build_with_chat_template(
    tok: AutoTokenizer, texts: List[str], seq_len: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    encs = []
    for p in texts:
        msgs = [{"role": "user", "content": p}]
        ids = tok.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            tokenize=False,
        )
        encs.append(ids)

    batch = tok(encs, padding="max_length", max_length=seq_len, return_tensors="pt", return_attention_mask=True)
    input_ids = batch["input_ids"]                           # (B,T)
    attention_mask = batch["attention_mask"]                 # (B,T)
    position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)  # (B,T)
    return input_ids, position_ids, attention_mask

def run_cp_prefill_tp_decode(
    seq_len, batch, model, device, mesh, cp_mesh, tp_mesh, sdpa_backend,
    results_path, warmup_count: int, rotate_method: str, decode_steps: int,
    input_mode: str = "random",
    repo_name: Optional[str] = None,
    prompt: Optional[str] = None,
    input_path: Optional[str] = None,
    lbv2_field: str = "text",
    lbv2_offset: int = 0,
    ):
    rank  = dist.get_rank()
    world = dist.get_world_size()

    ### top nvtx label: including tp and cp
    nvtx_label = f"CP{cp_mesh.mesh.shape[0]}xTP{tp_mesh.mesh.shape[0]}_SEQ{seq_len}_B{batch}"
    nvtx.range_push(nvtx_label)
    nvtx.range_push("Start")

    ### CP warmup
    warmup(model, device, cp_mesh, sdpa_backend, warmup_count, seq_len, batch)
    cm.reset_comm()
    dist.barrier()

    if input_mode == "random":
        input_ids = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
        position_ids = torch.arange(seq_len, device=device, dtype=torch.long)[None, :].expand(batch, -1).contiguous()
        attention_mask = torch.ones((batch, seq_len), device=device, dtype=torch.long)
    else:
        if repo_name is None:
            raise RuntimeError("Tokenizer requires --repo to be set.")
        tok = tok_util._ensure_tokenizer(repo_name)
        if input_mode == "text":
            if not prompt:
                raise RuntimeError("--input_mode text requires --prompt")
            iid_cpu, pos_cpu, attn_cpu = _build_with_chat_template(tok, [prompt]*batch, seq_len)
        elif input_mode == "file":
            if not input_path:
                raise RuntimeError("--input_mode file requires --input_path")
            iid_cpu, pos_cpu, attn_cpu = _build_with_chat_template(tok, [prompt]*batch, seq_len)
        elif input_mode == "longbench_v2":
            if not input_path:
                raise RuntimeError("--input_mode longbench_v2 requires --input_path to JSONL")
            iid_cpu, pos_cpu, attn_cpu = tok_util._build_text_batch_from_longbench_v2(
                tok, input_path, batch, seq_len, text_field=lbv2_field, offset=lbv2_offset
            )
        else:
            raise RuntimeError(f"Unknown input_mode: {input_mode}")
        input_ids = iid_cpu.to(device)
        position_ids = pos_cpu.to(device)
        attention_mask = attn_cpu.to(device)

    # ---------- Prefill E2E (측정) ----------
    wall_t0 = time.time()
    torch.cuda.synchronize()
    start_evt = torch.cuda.Event(True)
    end_evt   = torch.cuda.Event(True)

    start_evt.record()
    
    cm._PREFILL_START_TIME = time.time()
    # ====== PREFILL PHASE DEFINITION ======
    # Prefill: From input token preparation to final output generation
    # This includes: input prep → forward pass → KV cache generation → output processing
    # Excludes: model loading, warmup, post-processing, etc.
    with torch.no_grad():
        nvtx.range_push("PREFILL_TOTAL") # Input preparation phase
        nvtx.range_push("PREFILL_INPUT_PREP") # Any input preprocessing if needed
        nvtx.range_pop()  # PREFILL_INPUT_PREP
        
        with sdpa_kernel(sdpa_backend):
            with context_parallel(cp_mesh, buffers=(input_ids, position_ids), buffer_seq_dims=(1, 1)):
                # Main forward pass computation
                nvtx.range_push("PREFILL_FORWARD")
                if _KV_QUANT_MODE == "int8":
                    with cm.kv_phase(), quant.apply_transform(int8_quant):
                        nvtx.range_push("KV_COMMUNICATION")
                        outputs = model(input_ids, position_ids=position_ids, use_cache=True)
                        nvtx.range_pop()  # KV_COMMUNICATION
                else:
                    with cm.kv_phase():
                        nvtx.range_push("KV_COMMUNICATION")
                        outputs = model(input_ids, position_ids=position_ids, use_cache=True)
                        nvtx.range_pop()  # KV_COMMUNICATION
                nvtx.range_pop()

        # Output processing phase (if any)
        nvtx.range_push("PREFILL_OUTPUT_PROC")
        # Any output post-processing if needed
        nvtx.range_pop()  # PREFILL_OUTPUT_PROC
        nvtx.range_pop()  # PREFILL_TOTAL
    
    end_evt.record()
    cm._PREFILL_START_TIME = None
    end_evt.synchronize()
    torch.cuda.synchronize()

    wall_ms = (time.time() - wall_t0) * 1000.0
    gpu_ms  = start_evt.elapsed_time(end_evt)  # 참고용 (현재 CSV에는 미기록)
    local_comm = cm.get_comm_tensor(device)
    agg_stats = cm.aggregate_run_metrics(local_comm, wall_ms, gpu_ms, device)

    if rank == 0:
        # Write prefill results
        row = [
            world, seq_len, batch,
            agg_stats["kv_bytes_sum"] / 1e6, agg_stats["kv_time_max"],
            agg_stats["comm_bytes_sum"] / 1e6, agg_stats["comm_time_max"],
            agg_stats["wall_ms_max"]
        ]
        io.write_csv(results_path, row)
    dist.barrier()

    ### start decoding for the given steps
    need_any_decode = (decode_steps > 0) or _DECODE_ALL
    if need_any_decode:
        nvtx.range_push("KV_ROTATE_CP_TO_TP")
        rotated_past = tpwrap.rotate_kv_cache_from_cp_to_tp(
            outputs.past_key_values,
            cp_mesh,
            tp_mesh,
            method=rotate_method,
            seq_len=seq_len,
        )
        nvtx.range_pop()  # KV_ROTATE_CP_TO_TP

        steps_to_run = max(1, decode_steps) if _DECODE_ALL and decode_steps == 0 else decode_steps
        nvtx.range_push("DECODE_TOTAL_TP")
        with torch.no_grad():
            ids = input_ids
            pos = position_ids
            attn = attention_mask
            eos_id = None
            try:
                eos_id = tok.eos_token_id if (tok is not None) else None
            except NameError:
                eos_id = None
            finished = torch.zeros((batch,), dtype=torch.bool, device=ids.device)
            for step in range(steps_to_run):
                next_pos = pos[:, -1:] + 1
                with sdpa_kernel(sdpa_backend):
                    out = model(
                        ids[:, -1:], position_ids=next_pos, attention_mask=None,
                        use_cache=True, past_key_values=rotated_past
                    )
                    logits = out.logits[:, -1, :]
                    if eos_id is not None and finished.any():
                        logits[finished, :] = -float("inf")
                        logits[finished, eos_id] = 0.0
                    next_id = logits.argmax(dim=-1, keepdim=True)
                ids = torch.cat([ids, next_id], dim=1)
                pos = torch.cat([pos, next_pos], dim=1)
                attn = torch.cat([attn,
                                  torch.ones((attn.size(0), 1),
                                             device=attn.device,
                                             dtype=attn.dtype)], dim=1)
                rotated_past = out.past_key_values
                if eos_id is not None:
                    finished |= (next_id.squeeze(1) == eos_id)
                    if bool(finished.all()):
                        if _DECODE_ALL and dist.get_rank() == 0:
                            print(f"[STOP] All sequences reached EOS at step {step+1}")
                        break
                if _DECODE_ALL and rank == 0:
                    try:
                        tok = AutoTokenizer.from_pretrained(repo_name) if repo_name else None
                        tid = next_id.item()
                        if tok is not None:
                            s = tok.decode([tid], skip_special_tokens=False)
                            print(f"[STEP {step+1}] id={tid} str={repr(s)}")
                        else:
                            print(f"[STEP {step+1}] id={tid}")
                    except Exception as e:
                        print(f"[STEP {step+1}] Failed to decode token: {e}", file=sys.stderr)
        nvtx.range_pop()  # DECODE_TOTAL_TP
    nvtx.range_pop()  # End "Start"
    nvtx.range_pop()  # End top label

### on parent dir of llm_cp
### random:
### torchrun --standalone --nnodes=1 --nproc-per-node=8 -m llm_cp.run --seq_list 1024 --batch_list 1 --kv_quant int8 --decode_steps 10 --cp_size 4 --tp_size 2 --decode_all
### text:
### torchrun --standalone --nnodes=1 --nproc-per-node=8 \
#  -m llm_cp.run --seq_list 1024 --batch_list 1 \
#  --input_mode text --prompt "Hello world!" \
#  --cp_size 4 --tp_size 2 --decode_steps 10 --decode_all
# ====================== Entrypoint ============================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    p.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--results", type=str, default="cp_baseline.csv")

    p.add_argument("--seq_list", nargs="+", type=int, required=True)
    p.add_argument("--batch_list", nargs="+", type=int, required=True)
    p.add_argument("--input_mode", type=str, default="random",
                   choices=["random", "text", "file", "longbench_v2"],
                   help="Input source: random ids, single prompt, text file (one per line), LongBench v2 JSONL")
    p.add_argument("--prompt", type=str, default=None, help="Used when --input_mode text")
    p.add_argument("--input_path", type=str, default=None, help="File path for --input_mode file/longbench_v2")
    p.add_argument("--lbv2_field", type=str, default="text", help="JSONL field name for LongBench v2 text")
    p.add_argument("--lbv2_offset", type=int, default=0, help="Start index in LongBench v2 JSONL")

    p.add_argument("--load_balance", action="store_true", default=False)
    p.add_argument("--rotate", type=str, default="allgather",
                   choices=["allgather", "alltoall"])
    p.add_argument("--warmup", type=int, default=0,
                   help="Number of warmup sessions (default: 0)")
    p.add_argument("--kv_quant", type=str, default="none",
                   choices=["none", "int8"],
                   help="Quantization flag (default: none)")
    p.add_argument("--decode_all", action="store_true", default=False,
                   help="Print every decoded token step-by-step on Rank0")
    p.add_argument("--cp_size", type=int, default=None,
                   help="CP group size (default: inferred)")
    p.add_argument("--tp_size", type=int, default=None,
                   help="TP group size (default: inferred)")
    p.add_argument("--decode_steps", type=int, default=1,
                   help="Number of decoding steps under TP (0 to skip, unless dump_first_token)")
    return p.parse_args()

def main():
    args = parse_args()
    global _KV_QUANT_MODE, _DECODE_ALL
    _KV_QUANT_MODE = args.kv_quant  # "none" or "int8"
    _DECODE_ALL = args.decode_all

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    try:
        dist.init_process_group(
            backend="nccl",
            device_id=local_rank
        )
    except TypeError:
        dist.init_process_group(backend="nccl")
    rank  = dist.get_rank()
    world = dist.get_world_size()

    set_rotate_method(args.rotate)
    if rank == 0:
        print(f"[CP/TP] rotate={args.rotate} kv_quant={_KV_QUANT_MODE}")
    
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]
    
    # 모델 1회 로드
    model = AutoModelForCausalLM.from_pretrained(
        args.repo,
        dtype=dtype,
        device_map=None
    ).to(device).eval()

    # CP mesh + load balance
    arg_cp = getattr(args, "cp_size", None)
    arg_tp = getattr(args, "tp_size", None)
    if arg_cp is None or arg_tp is None:
        tp_guess = 2 if (world % 2 == 0) else 1
        cp_guess = world // tp_guess
        cp_size = arg_cp or cp_guess
        tp_size = arg_tp or tp_guess
    else:
        cp_size, tp_size = arg_cp, arg_tp

    mesh, cp_mesh, tp_mesh = build_2d_mesh(cp_size, tp_size)
    
    _cp_options.enable_load_balance = args.load_balance
    sdpa_backend = SDPBackend.FLASH_ATTENTION
    
    cfg = getattr(model, "config", None)
    num_heads = getattr(cfg, "num_attention_heads", None)
    hidden    = getattr(cfg, "hidden_size", None)
    if num_heads is not None:
        assert num_heads % tp_size == 0, f"num_heads({num_heads}) % tp_size({tp_size}) != 0"
    if hidden is not None:
        assert hidden % tp_size == 0, f"hidden_size({hidden}) % tp_size({tp_size}) != 0"

    tokenizer = None
    if args.input_mode != "random":
        if rank == 0:
            print(f"[TOK] loading tokenizer for {args.repo} (padding_side=left)")
        tokenizer = tok_util._ensure_tokenizer(args.repo)
        if hasattr(model, "resize_token_embeddings"):
            model.resize_token_embeddings(len(tokenizer))

    ### Turn on TP sharding
    if _TP_PARALLEL_AVAILABLE and tp_size > 1:
        if rank == 0:
            print("[TP] enabling tensor-parallel sharding...")
        model = tpwrap.apply_qwen2_tp(model, tp_mesh)
        dist.barrier()
        model.eval()

    # run
    decode_steps = getattr(args, "decode_steps", 0)  # 없으면 0
    for seq_len in args.seq_list:
        for batch in args.batch_list:
            if rank == 0:
                print(
                    f"[RUN] CP={cp_size} TP={tp_size} SEQ={seq_len} B={batch} "
                    f"RR={'on' if args.load_balance else 'off'} ROT={args.rotate} "
                    f"WU={args.warmup} Q={args.kv_quant} DEC_STEPS={decode_steps} "
                    f"DUMP={args.decode_all} IN={args.input_mode}"
                )
            run_cp_prefill_tp_decode(
                seq_len=seq_len, batch=batch, model=model, device=device, mesh=mesh, cp_mesh=cp_mesh, tp_mesh=tp_mesh, sdpa_backend=sdpa_backend,
                results_path=args.results, warmup_count=args.warmup, rotate_method=args.rotate, decode_steps=decode_steps,
                input_mode=args.input_mode,
                repo_name=args.repo,
                prompt=args.prompt,
                input_path=args.input_path,
                lbv2_field=args.lbv2_field,
                lbv2_offset=args.lbv2_offset,
            )
    dist.destroy_process_group()

if __name__ == "__main__":
    main()