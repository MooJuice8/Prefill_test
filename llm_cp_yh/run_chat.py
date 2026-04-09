# llm_cp/run.py
# CP prefill + TP decode with generate-like decoding quality:
# - chat template (default on)
# - sampling (temperature/top_p/top_k), repetition penalty, EOS stop
# - prefill: FLASH_ATTENTION, decode: EFFICIENT_ATTENTION (mask-friendly)
# - preserves CP/TP meshes, KV rotation, comm metrics, NVTX, int8 KV comm

import time, argparse, os, sys, json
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

from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from transformers.cache_utils import Cache, DynamicCache

from .utils import comm_metrics as cm
from .utils import quant
from .utils import io
from .utils import fc as fcwrap

# enable collective patching + kv int8 transform
fcwrap.enable_comm_patch()
int8_quant = quant.make_kv_int8_transform()

# ------------------------- HF Cache helper -------------------------
def _wrap_legacy_as_cache(legacy):
    if 'DynamicCache' in globals() and hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(legacy)
    if 'Cache' in globals() and hasattr(Cache, "from_legacy_cache"):
        return Cache.from_legacy_cache(legacy)
    raise RuntimeError("Neither DynamicCache.from_legacy_cache nor Cache.from_legacy_cache is available "
                       "(please upgrade transformers).")

# ------------------------- TP sharding for Qwen2 -------------------------
def apply_qwen2_tp(model, tp_mesh):
    try:
        n_layers = len(model.model.layers)
    except Exception as e:
        raise RuntimeError(f"Failed to get number of layers in Qwen2: {e}")
    spec = {}
    for i in range(n_layers):
        base = f"model.layers.{i}"
        # Self-attention
        for name in ("q_proj", "k_proj", "v_proj"):
            spec[f"{base}.self_attn.{name}"] = ColwiseParallel()
        # Out proj
        attn = model.model.layers[i].self_attn
        if hasattr(attn, "o_proj"):
            spec[f"{base}.self_attn.o_proj"] = RowwiseParallel()
        elif hasattr(attn, "out_proj"):
            spec[f"{base}.self_attn.out_proj"] = RowwiseParallel()
        else:
            raise RuntimeError(f"Layer {i}: No o_proj/out_proj in self_attn")
        # MLP
        mlp = model.model.layers[i].mlp
        if hasattr(mlp, "gate_proj"):
            spec[f"{base}.mlp.gate_proj"] = ColwiseParallel()
        if hasattr(mlp, "up_proj"):
            spec[f"{base}.mlp.up_proj"] = ColwiseParallel()
        if hasattr(mlp, "down_proj"):
            spec[f"{base}.mlp.down_proj"] = RowwiseParallel()
    model = parallelize_module(model, tp_mesh, spec)
    return model

# ------------------------- Device mesh -------------------------
def build_2d_mesh(cp_size: int, tp_size: int):
    world = dist.get_world_size()
    assert cp_size * tp_size == world, f"cp_size*tp_size({cp_size*tp_size}) != world({world})"
    mesh = init_device_mesh("cuda", (cp_size, tp_size), mesh_dim_names=("cp", "tp"))
    return mesh, mesh["cp"], mesh["tp"]

# ------------------------- KV rotate (CP -> TP) -------------------------
def _infer_concat_dim_for_kv(k: torch.Tensor, cp_size: int, seq_len: Optional[int]) -> int:
    if seq_len is not None:
        for d, sz in enumerate(k.shape):
            if sz * cp_size == seq_len:
                return d
    if k.ndim >= 3:
        if k.ndim > 2: return 2
        return 1
    return max(0, k.ndim - 1)

def rotate_kv_cache_from_cp_to_tp(
    past_kv, cp_mesh, tp_mesh, method: str = "allgather", *, seq_len: Optional[int] = None,
):
    if past_kv is None:
        return
    input_was_cache = False
    if hasattr(past_kv, "to_legacy_cache"):
        try:
            legacy = past_kv.to_legacy_cache()
            input_was_cache = True
        except Exception:
            legacy = past_kv
    else:
        legacy = past_kv

    if cp_mesh.mesh.shape[0] == 1:
        return past_kv if input_was_cache else _wrap_legacy_as_cache(legacy)
    try:
        cp_pg = cp_mesh.get_group()
    except Exception:
        cp_pg = None
    if method != "allgather" or cp_pg is None:
        return _wrap_legacy_as_cache(legacy)

    cp_size = cp_mesh.mesh.shape[0]
    new_legacy = []
    for lv in legacy:
        if isinstance(lv, (list, tuple)) and len(lv) >= 2 and torch.is_tensor(lv[0]) and torch.is_tensor(lv[1]):
            k, v = lv[0], lv[1]
            try:
                concat_dim_k = _infer_concat_dim_for_kv(k, cp_size, seq_len)
                concat_dim_v = _infer_concat_dim_for_kv(v, cp_size, seq_len)
                if concat_dim_k != concat_dim_v and dist.get_rank() == 0:
                    print(f"[rotate_kv] Warning: concat_dim differs (k={concat_dim_k}, v={concat_dim_v}); using k's dim.", file=sys.stderr)
                concat_dim = concat_dim_k
            except Exception as e:
                concat_dim = 2
                if dist.get_rank() == 0:
                    print(f"[rotate_kv] Fallback to dim=2: {e}", file=sys.stderr)
            k_g = [torch.empty_like(k) for _ in range(cp_size)]
            v_g = [torch.empty_like(v) for _ in range(cp_size)]
            dist.all_gather(k_g, k, group=cp_pg)
            dist.all_gather(v_g, v, group=cp_pg)
            k_cat = torch.cat(k_g, dim=concat_dim)
            v_cat = torch.cat(v_g, dim=concat_dim)
            if len(lv) == 2:
                new_legacy.append((k_cat, v_cat))
            else:
                tmp = list(lv); tmp[0] = k_cat; tmp[1] = v_cat; new_legacy.append(tuple(tmp))
        else:
            new_legacy.append(lv)
    return _wrap_legacy_as_cache(new_legacy)

# ------------------------- Warmup -------------------------
def warmup(model, device, cp_mesh, sdpa_backend, warmup_count: int, seq_len, batch):
    if warmup_count > 0:
        nvtx.range_push("Warmup")
        input_ids_w = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
        attention_mask_w = torch.ones((batch, seq_len), device=device, dtype=torch.long)
        position_ids_w = (attention_mask_w.cumsum(dim=1) - 1).clamp(min=0)
        with torch.no_grad():
            for _ in range(warmup_count):
                with sdpa_kernel(sdpa_backend):
                    with context_parallel(cp_mesh, buffers=(input_ids_w, position_ids_w, attention_mask_w),
                                          buffer_seq_dims=(1, 1, 1)):
                        _ = model(input_ids_w, attention_mask=attention_mask_w,
                                  position_ids=position_ids_w, use_cache=True)
                dist.barrier()
        nvtx.range_pop()

# ------------------------- Tokenization helpers -------------------------
def _ensure_tokenizer(repo: str) -> PreTrainedTokenizerBase:
    tok = AutoTokenizer.from_pretrained(repo, use_fast=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok

def _tokenize_texts(tokenizer: PreTrainedTokenizerBase, texts: List[str], seq_len: int,
                    use_chat_template: bool, system_prompt: Optional[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if use_chat_template:
        encs = []
        for p in texts:
            msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + \
                   [{"role": "user", "content": p}]
            ids = tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=True, truncation=True, max_length=seq_len, return_tensors=None
            )
            encs.append({"input_ids": ids})
        batch = tokenizer.pad(encs, padding=True, return_tensors="pt")
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
    else:
        enc = tokenizer(
            texts, max_length=seq_len, padding="max_length", truncation=True,
            return_tensors="pt", return_attention_mask=True
        )
        input_ids, attention_mask = enc.input_ids, enc.attention_mask
    position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)
    return input_ids, attention_mask, position_ids

# ------------------------- Sampling utilities -------------------------
def _apply_repetition_penalty_(logits: torch.Tensor, ids: torch.Tensor, penalty: float):
    """In-place repetition penalty (per batch): scales logits for seen tokens."""
    if penalty == 1.0: return
    # ids: (B, Tcur)
    B, V = logits.size(0), logits.size(1)
    for b in range(B):
        seen = ids[b].unique()
        # logits[b, seen] = logits[b, seen] / penalty (for positive), * penalty (for negative) per standard
        l = logits[b].index_select(0, seen)
        # sign-aware update
        l = torch.where(l > 0, l / penalty, l * penalty)
        logits[b].index_copy_(0, seen, l)

def _top_k_top_p_filter(probs: torch.Tensor, top_k: int, top_p: float):
    """Filter probs in-place to satisfy top-k and top-p."""
    if top_k > 0:
        top_k = min(top_k, probs.size(-1))
        values, indices = torch.topk(probs, top_k, dim=-1)
        mask = torch.ones_like(probs, dtype=torch.bool)
        mask.scatter_(1, indices, False)
        probs[mask] = 0
    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        # keep smallest set with cumprob <= top_p
        cutoff = cumprobs > top_p
        # ensure at least the first token kept
        cutoff[..., 0] = False
        sorted_probs[cutoff] = 0
        # scatter back
        probs.zero_().scatter_(1, sorted_indices, sorted_probs)
    # renormalize
    probs.div_(probs.sum(dim=-1, keepdim=True).clamp_min_(1e-12))

def _sample_next_token(logits: torch.Tensor, temperature: float, top_k: int, top_p: float,
                       do_sample: bool) -> torch.Tensor:
    # logits: (B,V) -> (B,1)
    if not do_sample:
        return logits.argmax(dim=-1, keepdim=True)
    probs = torch.softmax(logits / max(1e-6, temperature), dim=-1)
    _top_k_top_p_filter(probs, top_k, top_p)
    return torch.multinomial(probs, num_samples=1)

# ------------------------- Main run (CP prefill + TP decode) -------------------------
def run_cp_prefill_tp_decode(
    seq_len,
    batch,
    model,
    device,
    mesh,
    cp_mesh,
    tp_mesh,
    sdpa_prefill_backend: SDPBackend,
    sdpa_decode_backend: SDPBackend,
    *,
    results_path,
    warmup_count: int,
    rotate_method: str,
    decode_steps: int,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    stop_at_eos: bool,
    kv_quant_mode: str,
    repo_name: Optional[str] = None,
    input_mode: str = "text",
    prompt: Optional[str] = None,
    input_path: Optional[str] = None,
    use_chat_template: bool = True,
    system_prompt: Optional[str] = "You are a helpful coding assistant.",
):
    rank  = dist.get_rank()
    world = dist.get_world_size()

    nvtx_label = f"CP{cp_mesh.mesh.shape[0]}xTP{tp_mesh.mesh.shape[0]}_SEQ{seq_len}_B{batch}"
    nvtx.range_push(nvtx_label)
    nvtx.range_push("Start")

    # warmup
    warmup(model, device, cp_mesh, sdpa_prefill_backend, warmup_count, seq_len, batch)
    cm.reset_comm()
    dist.barrier()

    # ----- 입력 준비 -----
    if repo_name is None:
        raise RuntimeError("Tokenizer requires --repo to be set.")
    tok = _ensure_tokenizer(repo_name)

    if input_mode == "text":
        if not prompt:
            raise RuntimeError("--input_mode text requires --prompt")
        iid_cpu, attn_cpu, pos_cpu = _tokenize_texts(tok, [prompt]*batch, seq_len, use_chat_template, system_prompt)
    elif input_mode == "file":
        if not input_path:
            raise RuntimeError("--input_mode file requires --input_path")
        lines = [ln.strip() for ln in Path(input_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) < batch: lines = lines + [lines[-1]] * (batch - len(lines))
        iid_cpu, attn_cpu, pos_cpu = _tokenize_texts(tok, lines[:batch], seq_len, use_chat_template, system_prompt)
    else:
        raise RuntimeError(f"Unsupported input_mode for this run: {input_mode}")

    input_ids = iid_cpu.to(device)
    attention_mask = attn_cpu.to(device)
    position_ids = pos_cpu.to(device)

    cp_size = cp_mesh.mesh.shape[0]
    B, T = input_ids.size()
    rem = T % cp_size
    if rem != 0:
        pad_left = cp_size - rem  # left pad so that (T + pad_left) % cp_size == 0

        pad_id = tok.pad_token_id if (tok is not None and tok.pad_token_id is not None) else (
            tok.eos_token_id if (tok is not None and tok.eos_token_id is not None) else 0
        )

        # build left pads on the same device/dtype
        pad_ids  = torch.full((B, pad_left), pad_id, dtype=input_ids.dtype, device=input_ids.device)
        pad_mask = torch.zeros((B, pad_left), dtype=attention_mask.dtype, device=attention_mask.device)
        pad_pos  = torch.zeros((B, pad_left), dtype=position_ids.dtype, device=position_ids.device)

        # concat on the left (dim=1)
        input_ids      = torch.cat([pad_ids,  input_ids],      dim=1)
        attention_mask = torch.cat([pad_mask, attention_mask], dim=1)
        position_ids   = torch.cat([pad_pos,  position_ids],   dim=1)

    # 타이머/이벤트
    wall_t0 = time.time()
    torch.cuda.synchronize()
    start_evt = torch.cuda.Event(True)
    end_evt   = torch.cuda.Event(True)

    start_evt.record()
    cm._PREFILL_START_TIME = time.time()

    # ===== PREFILL =====
    with torch.no_grad():
        nvtx.range_push("PREFILL_TOTAL")
        with sdpa_kernel(sdpa_prefill_backend):
            with context_parallel(cp_mesh,
                                  buffers=(input_ids, position_ids, attention_mask),
                                  buffer_seq_dims=(1, 1, 1)):
                nvtx.range_push("PREFILL_FORWARD")
                if kv_quant_mode == "int8":
                    with cm.kv_phase(), quant.apply_transform(int8_quant):
                        nvtx.range_push("KV_COMMUNICATION")
                        outputs = model(input_ids, attention_mask=attention_mask,
                                        position_ids=position_ids, use_cache=True)
                        nvtx.range_pop()
                else:
                    with cm.kv_phase():
                        nvtx.range_push("KV_COMMUNICATION")
                        outputs = model(input_ids, attention_mask=attention_mask,
                                        position_ids=position_ids, use_cache=True)
                        nvtx.range_pop()
                nvtx.range_pop()  # PREFILL_FORWARD
        nvtx.range_pop()  # PREFILL_TOTAL

    end_evt.record()
    cm._PREFILL_START_TIME = None
    end_evt.synchronize()
    torch.cuda.synchronize()

    # 집계/CSV
    wall_ms = (time.time() - wall_t0) * 1000.0
    gpu_ms  = start_evt.elapsed_time(end_evt)
    local_comm = cm.get_comm_tensor(device)
    agg_stats = cm.aggregate_run_metrics(local_comm, wall_ms, gpu_ms, device)

    if rank == 0:
        row = [
            world, seq_len, batch,
            agg_stats["kv_bytes_sum"] / 1e6, agg_stats["kv_time_max"],
            agg_stats["comm_bytes_sum"] / 1e6, agg_stats["comm_time_max"],
            agg_stats["wall_ms_max"],
        ]
        io.write_csv(results_path, row)
    dist.barrier()

    # ===== DECODE (generate-like) =====
    steps_to_run = max(decode_steps, max_new_tokens)
    if steps_to_run > 0:
        nvtx.range_push("KV_ROTATE_CP_TO_TP")
        rotated_past = rotate_kv_cache_from_cp_to_tp(
            outputs.past_key_values,
            cp_mesh, tp_mesh, method=rotate_method, seq_len=input_ids.size(1),
        )
        nvtx.range_pop()

        nvtx.range_push("DECODE_TOTAL_TP")
        with torch.no_grad():
            ids = input_ids
            pos = position_ids
            attn = attention_mask
            eos_id = tok.eos_token_id if stop_at_eos else None
            finished = torch.zeros((batch,), dtype=torch.bool, device=device)

            for step in range(steps_to_run):
                next_pos = pos[:, -1:] + 1
                with sdpa_kernel(sdpa_decode_backend):
                    out = model(
                        ids[:, -1:], position_ids=next_pos, attention_mask=attn,
                        use_cache=True, past_key_values=rotated_past
                    )
                logits = out.logits[:, -1, :]  # (B,V)

                # repetition penalty (in-place)
                if repetition_penalty != 1.0:
                    _apply_repetition_penalty_(logits, ids, repetition_penalty)

                # mask finished rows' logits so they keep generating eos
                if eos_id is not None and finished.any():
                    logits[finished, :] = -float("inf")
                    logits[finished, eos_id] = 0.0

                next_id = _sample_next_token(logits, temperature, top_k, top_p, do_sample)  # (B,1)

                # append & update
                ids = torch.cat([ids, next_id], dim=1)
                pos = torch.cat([pos, next_pos], dim=1)
                attn = torch.cat([attn, torch.ones((attn.size(0), 1), device=attn.device, dtype=attn.dtype)], dim=1)
                rotated_past = out.past_key_values

                # stop at eos
                if eos_id is not None:
                    finished |= (next_id.squeeze(1) == eos_id)
                    if bool(finished.all()):
                        break

        nvtx.range_pop()  # DECODE_TOTAL_TP

        # 최종 출력 (배치별, 새로 생성된 부분만)
        if rank == 0:
            orig_len = attention_mask.sum(dim=1).tolist()
            for bi in range(batch):
                gen_ids = ids[bi, int(orig_len[bi]):].tolist()
                text = tok.decode(gen_ids, skip_special_tokens=True)
                print("=" * 80)
                print(f"[BATCH {bi}]")
                print("-" * 80)
                print(text.strip())

    nvtx.range_pop()  # "Start"
    nvtx.range_pop()  # top label

# ------------------------- CLI -------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    p.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--results", type=str, default="cp_baseline.csv")

    p.add_argument("--seq_list", nargs="+", type=int, required=True)
    p.add_argument("--batch_list", nargs="+", type=int, required=True)

    # 입력
    p.add_argument("--input_mode", type=str, default="text", choices=["text","file"],
                   help="Use natural text inputs (default: text)")
    p.add_argument("--prompt", type=str, default=None, help="Used when --input_mode text")
    p.add_argument("--input_path", type=str, default=None, help="File for --input_mode file")
    p.add_argument("--use_chat_template", action="store_true", default=True)
    p.add_argument("--system_prompt", type=str, default="You are a helpful coding assistant.")

    # CP/TP
    p.add_argument("--load_balance", action="store_true", default=False)
    p.add_argument("--rotate", type=str, default="allgather", choices=["allgather", "alltoall"])
    p.add_argument("--warmup", type=int, default=0, help="Number of warmup sessions (default: 0)")
    p.add_argument("--kv_quant", type=str, default="none", choices=["none", "int8"])

    p.add_argument("--cp_size", type=int, default=None, help="CP group size")
    p.add_argument("--tp_size", type=int, default=None, help="TP group size")

    # 디코딩 품질 (generate-like)
    p.add_argument("--decode_steps", type=int, default=0, help="Greedy/sampling steps (if >0)")
    p.add_argument("--max_new_tokens", type=int, default=0, help="Alternative to decode_steps")
    p.add_argument("--do_sample", action="store_true", default=True)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--repetition_penalty", type=float, default=1.1)
    p.add_argument("--stop_at_eos", action="store_true", default=True)

    # SDPA backends
    p.add_argument("--sdpa_prefill", type=str, choices=["flash","efficient","math"], default="flash")
    p.add_argument("--sdpa_decode", type=str, choices=["flash","efficient","math"], default="efficient")
    return p.parse_args()

def _sdpa_choice(name: str) -> SDPBackend:
    if name == "flash": return SDPBackend.FLASH_ATTENTION
    if name == "efficient": return SDPBackend.EFFICIENT_ATTENTION
    return SDPBackend.MATH

def main():
    args = parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    try:
        dist.init_process_group(backend="nccl", device_id=local_rank)
    except TypeError:
        dist.init_process_group(backend="nccl")
    rank  = dist.get_rank()
    world = dist.get_world_size()

    set_rotate_method(args.rotate)
    if rank == 0:
        print(f"[CP/TP] rotate={args.rotate} kv_quant={args.kv_quant}")

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    # 모델 로드
    model = AutoModelForCausalLM.from_pretrained(
        args.repo, dtype=dtype, device_map=None
    ).to(device).eval()

    # CP/TP 크기 추정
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
    sdpa_prefill_backend = _sdpa_choice(args.sdpa_prefill)
    sdpa_decode_backend  = _sdpa_choice(args.sdpa_decode)

    # TP 제약 확인 (TP 가용 시)
    cfg = getattr(model, "config", None)
    num_heads = getattr(cfg, "num_attention_heads", None)
    hidden    = getattr(cfg, "hidden_size", None)
    if _TP_PARALLEL_AVAILABLE and tp_size > 1:
        if num_heads is not None:
            assert num_heads % tp_size == 0, f"num_heads({num_heads}) % tp_size({tp_size}) != 0"
        if hidden is not None:
            assert hidden % tp_size == 0, f"hidden_size({hidden}) % tp_size({tp_size}) != 0"

    # tokenizer 미리 로드 & pad 보정
    if rank == 0:
        print(f"[TOK] loading tokenizer for {args.repo} (padding_side=left, chat_template={args.use_chat_template})")
    tok = _ensure_tokenizer(args.repo)
    if hasattr(model, "resize_token_embeddings"):
        model.resize_token_embeddings(len(tok))

    # TP sharding
    if _TP_PARALLEL_AVAILABLE and tp_size > 1:
        if rank == 0:
            print("[TP] enabling tensor-parallel sharding...")
        model = apply_qwen2_tp(model, tp_mesh)
        dist.barrier()
        model.eval()

    # run
    decode_steps = args.decode_steps or args.max_new_tokens or 0
    for seq_len in args.seq_list:
        for batch in args.batch_list:
            if rank == 0:
                print(
                    f"[RUN] CP={cp_size} TP={tp_size} SEQ={seq_len} B={batch} "
                    f"RR={'on' if args.load_balance else 'off'} ROT={args.rotate} "
                    f"WU={args.warmup} Q={args.kv_quant} "
                    f"DEC_STEPS={decode_steps} SAMPLE={args.do_sample} T={args.temperature} "
                    f"TOPK={args.top_k} TOPP={args.top_p} REP={args.repetition_penalty} "
                    f"EOS={args.stop_at_eos} SDPA(P/D)={args.sdpa_prefill}/{args.sdpa_decode}"
                )
            run_cp_prefill_tp_decode(
                seq_len=seq_len,
                batch=batch,
                model=model,
                device=device,
                mesh=mesh,
                cp_mesh=cp_mesh,
                tp_mesh=tp_mesh,
                sdpa_prefill_backend=sdpa_prefill_backend,
                sdpa_decode_backend=sdpa_decode_backend,
                results_path=args.results,
                warmup_count=args.warmup,
                rotate_method=args.rotate,
                decode_steps=args.decode_steps,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                stop_at_eos=args.stop_at_eos,
                kv_quant_mode=args.kv_quant,
                repo_name=args.repo,
                input_mode=args.input_mode,
                prompt=args.prompt,
                input_path=args.input_path,
                use_chat_template=args.use_chat_template,
                system_prompt=args.system_prompt,
            )

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
