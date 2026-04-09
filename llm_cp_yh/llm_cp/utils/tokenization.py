import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from typing import List, Tuple
import json
from pathlib import Path

def _ensure_tokenizer(repo: str) -> PreTrainedTokenizerBase:
    tok = AutoTokenizer.from_pretrained(repo, use_fast=True)
    if tok.pad_token is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        else:
            tok.add_special_tokens({"pad_token": "<|pad|>"})
    tok.padding_side = "left"
    return tok

def _tokenize_texts(
    tokenizer: PreTrainedTokenizerBase, texts: List[str], seq_len: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    enc = tokenizer(
        texts,
        max_length=seq_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
        return_attention_mask=True,
    )
    input_ids: torch.Tensor = enc.input_ids
    attn: torch.Tensor = enc.attention_mask
    # 좌측 패딩 기준 position_ids: 유효 토큰에 대해 0..(len-1), pad는 0으로 clamp
    pos: torch.Tensor = (attn.cumsum(dim=1) - 1).clamp(min=0)
    return input_ids, pos, attn


def _build_text_batch_from_prompt(
    tokenizer: PreTrainedTokenizerBase, prompt: str, batch: int, seq_len: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    texts = [prompt] * batch
    return _tokenize_texts(tokenizer, texts, seq_len)


def _build_text_batch_from_file(
    tokenizer: PreTrainedTokenizerBase, path: str, batch: int, seq_len: int, repeat_last: bool=True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"Empty text file: {path}")
    if len(lines) < batch:
        if repeat_last:
            lines = lines + [lines[-1]] * (batch - len(lines))
        else:
            raise RuntimeError(f"Not enough lines in {path} for batch={batch}")
    texts = lines[:batch]
    return _tokenize_texts(tokenizer, texts, seq_len)


def _build_text_batch_from_longbench_v2(
    tokenizer: PreTrainedTokenizerBase,
    path: str,
    batch: int,
    seq_len: int,
    text_field: str = "text",
    offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    LongBench v2 JSONL 어댑터 (필드 이름이 태스크별로 다를 수 있어 text_field로 지정)
    각 줄은 JSON 객체. 우선 text_field, 없으면 input→query 순으로 사용.
    """
    items: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if text_field in obj and isinstance(obj[text_field], str):
                items.append(obj[text_field])
            elif "input" in obj and isinstance(obj["input"], str):
                items.append(obj["input"])
            elif "query" in obj and isinstance(obj["query"], str):
                items.append(obj["query"])
    if not items:
        raise RuntimeError(f"No textual instances found in {path} (fields tried: {text_field}/input/query)")
    if offset >= len(items):
        raise RuntimeError(f"offset {offset} >= dataset size {len(items)}")
    slice_items = items[offset: offset + batch]
    if len(slice_items) < batch:
        slice_items = slice_items + [slice_items[-1]] * (batch - len(slice_items))
    return _tokenize_texts(tokenizer, slice_items, seq_len)