import os
import heapq
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as fc
from torch.distributed.device_mesh import DeviceMesh

from .quant_dual import CommTransform


_MERGE_CONFIG = {
    "similarity_threshold": 0.95,
    "preserve_load_balance_chunks": True,
}

_MERGE_ENABLED = False
_ORIGINAL_RING_ATTENTION = None
_ORIGINAL_ALLTOALL_FUNCTIONS = {}
_MERGE_RING_ATTENTION_CALL_COUNT = 0
_MERGE_ACTIVE_CALL_ID = None


def _merge_log_enabled() -> bool:
    return os.environ.get("LONGBENCH_LOG_KV_MERGE", "0") == "1"


def _rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def _resolve_process_group(group):
    if group is None:
        return None
    if isinstance(group, DeviceMesh):
        return group.get_group()
    return group


def _maybe_expand_kv_heads(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand KV heads to match Q heads for GQA, if needed."""
    if q.dim() < 2 or k.dim() < 2:
        return k, v
    q_heads = q.size(1)
    kv_heads = k.size(1)
    if q_heads == kv_heads:
        return k, v
    if kv_heads <= 0 or q_heads % kv_heads != 0:
        return k, v
    repeat_factor = q_heads // kv_heads
    return k.repeat_interleave(repeat_factor, dim=1), v.repeat_interleave(repeat_factor, dim=1)


def _merge_log(msg: str) -> None:
    if not _merge_log_enabled():
        return
    if dist.is_initialized():
        try:
            rank = dist.get_rank()
        except Exception:
            rank = 0
    else:
        rank = 0
    print(f"[KV-MERGE][r{rank}] {msg}", flush=True)


def _get_current_layer_id() -> int:
    if _MERGE_ACTIVE_CALL_ID is not None:
        return int(_MERGE_ACTIVE_CALL_ID)
    try:
        from .recomputation_dual import _get_current_layer_id as _g
        return _g()
    except Exception:
        return int(_MERGE_RING_ATTENTION_CALL_COUNT)


def enable_similarity_merge(
    similarity_threshold: float = 0.95,
    preserve_load_balance_chunks: bool = True,
):
    global _MERGE_ENABLED
    _MERGE_CONFIG["similarity_threshold"] = float(similarity_threshold)
    _MERGE_CONFIG["preserve_load_balance_chunks"] = bool(
        preserve_load_balance_chunks
    )
    _MERGE_ENABLED = True
    if _rank0():
        print(
            "[KV-MERGE] Enabled: "
            f"threshold={_MERGE_CONFIG['similarity_threshold']:.4f}, "
            f"preserve_lb_chunks={_MERGE_CONFIG['preserve_load_balance_chunks']}",
            flush=True,
        )


def disable_similarity_merge():
    global _MERGE_ENABLED
    _MERGE_ENABLED = False
    if _rank0():
        print("[KV-MERGE] Disabled", flush=True)


def similarity_merge_enabled() -> bool:
    return _MERGE_ENABLED


@dataclass
class GroupInfo:
    start: int
    end: int

    @property
    def size(self) -> int:
        return self.end - self.start


def _normalize_rows(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x.float(), dim=-1, eps=1e-12)


def _flatten_token_features(x: torch.Tensor) -> torch.Tensor:
    # Similarity is intentionally token-level, not head-aware.
    return x.float().flatten(1)


def _consecutive_cosine(tokens: torch.Tensor) -> torch.Tensor:
    if tokens.size(0) <= 1:
        return torch.empty(0, device=tokens.device, dtype=torch.float32)
    normalized = _normalize_rows(_flatten_token_features(tokens))
    return (normalized[:-1] * normalized[1:]).sum(dim=-1)


def _initial_groups(consecutive_sim: torch.Tensor, length: int, threshold: float) -> list[GroupInfo]:
    groups: list[GroupInfo] = []
    start = 0
    for idx in range(max(0, length - 1)):
        if float(consecutive_sim[idx].item()) < threshold:
            groups.append(GroupInfo(start=start, end=idx + 1))
            start = idx + 1
    groups.append(GroupInfo(start=start, end=length))
    return groups


def _boundary_similarity(consecutive_sim: torch.Tensor, left: GroupInfo, right: GroupInfo) -> float:
    boundary = left.end - 1
    if boundary < 0 or boundary >= consecutive_sim.numel():
        return float("-inf")
    return float(consecutive_sim[boundary].item())


def _merge_adjacent_groups(groups: list[GroupInfo], consecutive_sim: torch.Tensor, target_groups: int) -> list[GroupInfo]:
    groups = list(groups)
    while len(groups) > target_groups:
        best_idx = 0
        best_score = float("-inf")
        for idx in range(len(groups) - 1):
            score = _boundary_similarity(consecutive_sim, groups[idx], groups[idx + 1])
            if score > best_score:
                best_score = score
                best_idx = idx
        merged = GroupInfo(start=groups[best_idx].start, end=groups[best_idx + 1].end)
        groups[best_idx:best_idx + 2] = [merged]
    return groups


def _group_internal_split_score(consecutive_sim: torch.Tensor, group: GroupInfo) -> tuple[float, int]:
    if group.size <= 1:
        return float("inf"), -1
    sims = consecutive_sim[group.start:group.end - 1]
    min_value, min_idx = torch.min(sims, dim=0)
    return float(min_value.item()), int(group.start + min_idx.item())


def _split_groups(groups: list[GroupInfo], consecutive_sim: torch.Tensor, target_groups: int) -> list[GroupInfo]:
    groups = list(groups)
    if len(groups) >= target_groups:
        return groups

    # Greedy split with incremental updates. This preserves the same
    # weakest-boundary splitting rule as the original implementation, but
    # avoids rescanning every group on every iteration.
    active_groups: dict[int, GroupInfo] = {idx: group for idx, group in enumerate(groups)}
    next_group_id = len(groups)
    heap: list[tuple[float, int, int]] = []

    def push_candidate(group_id: int, group: GroupInfo) -> None:
        score, split_boundary = _group_internal_split_score(consecutive_sim, group)
        if split_boundary >= 0:
            heapq.heappush(heap, (score, split_boundary, group_id))

    for group_id, group in active_groups.items():
        push_candidate(group_id, group)

    while len(active_groups) < target_groups:
        while heap:
            score, split_boundary, group_id = heapq.heappop(heap)
            group = active_groups.get(group_id)
            if group is None:
                continue
            current_score, current_boundary = _group_internal_split_score(
                consecutive_sim, group
            )
            if current_boundary < 0:
                break
            if (
                abs(current_score - score) > 1e-12
                or current_boundary != split_boundary
            ):
                heapq.heappush(heap, (current_score, current_boundary, group_id))
                continue
            left = GroupInfo(start=group.start, end=split_boundary + 1)
            right = GroupInfo(start=split_boundary + 1, end=group.end)
            del active_groups[group_id]
            left_id = next_group_id
            next_group_id += 1
            right_id = next_group_id
            next_group_id += 1
            active_groups[left_id] = left
            active_groups[right_id] = right
            push_candidate(left_id, left)
            push_candidate(right_id, right)
            break
        else:
            raise RuntimeError(
                f"Unable to split groups to reach target={target_groups}; "
                f"current={len(active_groups)}"
            )

    return sorted(active_groups.values(), key=lambda group: group.start)


def _allocate_segment_targets(lengths: list[int], total_target: int) -> list[int]:
    if sum(lengths) == 0:
        return [0 for _ in lengths]
    raw = [length / 2.0 for length in lengths]
    targets = [int(v) for v in raw]
    deficit = total_target - sum(targets)
    if deficit > 0:
        remainders = sorted(
            range(len(lengths)),
            key=lambda idx: (-(raw[idx] - targets[idx]), idx),
        )
        for idx in remainders[:deficit]:
            targets[idx] += 1
    return targets


def _compute_segment_groups(tokens: torch.Tensor, target_tokens: int, threshold: float) -> list[GroupInfo]:
    length = tokens.size(0)
    if length == 0:
        return []
    if target_tokens <= 0 or target_tokens > length:
        raise ValueError(
            f"Invalid target_tokens={target_tokens} for segment length={length}"
        )
    if target_tokens == length:
        return [GroupInfo(i, i + 1) for i in range(length)]

    consecutive_sim = _consecutive_cosine(tokens).cpu()
    if _merge_log_enabled() and consecutive_sim.numel() > 0:
        sim_cpu = consecutive_sim.detach().float().cpu()
        quantiles = torch.quantile(
            sim_cpu,
            torch.tensor([0.25, 0.50, 0.75], dtype=sim_cpu.dtype),
        )
        above = int((sim_cpu >= threshold).sum().item())
        _merge_log(
            f"segment_sim_stats len={length} target={target_tokens} threshold={threshold:.4f} "
            f"min={float(sim_cpu.min().item()):.6f} max={float(sim_cpu.max().item()):.6f} "
            f"mean={float(sim_cpu.mean().item()):.6f} "
            f"p25={float(quantiles[0].item()):.6f} p50={float(quantiles[1].item()):.6f} "
            f"p75={float(quantiles[2].item()):.6f} above_thresh={above}/{sim_cpu.numel()}"
        )
    groups = _initial_groups(consecutive_sim, length, threshold)
    _merge_log(
        f"segment_init len={length} target={target_tokens} threshold={threshold:.4f} "
        f"initial_groups={[g.size for g in groups]}"
    )
    if len(groups) > target_tokens:
        groups = _merge_adjacent_groups(groups, consecutive_sim, target_tokens)
    elif len(groups) < target_tokens:
        groups = _split_groups(groups, consecutive_sim, target_tokens)
    _merge_log(
        f"segment_final len={length} target={target_tokens} "
        f"final_groups={[g.size for g in groups]}"
    )
    return groups


def _merge_groups_for_segment(
    k_seg: torch.Tensor,
    v_seg: torch.Tensor,
    groups: list[GroupInfo],
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    merged_k = []
    merged_v = []
    pivots = []
    for group in groups:
        k_group = k_seg[group.start:group.end]
        v_group = v_seg[group.start:group.end]
        centroid = k_group.float().mean(dim=0)
        distances = ((k_group.float() - centroid) ** 2).flatten(1).sum(dim=1)
        pivot = int(group.start + torch.argmin(distances).item())
        pivots.append(pivot)
        pivot_k = k_seg[pivot].float()
        num_features = int(k_group[0].numel())
        group_size = max(1, group.size)
        head_dim = int(k_group.shape[-1]) if k_group.dim() >= 1 else 1
        sigma = (2.0 * group_size) ** 0.5 * (float(head_dim) ** 0.5)
        pivot_dist = ((k_group.float() - pivot_k) ** 2).flatten(1).sum(dim=1)
        pivot_dist = pivot_dist / max(float(num_features), 1.0)
        weights = torch.exp(-pivot_dist / max(2.0 * sigma * sigma, 1e-12))
        weights = weights / weights.sum().clamp_min(1e-12)
        weights = weights.to(k_group.dtype)
        weight_view = weights.view(weights.size(0), *([1] * (k_group.dim() - 1)))
        _merge_log(
            f"group start={group.start} end={group.end} size={group.size} pivot={pivot} "
            f"num_features={num_features} head_dim={head_dim} sigma={sigma:.4f} "
            f"weights={[round(float(w), 6) for w in weights.float().cpu().tolist()]}"
        )
        merged_k.append((weight_view * k_group).sum(dim=0, keepdim=True))
        merged_v.append((weight_view * v_group).sum(dim=0, keepdim=True))
    return torch.cat(merged_k, dim=0), torch.cat(merged_v, dim=0), pivots


def similarity_merge_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    seq_dim: int,
    similarity_threshold: float = 0.95,
    preserve_load_balance_chunks: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if key.shape != value.shape:
        raise ValueError(
            f"Key/value shape mismatch: {tuple(key.shape)} vs {tuple(value.shape)}"
        )
    if key.dim() not in (3, 4):
        raise ValueError(
            f"Expected rank-3 or rank-4 KV tensors, got shape={tuple(key.shape)}"
        )

    seq_len = int(key.size(seq_dim))
    if seq_len <= 0 or seq_len % 2 != 0:
        raise ValueError(
            f"Similarity merge requires an even sequence length, got seq_len={seq_len}"
        )

    key_seq_first = key.movedim(seq_dim, 0).contiguous()
    value_seq_first = value.movedim(seq_dim, 0).contiguous()
    flat_tokens = _flatten_token_features(key_seq_first)

    target_tokens = seq_len // 2
    if preserve_load_balance_chunks and seq_len % 2 == 0:
        half = seq_len // 2
        segment_lengths = [half, seq_len - half]
    else:
        segment_lengths = [seq_len]
    segment_targets = _allocate_segment_targets(segment_lengths, target_tokens)

    merged_key_segments = []
    merged_value_segments = []
    group_sizes = []
    pivots = []
    start = 0
    for segment_len, segment_target in zip(segment_lengths, segment_targets):
        end = start + segment_len
        seg_tokens = flat_tokens[start:end]
        seg_groups = _compute_segment_groups(
            seg_tokens,
            target_tokens=segment_target,
            threshold=similarity_threshold,
        )
        merged_k_seg, merged_v_seg, seg_pivots = _merge_groups_for_segment(
            key_seq_first[start:end],
            value_seq_first[start:end],
            seg_groups,
        )
        merged_key_segments.append(merged_k_seg)
        merged_value_segments.append(merged_v_seg)
        group_sizes.extend([group.size for group in seg_groups])
        pivots.extend(seg_pivots)
        start = end

    merged_key = torch.cat(merged_key_segments, dim=0).movedim(0, seq_dim).contiguous()
    merged_value = torch.cat(merged_value_segments, dim=0).movedim(0, seq_dim).contiguous()

    meta = {
        "input_tokens": seq_len,
        "output_tokens": int(merged_key.size(seq_dim)),
        "target_tokens": target_tokens,
        "segment_lengths": segment_lengths,
        "segment_targets": segment_targets,
        "group_sizes": group_sizes,
        "pivot_indices": pivots,
    }
    _merge_log(
        f"merge_complete seq_dim={seq_dim} input_shape={tuple(key.shape)} output_shape={tuple(merged_key.shape)} "
        f"segment_lengths={segment_lengths} segment_targets={segment_targets} "
        f"group_sizes={group_sizes} pivots={pivots}"
    )
    return merged_key, merged_value, meta


def _log_merge_event(
    group,
    seq_dim: int,
    original_key: torch.Tensor,
    merged_key: torch.Tensor,
    meta: dict,
):
    if not _merge_log_enabled():
        return
    pg = _resolve_process_group(group)
    if dist.is_initialized():
        global_rank = dist.get_rank()
        cp_rank = dist.get_rank(pg) if pg is not None else global_rank
        cp_world_size = dist.get_world_size(pg) if pg is not None else dist.get_world_size()
    else:
        global_rank = 0
        cp_rank = 0
        cp_world_size = 1
    print(
        f"[KV-MERGE] global_rank={global_rank} cp_rank={cp_rank}/{cp_world_size} "
        f"seq_dim={seq_dim} in_seq={meta['input_tokens']} out_seq={meta['output_tokens']} "
        f"group_count={len(meta['group_sizes'])} groups={meta['group_sizes']} "
        f"orig_shape={tuple(original_key.shape)} merged_shape={tuple(merged_key.shape)}",
        flush=True,
    )


def _patch_alltoall_rotater_for_similarity_merge():
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    if "_AllToAllRotater_exchange_buffers_merge_ring" not in _ORIGINAL_ALLTOALL_FUNCTIONS:
        _ORIGINAL_ALLTOALL_FUNCTIONS["_AllToAllRotater_exchange_buffers_merge_ring"] = (
            _AllToAllRotater.exchange_buffers
        )
    if "_AllToAllRotater_next_buffer_merge_ring" not in _ORIGINAL_ALLTOALL_FUNCTIONS:
        _ORIGINAL_ALLTOALL_FUNCTIONS["_AllToAllRotater_next_buffer_merge_ring"] = (
            _AllToAllRotater.next_buffer
        )

    def patched_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
        if not _MERGE_ENABLED:
            return _ORIGINAL_ALLTOALL_FUNCTIONS[
                "_AllToAllRotater_exchange_buffers_merge_ring"
            ](self, curr_buffer)

        current_layer = _get_current_layer_id()
        if getattr(self, "_merge_layer", None) != current_layer:
            self._merge_layer = current_layer
            self._merge_step = 0
            self._merge_flat_buf = None

        step = getattr(self, "_merge_step", 0)
        size = dist.get_world_size(self._pg)
        dsts = list(range(1, size)) + [0]

        if step == 0:
            send_flat = curr_buffer.contiguous().view(-1)
        else:
            send_flat = getattr(self, "_merge_flat_buf", None)
            if send_flat is None:
                send_flat = curr_buffer.contiguous().view(-1)

        _merge_log(
            f"alltoall_exchange layer={current_layer} step={step} "
            f"send_numel={send_flat.numel()} send_shape={tuple(send_flat.shape)}"
        )

        self._buffer = fc.permute_tensor(send_flat, dsts, self._pg)
        self._merge_flat_buf = send_flat
        self._merge_step = step + 1
        return None

    def patched_next_buffer(self) -> torch.Tensor:
        current_layer = _get_current_layer_id()
        if getattr(self, "_merge_layer", None) != current_layer:
            return _ORIGINAL_ALLTOALL_FUNCTIONS[
                "_AllToAllRotater_next_buffer_merge_ring"
            ](self)

        assert self._buffer is not None
        recv = self._buffer.wait() if hasattr(self._buffer, "wait") else self._buffer
        self._merge_flat_buf = recv.contiguous()
        _merge_log(
            f"alltoall_next layer={current_layer} step={getattr(self, '_merge_step', None)} "
            f"recv_numel={recv.numel()} recv_shape={tuple(recv.shape)}"
        )
        return self._merge_flat_buf

    _AllToAllRotater.exchange_buffers = patched_exchange_buffers
    _AllToAllRotater.next_buffer = patched_next_buffer
    _AllToAllRotater._patched_for_similarity_merge = True


def _restore_alltoall_rotater_for_similarity_merge():
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    orig_ex = _ORIGINAL_ALLTOALL_FUNCTIONS.get(
        "_AllToAllRotater_exchange_buffers_merge_ring"
    )
    orig_nb = _ORIGINAL_ALLTOALL_FUNCTIONS.get(
        "_AllToAllRotater_next_buffer_merge_ring"
    )
    if orig_ex is not None:
        _AllToAllRotater.exchange_buffers = orig_ex
        del _ORIGINAL_ALLTOALL_FUNCTIONS[
            "_AllToAllRotater_exchange_buffers_merge_ring"
        ]
    if orig_nb is not None:
        _AllToAllRotater.next_buffer = orig_nb
        del _ORIGINAL_ALLTOALL_FUNCTIONS[
            "_AllToAllRotater_next_buffer_merge_ring"
        ]
    if hasattr(_AllToAllRotater, "_patched_for_similarity_merge"):
        try:
            delattr(_AllToAllRotater, "_patched_for_similarity_merge")
        except Exception:
            pass


def _patch_ring_attention_for_similarity_merge():
    global _ORIGINAL_RING_ATTENTION, _MERGE_ACTIVE_CALL_ID, _MERGE_RING_ATTENTION_CALL_COUNT
    import torch.distributed.tensor.experimental._attention as attention_module
    from torch.distributed.tensor.experimental._attention import (
        _CausalBehavior,
        _SDPAMerger,
        _cp_options,
        _create_rotater,
        _is_causal_behavior,
    )

    if _ORIGINAL_RING_ATTENTION is None:
        _ORIGINAL_RING_ATTENTION = attention_module._templated_ring_attention

    def patched_ring_attention(
        group,
        seq_dim,
        op,
        query,
        key,
        value,
        is_causal=False,
        **kwargs,
    ):
        global _MERGE_ACTIVE_CALL_ID, _MERGE_RING_ATTENTION_CALL_COUNT
        if not _MERGE_ENABLED:
            return _ORIGINAL_RING_ATTENTION(
                group, seq_dim, op, query, key, value, is_causal, **kwargs
            )

        if is_causal and (query.size(2) != key.size(2)):
            raise NotImplementedError(
                "is_causal requires the same query and context sequence lengths"
            )
        if not is_causal and _cp_options.enable_load_balance:
            raise RuntimeError("Load balancing requires `is_causal=True`.")

        pg = _resolve_process_group(group)
        assert isinstance(pg, dist.ProcessGroup), (
            "process group must be single dimension"
        )
        rank = dist.get_rank(pg)
        size = dist.get_world_size(pg)

        key = key.contiguous()
        value = value.contiguous()

        preserve_lb = bool(_MERGE_CONFIG["preserve_load_balance_chunks"]) and bool(
            _cp_options.enable_load_balance
        )
        call_id = _MERGE_RING_ATTENTION_CALL_COUNT
        _MERGE_ACTIVE_CALL_ID = call_id
        try:
            _merge_log(
                f"ring_enter call_id={call_id} rotate_method={_cp_options.rotate_method} "
                f"load_balance={_cp_options.enable_load_balance} seq_dim={seq_dim} "
                f"q_shape={tuple(query.shape)} k_shape={tuple(key.shape)} v_shape={tuple(value.shape)}"
            )
            send_key, send_value, merge_meta = similarity_merge_kv(
                key,
                value,
                seq_dim=seq_dim,
                similarity_threshold=float(_MERGE_CONFIG["similarity_threshold"]),
                preserve_load_balance_chunks=preserve_lb,
            )
            _log_merge_event(group, seq_dim, key, send_key, merge_meta)

            send_key_numel = send_key.numel()
            send_key_shape = tuple(send_key.shape)
            send_value_shape = tuple(send_value.shape)
            _merge_log(
                f"ring_local_merged call_id={call_id} send_key_shape={send_key_shape} "
                f"send_value_shape={send_value_shape} send_key_numel={send_key_numel} "
                f"send_value_numel={send_value.numel()}"
            )

            sdpa_merger = _SDPAMerger(_cp_options.convert_to_f32, seq_dim=seq_dim)
            rotater = _create_rotater(pg, 2)
            next_kv = None
            rest = []

            for i in range(size):
                if i > 0:
                    # Receive merged KV from the previous rank in the ring.
                    next_kv = rotater.next_buffer()
                    curr_key = next_kv[:send_key_numel].reshape(send_key_shape)
                    curr_value = next_kv[send_key_numel:].reshape(send_value_shape)
                    _merge_log(
                        f"ring_recv call_id={call_id} iter={i} "
                        f"recv_flat_shape={tuple(next_kv.shape)} curr_key_shape={tuple(curr_key.shape)} "
                        f"curr_value_shape={tuple(curr_value.shape)}"
                    )
                else:
                    # i=0: use FULL local KV for the local SDPA so that is_causal=True
                    # works correctly.  With merged (half-length) KV the bottom-right
                    # causal mask zeros out the first seq_len//2 queries and fixes their
                    # LSE at +inf, making all subsequent SDPAMerger updates a no-op for
                    # those positions.  Only the buffer we *send* into the ring is merged.
                    curr_key = key
                    curr_value = value

                if i < (size - 1):
                    # At i=0 send the pre-merged KV; at i>0 forward what we received.
                    kv_to_send = (
                        torch.cat([send_key.flatten(), send_value.flatten()])
                        if i == 0
                        else torch.cat([curr_key.flatten(), curr_value.flatten()])
                    )
                    _merge_log(
                        f"ring_send call_id={call_id} iter={i} "
                        f"curr_key_shape={tuple(curr_key.shape)} curr_value_shape={tuple(curr_value.shape)} "
                        f"send_flat_shape={tuple(kv_to_send.shape)} send_numel={kv_to_send.numel()}"
                    )
                    next_kv = rotater.exchange_buffers(kv_to_send)

                is_causal_behavior = _is_causal_behavior(
                    rank=rank, world_size=size, i=i, is_causal=is_causal
                )
                if is_causal_behavior == _CausalBehavior.SKIP:
                    _merge_log(f"ring_skip call_id={call_id} iter={i}")
                    continue

                if i == 0 or (not _cp_options.enable_load_balance or not is_causal):
                    q, k, v, partial = (query, curr_key, curr_value, False)
                elif i <= rank:
                    q, k, v, partial = (
                        query,
                        curr_key.chunk(2, dim=2)[0],
                        curr_value.chunk(2, dim=2)[0],
                        False,
                    )
                else:
                    q, k, v, partial = query.chunk(2, dim=2)[1], curr_key, curr_value, True

                _merge_log(
                    f"ring_attn call_id={call_id} iter={i} partial={partial} "
                    f"q_shape={tuple(q.shape)} k_shape={tuple(k.shape)} v_shape={tuple(v.shape)} "
                    f"is_causal_behavior={is_causal_behavior.value}"
                )

                k_attn, v_attn = _maybe_expand_kv_heads(q, k, v)
                out, logsumexp, *rest = op(
                    q,
                    k_attn,
                    v_attn,
                    is_causal=is_causal_behavior.value,
                    **kwargs,
                )
                sdpa_merger.step(out, logsumexp, partial)

            return *sdpa_merger.results(), *rest
        finally:
            _merge_log(f"ring_exit call_id={call_id}")
            _MERGE_ACTIVE_CALL_ID = None
            _MERGE_RING_ATTENTION_CALL_COUNT += 1

    attention_module._templated_ring_attention = patched_ring_attention


def _restore_original_ring_attention():
    global _ORIGINAL_RING_ATTENTION
    if _ORIGINAL_RING_ATTENTION is None:
        return
    import torch.distributed.tensor.experimental._attention as attention_module

    attention_module._templated_ring_attention = _ORIGINAL_RING_ATTENTION


class SimilarityMergeTransform(CommTransform):
    def __init__(
        self,
        similarity_threshold: float = 0.95,
        preserve_load_balance_chunks: bool = True,
    ):
        self.similarity_threshold = float(similarity_threshold)
        self.preserve_load_balance_chunks = bool(preserve_load_balance_chunks)
        self._runtime_active = False

    def setup(self):
        enable_similarity_merge(
            similarity_threshold=self.similarity_threshold,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
        )
        _patch_ring_attention_for_similarity_merge()
        _patch_alltoall_rotater_for_similarity_merge()
        self._runtime_active = True
        if _rank0():
            print("✓ Similarity KV merge ready", flush=True)

    def cleanup(self):
        disable_similarity_merge()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_similarity_merge()
        self._runtime_active = False

    def ensure_active(self):
        if self._runtime_active:
            return
        enable_similarity_merge(
            similarity_threshold=self.similarity_threshold,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
        )
        _patch_ring_attention_for_similarity_merge()
        _patch_alltoall_rotater_for_similarity_merge()
        self._runtime_active = True

    def suspend_for_decode(self):
        if not self._runtime_active:
            return
        disable_similarity_merge()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_similarity_merge()
        self._runtime_active = False

    def pre(self, op_name: str, args, kwargs, scope: dict):
        return args, kwargs, None

    def post(self, op_name: str, out, token, scope: dict):
        return out


def make_similarity_merge_transform(
    similarity_threshold: float = 0.95,
    preserve_load_balance_chunks: bool = True,
) -> SimilarityMergeTransform:
    return SimilarityMergeTransform(
        similarity_threshold=similarity_threshold,
        preserve_load_balance_chunks=preserve_load_balance_chunks,
    )
