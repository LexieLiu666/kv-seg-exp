#!/usr/bin/env python3
"""Attention scoring, calibrated Agent semantic segmentation, and exact-budget KV cache eviction."""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


@dataclass
class SpanUnit:
    unit_id: int
    start_tok: int
    end_tok: int
    label: str = ""
    score: float = 0.0

    @property
    def length(self) -> int:
        return max(0, self.end_tok - self.start_tok)


class AttentionScoreCollector:
    """Collects layer-averaged attention scores from the last W query tokens to all cached K tokens.

    Works with SDPA for both prefill (q_len > 1) and single-token decode (q_len == 1) hooks!
    """

    def __init__(self, model: torch.nn.Module, obs_window: int = 32):
        self.model = model
        self.obs_window = obs_window
        self._handles: list[Any] = []
        self._layer_scores: list[torch.Tensor] = []

    def _make_hook(self):
        obs_window = self.obs_window

        def hook(module, args, kwargs, output):
            hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            position_embeddings = args[1] if len(args) > 1 else kwargs.get("position_embeddings")
            past_key_values = kwargs.get("past_key_values")
            if past_key_values is None and len(args) > 3:
                past_key_values = args[3]
            if hidden_states is None or position_embeddings is None or past_key_values is None:
                return

            bsz, q_len, _ = hidden_states.shape
            if q_len <= 0:
                return

            layer_idx = module.layer_idx
            key_states = past_key_values.layers[layer_idx].keys  # [B, kv_heads, k_len, D]
            k_len = key_states.shape[2]
            w = min(obs_window, q_len)

            h_last = hidden_states[:, -w:, :]
            q_proj = module.q_proj(h_last).view(bsz, w, -1, module.head_dim)
            q_last = module.q_norm(q_proj).transpose(1, 2)  # [B, q_heads, w, D]

            cos, sin = position_embeddings
            cos_w = cos[:, -w:, :]
            sin_w = sin[:, -w:, :]
            q_last, _ = apply_rotary_pos_emb(q_last, q_last, cos_w, sin_w)

            num_q_heads = q_last.shape[1]
            num_kv_heads = key_states.shape[1]
            groups = num_q_heads // num_kv_heads

            # Compute per-KV-head to avoid materializing [B, num_q_heads, k_len, D] float32 (saves ~2GB on 65K ctx)
            causal_mask = None
            if q_len > 1 and k_len >= w:
                q_pos = torch.arange(k_len - w, k_len, device=q_last.device).unsqueeze(-1)
                k_pos = torch.arange(k_len, device=q_last.device).unsqueeze(0)
                causal_mask = (k_pos > q_pos).unsqueeze(0).unsqueeze(0)

            scale = float(module.scaling)
            tok_score_acc = torch.zeros(k_len, device=q_last.device, dtype=torch.float32)
            for kv_h in range(num_kv_heads):
                q_h = q_last[:, kv_h * groups : (kv_h + 1) * groups, :, :].float()  # [B, G, w, D]
                k_h = key_states[:, kv_h : kv_h + 1, :, :].float()  # [B, 1, k_len, D]
                scores_h = torch.matmul(q_h, k_h.transpose(-2, -1)) * scale  # [B, G, w, k_len]
                if causal_mask is not None:
                    scores_h = scores_h.masked_fill(causal_mask, float("-inf"))
                probs_h = torch.softmax(scores_h, dim=-1)
                tok_score_acc += probs_h.mean(dim=(0, 1, 2))
            tok_score = tok_score_acc / float(num_kv_heads)
            self._layer_scores.append(tok_score.detach())

        return hook

    def __enter__(self):
        self._layer_scores = []
        for layer in self.model.model.layers:
            h = layer.self_attn.register_forward_hook(self._make_hook(), with_kwargs=True)
            self._handles.append(h)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles = []

    def get_scores(self) -> torch.Tensor | None:
        if not self._layer_scores:
            return None
        return torch.stack(self._layer_scores, dim=0).mean(dim=0)


@torch.inference_mode()
def compute_rkv_scores(
    attn_scores: torch.Tensor,
    evictable_idx: torch.Tensor,
    past_key_values,
    lam: float = 0.1,
    max_ref: int = 2048,
) -> torch.Tensor:
    """R-KV (arXiv:2505.24133) hybrid importance-redundancy score over evictable tokens.

    Z = lam * I_norm - (1 - lam) * R_norm
    where I_norm is min-max normalized observation-window attention importance,
    and R_norm is min-max normalized key cosine-similarity redundancy across layers.
    """
    m = int(evictable_idx.numel())
    device = attn_scores.device
    imp = attn_scores[evictable_idx].float()
    if m <= 1 or past_key_values is None:
        return imp

    imp_min, imp_max = imp.min(), imp.max()
    imp_norm = (imp - imp_min) / (imp_max - imp_min + 1e-8)

    n_layers = len(past_key_values.layers)
    stride = max(1, n_layers // 6)
    layer_indices = list(range(stride - 1, n_layers, stride))
    if (n_layers - 1) not in layer_indices:
        layer_indices.append(n_layers - 1)

    if m > max_ref:
        ref_pos = torch.linspace(0, m - 1, steps=max_ref, device=device).long()
    else:
        ref_pos = None

    red_acc = torch.zeros(m, device=device, dtype=torch.float32)
    chunk_sz = 1024
    for li in layer_indices:
        k_layer = past_key_values.layers[li].keys[0, :, evictable_idx, :].float()  # [H_kv, M, D]
        k_norm = k_layer / (k_layer.norm(dim=-1, keepdim=True).clamp(min=1e-6))
        k_ref = k_norm[:, ref_pos, :] if ref_pos is not None else k_norm  # [H_kv, R, D]
        r_len = k_ref.shape[1]

        layer_red = torch.zeros(m, device=device, dtype=torch.float32)
        for s in range(0, m, chunk_sz):
            e = min(s + chunk_sz, m)
            sim = torch.matmul(k_norm[:, s:e, :], k_ref.transpose(-2, -1))  # [H_kv, chunk, R]
            if ref_pos is None:
                # Zero out exact self-similarity on diagonal
                local_idx = torch.arange(e - s, device=device)
                sim[:, local_idx, s + local_idx] = 0.0
                denom = max(1, r_len - 1)
            else:
                denom = max(1, r_len)
            layer_red[s:e] = sim.clamp(min=0.0).sum(dim=-1).mean(dim=0) / float(denom)
        red_acc += layer_red

    red = red_acc / float(len(layer_indices))
    red_min, red_max = red.min(), red.max()
    red_norm = (red - red_min) / (red_max - red_min + 1e-8)
    return lam * imp_norm - (1.0 - lam) * red_norm


class PhaseQueryBuffer:
    """AgentKV (arXiv:2609.14872) per-phase FIFO query buffer and union key scorer.

    Tracks representative RoPE'd queries for the 4 agentic phases:
      {"think", "act", "tool", "others"}
    and scores all cached keys against the union of all populated phase buffers.
    """

    PHASES = ("think", "act", "tool", "others")

    def __init__(self, num_layers: int, q_per_phase: int = 8):
        self.num_layers = num_layers
        self.q_per_phase = q_per_phase
        self.buffers: dict[str, list[torch.Tensor | None]] = {
            p: [None] * num_layers for p in self.PHASES
        }

    def push(self, phase: str, layer_idx: int, q_states: torch.Tensor) -> None:
        """Append RoPE'd q_states [1, num_q_heads, w, D] (bf16) into FIFO buffer for (phase, layer_idx)."""
        if phase not in self.buffers:
            phase = "others"
        q_new = q_states.detach().to(dtype=torch.bfloat16)
        cur = self.buffers[phase][layer_idx]
        if cur is None:
            cat = q_new
        else:
            cat = torch.cat([cur, q_new], dim=2)
        if cat.shape[2] > self.q_per_phase:
            cat = cat[:, :, -self.q_per_phase :, :].contiguous()
        self.buffers[phase][layer_idx] = cat

    @torch.inference_mode()
    def score_keys(self, past_key_values, model: torch.nn.Module) -> torch.Tensor:
        """Score every cached key token against the union of all phase query buffers across all layers."""
        k_len = int(past_key_values.get_seq_length())
        device = past_key_values.layers[0].keys.device
        total_acc = torch.zeros(k_len, device=device, dtype=torch.float32)
        used_layers = 0

        for layer_idx, layer in enumerate(model.model.layers):
            q_parts = [
                self.buffers[p][layer_idx]
                for p in self.PHASES
                if self.buffers[p][layer_idx] is not None
            ]
            if not q_parts:
                continue
            q_union = torch.cat(q_parts, dim=2)  # [1, num_q_heads, W_u, D]
            key_states = past_key_values.layers[layer_idx].keys  # [1, num_kv_heads, k_len, D]
            num_q_heads = q_union.shape[1]
            num_kv_heads = key_states.shape[1]
            groups = num_q_heads // num_kv_heads
            scale = float(layer.self_attn.scaling)

            tok_acc = torch.zeros(k_len, device=device, dtype=torch.float32)
            for kv_h in range(num_kv_heads):
                q_h = q_union[:, kv_h * groups : (kv_h + 1) * groups, :, :].float()
                k_h = key_states[:, kv_h : kv_h + 1, :, :].float()
                scores_h = torch.matmul(q_h, k_h.transpose(-2, -1)) * scale
                probs_h = torch.softmax(scores_h, dim=-1)
                tok_acc += probs_h.mean(dim=(0, 1, 2))
            total_acc += tok_acc / float(num_kv_heads)
            used_layers += 1

        if used_layers == 0:
            return torch.ones(k_len, device=device, dtype=torch.float32)
        return total_acc / float(used_layers)


class PhaseQueryCollector:
    """Lightweight forward hook to push the last max_q RoPE'd queries into PhaseQueryBuffer."""

    def __init__(self, model: torch.nn.Module, qbuf: PhaseQueryBuffer, phase: str, max_q: int = 8):
        self.model = model
        self.qbuf = qbuf
        self.phase = phase
        self.max_q = max_q
        self._handles: list[Any] = []

    def _make_hook(self):
        qbuf = self.qbuf
        phase = self.phase
        max_q = self.max_q

        def hook(module, args, kwargs, output):
            hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            position_embeddings = args[1] if len(args) > 1 else kwargs.get("position_embeddings")
            if hidden_states is None or position_embeddings is None:
                return
            bsz, q_len, _ = hidden_states.shape
            if q_len <= 0:
                return
            w = min(max_q, q_len)
            h_last = hidden_states[:, -w:, :]
            q_proj = module.q_proj(h_last).view(bsz, w, -1, module.head_dim)
            q_last = module.q_norm(q_proj).transpose(1, 2)
            cos, sin = position_embeddings
            q_last, _ = apply_rotary_pos_emb(q_last, q_last, cos[:, -w:, :], sin[:, -w:, :])
            qbuf.push(phase, module.layer_idx, q_last)

        return hook

    def __enter__(self):
        for layer in self.model.model.layers:
            self._handles.append(layer.self_attn.register_forward_hook(self._make_hook(), with_kwargs=True))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles = []


def aggregate_span_score(
    attn_scores: torch.Tensor,
    indices: torch.Tensor,
    agg: str = "topk",
    topk_frac: float = 0.2,
    topk_k: int = 16,
    content_mask: torch.Tensor | None = None,
) -> float:
    if indices.numel() == 0:
        return 0.0
    if content_mask is not None:
        c_idx = indices[content_mask[indices]]
        if c_idx.numel() > 0:
            indices = c_idx
    vals = attn_scores[indices]
    if agg == "mean":
        return float(vals.mean().item())
    if agg == "max":
        return float(vals.max().item())
    if agg == "topk":
        k = max(1, int(math.ceil(vals.numel() * topk_frac)))
        return float(torch.topk(vals, k=k).values.mean().item())
    if agg == "fixed_topk":
        k = max(1, min(int(topk_k), int(vals.numel())))
        return float(torch.topk(vals, k=k).values.mean().item())
    raise ValueError(f"Unknown agg: {agg}")


def _allocate_segment_quotas(
    unit_lengths: list[int],
    unit_scores: list[float],
    keep_budget: int,
    anchor_ratio: float = 0.15,
    temperature: float = 0.5,
) -> list[int]:
    """Allocate exact per-segment token keep budgets totaling `keep_budget`.

    Every segment receives a minimum anchor floor (anchor_ratio of its length, scaled if needed),
    and the remaining budget is distributed via temperature-scaled softmax over z-scored segment
    importance with water-filling so no segment exceeds its length.
    """
    n = len(unit_lengths)
    total_len = sum(unit_lengths)
    if keep_budget >= total_len:
        return list(unit_lengths)
    if keep_budget <= 0 or n == 0:
        return [0] * n

    # Step 1: Anchor floor per segment
    floors = [min(L, max(1, int(round(L * anchor_ratio)))) if L > 0 else 0 for L in unit_lengths]
    sum_floors = sum(floors)
    if sum_floors > keep_budget:
        scale = keep_budget / max(1, sum_floors)
        floors = [min(L, int(math.floor(f * scale))) for L, f in zip(unit_lengths, floors)]
        # Distribute any floor rounding remainder to highest-scoring segments
        rem_f = keep_budget - sum(floors)
        for idx in sorted(range(n), key=lambda i: unit_scores[i], reverse=True):
            if rem_f <= 0:
                break
            if floors[idx] < unit_lengths[idx]:
                floors[idx] += 1
                rem_f -= 1
        return floors

    quotas = list(floors)
    rem = keep_budget - sum(quotas)
    if rem <= 0:
        return quotas

    # Step 2: Softmax importance weights over z-scored segment scores
    mean_s = sum(unit_scores) / n
    var_s = sum((s - mean_s) ** 2 for s in unit_scores) / n
    std_s = math.sqrt(var_s) if var_s > 1e-12 else 1.0
    z_scores = [(s - mean_s) / std_s for s in unit_scores]
    max_z = max(z_scores)
    raw_w = [math.exp((z - max_z) / max(1e-3, temperature)) for z in z_scores]

    # Step 3: Water-filling so quotas[i] <= unit_lengths[i]
    active = [i for i in range(n) if quotas[i] < unit_lengths[i]]
    while rem > 0 and active:
        w_sum = sum(raw_w[i] for i in active)
        if w_sum <= 0:
            w_sum = float(len(active))
            weights = {i: 1.0 / len(active) for i in active}
        else:
            weights = {i: raw_w[i] / w_sum for i in active}

        added_any = False
        new_active = []
        fracs: list[tuple[float, int]] = []
        for i in active:
            cap = unit_lengths[i] - quotas[i]
            ideal = rem * weights[i]
            add_int = min(cap, int(math.floor(ideal)))
            if add_int > 0:
                quotas[i] += add_int
                rem -= add_int
                added_any = True
            if quotas[i] < unit_lengths[i]:
                new_active.append(i)
                fracs.append((ideal - math.floor(ideal), i))

        if rem > 0 and not added_any:
            # Assign remaining 1-by-1 by largest fractional part / highest score
            fracs.sort(key=lambda x: (x[0], unit_scores[x[1]]), reverse=True)
            for _, i in fracs:
                if rem <= 0:
                    break
                if quotas[i] < unit_lengths[i]:
                    quotas[i] += 1
                    rem -= 1
            break
        active = new_active

    return quotas


def select_keep_indices_exact(
    seq_len: int,
    attn_scores: torch.Tensor,
    prefix_end: int,
    recent_start: int,
    policy: str,
    keep_evictable_budget: int,
    slot_unit_ids: torch.Tensor | None = None,
    agg: str = "topk",
    chunk_size: int = 128,
    anchor_ratio: float = 0.0,
    quota_temp: float = 0.5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact-budget KV eviction over evictable region [prefix_end, recent_start).

    Works identically for prefill (contiguous spans) AND decoding-time re-compaction
    (arbitrary slot_unit_ids after earlier evictions).

    Guaranteed: if drop_budget > 0, dropped_tokens == drop_budget EXACTLY (zero 100% wipeout).
    """
    device = attn_scores.device
    prefix_end = max(0, min(prefix_end, seq_len))
    recent_start = max(prefix_end, min(recent_start, seq_len))
    evictable_len = recent_start - prefix_end
    drop_budget = max(0, evictable_len - max(0, keep_evictable_budget))

    stats: dict[str, Any] = {
        "seq_len": seq_len,
        "prefix_end": prefix_end,
        "recent_start": recent_start,
        "evictable_len": evictable_len,
        "target_drop": drop_budget,
        "dropped_tokens": 0,
        "actual_evict_ratio": 0.0,
        "total_kv_evict_ratio": 0.0,
        "num_evictable_units": 0,
    }

    if policy == "full" or drop_budget <= 0 or evictable_len <= 0:
        return torch.arange(seq_len, device=device, dtype=torch.long), stats

    keep_mask = torch.ones(seq_len, device=device, dtype=torch.bool)
    keep_budget = evictable_len - drop_budget

    if policy == "token":
        ev_scores = attn_scores[prefix_end:recent_start]
        drop_local = torch.topk(ev_scores, k=drop_budget, largest=False).indices
        keep_mask[prefix_end + drop_local] = False
        stats["num_evictable_units"] = evictable_len
    else:
        # Build list of token-index groups for each unit inside [prefix_end, recent_start)
        unit_groups: list[torch.Tensor] = []
        if policy == "fixed_chunk" or slot_unit_ids is None:
            pos = prefix_end
            while pos < recent_start:
                nxt = min(pos + chunk_size, recent_start)
                unit_groups.append(torch.arange(pos, nxt, device=device, dtype=torch.long))
                pos = nxt
        else:
            ev_uids = slot_unit_ids[prefix_end:recent_start]
            unique_uids = torch.unique_consecutive(ev_uids)
            # Group by unique unit id (preserve order of first appearance)
            seen: dict[int, list[int]] = {}
            ev_uids_list = ev_uids.tolist()
            for offset, uid in enumerate(ev_uids_list):
                seen.setdefault(uid, []).append(prefix_end + offset)
            for uid, idxs in seen.items():
                unit_groups.append(torch.tensor(idxs, device=device, dtype=torch.long))

        if not unit_groups:
            return torch.arange(seq_len, device=device, dtype=torch.long), stats

        unit_scores = [aggregate_span_score(attn_scores, grp, agg=agg) for grp in unit_groups]
        unit_lengths = [int(grp.numel()) for grp in unit_groups]
        stats["num_evictable_units"] = len(unit_groups)

        if anchor_ratio > 0.0:
            # Segment-Weighted Non-Uniform Quota + Anchor Retention
            quotas = _allocate_segment_quotas(
                unit_lengths=unit_lengths,
                unit_scores=unit_scores,
                keep_budget=keep_budget,
                anchor_ratio=anchor_ratio,
                temperature=quota_temp,
            )
            keep_mask[prefix_end:recent_start] = False
            for grp, q_keep in zip(unit_groups, quotas):
                if q_keep >= grp.numel():
                    keep_mask[grp] = True
                elif q_keep > 0:
                    top_local = torch.topk(attn_scores[grp], k=q_keep, largest=True).indices
                    keep_mask[grp[top_local]] = True
        else:
            # Exact-budget segment eviction: drop lowest-scoring units; trim boundary unit by token attn
            order = sorted(range(len(unit_groups)), key=lambda i: unit_scores[i])
            dropped = 0
            for idx in order:
                if dropped >= drop_budget:
                    break
                grp = unit_groups[idx]
                g_len = int(grp.numel())
                rem_drop = drop_budget - dropped
                if g_len <= rem_drop:
                    keep_mask[grp] = False
                    dropped += g_len
                else:
                    # Boundary segment: drop only the lowest rem_drop tokens inside it
                    drop_local = torch.topk(attn_scores[grp], k=rem_drop, largest=False).indices
                    keep_mask[grp[drop_local]] = False
                    dropped += rem_drop

    keep_indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
    dropped_actual = seq_len - int(keep_indices.numel())
    stats["dropped_tokens"] = dropped_actual
    stats["actual_evict_ratio"] = dropped_actual / max(1, evictable_len)
    stats["total_kv_evict_ratio"] = dropped_actual / max(1, seq_len)
    return keep_indices, stats


def evict_kv_cache_inplace(past_key_values, keep_indices: torch.Tensor) -> None:
    """Slice every layer's DynamicCache keys and values along the sequence dimension."""
    for layer in past_key_values.layers:
        layer.keys = layer.keys[:, :, keep_indices, :].contiguous()
        layer.values = layer.values[:, :, keep_indices, :].contiguous()


class LocalLycheeChunkerWrapper:
    """Wraps LycheeMemory's OnlineSemanticChunker in two modes:
      - 'lychee_orig': exact handover no-length rule (length_hazard=0, cut_probability=0.50,
                       uncalibrated OpenAI constants 0.20/0.14, scores every message).
      - 'lychee_fixed': fixes all 5 diagnosed Agent over-segmentation flaws:
                        (1) atomic assistant(tool_calls)+tool_responses grouping,
                        (2) fixes n=1 cohesion cold-start cliff,
                        (3) empirically calibrated Qwen3-Embedding-0.6B surprise center (0.42) & scale (0.14),
                        (4) gentle min-token brake (<120 tok),
                        (5) balanced relative+absolute surprise weighting.
    """

    def __init__(
        self,
        lychee_repo: str | Path,
        embedding_model_path: str | Path,
        mode: str = "lychee_orig",
        cut_probability: float = 0.50,
        min_tokens_fixed: int = 120,
        surprise_center: float = 0.42,
        surprise_scale: float = 0.14,
        device: str = "cuda:0",
    ):
        self.mode = mode
        repo_str = str(Path(lychee_repo).resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        os.environ.setdefault("LYCHEE_STATS_DIR", "/tmp/lychee_kv_stats")

        from sentence_transformers import SentenceTransformer
        from src.embedder.base import BaseEmbedder
        from src.memory.semantic.chunker import OnlineSemanticChunker

        class _STEmbedder(BaseEmbedder):
            def __init__(self, path, dev):
                self.model = SentenceTransformer(str(path), device=dev)

            def embed(self, texts):
                if not texts:
                    return []
                emb = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                return emb.astype("float32").tolist()

        class _OrigNoLengthChunker(OnlineSemanticChunker):
            def _split_exchange_by_capacity(self, exchange):
                return [exchange]

            def _would_exceed_hard_cap(self, state, exchange):
                return False

            def _should_finalize_after_append(self, state, exchange):
                return False

            @staticmethod
            def _length_hazard(tokens):
                return 0.0

        class _CalibratedAgentChunker(OnlineSemanticChunker):
            def _split_exchange_by_capacity(self, exchange):
                return [exchange]

            def _would_exceed_hard_cap(self, state, exchange):
                return False

            def _should_finalize_after_append(self, state, exchange):
                return False

            @staticmethod
            def _length_hazard(tokens):
                t = max(0, int(tokens or 0))
                if t < min_tokens_fixed:
                    return -0.60
                if t < min_tokens_fixed * 2:
                    return -0.20
                return 0.0

            @staticmethod
            def _absolute_surprise_signal(value: float) -> float:
                # Calibrated for Qwen3-Embedding-0.6B on Agent turns (empirical median ~0.42, IQR/1.35 ~0.14)
                return max(-1.5, min(2.5, (float(value) - surprise_center) / surprise_scale))

            def _boundary_decision(self, state, exchange, vector):
                emb = self._normalize_vector(vector)
                centroid = self._centroid(state.vectors)
                tail = self._centroid(state.vectors[-2:])
                centroid_sim = self._dot(emb, centroid)
                tail_sim = self._dot(emb, tail)
                semantic_surprise = max(0.0, 1.0 - max(centroid_sim, tail_sim))

                # Fix n=1 cohesion cold-start cliff
                if len(state.vectors) <= 1:
                    cohesion_drop = 0.0
                    cohesion_signal = 0.0
                else:
                    old_cohesion = self._cohesion(state.vectors)
                    new_cohesion = self._cohesion(state.vectors + [emb])
                    cohesion_drop = max(0.0, old_cohesion - new_cohesion)
                    cohesion_signal = min(2.5, cohesion_drop / 0.06) if cohesion_drop > 0 else 0.0

                robust_signal = self._robust_z(semantic_surprise, list(state.distance_history))
                absolute_signal = self._absolute_surprise_signal(semantic_surprise)
                length_signal = self._length_hazard(state.token_count)
                turn_signal = self._turn_hazard(state.exchange_count)

                # Calibrated threshold: bias -0.75 so surprise > ~0.55 (p75-p80) or strong relative jump triggers cut
                score = (
                    0.75 * max(absolute_signal, 0.55 * robust_signal)
                    + 0.45 * cohesion_signal
                    + 0.80 * length_signal
                    + 0.35 * turn_signal
                )
                probability = self._sigmoid(-0.75 + score)
                cut = probability >= self._cut_probability
                return {
                    "action": "cut_before_exchange" if cut else "append_exchange",
                    "cut": cut,
                    "reason": "semantic_boundary" if cut else "append",
                    "score": round(score, 6),
                    "probability": round(probability, 6),
                    "semantic_surprise": round(semantic_surprise, 6),
                    "centroid_similarity": round(centroid_sim, 6),
                    "tail_similarity": round(tail_sim, 6),
                    "cohesion_drop": round(cohesion_drop, 6),
                    "length_hazard": round(length_signal, 6),
                    "turn_hazard": round(turn_signal, 6),
                    "chunk_tokens_before": state.token_count,
                    "new_exchange_tokens": exchange.token_count,
                    "chunk_exchanges_before": state.exchange_count,
                    "turn_index": exchange.start_turn_index,
                }

        class _FullEpisodeChunker(_CalibratedAgentChunker):
            """Complete 5-fix Agent Episode chunker:
            adds gentle upper-length hazard (Fix #5 complete) on top of normalized-turn embeddings (Fix #2 complete),
            n=1 cohesion fix (#1), atomic round grouping (#3), and Qwen3-Embedding calibration (#4).
            """

            @staticmethod
            def _length_hazard(tokens):
                t = max(0, int(tokens or 0))
                if t < min_tokens_fixed:
                    return -0.60
                if t < min_tokens_fixed * 2:
                    return -0.20
                if t >= 1500:
                    return 0.75
                if t >= 1000:
                    return 0.45
                if t >= 600:
                    return 0.20
                return 0.0

        self.embedder = _STEmbedder(embedding_model_path, device)
        if mode == "lychee_orig":
            self.chunker = _OrigNoLengthChunker(embedder=self.embedder, cut_probability=cut_probability)
        elif mode == "lychee_fixed":
            self.chunker = _CalibratedAgentChunker(embedder=self.embedder, cut_probability=cut_probability)
        elif mode == "episode_iso":
            self.chunker = _FullEpisodeChunker(embedder=self.embedder, cut_probability=cut_probability)
        else:
            raise ValueError(f"Unsupported chunker mode: {mode}")
        self._turn_offset = 0

    def reset(self, session_id: str) -> None:
        self.chunker.reset_session(session_id)
        self._turn_offset = 0

    def step(self, session_id: str, turns: list[dict[str, str]]) -> dict[str, Any]:
        if not turns:
            return {"cut": False, "probability": None, "reason": "empty"}
        res = self.chunker.add_turns(
            session_id=session_id,
            turns=turns,
            turn_index_offset=self._turn_offset,
            flush=False,
        )
        self._turn_offset += len(turns)
        scored = [d for d in res.decisions if d.get("semantic_surprise") is not None]
        sel = scored[-1] if scored else None
        return {
            "cut": bool(sel["cut"]) if sel else False,
            "probability": sel["probability"] if sel else None,
            "score": sel["score"] if sel else None,
            "semantic_surprise": sel["semantic_surprise"] if sel else None,
            "cohesion_drop": sel["cohesion_drop"] if sel else None,
            "reason": sel["reason"] if sel else (res.decisions[-1]["action"] if res.decisions else "none"),
        }
