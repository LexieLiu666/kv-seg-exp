#!/usr/bin/env python3
"""KV-Tensor Distribution Physics Audit Across Semantic Boundaries.

Directly inspects raw Pre-RoPE Key, Post-RoPE Key, and Value tensors across representative layers
of Qwen3-8B on real long-horizon Agent trajectories (corpus_120) to test 4 foundational KV laws:

  1. Key Spatial Compactness (Pre-RoPE & Post-RoPE):
       Intra-block cosine dispersion & Quest [min, max] AABB width.
  2. Low-Rank Compressibility (ShadowKV / SeKV root; Pre-RoPE K, Post-RoPE K, V):
       Fixed-rank SVD Frobenius reconstruction error & spectral effective rank.
  3. Sparse Block Retrieval Recall (Quest / InfLLM / ClusterKV root; real future Q_eval):
       Centroid & Quest-AABB top-budget (10% / 20%) attention mass capture & top-5% token recall.
  4. Controlled Per-Channel 4-Bit Quantization Error (KIVI / SemKV root; Pre-RoPE & Post-RoPE K):
       Exact attention logit RMSE & attention-distribution KL vs real future Q_eval.

Evaluated at TWO confounder-free scales:
  - Scale 1 (Macro Segments, strict length-matched controls):
      * sem_lychee vs ctrl_perm_lychee (EXACT same count & length multiset, permuted)
                   vs ctrl_shift_lychee (circularly shifted by half median len)
                   vs ctrl_equal_lychee (exact same block count, uniform length)
      * sem_phase  vs ctrl_perm_phase  vs ctrl_equal_phase
  - Scale 2 (Micro Hardware 64-Token Blocks, ZERO length & ZERO position bias):
      * straddle_64 (64-token blocks crossing a semantic boundary) vs
        interior_64 (immediately adjacent 64-token blocks wholly inside a semantic segment)
      Measured separately for Lychee boundaries and Phase boundaries!
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_gate2_oracle_excision import open_text_maybe_gz, tokenize_messages_with_spans


class LayerKVQCaptureHook:
    """Captures Pre-RoPE K, Post-RoPE K, V (for prefix) and Post-RoPE Q (for eval) on selected layers."""

    def __init__(self, model: torch.nn.Module, target_layers: list[int], capture_mode: str = "kv"):
        self.layers = model.model.layers
        self.target_layers = list(target_layers)
        self.capture_mode = capture_mode  # "kv" or "q"
        self._handles: list[Any] = []
        self.k_pre: dict[int, list[torch.Tensor]] = {l: [] for l in self.target_layers}
        self.k_post: dict[int, list[torch.Tensor]] = {l: [] for l in self.target_layers}
        self.v_list: dict[int, list[torch.Tensor]] = {l: [] for l in self.target_layers}
        self.q_post: dict[int, list[torch.Tensor]] = {l: [] for l in self.target_layers}
        self.cos_list: list[torch.Tensor] = []
        self.sin_list: list[torch.Tensor] = []
        self._first_layer = self.target_layers[0]

    def _make_hook(self, layer_idx: int):
        def pre_hook(module, args, kwargs):
            hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
            position_embeddings = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            if hidden_states is None or position_embeddings is None:
                return
            cos, sin = position_embeddings
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, module.head_dim)

            if self.capture_mode == "kv":
                k_raw = module.k_proj(hidden_states).view(hidden_shape)
                if hasattr(module, "k_norm") and module.k_norm is not None:
                    k_raw = module.k_norm(k_raw)
                k_pre = k_raw.transpose(1, 2)  # [1, H_kv, T, D]
                v = module.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                _, k_rot = apply_rotary_pos_emb(k_pre, k_pre, cos, sin)
                self.k_pre[layer_idx].append(k_pre[0].detach().cpu())
                self.k_post[layer_idx].append(k_rot[0].detach().cpu())
                self.v_list[layer_idx].append(v[0].detach().cpu())
                if layer_idx == self._first_layer:
                    self.cos_list.append(cos[0].detach().to("cpu", dtype=torch.float32))
                    self.sin_list.append(sin[0].detach().to("cpu", dtype=torch.float32))
            else:
                q_raw = module.q_proj(hidden_states).view(hidden_shape)
                if hasattr(module, "q_norm") and module.q_norm is not None:
                    q_raw = module.q_norm(q_raw)
                q_pre = q_raw.transpose(1, 2)  # [1, H_q, T, D]
                q_rot, _ = apply_rotary_pos_emb(q_pre, q_pre, cos, sin)
                self.q_post[layer_idx].append(q_rot[0].detach().to("cpu", dtype=torch.float32))

        return pre_hook

    def __enter__(self):
        for lid in self.target_layers:
            self._handles.append(self.layers[lid].self_attn.register_forward_pre_hook(self._make_hook(lid), with_kwargs=True))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles = []

    def finalize_kv(self) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
        kp = {l: torch.cat(self.k_pre[l], dim=1) for l in self.target_layers}   # [H_kv, L, D]
        kr = {l: torch.cat(self.k_post[l], dim=1) for l in self.target_layers}  # [H_kv, L, D]
        vv = {l: torch.cat(self.v_list[l], dim=1) for l in self.target_layers}  # [H_kv, L, D]
        cos_all = torch.cat(self.cos_list, dim=0)  # [L, D]
        sin_all = torch.cat(self.sin_list, dim=0)  # [L, D]
        return kp, kr, vv, cos_all, sin_all

    def finalize_q(self) -> dict[int, torch.Tensor]:
        return {l: torch.cat(self.q_post[l], dim=1) for l in self.target_layers}  # [H_q, T_q, D]


@torch.no_grad()
def extract_trajectory_kvq(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,  # [1, L] on device
    eval_ids: torch.Tensor,    # [1, T_q] on device
    target_layers: list[int],
    chunk_size: int = 1024,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
    device = prefix_ids.device
    L = int(prefix_ids.shape[1])
    T_q = int(eval_ids.shape[1])
    cache = DynamicCache()

    with LayerKVQCaptureHook(model, target_layers, capture_mode="kv") as kv_hook:
        for s in range(0, L, chunk_size):
            e = min(L, s + chunk_size)
            pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
            cpos = torch.arange(s, e, device=device, dtype=torch.long)
            model(
                input_ids=prefix_ids[:, s:e],
                position_ids=pos,
                cache_position=cpos,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
    k_pre, k_post, v_all, cos_all, sin_all = kv_hook.finalize_kv()

    with LayerKVQCaptureHook(model, target_layers, capture_mode="q") as q_hook:
        model(
            input_ids=eval_ids,
            position_ids=torch.arange(L, L + T_q, device=device, dtype=torch.long).unsqueeze(0),
            cache_position=torch.arange(L, L + T_q, device=device, dtype=torch.long),
            past_key_values=cache,
            use_cache=False,
            logits_to_keep=1,
        )
    q_post = q_hook.finalize_q()

    del cache
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return k_pre, k_post, v_all, q_post, cos_all, sin_all


def spans_from_cut_positions(hist_start: int, hist_end: int, cuts: list[int]) -> list[tuple[int, int]]:
    pts = sorted(set([hist_start] + [c for c in cuts if hist_start < c < hist_end] + [hist_end]))
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1) if pts[i + 1] > pts[i]]


def make_length_matched_controls(
    segs: list[tuple[int, int]],
    hist_start: int,
    hist_end: int,
    seed: int = 42,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Build 3 strict controls for a segmentation `segs` over [hist_start, hist_end):
      1. perm: exact same segment count & exact same length multiset, randomly permuted (different boundary positions!)
      2. shift: circularly shifted cut points by half the median segment length (cuts land in segment interiors!)
      3. equal: exact same segment count, uniform equal length.
    """
    M = len(segs)
    L_h = hist_end - hist_start
    if M <= 1:
        return list(segs), list(segs), list(segs)
    lens = [e - s for s, e in segs]

    # 1. Permuted length multiset (avoid identical ordering if possible)
    rng = np.random.default_rng(seed)
    perm_lens = list(lens)
    for _ in range(8):
        rng.shuffle(perm_lens)
        if perm_lens != lens:
            break
    perm_segs, cur = [], hist_start
    for ln in perm_lens:
        perm_segs.append((cur, cur + ln))
        cur += ln

    # 2. Half-median circular shift of interior cuts
    med_len = int(np.median(lens))
    shift_amt = max(32, med_len // 2)
    orig_cuts = [s - hist_start for s, _ in segs[1:]]
    shifted_cuts = [hist_start + ((c + shift_amt) % L_h) for c in orig_cuts]
    shift_segs = spans_from_cut_positions(hist_start, hist_end, shifted_cuts)

    # 3. Equal-length blocks with exact same count M
    edges = np.linspace(hist_start, hist_end, M + 1, dtype=np.int64)
    equal_segs = [(int(edges[i]), int(edges[i + 1])) for i in range(M) if edges[i + 1] > edges[i]]
    return perm_segs, shift_segs, equal_segs


def apply_rope_single_head_batch(k_pre: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to k_pre [H_kv, L, D] using cos/sin [L, D]. Matches Qwen3 apply_rotary_pos_emb."""
    c = cos.unsqueeze(0)  # [1, L, D]
    s = sin.unsqueeze(0)
    d2 = k_pre.shape[-1] // 2
    x1 = k_pre[..., :d2]
    x2 = k_pre[..., d2:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (k_pre * c) + (rot * s)


def quantize_4bit_per_channel_block(x: torch.Tensor) -> torch.Tensor:
    """Asymmetric 4-bit per-channel quantization along token dim for x [H_kv, n_B, D]."""
    x_min = x.amin(dim=1, keepdim=True)
    x_max = x.amax(dim=1, keepdim=True)
    scale = (x_max - x_min).clamp_min(1e-6) / 15.0
    q = torch.round((x - x_min) / scale).clamp(0.0, 15.0)
    return q * scale + x_min


@torch.no_grad()
def eval_partition_metrics_layer(
    k_pre: torch.Tensor,    # [H_kv, L_full, D] float32 on device
    k_post: torch.Tensor,   # [H_kv, L_full, D] float32 on device
    v_all: torch.Tensor,    # [H_kv, L_full, D] float32 on device
    q_post: torch.Tensor,   # [H_q, T_q, D] float32 on device
    cos_all: torch.Tensor,  # [L_full, D] float32 on device
    sin_all: torch.Tensor,  # [L_full, D] float32 on device
    segs: list[tuple[int, int]],
    hist_start: int,
    hist_end: int,
    svd_rank: int = 16,
) -> dict[str, float]:
    """Compute all 4 physics metrics for a partition `segs` over [hist_start, hist_end) on one layer."""
    H_kv, L_full, D = k_pre.shape
    H_q, T_q, _ = q_post.shape
    G = H_q // H_kv
    scale_attn = 1.0 / math.sqrt(D)
    L_h = hist_end - hist_start

    # Exact full-sequence future attention probabilities: [H_kv, G, T_q, L_full]
    q_g = q_post.view(H_kv, G, T_q, D)
    logits_full = torch.matmul(q_g, k_post.unsqueeze(1).transpose(-1, -2)) * scale_attn
    probs_full = torch.softmax(logits_full, dim=-1)  # [H_kv, G, T_q, L_full]
    # History-only attention slice & head-averaged importance for top-5% heavy hitter recall
    probs_hist = probs_full[..., hist_start:hist_end]  # [H_kv, G, T_q, L_h]
    hist_mass_total = probs_hist.sum(dim=-1).clamp_min(1e-8)  # [H_kv, G, T_q]
    # True top-5% heavy hitters per (h, g, t)
    k_hh = max(1, int(math.ceil(0.05 * L_h)))
    hh_thresh = torch.topk(probs_hist, k=k_hh, dim=-1).values[..., -1:]  # [H_kv, G, T_q, 1]
    hh_mask = probs_hist >= hh_thresh  # [H_kv, G, T_q, L_h]

    # Accumulators (token-weighted across blocks)
    disp_pre_sum = disp_post_sum = 0.0
    aabb_pre_sum = aabb_post_sum = 0.0
    svd_kpre_sum = svd_kpost_sum = svd_v_sum = 0.0
    erank_kpre_sum = erank_v_sum = 0.0
    tot_tok_w = 0.0

    # Quantized full-length tensors (keep system/outside-hist exact BF16/FP32 so only hist differs!)
    k_post_q = k_post.clone()
    k_pre_q = k_pre.clone()

    # Block summaries for sparse retrieval (Metric 3)
    M = len(segs)
    seg_lens = torch.tensor([e - s for s, e in segs], device=k_pre.device, dtype=torch.long)
    cent_scores = torch.zeros((H_kv, G, T_q, M), device=k_pre.device, dtype=torch.float32)
    quest_scores = torch.zeros((H_kv, G, T_q, M), device=k_pre.device, dtype=torch.float32)

    for bi, (s, e) in enumerate(segs):
        n_b = e - s
        if n_b <= 0:
            continue
        kp_b = k_pre[:, s:e, :]   # [H_kv, n_b, D]
        kr_b = k_post[:, s:e, :]
        v_b = v_all[:, s:e, :]

        # --- Metric 1: Spatial Compactness ---
        # Cosine dispersion around unit centroid
        kp_u = kp_b / kp_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        kp_c = kp_u.mean(dim=1, keepdim=True)
        kp_c = kp_c / kp_c.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        disp_pre = float((1.0 - (kp_u * kp_c).sum(dim=-1)).mean().item())

        kr_u = kr_b / kr_b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        kr_c = kr_u.mean(dim=1, keepdim=True)
        kr_c = kr_c / kr_c.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        disp_post = float((1.0 - (kr_u * kr_c).sum(dim=-1)).mean().item())

        # Quest AABB [min, max] width
        kp_min, kp_max = kp_b.amin(dim=1), kp_b.amax(dim=1)  # [H_kv, D]
        kr_min, kr_max = kr_b.amin(dim=1), kr_b.amax(dim=1)
        aabb_pre = float((kp_max - kp_min).mean().item())
        aabb_post = float((kr_max - kr_min).mean().item())

        disp_pre_sum += disp_pre * n_b
        disp_post_sum += disp_post * n_b
        aabb_pre_sum += aabb_pre * n_b
        aabb_post_sum += aabb_post * n_b

        # --- Metric 2: Low-Rank SVD Compressibility (Pre-RoPE K, Post-RoPE K, V) ---
        # Compute singular values via Gram matrix (D x D = 128 x 128 -> ultra-fast even when n_b=3000!)
        def svd_err_and_erank(x_blk: torch.Tensor) -> tuple[float, float]:
            # x_blk: [H_kv, n_b, D] -> gram [H_kv, D, D] (or [H_kv, n_b, n_b] if n_b < D)
            if x_blk.shape[1] >= x_blk.shape[2]:
                gram = torch.matmul(x_blk.transpose(-1, -2), x_blk)  # [H_kv, D, D]
            else:
                gram = torch.matmul(x_blk, x_blk.transpose(-1, -2))  # [H_kv, n_b, n_b]
            evals = torch.linalg.eigvalsh(gram).clamp_min(0.0)  # ascending [H_kv, K]
            evals = torch.flip(evals, dims=[-1])  # descending
            tot_e = evals.sum(dim=-1).clamp_min(1e-8)
            r_eff = min(svd_rank, evals.shape[-1])
            rem_e = evals[:, r_eff:].sum(dim=-1)
            rel_err = float(torch.sqrt((rem_e / tot_e).clamp_min(0.0)).mean().item())
            p = (evals / tot_e.unsqueeze(-1)).clamp_min(1e-12)
            ent = -(p * torch.log(p)).sum(dim=-1)
            erank = float(torch.exp(ent).mean().item())
            return rel_err, erank

        e_kp, er_kp = svd_err_and_erank(kp_b)
        e_kr, _ = svd_err_and_erank(kr_b)
        e_v, er_v = svd_err_and_erank(v_b)
        svd_kpre_sum += e_kp * n_b
        svd_kpost_sum += e_kr * n_b
        svd_v_sum += e_v * n_b
        erank_kpre_sum += er_kp * n_b
        erank_v_sum += er_v * n_b
        tot_tok_w += n_b

        # --- Metric 3 Proxy Scores (Centroid & Quest AABB on Post-RoPE K) ---
        mu_kr = kr_b.mean(dim=1)  # [H_kv, D]
        cent_scores[..., bi] = torch.einsum("hgtd,hd->hgt", q_g, mu_kr) * scale_attn
        # Quest upper bound: sum_d max(q_d * k_min_d, q_d * k_max_d)
        q_kmin = q_g * kr_min[:, None, None, :]
        q_kmax = q_g * kr_max[:, None, None, :]
        quest_scores[..., bi] = torch.maximum(q_kmin, q_kmax).sum(dim=-1) * scale_attn

        # --- Metric 4: Per-Channel 4-Bit Quantization inside block B ---
        k_post_q[:, s:e, :] = quantize_4bit_per_channel_block(kr_b)
        k_pre_q[:, s:e, :] = quantize_4bit_per_channel_block(kp_b)

    # --- Finalize Metric 3: Sparse Block Retrieval at 10% and 20% exact token budget ---
    # Compute block-level true attention mass & true heavy-hitter count for fast vectorized evaluation!
    blk_mass = torch.zeros((H_kv, G, T_q, M), device=k_pre.device, dtype=torch.float32)
    blk_hh = torch.zeros((H_kv, G, T_q, M), device=k_pre.device, dtype=torch.float32)
    for bi, (s, e) in enumerate(segs):
        hs, he = s - hist_start, e - hist_start
        blk_mass[..., bi] = probs_hist[..., hs:he].sum(dim=-1)
        blk_hh[..., bi] = hh_mask[..., hs:he].float().sum(dim=-1)
    tot_hh = blk_hh.sum(dim=-1).clamp_min(1.0)  # [H_kv, G, T_q]

    def eval_retrieval(scores_blk: torch.Tensor, frac: float) -> tuple[float, float]:
        budget_toks = max(1, int(round(frac * L_h)))
        order = torch.argsort(scores_blk, dim=-1, descending=True)  # [H_kv, G, T_q, M]
        sorted_lens = seg_lens[order]  # [H_kv, G, T_q, M]
        cum_lens = torch.cumsum(sorted_lens, dim=-1)
        # Select blocks greedily while cumulative tokens <= budget (plus fractional credit on the 1 boundary block
        # so variable-length partitions NEVER get unfair extra tokens!)
        prev_cum = cum_lens - sorted_lens
        take_toks = (budget_toks - prev_cum).clamp(min=0)
        take_frac = (take_toks.float() / sorted_lens.float().clamp_min(1.0)).clamp(0.0, 1.0)
        sorted_mass = blk_mass.gather(-1, order)
        sorted_hh = blk_hh.gather(-1, order)
        cap_mass = ((sorted_mass * take_frac).sum(dim=-1) / hist_mass_total).mean().item()
        cap_hh = ((sorted_hh * take_frac).sum(dim=-1) / tot_hh).mean().item()
        return float(cap_mass), float(cap_hh)

    cent_m10, cent_r10 = eval_retrieval(cent_scores, 0.10)
    cent_m20, cent_r20 = eval_retrieval(cent_scores, 0.20)
    quest_m10, quest_r10 = eval_retrieval(quest_scores, 0.10)
    quest_m20, quest_r20 = eval_retrieval(quest_scores, 0.20)

    # --- Finalize Metric 4: Attention Logit RMSE & KL under 4-Bit Quantization ---
    # (a) Post-RoPE K quantization
    logits_qpost = torch.matmul(q_g, k_post_q.unsqueeze(1).transpose(-1, -2)) * scale_attn
    rmse_qpost = float(torch.sqrt(((logits_qpost[..., hist_start:hist_end] - logits_full[..., hist_start:hist_end]) ** 2).mean()).item())
    lp_full = torch.log_softmax(logits_full, dim=-1)
    lp_qpost = torch.log_softmax(logits_qpost, dim=-1)
    kl_qpost = float((probs_full * (lp_full - lp_qpost)).sum(dim=-1).clamp_min(0.0).mean().item())

    # (b) Pre-RoPE K quantization -> re-apply RoPE -> exact attention distortion!
    k_pre_q_rot = apply_rope_single_head_batch(k_pre_q, cos_all, sin_all)
    logits_qpre = torch.matmul(q_g, k_pre_q_rot.unsqueeze(1).transpose(-1, -2)) * scale_attn
    rmse_qpre = float(torch.sqrt(((logits_qpre[..., hist_start:hist_end] - logits_full[..., hist_start:hist_end]) ** 2).mean()).item())
    lp_qpre = torch.log_softmax(logits_qpre, dim=-1)
    kl_qpre = float((probs_full * (lp_full - lp_qpre)).sum(dim=-1).clamp_min(0.0).mean().item())

    w = max(1.0, tot_tok_w)
    return {
        "n_segs": float(M),
        "disp_pre": disp_pre_sum / w,
        "disp_post": disp_post_sum / w,
        "aabb_pre": aabb_pre_sum / w,
        "aabb_post": aabb_post_sum / w,
        "svd_err_kpre": svd_kpre_sum / w,
        "svd_err_kpost": svd_kpost_sum / w,
        "svd_err_v": svd_v_sum / w,
        "erank_kpre": erank_kpre_sum / w,
        "erank_v": erank_v_sum / w,
        "cent_mass10": cent_m10,
        "cent_rec10": cent_r10,
        "cent_mass20": cent_m20,
        "cent_rec20": cent_r20,
        "quest_mass10": quest_m10,
        "quest_rec10": quest_r10,
        "quest_mass20": quest_m20,
        "quest_rec20": quest_r20,
        "q4_rmse_post": rmse_qpost,
        "q4_kl_post": kl_qpost,
        "q4_rmse_pre": rmse_qpre,
        "q4_kl_pre": kl_qpre,
    }


@torch.no_grad()
def eval_scale2_micro64_straddle_vs_interior(
    k_pre: torch.Tensor,   # [H_kv, L_full, D]
    k_post: torch.Tensor,  # [H_kv, L_full, D]
    v_all: torch.Tensor,   # [H_kv, L_full, D]
    q_post: torch.Tensor,  # [H_q, T_q, D]
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    boundary_toks: list[int],
    hist_start: int,
    hist_end: int,
    blk_len: int = 64,
    svd_rank: int = 16,
) -> dict[str, Any]:
    """Scale 2 (ZERO length bias, ZERO position bias!):
    For every semantic boundary b in boundary_toks:
      - Straddling block: [b - blk_len//2, b + blk_len//2)  (exact len=64, centered on boundary b!)
      - Paired Interior blocks: [b - blk_len, b) and [b, b + blk_len) (exact len=64, wholly inside left/right seg!)
    Directly tests whether crossing a semantic boundary degrades K compactness, SVD rank, and 4-bit quant error!
    """
    H_kv, L_full, D = k_pre.shape
    H_q, T_q, _ = q_post.shape
    G = H_q // H_kv
    q_g = q_post.view(H_kv, G, T_q, D)
    scale_attn = 1.0 / math.sqrt(D)
    half = blk_len // 2

    def block_stats(s: int, e: int) -> dict[str, float]:
        kp = k_pre[:, s:e, :]
        kr = k_post[:, s:e, :]
        vb = v_all[:, s:e, :]
        kp_u = kp / kp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        kp_c = kp_u.mean(dim=1, keepdim=True)
        kp_c = kp_c / kp_c.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        disp_pre = float((1.0 - (kp_u * kp_c).sum(dim=-1)).mean().item())
        aabb_pre = float((kp.amax(dim=1) - kp.amin(dim=1)).mean().item())
        aabb_post = float((kr.amax(dim=1) - kr.amin(dim=1)).mean().item())

        def svd_e(x: torch.Tensor) -> tuple[float, float]:
            gram = torch.matmul(x, x.transpose(-1, -2))  # [H_kv, 64, 64]
            ev = torch.flip(torch.linalg.eigvalsh(gram).clamp_min(0.0), dims=[-1])
            tot = ev.sum(dim=-1).clamp_min(1e-8)
            err = float(torch.sqrt((ev[:, svd_rank:].sum(dim=-1) / tot).clamp_min(0.0)).mean().item())
            p = (ev / tot.unsqueeze(-1)).clamp_min(1e-12)
            er = float(torch.exp(-(p * torch.log(p)).sum(dim=-1)).mean().item())
            return err, er

        svd_kp, er_kp = svd_e(kp)
        svd_kr, _ = svd_e(kr)
        svd_v, er_v = svd_e(vb)

        # Local 4-bit quant logit RMSE on this exact 64-token block
        kr_q = quantize_4bit_per_channel_block(kr)
        kp_q = apply_rope_single_head_batch(quantize_4bit_per_channel_block(kp), cos_all[s:e], sin_all[s:e])
        l_true = torch.matmul(q_g, kr.unsqueeze(1).transpose(-1, -2)) * scale_attn
        l_qpost = torch.matmul(q_g, kr_q.unsqueeze(1).transpose(-1, -2)) * scale_attn
        l_qpre = torch.matmul(q_g, kp_q.unsqueeze(1).transpose(-1, -2)) * scale_attn
        rmse_post = float(torch.sqrt(((l_qpost - l_true) ** 2).mean()).item())
        rmse_pre = float(torch.sqrt(((l_qpre - l_true) ** 2).mean()).item())
        return {
            "disp_pre": disp_pre,
            "aabb_pre": aabb_pre,
            "aabb_post": aabb_post,
            "svd_kpre": svd_kp,
            "svd_kpost": svd_kr,
            "svd_v": svd_v,
            "erank_kpre": er_kp,
            "erank_v": er_v,
            "q4_rmse_post": rmse_post,
            "q4_rmse_pre": rmse_pre,
        }

    # Filter boundaries that have >= blk_len room on both sides without hitting another boundary!
    b_sorted = sorted(set(b for b in boundary_toks if hist_start + blk_len <= b <= hist_end - blk_len))
    straddle_list, interior_list = [], []
    for idx, b in enumerate(b_sorted):
        left_lim = b_sorted[idx - 1] if idx > 0 else hist_start
        right_lim = b_sorted[idx + 1] if idx + 1 < len(b_sorted) else hist_end
        if (b - left_lim) >= blk_len and (right_lim - b) >= blk_len:
            st = block_stats(b - half, b + half)
            in_l = block_stats(b - blk_len, b)
            in_r = block_stats(b, b + blk_len)
            in_avg = {k: 0.5 * (in_l[k] + in_r[k]) for k in st}
            straddle_list.append(st)
            interior_list.append(in_avg)

    if not straddle_list:
        return {"n_pairs": 0}
    keys = list(straddle_list[0].keys())
    return {
        "n_pairs": len(straddle_list),
        "straddle": {k: float(np.mean([x[k] for x in straddle_list])) for k in keys},
        "interior": {k: float(np.mean([x[k] for x in interior_list])) for k in keys},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--corpus-path", type=str, required=True)
    ap.add_argument("--annot-path", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--max-prefix-tokens", type=int, default=22000)
    ap.add_argument("--max-eval-q", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--layers", type=str, default="0,7,14,21,28,35")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-trials", type=int, default=0, help="0 = all eligible trials in shard")
    ap.add_argument("--min-free-gb", type=float, default=18.0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"kv_geom_shard{args.shard_id}_of_{args.num_shards}.jsonl"

    done_ids: set[str] = set()
    if args.resume and out_jsonl.exists():
        with open(out_jsonl) as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["trial_id"])
        print(f"[Resume] Loaded {len(done_ids)} completed trials from {out_jsonl}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        free_b, tot_b = torch.cuda.mem_get_info(device)
        free_gb, tot_gb = free_b / 1e9, tot_b / 1e9
        name = torch.cuda.get_device_name(device)
        print(f"[GPU Guard] {name} | free={free_gb:.2f}GB / {tot_gb:.2f}GB", flush=True)
        if free_gb < args.min_free_gb:
            raise RuntimeError(
                f"GPU free memory {free_gb:.2f}GB < --min-free-gb {args.min_free_gb:.1f}GB! "
                "Check CUDA_DEVICE_ORDER=PCI_BUS_ID and GPU index."
            )

    with open_text_maybe_gz(Path(args.corpus_path)) as f:
        corpus = {r["trial_id"]: r for r in (json.loads(l) for l in f if l.strip())}
    with open_text_maybe_gz(Path(args.annot_path)) as f:
        annots = [json.loads(l) for l in f if l.strip()]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    target_layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]

    # Select trials with rich history (pick latest assistant turn whose prefix <= max_prefix_tokens and >= 4096)
    eligible: list[dict[str, Any]] = []
    for a in annots:
        tid = a["trial_id"]
        full_msgs = corpus[tid]["messages"]
        off = 1 if full_msgs[0]["role"] == "system" else 0
        all_ids, spans = tokenize_messages_with_spans(tokenizer, full_msgs)
        sys_end = spans[0][1] if off == 1 else 0
        # Find latest assistant turn fitting <= max_prefix_tokens with at least 32 eval tokens
        chosen_fi = None
        for fi in range(len(full_msgs) - 1, off + 6, -1):
            if full_msgs[fi]["role"] != "assistant":
                continue
            L_pre = spans[fi][0]
            ev_len = spans[fi][1] - spans[fi][0]
            if 4096 <= L_pre <= args.max_prefix_tokens and ev_len >= 16:
                chosen_fi = fi
                break
        if chosen_fi is None:
            continue
        # Count lychee cuts & phase cuts strictly inside [sys_end, L_pre)
        L_pre = spans[chosen_fi][0]
        lyc_cuts = [spans[i + off][0] for i in range(1, chosen_fi - off) if a["lychee_cut"][i] == 1]
        ph_cuts = [spans[i + off][0] for i in range(1, chosen_fi - off) if a["y_phase_boundary"][i] == 1]
        if len(lyc_cuts) >= 2 and (L_pre - sys_end) >= 2048:
            eligible.append({
                "trial_id": tid,
                "domain": a["domain"],
                "split": a["split"],
                "eval_fi": chosen_fi,
                "L_prefix": L_pre,
                "sys_end": sys_end,
                "lyc_cuts": lyc_cuts,
                "ph_cuts": ph_cuts,
            })

    shard_items = [x for idx, x in enumerate(eligible) if idx % args.num_shards == args.shard_id]
    if args.max_trials > 0:
        shard_items = shard_items[: args.max_trials]

    print(
        f"Total eligible trials={len(eligible)}, shard {args.shard_id}/{args.num_shards} has {len(shard_items)} trials, layers={target_layers}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device).eval()

    with open(out_jsonl, "a", encoding="utf-8") as writer:
        for ti, item in enumerate(shard_items):
            tid = item["trial_id"]
            if tid in done_ids:
                continue
            t0 = time.perf_counter()
            full_msgs = corpus[tid]["messages"]
            all_ids, spans = tokenize_messages_with_spans(tokenizer, full_msgs)
            fi = item["eval_fi"]
            L_pre = spans[fi][0]
            ev_s, ev_e = spans[fi]
            # Use last <= max_eval_q tokens of the future assistant turn as real future queries
            eval_slice = all_ids[ev_s : min(ev_e, ev_s + args.max_eval_q)]

            prefix_t = torch.tensor([all_ids[:L_pre]], dtype=torch.long, device=device)
            eval_t = torch.tensor([eval_slice], dtype=torch.long, device=device)

            k_pre_map, k_post_map, v_map, q_map, cos_cpu, sin_cpu = extract_trajectory_kvq(
                model, prefix_t, eval_t, target_layers, chunk_size=args.chunk_size
            )
            del prefix_t, eval_t

            hist_start = item["sys_end"]
            hist_end = L_pre
            seed_base = 1000 + (abs(hash(tid)) % 100000)

            segs_lyc = spans_from_cut_positions(hist_start, hist_end, item["lyc_cuts"])
            perm_lyc, shift_lyc, eq_lyc = make_length_matched_controls(segs_lyc, hist_start, hist_end, seed=seed_base)

            segs_ph = spans_from_cut_positions(hist_start, hist_end, item["ph_cuts"])
            perm_ph, shift_ph, eq_ph = make_length_matched_controls(segs_ph, hist_start, hist_end, seed=seed_base + 7)

            partitions: dict[str, list[tuple[int, int]]] = {
                "sem_lychee": segs_lyc,
                "ctrl_perm_lychee": perm_lyc,
                "ctrl_shift_lychee": shift_lyc,
                "ctrl_equal_lychee": eq_lyc,
            }
            if len(segs_ph) >= 3:
                partitions.update({
                    "sem_phase": segs_ph,
                    "ctrl_perm_phase": perm_ph,
                    "ctrl_shift_phase": shift_ph,
                    "ctrl_equal_phase": eq_ph,
                })

            cos_gpu = cos_cpu.to(device=device, dtype=torch.float32)
            sin_gpu = sin_cpu.to(device=device, dtype=torch.float32)

            scale1_by_layer: dict[str, dict[str, Any]] = {}
            scale2_lyc_by_layer: dict[str, Any] = {}
            scale2_ph_by_layer: dict[str, Any] = {}

            for lid in target_layers:
                kp = k_pre_map[lid].to(device=device, dtype=torch.float32)
                kr = k_post_map[lid].to(device=device, dtype=torch.float32)
                vv = v_map[lid].to(device=device, dtype=torch.float32)
                qq = q_map[lid].to(device=device, dtype=torch.float32)

                scale1_by_layer[str(lid)] = {
                    pname: eval_partition_metrics_layer(kp, kr, vv, qq, cos_gpu, sin_gpu, psegs, hist_start, hist_end, svd_rank=16)
                    for pname, psegs in partitions.items()
                }
                scale2_lyc_by_layer[str(lid)] = eval_scale2_micro64_straddle_vs_interior(
                    kp, kr, vv, qq, cos_gpu, sin_gpu, item["lyc_cuts"], hist_start, hist_end, blk_len=64, svd_rank=16
                )
                scale2_ph_by_layer[str(lid)] = eval_scale2_micro64_straddle_vs_interior(
                    kp, kr, vv, qq, cos_gpu, sin_gpu, item["ph_cuts"], hist_start, hist_end, blk_len=64, svd_rank=16
                )
                del kp, kr, vv, qq

            del k_pre_map, k_post_map, v_map, q_map, cos_cpu, sin_cpu, cos_gpu, sin_gpu
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

            rec = {
                "trial_id": tid,
                "domain": item["domain"],
                "split": item["split"],
                "L_prefix": L_pre,
                "hist_len": hist_end - hist_start,
                "n_lyc_segs": len(segs_lyc),
                "n_ph_segs": len(segs_ph),
                "scale1": scale1_by_layer,
                "scale2_lychee_64": scale2_lyc_by_layer,
                "scale2_phase_64": scale2_ph_by_layer,
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
            writer.flush()

            # Quick live log from deep layer 28 (or last target layer)
            l_ref = str(target_layers[-2] if len(target_layers) >= 2 else target_layers[-1])
            s_sem = scale1_by_layer[l_ref]["sem_lychee"]
            s_prm = scale1_by_layer[l_ref]["ctrl_perm_lychee"]
            print(
                f"[{ti+1}/{len(shard_items)}] {item['domain']:8s} L={L_pre:5d} M_lyc={len(segs_lyc):2d} M_ph={len(segs_ph):2d} | "
                f"L{l_ref} aabbPre sem={s_sem['aabb_pre']:.3f}/prm={s_prm['aabb_pre']:.3f} "
                f"svdKpre sem={s_sem['svd_err_kpre']:.3f}/prm={s_prm['svd_err_kpre']:.3f} "
                f"qRec20 sem={s_sem['quest_rec20']:.3f}/prm={s_prm['quest_rec20']:.3f} "
                f"q4KL sem={s_sem['q4_kl_post']:.4f}/prm={s_prm['q4_kl_post']:.4f} ({rec['wall_s']:.1f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
