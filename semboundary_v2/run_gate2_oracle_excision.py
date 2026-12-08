#!/usr/bin/env python3
"""Gate 2: Oracle Pivot-Time Zero-Copy p16 KV Excision Physics & Quality Benchmark.

Tests the core physical mechanism on real 20K-30K token long-horizon Agent trajectories
(corpus_120) with ZERO approximations and bit-exact RoPE position preservation:

  Regime A (Single-Episode Pivot Excision):
    For each closed dead-end retry episode (error_episode) or closed phase/milestone episode
    (phase_episode) with span >= min_span_tokens, evaluate post-pivot real assistant action
    (matching real online AT_TURN commit-time excision where t_pivot + its tool response are kept
    and the next assistant turn t_eval is scored; optionally also evaluates right at t_pivot).

  Regime B (Cumulative Tight Multi-Phase Excision):
    Near the late stage of each trajectory where accumulated obsolete spans (closed dead-ends +
    superseded drafts + closed phases) reach >= 25% of history, excise ALL prior obsolete spans
    simultaneously and test high-pressure compression (35%-70% history removed) against matched-
    budget attention eviction.

  7 Matched Arms (Arms 4/5/6/7 strictly match exact physical 16-token page budget!):
    1. full_kv                : Uncompressed Full KV cache (reference + dead-end poisoning check)
    2. text_delete_reprefill  : Delete excised text & full re-prefill (Contexture/Folding upper bound + latency)
    3. kv_excise_hard_p16     : Zero-copy p16-aligned KV excision of excised span(s), original RoPE preserved
    4. kv_excise_anchored_p16 : Same as #3, keeping start(1 pg) + end(2 pg) boundary anchor pages per span
    5. attn_obs8_p16_top4     : Matched-budget obs8 attention eviction (sys + recent + p16 top4_mean)
    6. attn_obs8_p16_mean     : Matched-budget obs8 attention eviction (sys + recent + p16 mean, PagedEviction-style)
    7. random_p16             : Matched-budget random 16-token page retention (sys + recent + random)

Designed to run safely inside 24 GB RTX 4090 VRAM (stages full prefix KV cache on pinned CPU RAM
between arms so only ONE arm's cache ever resides on GPU, peak VRAM ~20.4 GB at 24K tokens), and
supports multi-GPU sharding via --shard-id / --num-shards and --resume.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


def open_text_maybe_gz(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def format_single_message_qwen3(msg: dict[str, Any]) -> str:
    """Deterministic prefix-additive Qwen3 chat formatting matching apply_chat_template."""
    role = str(msg.get("role", "user"))
    content = str(msg.get("content", "") or "")
    tcs = msg.get("tool_calls") or []
    if role == "tool":
        body = f"<tool_response>\n{content}\n</tool_response>"
        return f"<|im_start|>user\n{body}<|im_end|>\n"
    if role == "assistant":
        parts = []
        if content:
            parts.append(content)
        for tc in tcs:
            payload = {
                "name": tc.get("name", ""),
                "arguments": tc.get("arguments", {}),
            }
            parts.append(f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>")
        body = "\n".join(parts)
        return f"<|im_start|>assistant\n{body}<|im_end|>\n"
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def tokenize_messages_with_spans(
    tokenizer: Any,
    messages: list[dict[str, Any]],
) -> tuple[list[int], list[tuple[int, int]]]:
    """Tokenize each message independently with exact additive spans [start, end)."""
    all_ids: list[int] = []
    spans: list[tuple[int, int]] = []
    for m in messages:
        s = len(all_ids)
        text = format_single_message_qwen3(m)
        ids = tokenizer.encode(text, add_special_tokens=False)
        all_ids.extend(ids)
        spans.append((s, len(all_ids)))
    return all_ids, spans


def compute_tool_call_token_mask(tokenizer: Any, eval_msg: dict[str, Any], eval_ids: list[int]) -> list[bool]:
    """Identify token positions inside <tool_call>...</tool_call> within eval_ids."""
    tcs = eval_msg.get("tool_calls") or []
    if not tcs:
        return [False] * len(eval_ids)
    # Tokenize the prefix before the first <tool_call>
    content = str(eval_msg.get("content", "") or "")
    prefix_str = f"<|im_start|>assistant\n{content}\n" if content else "<|im_start|>assistant\n"
    prefix_ids = tokenizer.encode(prefix_str, add_special_tokens=False)
    # Exclude trailing <|im_end|>\n (typically last 2 tokens)
    end_ids = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
    start_tc = min(len(prefix_ids), len(eval_ids))
    end_tc = max(start_tc, len(eval_ids) - len(end_ids))
    mask = [False] * len(eval_ids)
    for idx in range(start_tc, end_tc):
        mask[idx] = True
    return mask


class ObsQueryCaptureHook:
    """Lightweight pre-hook capturing RoPE-applied query states for ONLY the last obs_window tokens."""

    def __init__(self, model: torch.nn.Module, obs_start_pos: int, obs_end_pos: int):
        self.model = model
        self.obs_start_pos = obs_start_pos
        self.obs_end_pos = obs_end_pos
        self.layers = model.model.layers
        self.q_obs: list[torch.Tensor | None] = [None] * len(self.layers)
        self._handles: list[Any] = []
        self._chunk_start = 0
        self._chunk_end = 0

    def set_chunk_range(self, s: int, e: int) -> None:
        self._chunk_start = s
        self._chunk_end = e

    def _make_hook(self, layer_idx: int):
        def pre_hook(module, args, kwargs):
            # Overlap of [chunk_start, chunk_end) with [obs_start_pos, obs_end_pos)
            ov_s = max(self._chunk_start, self.obs_start_pos)
            ov_e = min(self._chunk_end, self.obs_end_pos)
            if ov_e <= ov_s:
                return
            hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
            position_embeddings = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            if hidden_states is None or position_embeddings is None:
                return
            loc_s = ov_s - self._chunk_start
            loc_e = ov_e - self._chunk_start
            h_sub = hidden_states[:, loc_s:loc_e, :]
            cos, sin = position_embeddings
            cos_sub = cos[:, loc_s:loc_e, :]
            sin_sub = sin[:, loc_s:loc_e, :]
            input_shape = h_sub.shape[:-1]
            hidden_shape = (*input_shape, -1, module.head_dim)
            q = module.q_proj(h_sub).view(hidden_shape)
            if hasattr(module, "q_norm") and module.q_norm is not None:
                q = module.q_norm(q)
            q = q.transpose(1, 2)  # [1, H_q, T_sub, D]
            # apply_rotary_pos_emb accepts (q, k, cos, sin); pass q for k as dummy
            q_rot, _ = apply_rotary_pos_emb(q, q, cos_sub, sin_sub)
            q_cpu = q_rot.detach().float().cpu()
            if self.q_obs[layer_idx] is None:
                self.q_obs[layer_idx] = q_cpu
            else:
                self.q_obs[layer_idx] = torch.cat([self.q_obs[layer_idx], q_cpu], dim=2)

        return pre_hook

    def __enter__(self):
        for lid, layer in enumerate(self.layers):
            h = layer.self_attn.register_forward_pre_hook(self._make_hook(lid), with_kwargs=True)
            self._handles.append(h)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles = []


@torch.no_grad()
def chunked_prefill_with_obs(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,  # [1, L] on device
    chunk_size: int = 1024,
    obs_window: int = 8,
    stage_to_cpu: bool = True,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], np.ndarray | None, float]:
    """Run exact chunked prefill returning per-layer (K, V) list, exact 1D obs8 scores, and ms."""
    device = prefix_ids.device
    L = int(prefix_ids.shape[1])
    obs_start = max(0, L - obs_window)
    cache = DynamicCache()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    with ObsQueryCaptureHook(model, obs_start, L) as hook:
        for s in range(0, L, chunk_size):
            e = min(L, s + chunk_size)
            hook.set_chunk_range(s, e)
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

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    # Compute exact layer-and-head-averaged obs8 attention scores without expanding K!
    num_layers = len(cache.layers)
    obs_scores = torch.zeros(L, dtype=torch.float32, device=device)
    causal_k_pos = torch.arange(L, device=device)
    obs_q_pos = torch.arange(obs_start, L, device=device)
    causal_mask = causal_k_pos.unsqueeze(0) > obs_q_pos.unsqueeze(1)  # [T_obs, L]

    kv_staged: list[tuple[torch.Tensor, torch.Tensor]] = []
    for lid in range(num_layers):
        k_l = cache.layers[lid].keys   # [1, H_kv, L, D]
        v_l = cache.layers[lid].values # [1, H_kv, L, D]
        q_l = hook.q_obs[lid]          # [1, H_q, T_obs, D] on CPU
        if q_l is not None:
            q_gpu = q_l.to(device=device, dtype=torch.float32)  # [1, H_q, T_obs, D]
            H_q = q_gpu.shape[1]
            H_kv = k_l.shape[1]
            D = k_l.shape[3]
            G = H_q // H_kv
            # Reshape Q to [H_kv, G, T_obs, D] and K to [H_kv, 1, L, D] -> ZERO K expansion!
            q_g = q_gpu[0].view(H_kv, G, -1, D)
            k_f = k_l[0].float().unsqueeze(1)  # [H_kv, 1, L, D]
            logits = torch.matmul(q_g, k_f.transpose(-1, -2)) / math.sqrt(D)  # [H_kv, G, T_obs, L]
            logits.masked_fill_(causal_mask.view(1, 1, -1, L), float("-inf"))
            probs = torch.softmax(logits, dim=-1)  # [H_kv, G, T_obs, L]
            obs_scores += probs.mean(dim=(0, 1, 2))
            del q_gpu, q_g, k_f, logits, probs

        if stage_to_cpu and device.type == "cuda":
            kv_staged.append((k_l.detach().to("cpu", non_blocking=False), v_l.detach().to("cpu", non_blocking=False)))
        else:
            kv_staged.append((k_l.detach(), v_l.detach()))
        # Free layer from GPU immediately if staging to CPU
        if stage_to_cpu and device.type == "cuda":
            cache.layers[lid].keys = None
            cache.layers[lid].values = None

    obs_scores = (obs_scores / max(1, num_layers)).cpu().numpy()
    del cache
    if stage_to_cpu and device.type == "cuda":
        torch.cuda.empty_cache()
    return kv_staged, obs_scores, prefill_ms


def build_p16_excision_keep_indices(
    L: int,
    excise_ranges: list[tuple[int, int]],
    page_size: int = 16,
    anchor_start_pages: int = 0,
    anchor_end_pages: int = 0,
    sys_end: int = 0,
    recent_tokens: int = 128,
) -> tuple[np.ndarray, int]:
    """Select 16-token aligned page indices to keep after excising span(s) [s, e).

    Protected pages:
      - system prefix pages [0 .. ceil(sys_end / P))
      - sink page 0
      - recent window pages [floor((L - recent_tokens) / P) .. num_full_pages)
      - trailing partial page tokens [num_full_pages * P .. L)
    Any full page strictly inside an excised span [s, e) (except requested start/end anchor pages)
    is dropped cleanly at 16-token physical page granularity.
    """
    n_full = L // page_size
    tail_start = n_full * page_size
    protected = np.zeros(n_full, dtype=bool)
    if n_full > 0:
        protected[0] = True
    sys_pgs = min(n_full, (sys_end + page_size - 1) // page_size)
    protected[:sys_pgs] = True
    rec_start_pg = max(0, (L - recent_tokens) // page_size)
    protected[rec_start_pg:n_full] = True

    drop_pg = np.zeros(n_full, dtype=bool)
    for s_tok, e_tok in excise_ranges:
        # Full pages wholly inside [s_tok, e_tok) (conservative boundary: never cut into surrounding messages!)
        p_s = (s_tok + page_size - 1) // page_size
        p_e = min(n_full, e_tok // page_size)
        if p_e <= p_s:
            continue
        inner_s = p_s + anchor_start_pages
        inner_e = p_e - anchor_end_pages
        if inner_e > inner_s:
            drop_pg[inner_s:inner_e] = True

    keep_pg_mask = (~drop_pg) | protected
    keep_pgs = np.nonzero(keep_pg_mask)[0]
    parts = [np.arange(p * page_size, (p + 1) * page_size, dtype=np.int64) for p in keep_pgs]
    if tail_start < L:
        parts.append(np.arange(tail_start, L, dtype=np.int64))
    keep_idx = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    return keep_idx, int(keep_pgs.shape[0])


def build_p16_matched_budget_keep_indices(
    L: int,
    target_full_pages: int,
    obs_scores: np.ndarray,
    mode: str,  # "top4_mean", "mean", "random"
    page_size: int = 16,
    sys_end: int = 0,
    recent_tokens: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """Select EXACTLY target_full_pages full pages (+ trailing tail) using obs8 or random."""
    n_full = L // page_size
    tail_start = n_full * page_size
    protected = np.zeros(n_full, dtype=bool)
    if n_full > 0:
        protected[0] = True
    sys_pgs = min(n_full, (sys_end + page_size - 1) // page_size)
    protected[:sys_pgs] = True
    rec_start_pg = max(0, (L - recent_tokens) // page_size)
    protected[rec_start_pg:n_full] = True

    prot_pgs = np.nonzero(protected)[0]
    cand_pgs = np.nonzero(~protected)[0]
    n_need = max(0, min(len(cand_pgs), target_full_pages - len(prot_pgs)))

    if n_need == 0:
        chosen_cand = np.zeros(0, dtype=np.int64)
    elif mode == "random":
        rng = np.random.default_rng(seed)
        chosen_cand = np.sort(rng.choice(cand_pgs, size=n_need, replace=False))
    else:
        pg_scores = np.zeros(len(cand_pgs), dtype=np.float64)
        for idx, p in enumerate(cand_pgs):
            blk = obs_scores[p * page_size : (p + 1) * page_size]
            if mode == "top4_mean":
                k = min(4, len(blk))
                pg_scores[idx] = float(np.partition(blk, -k)[-k:].mean())
            elif mode == "mean":
                pg_scores[idx] = float(blk.mean())
            else:
                raise ValueError(f"Unknown mode: {mode}")
        top_local = np.argpartition(pg_scores, -n_need)[-n_need:]
        chosen_cand = np.sort(cand_pgs[top_local])

    keep_pgs = np.sort(np.concatenate([prot_pgs, chosen_cand]))
    parts = [np.arange(p * page_size, (p + 1) * page_size, dtype=np.int64) for p in keep_pgs]
    if tail_start < L:
        parts.append(np.arange(tail_start, L, dtype=np.int64))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


@torch.no_grad()
def evaluate_arm_from_staged_kv(
    model: torch.nn.Module,
    kv_staged: list[tuple[torch.Tensor, torch.Tensor]],
    keep_idx: np.ndarray,
    L_prefix: int,
    eval_ids: torch.Tensor,          # [1, T_eval] on device
    last_prefix_token: torch.Tensor, # [1, 1] on device (actually we predict eval_ids[0] from last prefix? No! Wait: eval_ids[0] is <|im_start|>, we score eval_ids[1:] predicted from eval_ids[:-1] plus eval_ids[0] predicted from prefix[-1] -> simpler: feed eval_ids directly and compute NLL on eval_ids[1:]!)
    tool_mask: np.ndarray,           # [T_eval] bool
    full_logprobs: torch.Tensor | None = None,  # [T_eval-1, V] float32 on CPU if computing KL
    device: torch.device = torch.device("cuda"),
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """Slice staged KV cache by keep_idx (original RoPE preserved!) and evaluate NLL/Top1/KL on eval_ids."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    keep_t = torch.as_tensor(keep_idx, dtype=torch.long)
    M = int(len(keep_idx))
    T = int(eval_ids.shape[1])

    arm_cache = DynamicCache()
    for lid, (k_cpu, v_cpu) in enumerate(kv_staged):
        if k_cpu.device != device:
            k_sel = k_cpu[:, :, keep_t, :].to(device=device, non_blocking=True)
            v_sel = v_cpu[:, :, keep_t, :].to(device=device, non_blocking=True)
        else:
            k_sel = k_cpu[:, :, keep_t.to(device), :]
            v_sel = v_cpu[:, :, keep_t.to(device), :]
        arm_cache.update(k_sel, v_sel, lid)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    slice_ms = (time.perf_counter() - t0) * 1000.0

    # Original logical RoPE positions [L_prefix .. L_prefix + T - 1]
    pos_ids = torch.arange(L_prefix, L_prefix + T, device=device, dtype=torch.long).unsqueeze(0)
    # Physical cache positions [M .. M + T - 1] so causal mask matches past_len == M!
    cache_pos = torch.arange(M, M + T, device=device, dtype=torch.long)

    t1 = time.perf_counter()
    out = model(
        input_ids=eval_ids,
        position_ids=pos_ids,
        cache_position=cache_pos,
        past_key_values=arm_cache,
        use_cache=False,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_ms = (time.perf_counter() - t1) * 1000.0

    logits = out.logits[0, :-1, :].float()   # [T-1, V] predicts eval_ids[1:]
    targets = eval_ids[0, 1:].long()         # [T-1]
    log_probs = F.log_softmax(logits, dim=-1)
    token_nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [T-1]
    preds = logits.argmax(dim=-1)
    token_hit = (preds == targets).float()

    # Align tool_mask for targets = eval_ids[1:]
    tmask = torch.as_tensor(tool_mask[1:], dtype=torch.bool, device=device)

    all_nll = float(token_nll.mean().item())
    all_top1 = float(token_hit.mean().item())
    has_tool = bool(tmask.any().item())
    tool_nll = float(token_nll[tmask].mean().item()) if has_tool else None
    tool_top1 = float(token_hit[tmask].mean().item()) if has_tool else None

    kl_all, kl_tool = 0.0, (0.0 if has_tool else None)
    ret_logprobs = None
    if full_logprobs is None:
        ret_logprobs = log_probs.detach().cpu()
    else:
        flp = full_logprobs.to(device=device, dtype=torch.float32)
        fp = flp.exp()
        kl_tok = (fp * (flp - log_probs)).sum(dim=-1).clamp_min(0.0)
        kl_all = float(kl_tok.mean().item())
        if has_tool:
            kl_tool = float(kl_tok[tmask].mean().item())
        del flp, fp, kl_tok

    del arm_cache, out, logits, log_probs, token_nll, token_hit
    if device.type == "cuda":
        torch.cuda.empty_cache()

    metrics = {
        "kept_tokens": M,
        "kept_ratio": round(M / max(1, L_prefix), 4),
        "all_nll": round(all_nll, 5),
        "all_top1": round(all_top1, 5),
        "tool_nll": round(tool_nll, 5) if tool_nll is not None else None,
        "tool_top1": round(tool_top1, 5) if tool_top1 is not None else None,
        "kl_vs_full": round(kl_all, 5),
        "tool_kl_vs_full": round(kl_tool, 5) if kl_tool is not None else None,
        "slice_ms": round(slice_ms, 2),
        "eval_ms": round(eval_ms, 2),
    }
    return metrics, ret_logprobs


@torch.no_grad()
def evaluate_text_delete_reprefill(
    model: torch.nn.Module,
    kept_prefix_ids: torch.Tensor,  # [1, M_txt] on device
    eval_ids: torch.Tensor,         # [1, T_eval] on device
    tool_mask: np.ndarray,
    full_logprobs: torch.Tensor,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Arm 2: Delete excised messages in text space and re-prefill from scratch (contiguous RoPE 0..M+T)."""
    device = kept_prefix_ids.device
    M = int(kept_prefix_ids.shape[1])
    T = int(eval_ids.shape[1])
    cache = DynamicCache()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for s in range(0, M, chunk_size):
        e = min(M, s + chunk_size)
        pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
        cpos = torch.arange(s, e, device=device, dtype=torch.long)
        model(
            input_ids=kept_prefix_ids[:, s:e],
            position_ids=pos,
            cache_position=cpos,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    reprefill_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    out = model(
        input_ids=eval_ids,
        position_ids=torch.arange(M, M + T, device=device, dtype=torch.long).unsqueeze(0),
        cache_position=torch.arange(M, M + T, device=device, dtype=torch.long),
        past_key_values=cache,
        use_cache=False,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_ms = (time.perf_counter() - t1) * 1000.0

    logits = out.logits[0, :-1, :].float()
    targets = eval_ids[0, 1:].long()
    log_probs = F.log_softmax(logits, dim=-1)
    token_nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    token_hit = (logits.argmax(dim=-1) == targets).float()
    tmask = torch.as_tensor(tool_mask[1:], dtype=torch.bool, device=device)

    flp = full_logprobs.to(device=device, dtype=torch.float32)
    kl_tok = (flp.exp() * (flp - log_probs)).sum(dim=-1).clamp_min(0.0)
    has_tool = bool(tmask.any().item())

    res = {
        "kept_tokens": M,
        "reprefill_ms": round(reprefill_ms, 2),
        "eval_ms": round(eval_ms, 2),
        "all_nll": round(float(token_nll.mean().item()), 5),
        "all_top1": round(float(token_hit.mean().item()), 5),
        "tool_nll": round(float(token_nll[tmask].mean().item()), 5) if has_tool else None,
        "tool_top1": round(float(token_hit[tmask].mean().item()), 5) if has_tool else None,
        "kl_vs_full": round(float(kl_tok.mean().item()), 5),
        "tool_kl_vs_full": round(float(kl_tok[tmask].mean().item()), 5) if has_tool else None,
    }
    del cache, out, logits, log_probs, flp, kl_tok
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def build_eval_cases(
    corpus: dict[str, dict[str, Any]],
    annots: list[dict[str, Any]],
    tokenizer: Any,
    max_prefix_tokens: int = 24000,
    min_span_tokens: int = 1000,
    max_single_cases_per_trial: int = 2,
) -> list[dict[str, Any]]:
    """Construct clean, deterministic Regime A (single dead-end / phase) & Regime B (cumulative tight) cases."""
    cases: list[dict[str, Any]] = []

    for a in annots:
        tid = a["trial_id"]
        row = corpus[tid]
        full_msgs = row["messages"]
        has_sys = full_msgs[0]["role"] == "system"
        off = 1 if has_sys else 0
        all_ids, spans = tokenize_messages_with_spans(tokenizer, full_msgs)
        sys_end = spans[0][1] if has_sys else 0

        # Helper to find the first assistant message strictly AFTER t_pivot_nosys
        def next_assistant_after(t_piv_nosys: int) -> int | None:
            for m_nosys in range(t_piv_nosys + 1, a["num_msgs"]):
                if a["roles"][m_nosys] == "assistant":
                    return m_nosys
            return None

        # --- Regime A: Single-Episode Pivot Excision (error_episodes & phase_episodes) ---
        cand_eps = []
        for ep in a["error_episodes"]:
            cand_eps.append(("single_dead_end", ep))
        for pe in a["phase_episodes"]:
            cand_eps.append(("single_phase", pe))

        # Prioritize error_episodes first, then largest phase_episodes, up to max_single_cases_per_trial each
        for regime_tag in ("single_dead_end", "single_phase"):
            typed = [ep for tg, ep in cand_eps if tg == regime_tag]
            typed.sort(key=lambda x: -x["span_tokens"])
            added = 0
            for ep in typed:
                t_fork_n = int(ep["t_fork"])
                t_piv_n = int(ep["t_pivot"])
                s_tok = spans[t_fork_n + off][0]
                e_tok = spans[t_piv_n + off][0]
                if e_tok - s_tok < min_span_tokens:
                    continue
                # Primary timing: post_pivot (after t_pivot + its tool outputs, matching AT_TURN online detection!)
                t_eval_n = next_assistant_after(t_piv_n)
                if t_eval_n is None:
                    continue
                eval_full_idx = t_eval_n + off
                L_prefix = spans[eval_full_idx][0]
                eval_s, eval_e = spans[eval_full_idx]
                if L_prefix > max_prefix_tokens or (eval_e - eval_s) < 8 or (eval_e - eval_s) > 2048:
                    continue
                # Ensure excised range does not overlap recent 128 tokens before eval
                if e_tok > L_prefix - 128:
                    continue
                cases.append({
                    "case_id": f"{regime_tag}::{tid}::f{t_fork_n}_p{t_piv_n}_e{t_eval_n}",
                    "regime": regime_tag,
                    "trial_id": tid,
                    "domain": a["domain"],
                    "split": a["split"],
                    "eval_full_idx": eval_full_idx,
                    "excise_msg_ranges_full": [(t_fork_n + off, t_piv_n + off)],
                    "L_prefix": L_prefix,
                    "excised_raw_tokens": e_tok - s_tok,
                    "sys_end": sys_end,
                    "eval_len": eval_e - eval_s,
                })
                added += 1
                if added >= max_single_cases_per_trial:
                    break

        # --- Regime B: Cumulative Tight Multi-Phase Excision ---
        # Find the latest assistant turn whose prefix <= max_prefix_tokens and has >= 25% cumulative
        # obsolete history tokens strictly before (L_prefix - 128).
        asst_full_idxs = [i for i in range(off + 4, len(full_msgs)) if full_msgs[i]["role"] == "assistant"]
        best_cum_case = None
        for eval_fi in reversed(asst_full_idxs):
            L_prefix = spans[eval_fi][0]
            eval_s, eval_e = spans[eval_fi]
            if L_prefix > max_prefix_tokens or (eval_e - eval_s) < 8 or (eval_e - eval_s) > 2048:
                continue
            eval_nosys = eval_fi - off
            # Collect all obsolete spans strictly closed BEFORE eval_nosys (keep active last turn!)
            obs_flags = [False] * eval_fi
            for ep in a["error_episodes"]:
                if ep["t_pivot"] < eval_nosys:
                    for j in range(ep["t_fork"] + off, ep["t_pivot"] + off):
                        obs_flags[j] = True
            for pe in a["phase_episodes"]:
                if pe["t_pivot"] < eval_nosys and (
                    pe["from_mode"] in ("DEBUG_VERIFY", "PLAN") or pe["kind"] == "milestone_close"
                ):
                    for j in range(pe["t_fork"] + off, pe["t_pivot"] + off):
                        obs_flags[j] = True
            # Also include superseded earlier file writes strictly superseded BEFORE eval_nosys
            # (strictly causal: never peek beyond eval_fi!)
            seen_writes: dict[str, list[int]] = {}
            for j in range(off + 1, eval_fi):
                if full_msgs[j]["role"] == "assistant":
                    for tc in (full_msgs[j].get("tool_calls") or []):
                        if tc.get("name") in ("Write", "Edit"):
                            fp = str((tc.get("arguments") or {}).get("file_path") or (tc.get("arguments") or {}).get("path") or "")
                            if fp:
                                seen_writes.setdefault(fp, []).append(j)
            for fp, w_idxs in seen_writes.items():
                if len(w_idxs) >= 2:
                    for wi in w_idxs[:-1]:
                        if spans[wi][1] <= L_prefix - 128:
                            obs_flags[wi] = True
                            if wi + 1 < eval_fi and full_msgs[wi + 1]["role"] == "tool" and spans[wi + 1][1] <= L_prefix - 128:
                                obs_flags[wi + 1] = True
            # Never excise system or user prompt [0..off]
            for j in range(0, off + 1):
                obs_flags[j] = False

            # Merge contiguous True message ranges
            ranges: list[tuple[int, int]] = []
            cur_s = None
            for j in range(off + 1, eval_fi):
                if obs_flags[j] and spans[j][1] <= L_prefix - 128:
                    if cur_s is None:
                        cur_s = j
                else:
                    if cur_s is not None:
                        ranges.append((cur_s, j))
                        cur_s = None
            if cur_s is not None:
                ranges.append((cur_s, eval_fi))

            exc_toks = sum(spans[e - 1][1] - spans[s][0] for s, e in ranges)
            hist_toks = max(1, L_prefix - sys_end)
            if exc_toks >= 2000 and (exc_toks / hist_toks) >= 0.25:
                best_cum_case = {
                    "case_id": f"cumulative_tight::{tid}::e{eval_nosys}",
                    "regime": "cumulative_tight",
                    "trial_id": tid,
                    "domain": a["domain"],
                    "split": a["split"],
                    "eval_full_idx": eval_fi,
                    "excise_msg_ranges_full": ranges,
                    "L_prefix": L_prefix,
                    "excised_raw_tokens": exc_toks,
                    "sys_end": sys_end,
                    "eval_len": eval_e - eval_s,
                }
                break
        if best_cum_case is not None:
            cases.append(best_cum_case)

    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--corpus-path", type=str, required=True)
    ap.add_argument("--annot-path", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--max-prefix-tokens", type=int, default=24000)
    ap.add_argument("--min-span-tokens", type=int, default=1000)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--obs-window", type=int, default=8)
    ap.add_argument("--recent-tokens", type=int, default=128)
    ap.add_argument("--anchor-start-pages", type=int, default=1)
    ap.add_argument("--anchor-end-pages", type=int, default=2)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-cases", type=int, default=0, help="0 = all cases in shard")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"results_shard{args.shard_id}_of_{args.num_shards}.jsonl"

    done_ids: set[str] = set()
    if args.resume and out_jsonl.exists():
        with open(out_jsonl) as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["case_id"])
        print(f"[Resume] Loaded {len(done_ids)} completed cases from {out_jsonl}", flush=True)

    with open_text_maybe_gz(Path(args.corpus_path)) as f:
        corpus = {r["trial_id"]: r for r in (json.loads(l) for l in f if l.strip())}
    with open_text_maybe_gz(Path(args.annot_path)) as f:
        annots = [json.loads(l) for l in f if l.strip()]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    cases = build_eval_cases(
        corpus, annots, tokenizer,
        max_prefix_tokens=args.max_prefix_tokens,
        min_span_tokens=args.min_span_tokens,
    )
    shard_cases = [c for idx, c in enumerate(cases) if idx % args.num_shards == args.shard_id]
    if args.max_cases > 0:
        shard_cases = shard_cases[: args.max_cases]

    print(
        f"Total eligible cases={len(cases)}, shard {args.shard_id}/{args.num_shards} has {len(shard_cases)} cases "
        f"(single_dead_end={sum(1 for c in shard_cases if c['regime']=='single_dead_end')}, "
        f"single_phase={sum(1 for c in shard_cases if c['regime']=='single_phase')}, "
        f"cumulative_tight={sum(1 for c in shard_cases if c['regime']=='cumulative_tight')})",
        flush=True,
    )

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        free_b, tot_b = torch.cuda.mem_get_info(device)
        print(
            f"[GPU Guard] {torch.cuda.get_device_name(device)} | free={free_b/1e9:.2f}GB / {tot_b/1e9:.2f}GB",
            flush=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=dtype_map[args.dtype],
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device).eval()

    with open(out_jsonl, "a", encoding="utf-8") as writer:
        for ci, case in enumerate(shard_cases):
            cid = case["case_id"]
            if cid in done_ids:
                continue
            t_case0 = time.perf_counter()
            row = corpus[case["trial_id"]]
            full_msgs = row["messages"]
            all_ids, spans = tokenize_messages_with_spans(tokenizer, full_msgs)
            eval_fi = case["eval_full_idx"]
            L_prefix = spans[eval_fi][0]
            eval_s, eval_e = spans[eval_fi]
            prefix_ids_list = all_ids[:L_prefix]
            eval_ids_list = all_ids[eval_s:eval_e]
            tool_mask = np.asarray(
                compute_tool_call_token_mask(tokenizer, full_msgs[eval_fi], eval_ids_list),
                dtype=bool,
            )

            excise_tok_ranges = [
                (spans[ms][0], spans[me - 1][1])
                for ms, me in case["excise_msg_ranges_full"]
                if me > ms
            ]

            prefix_t = torch.tensor([prefix_ids_list], dtype=torch.long, device=device)
            eval_t = torch.tensor([eval_ids_list], dtype=torch.long, device=device)

            # 1. Single exact chunked prefill + obs8 capture (stage KV to CPU so GPU stays <21GB!)
            kv_staged, obs_scores, full_prefill_ms = chunked_prefill_with_obs(
                model, prefix_t,
                chunk_size=args.chunk_size,
                obs_window=args.obs_window,
                stage_to_cpu=(device.type == "cuda"),
            )

            # Arm 1: Full KV
            full_idx = np.arange(L_prefix, dtype=np.int64)
            m_full, full_logprobs = evaluate_arm_from_staged_kv(
                model, kv_staged, full_idx, L_prefix, eval_t, prefix_t[:, -1:], tool_mask,
                full_logprobs=None, device=device,
            )

            # Arm 3: KV-Excise-Hard (p16 aligned, 0 anchor pages)
            hard_idx, hard_pgs = build_p16_excision_keep_indices(
                L_prefix, excise_tok_ranges,
                page_size=args.page_size,
                anchor_start_pages=0, anchor_end_pages=0,
                sys_end=case["sys_end"], recent_tokens=args.recent_tokens,
            )
            m_hard, _ = evaluate_arm_from_staged_kv(
                model, kv_staged, hard_idx, L_prefix, eval_t, prefix_t[:, -1:], tool_mask,
                full_logprobs=full_logprobs, device=device,
            )

            # Arm 4: KV-Excise-Anchored (p16 aligned, start=1pg + end=2pg per span)
            anch_idx, anch_pgs = build_p16_excision_keep_indices(
                L_prefix, excise_tok_ranges,
                page_size=args.page_size,
                anchor_start_pages=args.anchor_start_pages,
                anchor_end_pages=args.anchor_end_pages,
                sys_end=case["sys_end"], recent_tokens=args.recent_tokens,
            )
            m_anch, _ = evaluate_arm_from_staged_kv(
                model, kv_staged, anch_idx, L_prefix, eval_t, prefix_t[:, -1:], tool_mask,
                full_logprobs=full_logprobs, device=device,
            )

            # Arm 5: Attention-Eviction obs8 + sys (p16, top4_mean) MATCHED exact page count == anch_pgs
            obs_top4_idx = build_p16_matched_budget_keep_indices(
                L_prefix, anch_pgs, obs_scores, mode="top4_mean",
                page_size=args.page_size, sys_end=case["sys_end"], recent_tokens=args.recent_tokens,
            )
            assert len(obs_top4_idx) == len(anch_idx), f"Budget mismatch: {len(obs_top4_idx)} vs {len(anch_idx)}"
            m_obs_top4, _ = evaluate_arm_from_staged_kv(
                model, kv_staged, obs_top4_idx, L_prefix, eval_t, prefix_t[:, -1:], tool_mask,
                full_logprobs=full_logprobs, device=device,
            )

            # Arm 6: Attention-Eviction obs8 + sys (p16, mean — PagedEviction-style) MATCHED exact page count
            obs_mean_idx = build_p16_matched_budget_keep_indices(
                L_prefix, anch_pgs, obs_scores, mode="mean",
                page_size=args.page_size, sys_end=case["sys_end"], recent_tokens=args.recent_tokens,
            )
            m_obs_mean, _ = evaluate_arm_from_staged_kv(
                model, kv_staged, obs_mean_idx, L_prefix, eval_t, prefix_t[:, -1:], tool_mask,
                full_logprobs=full_logprobs, device=device,
            )

            # Arm 7: Random p16 + sys MATCHED exact page count
            rand_idx = build_p16_matched_budget_keep_indices(
                L_prefix, anch_pgs, obs_scores, mode="random",
                page_size=args.page_size, sys_end=case["sys_end"], recent_tokens=args.recent_tokens,
                seed=42 + (abs(hash(cid)) % 100000),
            )
            m_rand, _ = evaluate_arm_from_staged_kv(
                model, kv_staged, rand_idx, L_prefix, eval_t, prefix_t[:, -1:], tool_mask,
                full_logprobs=full_logprobs, device=device,
            )

            # Free staged CPU KV before Arm 2 text re-prefill
            del kv_staged
            gc.collect()

            # Arm 2: Text-Delete + Full Re-Prefill (drop the exact excised message ranges from text)
            drop_msg_set: set[int] = set()
            for ms, me in case["excise_msg_ranges_full"]:
                for j in range(ms, me):
                    drop_msg_set.add(j)
            kept_txt_ids: list[int] = []
            for j in range(0, eval_fi):
                if j not in drop_msg_set:
                    s_j, e_j = spans[j]
                    kept_txt_ids.extend(all_ids[s_j:e_j])
            kept_txt_t = torch.tensor([kept_txt_ids], dtype=torch.long, device=device)
            m_txt = evaluate_text_delete_reprefill(
                model, kept_txt_t, eval_t, tool_mask, full_logprobs, chunk_size=args.chunk_size,
            )

            del full_logprobs, prefix_t, eval_t, kept_txt_t
            if device.type == "cuda":
                torch.cuda.empty_cache()

            rec = {
                **case,
                "n_eval_tokens": len(eval_ids_list) - 1,
                "n_tool_tokens": int(tool_mask[1:].sum()),
                "full_prefill_ms": round(full_prefill_ms, 2),
                "hard_full_pages": hard_pgs,
                "anch_full_pages": anch_pgs,
                "total_full_pages": L_prefix // args.page_size,
                "arms": {
                    "full_kv": m_full,
                    "text_delete_reprefill": m_txt,
                    "kv_excise_hard_p16": m_hard,
                    "kv_excise_anchored_p16": m_anch,
                    "attn_obs8_p16_top4": m_obs_top4,
                    "attn_obs8_p16_mean": m_obs_mean,
                    "random_p16": m_rand,
                },
                "case_wall_s": round(time.perf_counter() - t_case0, 2),
            }
            writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
            writer.flush()
            print(
                f"[{ci+1}/{len(shard_cases)}] {case['regime']:16s} L={L_prefix:5d} keep={m_anch['kept_ratio']:.2f} | "
                f"NLL full={m_full['all_nll']:.3f} txt={m_txt['all_nll']:.3f} hard={m_hard['all_nll']:.3f} "
                f"anch={m_anch['all_nll']:.3f} obs4={m_obs_top4['all_nll']:.3f} rand={m_rand['all_nll']:.3f} "
                f"({rec['case_wall_s']:.1f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
