#!/usr/bin/env python3
"""Large-N Gate Experiment (Stage 1): Full LoCoMo10 (ALL 10 conversations, N~1,528 QAs).

Tests Reversible KV-Cache Recall Granularity:
  Does our frozen 47D Online Semantic-Boundary model (`invariant_mlp_v3_47d_qwen3_8b.pt`)
  beat DynamicKV-style fixed storage blocks (`fixed_128/256/512/matched`), StepKV (`turn`),
  and matched-rate `random` (5 seeds) under STRICTLY CAUSAL, ZERO-TRAINING native LLM routing
  at exact matched token budgets B in {512, 1024, 2048, 4096}?

Zero data leakage: every question is encoded STANDALONE (no conversation history in context).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, "/mnt/docker-data/liuxiaoyu/kv_seg_exp")
from native_segmenter import NativeHiddenSegmenter, resolve_depth_layer_indices

MODEL_PATH = "/mnt/docker-data/liuxiaoyu/models/Qwen3-8B"
CKPT_47D = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step2_native_mlp/invariant_mlp_v3_47d_qwen3_8b.pt")
LOCOMO_PATH = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp/data/locomo/locomo10.json")

PROBE_LAYERS = [17, 21, 25, 29]  # mid-late retrieval layers for Qwen3-8B (36 layers)
BUDGETS = [512, 1024, 2048, 4096]
RANDOM_SEEDS = [42, 43, 44, 45, 46]


def build_locomo_with_spans(conv_item: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    """Build exact Qwen3 ChatML token sequence with exact token spans for:
      - each ChatML message (role, start, end)
      - each human session (sess_num, start, end)
      - each original dialogue turn dia_id (start, end)
    """
    c = conv_item["conversation"]
    speaker_a = c["speaker_a"]
    speaker_b = c["speaker_b"]
    sess_keys = sorted(
        [k for k in c if k.startswith("session_") and not k.endswith("_date_time")],
        key=lambda x: int(x.split("_")[1]),
    )

    sys_content = (
        f"You are reading a multi-session conversation between {speaker_a} and {speaker_b}. "
        "Pay close attention to dates, times, names, places, events, and preferences."
    )
    # List of ChatML messages: each stores role, list of (dia_id_or_None, sess_num, text_piece)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "pieces": [(None, 0, sys_content)]}
    ]

    for sk in sess_keys:
        s_num = int(sk.split("_")[1])
        dt = c.get(f"{sk}_date_time", "")
        turns = c[sk]
        for t_idx, turn in enumerate(turns):
            spk = turn["speaker"]
            did = str(turn.get("dia_id", "")).strip() or None
            role = "user" if spk == speaker_a else "assistant"
            txt = turn.get("text", "").strip()
            cap = turn.get("blip_caption", "").strip()
            if cap:
                txt = f"{txt} [shared image: {cap}]" if txt else f"[shared image: {cap}]"
            prefix = f"[Session {s_num} | {dt}] " if t_idx == 0 else ""
            line = f"{prefix}{spk}: {txt}"

            if len(msgs) == 1:
                if role == "assistant":
                    msgs.append({
                        "role": "user",
                        "pieces": [(None, s_num, f"[Conversation start between {speaker_a} and {speaker_b}]")],
                    })
                msgs.append({"role": role, "pieces": [(did, s_num, line)]})
            elif msgs[-1]["role"] == role:
                msgs[-1]["pieces"].append((did, s_num, line))
            else:
                msgs.append({"role": role, "pieces": [(did, s_num, line)]})

    if msgs[-1]["role"] == "user":
        msgs.append({"role": "assistant", "pieces": [(None, int(sess_keys[-1].split("_")[1]), "Understood.")]})

    # Render exact ChatML string via tokenizer.apply_chat_template and locate exact char & token offsets
    plain_msgs = [
        {"role": m["role"], "content": "\n".join(p[2] for p in m["pieces"])}
        for m in msgs
    ]
    full_str = tokenizer.apply_chat_template(plain_msgs, tokenize=False, add_generation_prompt=False)
    enc = tokenizer(full_str, add_special_tokens=False, return_offsets_mapping=True)
    all_ids: list[int] = enc["input_ids"]
    offs: list[tuple[int, int]] = enc["offset_mapping"]
    ref_ids = tokenizer.apply_chat_template(plain_msgs, tokenize=True, add_generation_prompt=False)
    assert all_ids == ref_ids, f"Tokenization mismatch! len(all)={len(all_ids)} vs len(ref)={len(ref_ids)}"

    # Fast char -> token span helper using binary search on offset_mapping
    off_starts = np.array([o[0] for o in offs], dtype=np.int64)
    off_ends = np.array([o[1] for o in offs], dtype=np.int64)

    def char_to_tok_span(c0: int, c1: int) -> tuple[int, int]:
        # Tokens whose [oc0, oc1) overlaps [c0, c1)
        t0 = int(np.searchsorted(off_ends, c0, side="right"))
        t1 = int(np.searchsorted(off_starts, c1, side="left"))
        t1 = max(t0 + 1, min(len(all_ids), t1))
        return t0, t1

    msg_spans: list[tuple[str, int, int]] = []
    dia_spans: dict[str, tuple[int, int]] = {}
    sess_bounds: dict[int, list[int]] = {}

    cursor = 0
    for m in msgs:
        role = m["role"]
        tag_start = full_str.find(f"<|im_start|>{role}\n", cursor)
        assert tag_start >= cursor, f"Could not find <|im_start|>{role} from {cursor}"
        tag_end = full_str.find("<|im_end|>", tag_start)
        assert tag_end > tag_start, f"Could not find <|im_end|> from {tag_start}"
        msg_c1 = tag_end + len("<|im_end|>")
        if msg_c1 < len(full_str) and full_str[msg_c1] == "\n":
            msg_c1 += 1
        mt0, mt1 = char_to_tok_span(tag_start, msg_c1)
        msg_spans.append((role, mt0, mt1))

        if role != "system":
            p_cur = tag_start + len(f"<|im_start|>{role}\n")
            for did, s_num, txt in m["pieces"]:
                pc0 = full_str.find(txt, p_cur, tag_end + 1)
                assert pc0 >= 0, f"Could not locate piece {did} in message!"
                pc1 = pc0 + len(txt)
                p_cur = pc1
                abs_t0, abs_t1 = char_to_tok_span(pc0, pc1)
                if did is not None:
                    dia_spans[did] = (abs_t0, abs_t1)
                if s_num > 0:
                    if s_num not in sess_bounds:
                        sess_bounds[s_num] = [abs_t0, abs_t1]
                    else:
                        sess_bounds[s_num][0] = min(sess_bounds[s_num][0], abs_t0)
                        sess_bounds[s_num][1] = max(sess_bounds[s_num][1], abs_t1)
        cursor = msg_c1

    sys_end = msg_spans[0][2]
    # Build contiguous oracle session spans covering [sys_end, len(all_ids))
    ordered_s = sorted(sess_bounds.keys())
    oracle_session_spans: list[tuple[int, int]] = []
    cur = sys_end
    for idx_s, sn in enumerate(ordered_s):
        s_end = sess_bounds[sn][1] if idx_s < len(ordered_s) - 1 else len(all_ids)
        if idx_s < len(ordered_s) - 1:
            # Extend to start of next session so zero gaps between sessions
            next_start = sess_bounds[ordered_s[idx_s + 1]][0]
            s_end = max(s_end, next_start)
        s_end = min(len(all_ids), s_end)
        if s_end > cur:
            oracle_session_spans.append((cur, s_end))
            cur = s_end
    if cur < len(all_ids):
        if oracle_session_spans:
            oracle_session_spans[-1] = (oracle_session_spans[-1][0], len(all_ids))
        else:
            oracle_session_spans.append((cur, len(all_ids)))

    return {
        "input_ids": all_ids,
        "sys_end": sys_end,
        "msg_spans": msg_spans,
        "dia_spans": dia_spans,
        "oracle_session_spans": oracle_session_spans,
        "sys_content": sys_content,
    }


@torch.no_grad()
def extract_conv_representations(
    model: Any,
    input_ids: list[int],
    depth_layers: list[int],
    probe_layers: list[int],
    chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one causal KV-cached chunked prefill on Qwen3-8B and extract:
      - H_depths: [3, T, 4096] float16 (exact 47D layers {0.50, 0.67, 0.75})
      - K_probe:  [len(probe_layers), T, 8, 128] float16 (exact pre-RoPE k_norm output!)
    """
    T = len(input_ids)
    H = model.config.hidden_size
    n_kv = model.config.num_key_value_heads
    hd = model.config.head_dim

    h_out = np.empty((len(depth_layers), T, H), dtype=np.float16)
    k_out = np.empty((len(probe_layers), T, n_kv, hd), dtype=np.float16)

    cur_slice = [0, 0]
    handles = []

    layers = model.model.layers
    for slot_i, li in enumerate(depth_layers):
        def _make_h_hook(s_idx: int):
            def _hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                c0, c1 = cur_slice
                h_out[s_idx, c0:c1] = hs[0].to(dtype=torch.float16).cpu().numpy()
            return _hook
        handles.append(layers[li].register_forward_hook(_make_h_hook(slot_i)))

    for slot_i, li in enumerate(probe_layers):
        def _make_k_hook(s_idx: int):
            def _hook(_mod, _inp, out):
                # Qwen3Attention calls k_norm(k_proj(h).view(bsz, seq, n_kv, hd)) or [bsz, n_kv, seq, hd]
                t = out
                c0, c1 = cur_slice
                clen = c1 - c0
                if t.ndim == 4:
                    if t.shape[1] == clen:
                        arr = t[0]  # [clen, n_kv, hd]
                    else:
                        arr = t[0].transpose(0, 1)  # [clen, n_kv, hd]
                else:
                    raise RuntimeError(f"Unexpected k_norm output shape: {tuple(t.shape)}")
                k_out[s_idx, c0:c1] = arr.to(dtype=torch.float16).cpu().numpy()
            return _hook
        handles.append(layers[li].self_attn.k_norm.register_forward_hook(_make_k_hook(slot_i)))

    try:
        cache = DynamicCache()
        ids_t = torch.tensor(input_ids, dtype=torch.long, device=model.device).unsqueeze(0)
        for c0 in range(0, T, chunk_size):
            c1 = min(T, c0 + chunk_size)
            cur_slice[0], cur_slice[1] = c0, c1
            pos_ids = torch.arange(c0, c1, dtype=torch.long, device=model.device).unsqueeze(0)
            model(
                input_ids=ids_t[:, c0:c1],
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
            )
        del cache
        torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()

    return h_out, k_out


@torch.no_grad()
def extract_standalone_queries(
    model: Any,
    tokenizer: Any,
    sys_content: str,
    questions: list[str],
    depth_layers: list[int],
    probe_layers: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode each question STANDALONE (strictly causal: ZERO access to history!) and return:
      - Q_h_mean: [N_q, 3, 4096] float32 (mean hidden state over question tokens)
      - Q_h_last: [N_q, 3, 4096] float32 (final token hidden state)
      - Q_q_mean: [N_q, len(probe_layers), 32, 128] float32 (mean pre-RoPE q_norm over question tokens)
    """
    N = len(questions)
    H = model.config.hidden_size
    n_q = model.config.num_attention_heads
    hd = model.config.head_dim

    q_h_mean = np.zeros((N, len(depth_layers), H), dtype=np.float32)
    q_h_last = np.zeros((N, len(depth_layers), H), dtype=np.float32)
    q_q_mean = np.zeros((N, len(probe_layers), n_q, hd), dtype=np.float32)

    # Pre-tokenize standalone prompts and record exact question span
    sys_prefix = f"<|im_start|>system\n{sys_content}<|im_end|>\n<|im_start|>user\n"
    sys_prefix_len = len(tokenizer(sys_prefix, add_special_tokens=False)["input_ids"])

    # Capture hooks
    buf_h: dict[int, torch.Tensor] = {}
    buf_q: dict[int, torch.Tensor] = {}
    handles = []
    layers = model.model.layers
    for slot_i, li in enumerate(depth_layers):
        def _mh(s_idx: int):
            def _hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                buf_h[s_idx] = hs.detach()
            return _hook
        handles.append(layers[li].register_forward_hook(_mh(slot_i)))

    for slot_i, li in enumerate(probe_layers):
        def _mq(s_idx: int):
            def _hook(_mod, _inp, out):
                buf_q[s_idx] = out.detach()
            return _hook
        handles.append(layers[li].self_attn.q_norm.register_forward_hook(_mq(slot_i)))

    try:
        # Process in batches of 16 with right padding
        bsz = 16
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        for b0 in range(0, N, bsz):
            b_qs = questions[b0 : b0 + bsz]
            seq_list = []
            q_spans = []
            for q in b_qs:
                prompt = sys_prefix + q + "<|im_end|>\n"
                ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                seq_list.append(ids)
                # Question content spans [sys_prefix_len, len(ids) - 2) (exclude <|im_end|>\n)
                q_s = min(sys_prefix_len, max(0, len(ids) - 3))
                q_e = max(q_s + 1, len(ids) - 2)
                q_spans.append((q_s, q_e, len(ids) - 1))

            max_l = max(len(x) for x in seq_list)
            inp = torch.full((len(seq_list), max_l), pad_id, dtype=torch.long, device=model.device)
            attn = torch.zeros((len(seq_list), max_l), dtype=torch.long, device=model.device)
            for i, ids in enumerate(seq_list):
                inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=model.device)
                attn[i, : len(ids)] = 1

            buf_h.clear()
            buf_q.clear()
            model(input_ids=inp, attention_mask=attn, use_cache=False)

            for i, (q_s, q_e, last_i) in enumerate(q_spans):
                gi = b0 + i
                for slot_i in range(len(depth_layers)):
                    hs = buf_h[slot_i][i]  # [max_l, H]
                    q_h_mean[gi, slot_i] = hs[q_s:q_e].float().mean(dim=0).cpu().numpy()
                    q_h_last[gi, slot_i] = hs[last_i].float().cpu().numpy()
                for slot_i in range(len(probe_layers)):
                    qt = buf_q[slot_i][i]  # [max_l, 32, 128] or [32, max_l, 128]
                    if qt.shape[0] == max_l:
                        q_slice = qt[q_s:q_e]  # [ql, 32, 128]
                    else:
                        q_slice = qt[:, q_s:q_e, :].transpose(0, 1)
                    q_q_mean[gi, slot_i] = q_slice.float().mean(dim=0).cpu().numpy()
    finally:
        for h in handles:
            h.remove()

    return q_h_mean, q_h_last, q_q_mean


def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(n > 1e-12, x / np.maximum(n, 1e-12), 0.0).astype(np.float32)


def run_47d_segments(
    h_depths: np.ndarray,
    msg_spans: list[tuple[str, int, int]],
) -> tuple[list[tuple[int, int]], float, list[float]]:
    """Run exact frozen 47D NativeHiddenSegmenter over non-system messages."""
    seg = NativeHiddenSegmenter(mode="native_mlp", ckpt_path=CKPT_47D)
    seg.reset()

    non_sys = [(r, s, e) for (r, s, e) in msg_spans if r != "system" and e > s]
    if not non_sys:
        return [], 0.0, []

    unit_spans: list[tuple[int, int]] = []
    cur_s, cur_e = non_sys[0][1], non_sys[0][2]
    cuts = 0
    probs: list[float] = []

    for idx, (role, s, e) in enumerate(non_sys):
        vecs = []
        for d in range(h_depths.shape[0]):
            v = h_depths[d, s:e].astype(np.float32).mean(axis=0)
            n = float(np.linalg.norm(v))
            vecs.append((v / n).astype(np.float32) if n > 1e-12 else np.zeros_like(v))
        dec = seg.step(vecs, role, max(1, e - s))
        probs.append(float(dec.get("probability", dec.get("prob", 0.0))))
        if idx == 0:
            cur_s, cur_e = s, e
        else:
            if dec["cut"]:
                unit_spans.append((cur_s, cur_e))
                cur_s, cur_e = s, e
                cuts += 1
            else:
                cur_e = e
    unit_spans.append((cur_s, cur_e))
    cut_rate = cuts / max(1, len(non_sys) - 1)
    return unit_spans, cut_rate, probs


def build_fixed_spans(start: int, end: int, block_size: int) -> list[tuple[int, int]]:
    block_size = max(16, int(block_size))
    return [(s, min(end, s + block_size)) for s in range(start, end, block_size)]


def build_random_msg_spans(
    msg_spans: list[tuple[str, int, int]], cut_prob: float, seed: int
) -> list[tuple[int, int]]:
    non_sys = [(r, s, e) for (r, s, e) in msg_spans if r != "system" and e > s]
    rng = np.random.default_rng(seed)
    units: list[tuple[int, int]] = []
    cur_s, cur_e = non_sys[0][1], non_sys[0][2]
    for idx in range(1, len(non_sys)):
        _, s, e = non_sys[idx]
        if float(rng.random()) < cut_prob:
            units.append((cur_s, cur_e))
            cur_s, cur_e = s, e
        else:
            cur_e = e
    units.append((cur_s, cur_e))
    return units


def score_granularity_all_routers(
    units: list[tuple[int, int]],
    h_depths: np.ndarray,        # [3, T, H] fp16
    k_probe: np.ndarray,         # [L, T, 8, 128] fp16
    hist_h_mean: np.ndarray,     # [3, H] fp32 (causal history mean for anisotropy centering)
    q_h_mean: np.ndarray,        # [Nq, 3, H] fp32
    q_h_last: np.ndarray,        # [Nq, 3, H] fp32
    q_q_mean: np.ndarray,        # [Nq, L, 32, 128] fp32
) -> dict[str, np.ndarray]:
    """Compute [Nq, U] score matrix for each zero-training native router."""
    U = len(units)
    D, _, H = h_depths.shape
    L, _, n_kv, hd = k_probe.shape
    Nq = q_h_mean.shape[0]
    gqa = q_q_mean.shape[2] // n_kv  # 4 for Qwen3-8B

    u_h_mean = np.empty((U, D, H), dtype=np.float32)
    u_h_last = np.empty((U, D, H), dtype=np.float32)
    u_k_mean = np.empty((U, L, n_kv, hd), dtype=np.float32)
    u_k_min = np.empty((U, L, n_kv, hd), dtype=np.float32)
    u_k_max = np.empty((U, L, n_kv, hd), dtype=np.float32)

    for ui, (s, e) in enumerate(units):
        u_h_mean[ui] = h_depths[:, s:e, :].astype(np.float32).mean(axis=1)
        u_h_last[ui] = h_depths[:, e - 1, :].astype(np.float32)
        ks = k_probe[:, s:e, :, :].astype(np.float32)
        u_k_mean[ui] = ks.mean(axis=1)
        u_k_min[ui] = ks.min(axis=1)
        u_k_max[ui] = ks.max(axis=1)

    # Router 1: h_cent_raw (average cosine across 3 depths)
    s_raw = np.zeros((Nq, U), dtype=np.float32)
    s_aniso = np.zeros((Nq, U), dtype=np.float32)
    s_last = np.zeros((Nq, U), dtype=np.float32)
    for d in range(D):
        uh_r = l2_norm_rows(u_h_mean[:, d, :])
        qh_r = l2_norm_rows(q_h_mean[:, d, :])
        s_raw += qh_r @ uh_r.T

        mu = hist_h_mean[d][None, :]
        uh_c = l2_norm_rows(u_h_mean[:, d, :] - mu)
        qh_c = l2_norm_rows(q_h_mean[:, d, :] - mu)
        s_aniso += qh_c @ uh_c.T

        ul_c = l2_norm_rows(u_h_last[:, d, :] - mu)
        ql_c = l2_norm_rows(q_h_last[:, d, :] - mu)
        s_last += ql_c @ ul_c.T

    s_raw /= D
    s_aniso /= D
    s_last /= D

    # Router 4 & 5: KV-Key Mean Probe & Quest Min-Max Bounding Box Probe (GQA max over heads, mean over layers)
    # Reshape Q: [Nq, L, n_kv, gqa, hd]
    q_gqa = q_q_mean.reshape(Nq, L, n_kv, gqa, hd)
    s_kmean = np.zeros((Nq, U), dtype=np.float32)
    s_quest = np.zeros((Nq, U), dtype=np.float32)
    scale = 1.0 / math.sqrt(hd)

    for li in range(L):
        # K_mean: [U, n_kv, hd] -> dot with q_gqa[:, li]: [Nq, n_kv, gqa, hd] => [Nq, U, n_kv, gqa]
        km = u_k_mean[:, li]  # [U, n_kv, hd]
        ql = q_gqa[:, li]     # [Nq, n_kv, gqa, hd]
        # Compute per-head dot product via einsum
        dots = np.einsum("nkgh,ukh->nukg", ql, km, optimize=True) * scale
        # Max across all 32 query heads (captures sparse retrieval heads!)
        s_kmean += dots.reshape(Nq, U, -1).max(axis=-1)

        # Quest upper bound: sum_h max(q * k_min, q * k_max) = sum_h (q_+ * k_max + q_- * k_min)
        q_pos = np.maximum(ql, 0.0)
        q_neg = np.minimum(ql, 0.0)
        quest_dots = (
            np.einsum("nkgh,ukh->nukg", q_pos, u_k_max[:, li], optimize=True)
            + np.einsum("nkgh,ukh->nukg", q_neg, u_k_min[:, li], optimize=True)
        ) * scale
        s_quest += quest_dots.reshape(Nq, U, -1).max(axis=-1)

    s_kmean /= L
    s_quest /= L

    return {
        "h_cent_aniso": s_aniso,
        "h_cent_raw": s_raw,
        "h_last_aniso": s_last,
        "kv_kmean_probe": s_kmean,
        "kv_quest_minmax": s_quest,
    }


def evaluate_recall_and_integrity(
    units: list[tuple[int, int]],
    scores: np.ndarray,                 # [Nq, U]
    qa_ev_spans: list[list[tuple[int, int]]],
    budgets: list[int],
) -> dict[str, Any]:
    """Evaluate exact budget-matched Recall@B and structural boundary integrity."""
    Nq, U = scores.shape
    u_starts = np.array([s for s, _ in units], dtype=np.int64)
    u_ends = np.array([e for _, e in units], dtype=np.int64)
    u_lens = u_ends - u_starts

    # 1. Structural integrity (independent of router/budget)
    total_ev_turns = 0
    split_ev_turns = 0
    multi_ev_qas = 0
    colocated_multi_qas = 0

    # Precompute for each QA & each evidence turn which units overlap it and how many tokens
    qa_ev_unit_overlaps: list[list[tuple[int, list[tuple[int, int, int]]]]] = []
    # list per QA -> list per ev_turn -> (ev_len, [(unit_idx, ov_start, ov_end), ...])
    for ev_list in qa_ev_spans:
        ev_u_sets = []
        ev_entries = []
        for es, ee in ev_list:
            ev_len = max(1, ee - es)
            total_ev_turns += 1
            # Overlapping units
            ov_s = np.maximum(u_starts, es)
            ov_e = np.minimum(u_ends, ee)
            ov_l = ov_e - ov_s
            hit_u = np.flatnonzero(ov_l > 0)
            if len(hit_u) > 1:
                split_ev_turns += 1
            ev_u_sets.append(set(hit_u.tolist()))
            ev_entries.append((ev_len, [(int(u), int(ov_s[u]), int(ov_e[u])) for u in hit_u]))
        if len(ev_list) > 1:
            multi_ev_qas += 1
            # Co-located if intersection of unit sets is non-empty (all evidence turns share a unit!)
            if set.intersection(*ev_u_sets):
                colocated_multi_qas += 1
        qa_ev_unit_overlaps.append(ev_entries)

    # 2. Budget-matched recall
    out_by_b: dict[int, dict[str, Any]] = {}
    order_all = np.argsort(-scores, axis=1)  # [Nq, U] descending

    for B in budgets:
        full_intact = np.zeros(Nq, dtype=np.bool_)
        full_half = np.zeros(Nq, dtype=np.bool_)
        any_half = np.zeros(Nq, dtype=np.bool_)
        used_toks = np.zeros(Nq, dtype=np.int64)

        for qi in range(Nq):
            ord_u = order_all[qi]
            rem = B
            # Map unit_idx -> kept [s, e) span inside unit
            kept_map: dict[int, tuple[int, int]] = {}
            for ui in ord_u:
                if rem <= 0:
                    break
                ui_int = int(ui)
                ul = int(u_lens[ui_int])
                us = int(u_starts[ui_int])
                ue = int(u_ends[ui_int])
                if ul <= rem:
                    kept_map[ui_int] = (us, ue)
                    rem -= ul
                else:
                    # Clip final unit to exact remaining budget B for 100% strict byte parity
                    kept_map[ui_int] = (us, us + rem)
                    rem = 0
            used_toks[qi] = B - rem

            all_100 = True
            all_50 = True
            some_50 = False
            for ev_len, ov_list in qa_ev_unit_overlaps[qi]:
                cov = 0
                for u_i, os_, oe_ in ov_list:
                    ks_ke = kept_map.get(u_i)
                    if ks_ke is not None:
                        ks, ke = ks_ke
                        ov = min(oe_, ke) - max(os_, ks)
                        if ov > 0:
                            cov += ov
                if cov < ev_len:
                    all_100 = False
                if cov * 2 < ev_len:
                    all_50 = False
                else:
                    some_50 = True
            full_intact[qi] = all_100
            full_half[qi] = all_50
            any_half[qi] = some_50

        out_by_b[B] = {
            "full_intact": full_intact,
            "full_half": full_half,
            "any_half": any_half,
            "mean_used_toks": float(used_toks.mean()),
        }

    return {
        "num_units": U,
        "mean_unit_len": float(u_lens.mean()),
        "total_ev_turns": total_ev_turns,
        "split_ev_turns": split_ev_turns,
        "multi_ev_qas": multi_ev_qas,
        "colocated_multi_qas": colocated_multi_qas,
        "by_budget": out_by_b,
    }


def mcnemar_p(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on boolean hit arrays a vs b."""
    n10 = int(np.logical_and(a, ~b).sum())
    n01 = int(np.logical_and(~a, b).sum())
    n = n10 + n01
    if n == 0:
        return 0, 0, 1.0
    k = min(n10, n01)
    # Exact binomial two-sided p-value (sum_{i=0..k} C(n,i) / 2^n * 2)
    if n <= 1000:
        p = 0.0
        for i in range(k + 1):
            p += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0))
        p = min(1.0, 2.0 * p)
    else:
        # Continuity-corrected chi-square approximation
        chi2 = (abs(n10 - n01) - 1.0) ** 2 / n
        p = math.erfc(math.sqrt(chi2 / 2.0))
    return n10, n01, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="7")
    ap.add_argument("--out", type=str, default="/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/gate_recall_locomo10")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[Gate1-LoCoMo10] Loading Qwen3-8B on GPU {args.gpu}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    depth_layers = resolve_depth_layer_indices(model.config.num_hidden_layers)
    print(f"[Gate1-LoCoMo10] Loaded in {time.perf_counter()-t0:.1f}s | 47D depth_layers={depth_layers} probe_layers={PROBE_LAYERS}", flush=True)

    loco = json.loads(LOCOMO_PATH.read_text(encoding="utf-8"))

    # Aggregate global boolean arrays across ALL 10 conversations
    # Key: (granularity, router, budget) -> list of bool arrays per conv
    GRAN_NAMES = ["47D_semseg", "fixed_128", "fixed_256", "fixed_512", "fixed_matched", "turn", "random_matched", "oracle_session"]
    ROUTERS = ["h_cent_aniso", "h_cent_raw", "h_last_aniso", "kv_kmean_probe", "kv_quest_minmax"]

    global_hits_intact: dict[tuple[str, str, int], list[np.ndarray]] = defaultdict(list)
    global_hits_half: dict[tuple[str, str, int], list[np.ndarray]] = defaultdict(list)
    global_hits_any: dict[tuple[str, str, int], list[np.ndarray]] = defaultdict(list)
    global_cats: list[int] = []
    global_multi_flag: list[bool] = []

    struct_stats: dict[str, dict[str, float]] = {
        g: {"units": 0, "tok_sum": 0, "ev_turns": 0, "split_ev": 0, "multi_qa": 0, "coloc_qa": 0}
        for g in GRAN_NAMES
    }
    per_conv_summary: list[dict[str, Any]] = []

    for ci, item in enumerate(loco):
        tc = time.perf_counter()
        sid = item["sample_id"]
        built = build_locomo_with_spans(item, tokenizer)
        input_ids = built["input_ids"]
        sys_end = built["sys_end"]
        msg_spans = built["msg_spans"]
        dia_spans = built["dia_spans"]
        T = len(input_ids)

        # Collect valid non-adversarial QAs with 100% resolvable evidence dia_ids
        qas = []
        qa_ev_spans: list[list[tuple[int, int]]] = []
        for q in item["qa"]:
            cat = int(q.get("category", 0))
            if cat == 5:
                continue
            raw_evs = []
            for e in q.get("evidence", []):
                for part in str(e).replace(",", ";").split(";"):
                    p = part.strip()
                    if p:
                        raw_evs.append(p)
            if not raw_evs:
                continue
            spans = [dia_spans[p] for p in raw_evs if p in dia_spans]
            if len(spans) != len(raw_evs):
                continue
            qas.append(q)
            qa_ev_spans.append(spans)
            global_cats.append(cat)
            global_multi_flag.append(len(spans) > 1)

        # 1. Extract history representations (1 causal prefill)
        h_depths, k_probe = extract_conv_representations(model, input_ids, depth_layers, PROBE_LAYERS, chunk_size=2048)
        hist_h_mean = h_depths[:, sys_end:, :].astype(np.float32).mean(axis=1)  # [3, H]

        # 2. Extract standalone query representations (ZERO leakage!)
        q_texts = [q["question"] for q in qas]
        q_h_mean, q_h_last, q_q_mean = extract_standalone_queries(
            model, tokenizer, built["sys_content"], q_texts, depth_layers, PROBE_LAYERS
        )

        # 3. Build all 8 granularities
        u_47d, cut_rate_47d, _ = run_47d_segments(h_depths, msg_spans)
        mean_len_47d = (T - sys_end) / max(1, len(u_47d))
        u_turn = [(s, e) for (r, s, e) in msg_spans if r != "system" and e > s]

        gran_units: dict[str, list[tuple[int, int]]] = {
            "47D_semseg": u_47d,
            "fixed_128": build_fixed_spans(sys_end, T, 128),
            "fixed_256": build_fixed_spans(sys_end, T, 256),
            "fixed_512": build_fixed_spans(sys_end, T, 512),
            "fixed_matched": build_fixed_spans(sys_end, T, int(round(mean_len_47d))),
            "turn": u_turn,
            "oracle_session": built["oracle_session_spans"],
        }

        conv_rec: dict[str, Any] = {
            "conv_idx": ci,
            "sample_id": sid,
            "tokens": T,
            "hist_tokens": T - sys_end,
            "num_sessions": len(built["oracle_session_spans"]),
            "num_qas": len(qas),
            "cut_rate_47d": round(cut_rate_47d, 4),
            "num_47d_units": len(u_47d),
            "mean_47d_len": round(mean_len_47d, 1),
            "recalls_b2048_aniso": {},
        }

        # Evaluate deterministic granularities
        for gname, units in gran_units.items():
            sc_map = score_granularity_all_routers(units, h_depths, k_probe, hist_h_mean, q_h_mean, q_h_last, q_q_mean)
            first_r = True
            for rname in ROUTERS:
                ev = evaluate_recall_and_integrity(units, sc_map[rname], qa_ev_spans, BUDGETS)
                if first_r:
                    struct_stats[gname]["units"] += ev["num_units"]
                    struct_stats[gname]["tok_sum"] += (T - sys_end)
                    struct_stats[gname]["ev_turns"] += ev["total_ev_turns"]
                    struct_stats[gname]["split_ev"] += ev["split_ev_turns"]
                    struct_stats[gname]["multi_qa"] += ev["multi_ev_qas"]
                    struct_stats[gname]["coloc_qa"] += ev["colocated_multi_qas"]
                    first_r = False
                for B in BUDGETS:
                    global_hits_intact[(gname, rname, B)].append(ev["by_budget"][B]["full_intact"])
                    global_hits_half[(gname, rname, B)].append(ev["by_budget"][B]["full_half"])
                    global_hits_any[(gname, rname, B)].append(ev["by_budget"][B]["any_half"])
                if rname == "h_cent_aniso":
                    conv_rec["recalls_b2048_aniso"][gname] = round(100.0 * float(ev["by_budget"][2048]["full_intact"].mean()), 2)

        # Evaluate random_matched averaged across 5 seeds (exact fractional hit rate per QA, plus seed0 bool for McNemar)
        rand_intact_acc: dict[tuple[str, int], np.ndarray] = {(r, B): np.zeros(len(qas), dtype=np.float32) for r in ROUTERS for B in BUDGETS}
        rand_half_acc: dict[tuple[str, int], np.ndarray] = {(r, B): np.zeros(len(qas), dtype=np.float32) for r in ROUTERS for B in BUDGETS}
        rand_any_acc: dict[tuple[str, int], np.ndarray] = {(r, B): np.zeros(len(qas), dtype=np.float32) for r in ROUTERS for B in BUDGETS}
        for seed in RANDOM_SEEDS:
            u_rnd = build_random_msg_spans(msg_spans, cut_rate_47d, seed)
            sc_map = score_granularity_all_routers(u_rnd, h_depths, k_probe, hist_h_mean, q_h_mean, q_h_last, q_q_mean)
            first_r = True
            for rname in ROUTERS:
                ev = evaluate_recall_and_integrity(u_rnd, sc_map[rname], qa_ev_spans, BUDGETS)
                if first_r:
                    struct_stats["random_matched"]["units"] += ev["num_units"] / len(RANDOM_SEEDS)
                    struct_stats["random_matched"]["tok_sum"] += (T - sys_end) / len(RANDOM_SEEDS)
                    struct_stats["random_matched"]["ev_turns"] += ev["total_ev_turns"] / len(RANDOM_SEEDS)
                    struct_stats["random_matched"]["split_ev"] += ev["split_ev_turns"] / len(RANDOM_SEEDS)
                    struct_stats["random_matched"]["multi_qa"] += ev["multi_ev_qas"] / len(RANDOM_SEEDS)
                    struct_stats["random_matched"]["coloc_qa"] += ev["colocated_multi_qas"] / len(RANDOM_SEEDS)
                    first_r = False
                for B in BUDGETS:
                    rand_intact_acc[(rname, B)] += ev["by_budget"][B]["full_intact"].astype(np.float32) / len(RANDOM_SEEDS)
                    rand_half_acc[(rname, B)] += ev["by_budget"][B]["full_half"].astype(np.float32) / len(RANDOM_SEEDS)
                    rand_any_acc[(rname, B)] += ev["by_budget"][B]["any_half"].astype(np.float32) / len(RANDOM_SEEDS)
        for rname in ROUTERS:
            for B in BUDGETS:
                global_hits_intact[("random_matched", rname, B)].append(rand_intact_acc[(rname, B)])
                global_hits_half[("random_matched", rname, B)].append(rand_half_acc[(rname, B)])
                global_hits_any[("random_matched", rname, B)].append(rand_any_acc[(rname, B)])
        conv_rec["recalls_b2048_aniso"]["random_matched"] = round(100.0 * float(rand_intact_acc[("h_cent_aniso", 2048)].mean()), 2)

        per_conv_summary.append(conv_rec)
        print(
            f"  [{ci+1:2d}/10] {sid:8s} T={T:5d} sess={conv_rec['num_sessions']:2d} QAs={len(qas):3d} "
            f"47D={len(u_47d):2d}seg(avg={mean_len_47d:5.0f}t,cut={cut_rate_47d:.2f}) | "
            f"B=2048(aniso): 47D={conv_rec['recalls_b2048_aniso']['47D_semseg']:5.1f}% "
            f"fix256={conv_rec['recalls_b2048_aniso']['fixed_256']:5.1f}% "
            f"fixM={conv_rec['recalls_b2048_aniso']['fixed_matched']:5.1f}% "
            f"rnd={conv_rec['recalls_b2048_aniso']['random_matched']:5.1f}% "
            f"trn={conv_rec['recalls_b2048_aniso']['turn']:5.1f}% "
            f"ora={conv_rec['recalls_b2048_aniso']['oracle_session']:5.1f}% ({time.perf_counter()-tc:.1f}s)",
            flush=True,
        )
        del h_depths, k_probe

    # Aggregate global results
    N_total = len(global_cats)
    cats_arr = np.array(global_cats, dtype=np.int64)
    multi_arr = np.array(global_multi_flag, dtype=np.bool_)

    summary: dict[str, Any] = {
        "benchmark": "LoCoMo10_full",
        "num_convs": len(loco),
        "num_qas": N_total,
        "num_multi_ev_qas": int(multi_arr.sum()),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "structural": {},
        "results": {},
        "significance_vs_47d": {},
        "per_conv": per_conv_summary,
    }

    print(f"\n================ STRUCTURAL INTEGRITY (N={N_total} QAs, 10 convs) ================")
    for g in GRAN_NAMES:
        st = struct_stats[g]
        avg_len = st["tok_sum"] / max(1.0, st["units"])
        split_pct = 100.0 * st["split_ev"] / max(1.0, st["ev_turns"])
        coloc_pct = 100.0 * st["coloc_qa"] / max(1.0, st["multi_qa"])
        summary["structural"][g] = {
            "total_units": round(st["units"], 1),
            "mean_unit_len": round(avg_len, 1),
            "ev_split_pct": round(split_pct, 2),
            "multi_ev_coloc_pct": round(coloc_pct, 2),
        }
        print(f"  {g:16s} | units={st['units']:6.1f} | avg_len={avg_len:6.1f} | EvSplit={split_pct:5.2f}% | MultiEv-CoLoc={coloc_pct:5.2f}%")

    for rname in ROUTERS:
        print(f"\n================ ROUTER: {rname} (Full-Evidence 100%-Intact Recall@B, N={N_total}) ================")
        summary["results"][rname] = {}
        header = f"  {'Granularity':16s} | " + " | ".join(f"B={B:4d} (intact/50%)" for B in BUDGETS) + " | MultiEv B=2048"
        print(header)
        for g in GRAN_NAMES:
            summary["results"][rname][g] = {}
            parts = []
            for B in BUDGETS:
                arr_i = np.concatenate(global_hits_intact[(g, rname, B)]).astype(np.float64)
                arr_h = np.concatenate(global_hits_half[(g, rname, B)]).astype(np.float64)
                arr_a = np.concatenate(global_hits_any[(g, rname, B)]).astype(np.float64)
                mi = 100.0 * float(arr_i.mean())
                mh = 100.0 * float(arr_h.mean())
                ma = 100.0 * float(arr_a.mean())
                m_multi = 100.0 * float(arr_i[multi_arr].mean())
                summary["results"][rname][g][str(B)] = {
                    "full_intact_pct": round(mi, 2),
                    "full_half_pct": round(mh, 2),
                    "any_half_pct": round(ma, 2),
                    "multi_ev_intact_pct": round(m_multi, 2),
                }
                parts.append(f"{mi:5.2f}% / {mh:5.2f}% ")
            m2048 = summary["results"][rname][g]["2048"]["multi_ev_intact_pct"]
            print(f"  {g:16s} | " + " | ".join(parts) + f" | {m2048:5.2f}%")

    # Statistical significance at B=2048 & B=4096 for best routers
    print("\n================ PAIRED SIGNIFICANCE: 47D_semseg vs BASELINES (B=2048, Full-Intact) ================")
    for rname in ROUTERS:
        a47 = np.concatenate(global_hits_intact[("47D_semseg", rname, 2048)]).astype(np.bool_)
        summary["significance_vs_47d"][rname] = {}
        for cmp_g in ["fixed_128", "fixed_256", "fixed_512", "fixed_matched", "turn", "random_matched", "oracle_session"]:
            b_arr = np.concatenate(global_hits_intact[(cmp_g, rname, 2048)])
            diff_pp = 100.0 * float(a47.astype(np.float64).mean() - b_arr.astype(np.float64).mean())
            # Per-conv wins
            wins = sum(
                1 for ci in range(len(loco))
                if float(global_hits_intact[("47D_semseg", rname, 2048)][ci].mean())
                > float(global_hits_intact[(cmp_g, rname, 2048)][ci].mean())
            )
            losses = sum(
                1 for ci in range(len(loco))
                if float(global_hits_intact[("47D_semseg", rname, 2048)][ci].mean())
                < float(global_hits_intact[(cmp_g, rname, 2048)][ci].mean())
            )
            if cmp_g != "random_matched":
                n10, n01, pv = mcnemar_p(a47, b_arr.astype(np.bool_))
            else:
                # Threshold random mean hit >= 0.5 vs paired diff
                n10, n01, pv = mcnemar_p(a47, b_arr >= 0.5)
            summary["significance_vs_47d"][rname][cmp_g] = {
                "diff_pp": round(diff_pp, 2),
                "conv_w_l": f"{wins}W-{losses}L",
                "mcnemar_10_01": [n10, n01],
                "p_value": pv,
            }
            if rname in ("h_cent_aniso", "kv_quest_minmax", "kv_kmean_probe"):
                print(f"  [{rname:15s}] 47D vs {cmp_g:14s}: diff={diff_pp:+6.2f} pp | convs={wins}W-{losses}L | +{n10}/-{n01} | p={pv:.2e}")

    out_json = out_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
