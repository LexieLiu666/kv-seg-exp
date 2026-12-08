#!/usr/bin/env python3
"""Gate Refresh (Direction 4): Zero-Leakage Offline Working-Set Refresh Replay Extractor.

Single-pass causal full-KV extraction on corpus_120 (Qwen3-8B, all 36 layers) that freezes every
deployable feature strictly BEFORE the next assistant action is generated (after tool_response(t-1)
and the `<|im_start|>assistant\n` generation prompt have been prefilled, 0 generated assistant tokens):

  Frozen Online Features at Decision Step t (ZERO future leakage):
    1. Fixed interval: turn count, token delta, new candidate pages since last refresh t_last.
    2. Tool + Args rules: coarse mode (EXPLORE/PRODUCE/DEBUG_VERIFY/PLAN/COMMIT), tool name set,
       target file/command key, explicit commit/pass, tool error/nonzero exit, tool output length.
    3. RefreshKV (ACL 2025) Query cosine drift: exact pairwise T x T cosine distance matrices
       D_q[t_last, t] across ALL layers & heads (obs8 mean, last-1 token, mid-late, p90-head).
    4. 47D Native Hidden-State features: exact MultiScaleInvariantState (depths 0.50, 0.67, 0.75)
       + frozen `invariant_mlp_v3_47d_qwen3_8b.pt` probability on both prev_assistant and newly
       returned tool_response(s), plus exact pairwise T x T hidden-state cosine drift D_h[t_last, t].

  Online Page Selector (deployable at step t):
    - `obs8_page_mean` & `obs8_page_max`: exact p16-page attention scores from the last 8 tokens
      ending at `prompt_end_t` (strictly observable before generation, matching page16_flat_sys_obs).

  Offline Referee Ground Truth (NEVER used as trigger feature):
    - `act_page_mass_all` (first <=128 tokens of `<tool_call>...</tool_call>`, i.e., tool name + args)
    - `act_page_mass_head32` (first <=32 tokens of `<tool_call>...</tool_call>`, tool name + lead args)
    Computed from exact full-KV causal softmax probabilities across ALL layers at the exact causal
    query positions `[tc_start - 1 .. tc_end - 1)` predicting the tool-call tokens.

Safe for 24 GB RTX 4090 (single pass, chunk_size=1024, max_traj_tokens=20480, immediate per-layer
DynamicCache value/key release, peak VRAM ~19.8 GB). Supports multi-GPU sharding & --resume.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT))

from build_gate1_dataset import analyze_tool_output, classify_tool_call
from native_segmenter import (
    InvariantBoundaryMLP,
    MultiScaleInvariantState,
    SEM_REL_DEPTHS,
    _l2_normalize,
    resolve_depth_layer_indices,
)
from run_gate2_oracle_excision import (
    compute_tool_call_token_mask,
    open_text_maybe_gz,
    tokenize_messages_with_spans,
)

MODE_PRIORITY = {"COMMIT": 5, "DEBUG_VERIFY": 4, "PRODUCE": 3, "PLAN": 2, "EXPLORE": 1}


def summarize_assistant_tool_calls(msg: dict[str, Any]) -> dict[str, Any]:
    """Deterministic tool+args summary for an assistant message (mirrors build_gate1_dataset.py)."""
    tcs = msg.get("tool_calls") or []
    modes: list[str] = []
    targets: list[str] = []
    names: list[str] = []
    explicit_commit = False
    for tc in tcs:
        m, tgt = classify_tool_call(tc)
        modes.append(m)
        targets.append(tgt)
        names.append(str(tc.get("name", "")))
        if m == "COMMIT":
            explicit_commit = True
    primary_mode = max(modes, key=lambda x: MODE_PRIORITY.get(x, 0)) if modes else "NONE"
    return {
        "mode": primary_mode,
        "modes": sorted(set(modes)),
        "tool_names": sorted(set(names)),
        "targets": sorted(set(targets)),
        "explicit_commit": bool(explicit_commit),
        "n_tool_calls": len(tcs),
    }


def load_frozen_47d_mlp(ckpt_path: Path) -> tuple[InvariantBoundaryMLP, np.ndarray, np.ndarray, float]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mlp = InvariantBoundaryMLP(
        in_dim=int(ckpt["in_dim"]),
        hidden1=int(ckpt["hidden1"]),
        hidden2=int(ckpt["hidden2"]),
        dropout=0.0,
    )
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()
    mean = np.asarray(ckpt["feat_mean"], dtype=np.float32)
    std = np.maximum(np.asarray(ckpt["feat_std"], dtype=np.float32), 1e-5)
    thresh = float(ckpt.get("threshold", 0.5))
    return mlp, mean, std, thresh


@torch.no_grad()
def score_47d_prob(
    mlp: InvariantBoundaryMLP,
    mean: np.ndarray,
    std: np.ndarray,
    feat: np.ndarray | None,
) -> float:
    if feat is None:
        return 0.0
    x = torch.from_numpy(((feat.astype(np.float32) - mean) / std)[None, :])
    return float(torch.sigmoid(mlp(x)).item())


class SinglePassMultiTurnHook:
    """Captures:
      1. Post-RoPE Q vectors across ALL layers ONLY at the compact set of needed query positions.
      2. Mean-pooled L2-normalized hidden states per message at SEM_REL_DEPTHS (0.50, 0.67, 0.75).
    Zero extra forward passes, zero future leakage (strictly causal prefill).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        needed_q_positions: list[int],
        msg_spans: list[tuple[int, int]],
        rel_depths: tuple[float, ...] = SEM_REL_DEPTHS,
    ):
        self.layers = model.model.layers
        self.num_layers = len(self.layers)
        self.depth_layers = resolve_depth_layer_indices(self.num_layers, rel_depths)
        self.depth_map: dict[int, list[int]] = {}
        for slot, li in enumerate(self.depth_layers):
            self.depth_map.setdefault(li, []).append(slot)
        self.num_depths = len(self.depth_layers)

        self.needed_q_pos = sorted(set(int(p) for p in needed_q_positions))
        self.pos_to_idx = {p: i for i, p in enumerate(self.needed_q_pos)}
        self.msg_spans = list(msg_spans)
        self.num_msgs = len(self.msg_spans)

        # Storage filled incrementally per chunk
        self._q_buf: list[torch.Tensor | None] = [None] * self.num_layers  # CPU [H_q, N_q, D]
        self._msg_sums: list[list[torch.Tensor | None]] = [
            [None] * self.num_depths for _ in range(self.num_msgs)
        ]
        self._msg_counts: list[list[int]] = [[0] * self.num_depths for _ in range(self.num_msgs)]

        self._chunk_start = 0
        self._chunk_end = 0
        self._chunk_q_local: list[int] = []
        self._chunk_q_global_slot: list[int] = []
        self._chunk_msg_slices: list[tuple[int, int, int]] = []  # (msg_i, loc_s, loc_e)
        self._handles: list[Any] = []

    def set_chunk_range(self, start: int, end: int) -> None:
        self._chunk_start = start
        self._chunk_end = end
        loc_q, glob_q = [], []
        for p in self.needed_q_pos:
            if start <= p < end:
                loc_q.append(p - start)
                glob_q.append(self.pos_to_idx[p])
        self._chunk_q_local = loc_q
        self._chunk_q_global_slot = glob_q

        mslices = []
        for mi, (ms, me) in enumerate(self.msg_spans):
            ov_s = max(start, ms)
            ov_e = min(end, me)
            if ov_e > ov_s:
                mslices.append((mi, ov_s - start, ov_e - start))
        self._chunk_msg_slices = mslices

    def _make_q_pre_hook(self, layer_idx: int):
        def pre_hook(module, args, kwargs):
            if not self._chunk_q_local:
                return
            hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
            position_embeddings = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            if hidden_states is None or position_embeddings is None:
                return
            loc_t = torch.tensor(self._chunk_q_local, device=hidden_states.device, dtype=torch.long)
            h_sub = hidden_states.index_select(1, loc_t)  # [1, n_hit, H]
            cos, sin = position_embeddings
            cos_sub = cos.index_select(1, loc_t)
            sin_sub = sin.index_select(1, loc_t)
            input_shape = h_sub.shape[:-1]
            hidden_shape = (*input_shape, -1, module.head_dim)
            q = module.q_proj(h_sub).view(hidden_shape)
            if hasattr(module, "q_norm") and module.q_norm is not None:
                q = module.q_norm(q)
            q = q.transpose(1, 2)  # [1, H_q, n_hit, D]
            q_rot, _ = apply_rotary_pos_emb(q, q, cos_sub, sin_sub)
            q_cpu = q_rot[0].detach().to("cpu")  # keep native dtype (bf16 on GPU, fp32 on CPU)

            if self._q_buf[layer_idx] is None:
                H_q, _, D = q_cpu.shape
                self._q_buf[layer_idx] = torch.empty((H_q, len(self.needed_q_pos), D), dtype=q_cpu.dtype)
            slot_t = torch.tensor(self._chunk_q_global_slot, dtype=torch.long)
            self._q_buf[layer_idx].index_copy_(1, slot_t, q_cpu)

        return pre_hook

    def _make_hidden_post_hook(self, depth_slots: list[int]):
        def post_hook(_module, _args, output):
            if not self._chunk_msg_slices:
                return
            h = output[0] if isinstance(output, tuple) else output
            if h is None or h.ndim != 3:
                return
            h0 = h[0]  # [T, D]
            for mi, loc_s, loc_e in self._chunk_msg_slices:
                seg_sum = h0[loc_s:loc_e].float().sum(dim=0).detach().cpu()
                cnt_add = loc_e - loc_s
                for ds in depth_slots:
                    if self._msg_sums[mi][ds] is None:
                        self._msg_sums[mi][ds] = seg_sum.clone()
                    else:
                        self._msg_sums[mi][ds] = self._msg_sums[mi][ds] + seg_sum
                    self._msg_counts[mi][ds] += cnt_add

        return post_hook

    def __enter__(self):
        for lid in range(self.num_layers):
            self._handles.append(
                self.layers[lid].self_attn.register_forward_pre_hook(
                    self._make_q_pre_hook(lid), with_kwargs=True
                )
            )
            if lid in self.depth_map:
                self._handles.append(
                    self.layers[lid].register_forward_hook(
                        self._make_hidden_post_hook(self.depth_map[lid])
                    )
                )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles = []

    def finalize_msg_vecs(self) -> list[list[np.ndarray]]:
        out: list[list[np.ndarray]] = []
        for mi in range(self.num_msgs):
            row: list[np.ndarray] = []
            for d in range(self.num_depths):
                s_t = self._msg_sums[mi][d]
                cnt = self._msg_counts[mi][d]
                if s_t is None or cnt <= 0:
                    row.append(np.zeros(1, dtype=np.float32))
                else:
                    row.append(_l2_normalize((s_t / float(cnt)).numpy()))
            out.append(row)
        return out


def build_turn_plan(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    max_traj_tokens: int = 20480,
    obs_window: int = 8,
    max_act_q: int = 128,
    min_recent_tokens: int = 256,
    page_size: int = 16,
) -> dict[str, Any] | None:
    """Build deterministic causal turn plan for one trajectory within max_traj_tokens."""
    all_ids, spans = tokenize_messages_with_spans(tokenizer, messages)
    if not messages:
        return None
    sys_off = 1 if messages[0]["role"] == "system" else 0
    sys_end = spans[0][1] if sys_off == 1 else 0
    p_sys_end = int(math.ceil(sys_end / page_size))

    asst_hdr_len = len(tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False))
    asst_hdr_len = max(1, asst_hdr_len)

    # Identify all post-tool assistant tool-call turns whose query positions fit <= max_traj_tokens
    turns: list[dict[str, Any]] = []
    last_end_tok = 0
    prev_prompt_end = sys_end

    # Track the latest assistant message index seen prior to each turn
    last_asst_idx: int | None = None
    for mi in range(sys_off, len(messages)):
        role = messages[mi]["role"]
        ms, me = spans[mi]
        if role != "assistant":
            continue
        prompt_end = min(me, ms + asst_hdr_len)
        # Check if this assistant turn follows one or more tool responses and has tool_calls
        if (
            mi > sys_off
            and messages[mi - 1]["role"] == "tool"
            and last_asst_idx is not None
            and (messages[mi].get("tool_calls") or [])
        ):
            eval_ids = all_ids[ms:me]
            tc_mask = compute_tool_call_token_mask(tokenizer, messages[mi], eval_ids)
            tc_local_idxs = [idx for idx, flag in enumerate(tc_mask) if flag]
            if tc_local_idxs:
                # Causal LM: query at pos (p - 1) predicts token at pos p!
                act_q_pos_full = [ms + idx - 1 for idx in tc_local_idxs if (ms + idx - 1) >= prompt_end - 1]
                act_q_pos = act_q_pos_full[:max_act_q]
                if act_q_pos:
                    max_needed_pos = max(prompt_end - 1, act_q_pos[-1])
                    if max_needed_pos + 1 <= max_traj_tokens:
                        obs_start = max(0, prompt_end - obs_window)
                        obs_q_pos = list(range(obs_start, prompt_end))

                        # Collect all consecutive tool responses between last_asst_idx and mi
                        tool_msg_idxs = [
                            j for j in range(last_asst_idx + 1, mi) if messages[j]["role"] == "tool"
                        ]
                        prev_asst_summary = summarize_assistant_tool_calls(messages[last_asst_idx])
                        tool_err = False
                        tool_nonzero = False
                        tool_pass = False
                        tool_resp_toks = 0
                        for tj in tool_msg_idxs:
                            ts, te = spans[tj]
                            tool_resp_toks += (te - ts)
                            st_out = analyze_tool_output(str(messages[tj].get("content", "") or ""))
                            tool_err = tool_err or bool(st_out["is_error"])
                            tool_nonzero = tool_nonzero or bool(st_out["has_nonzero"])
                            tool_pass = tool_pass or bool(st_out["is_explicit_pass"])

                        # Reserved newly arrived / recent pages:
                        # Covers [prev_prompt_end, prompt_end) AND at least min_recent_tokens
                        new_start_tok = min(prev_prompt_end, max(sys_end, prompt_end - min_recent_tokens))
                        p_new_start = max(p_sys_end, new_start_tok // page_size)
                        P_t = int(math.ceil(prompt_end / page_size))

                        turns.append({
                            "turn_idx": len(turns),
                            "asst_msg_idx": mi,
                            "prev_asst_msg_idx": last_asst_idx,
                            "tool_msg_idxs": tool_msg_idxs,
                            "prompt_end": prompt_end,
                            "P_t": P_t,
                            "p_sys_end": p_sys_end,
                            "p_new_start": p_new_start,
                            "n_cand_pages": max(0, p_new_start - p_sys_end),
                            "obs_q_pos": obs_q_pos,
                            "act_q_pos": act_q_pos,
                            "n_act_q_total": len(act_q_pos_full),
                            "prev_asst_toks": spans[last_asst_idx][1] - spans[last_asst_idx][0],
                            "tool_resp_toks": tool_resp_toks,
                            "prev_mode": prev_asst_summary["mode"],
                            "prev_modes": prev_asst_summary["modes"],
                            "prev_tool_names": prev_asst_summary["tool_names"],
                            "prev_targets": prev_asst_summary["targets"],
                            "prev_explicit_commit": prev_asst_summary["explicit_commit"],
                            "tool_resp_is_error": tool_err,
                            "tool_resp_nonzero": tool_nonzero,
                            "tool_resp_is_pass": tool_pass,
                        })
                        last_end_tok = max(last_end_tok, max_needed_pos + 1)

        prev_prompt_end = prompt_end
        last_asst_idx = mi

    if len(turns) < 2:
        return None

    # Truncate message spans strictly up to the last needed token (every turn's prior messages are complete)
    last_msg_needed = turns[-1]["asst_msg_idx"]  # we only need hidden states up to asst_msg_idx - 1
    trunc_spans = spans[:last_msg_needed]
    L_run = max(last_end_tok, trunc_spans[-1][1] if trunc_spans else 0)
    if L_run > max_traj_tokens:
        # Pop turns from the end if trailing message span exceeded budget
        while turns and (turns[-1]["act_q_pos"][-1] + 1 > max_traj_tokens or spans[turns[-1]["asst_msg_idx"] - 1][1] > max_traj_tokens):
            turns.pop()
        if len(turns) < 2:
            return None
        last_msg_needed = turns[-1]["asst_msg_idx"]
        trunc_spans = spans[:last_msg_needed]
        L_run = max(turns[-1]["act_q_pos"][-1] + 1, trunc_spans[-1][1])

    return {
        "input_ids": all_ids[:L_run],
        "L_run": L_run,
        "sys_off": sys_off,
        "sys_end": sys_end,
        "p_sys_end": p_sys_end,
        "msg_spans": trunc_spans,
        "msg_roles": [messages[j]["role"] for j in range(last_msg_needed)],
        "turns": turns,
    }


def _aggregate_tokens_to_pages(tok_arr: np.ndarray, page_size: int = 16, mode: str = "sum") -> np.ndarray:
    L = len(tok_arr)
    P = int(math.ceil(L / page_size))
    pad = P * page_size - L
    if pad > 0:
        if mode == "sum":
            padded = np.pad(tok_arr, (0, pad), mode="constant", constant_values=0.0)
            return padded.reshape(P, page_size).sum(axis=1).astype(np.float32)
        elif mode == "mean":
            out = np.empty(P, dtype=np.float32)
            full_p = L // page_size
            if full_p > 0:
                out[:full_p] = tok_arr[: full_p * page_size].reshape(full_p, page_size).mean(axis=1)
            out[full_p] = tok_arr[full_p * page_size :].mean()
            return out
        elif mode == "max":
            out = np.empty(P, dtype=np.float32)
            full_p = L // page_size
            if full_p > 0:
                out[:full_p] = tok_arr[: full_p * page_size].reshape(full_p, page_size).max(axis=1)
            out[full_p] = tok_arr[full_p * page_size :].max()
            return out
    reshaped = tok_arr.reshape(P, page_size)
    if mode == "sum":
        return reshaped.sum(axis=1).astype(np.float32)
    if mode == "mean":
        return reshaped.mean(axis=1).astype(np.float32)
    if mode == "max":
        return reshaped.max(axis=1).astype(np.float32)
    raise ValueError(mode)


@torch.no_grad()
def extract_single_trajectory(
    model: torch.nn.Module,
    plan: dict[str, Any],
    mlp_47d: InvariantBoundaryMLP,
    mean_47d: np.ndarray,
    std_47d: np.ndarray,
    device: torch.device,
    chunk_size: int = 1024,
    page_size: int = 16,
    q_subbatch: int = 32,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run 1 causal pass and extract exact per-turn page scores, referee mass, RefreshKV & 47D."""
    turns = plan["turns"]
    T = len(turns)
    L_run = int(plan["L_run"])

    needed_q: list[int] = []
    for tr in turns:
        needed_q.extend(tr["obs_q_pos"])
        needed_q.extend(tr["act_q_pos"])

    input_t = torch.tensor([plan["input_ids"]], dtype=torch.long, device=device)
    cache = DynamicCache()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    with SinglePassMultiTurnHook(model, needed_q, plan["msg_spans"], SEM_REL_DEPTHS) as hook:
        for s in range(0, L_run, chunk_size):
            e = min(L_run, s + chunk_size)
            hook.set_chunk_range(s, e)
            pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
            cpos = torch.arange(s, e, device=device, dtype=torch.long)
            model(
                input_ids=input_t[:, s:e],
                position_ids=pos,
                cache_position=cpos,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
        msg_vecs = hook.finalize_msg_vecs()
        q_buf = hook._q_buf
        pos_to_idx = hook.pos_to_idx

    del input_t

    num_layers = len(cache.layers)
    midlate_start = num_layers // 3  # layers [12..35] for 36L Qwen3-8B
    num_midlate = max(1, num_layers - midlate_start)

    # Free all Value caches immediately (we only need Keys for exact attention weights!)
    for lid in range(num_layers):
        cache.layers[lid].values = None

    # Accumulators per turn
    obs8_tok_acc = [np.zeros(tr["prompt_end"], dtype=np.float64) for tr in turns]
    act_all_tok_acc = [np.zeros(tr["prompt_end"], dtype=np.float64) for tr in turns]
    act_h32_tok_acc = [np.zeros(tr["prompt_end"], dtype=np.float64) for tr in turns]

    # Pairwise T x T RefreshKV Query cosine distance accumulators
    dq_obs8_all_sum = np.zeros((T, T), dtype=np.float64)
    dq_obs8_mid_sum = np.zeros((T, T), dtype=np.float64)
    dq_last1_all_sum = np.zeros((T, T), dtype=np.float64)
    per_lh_dist_list: list[np.ndarray] = []  # [H_q, T, T] per layer for exact p90-head RefreshKV

    # Pre-resolve index tensors for each turn's obs8 and act queries
    obs_slot_t = [torch.tensor([pos_to_idx[p] for p in tr["obs_q_pos"]], dtype=torch.long) for tr in turns]
    act_slot_t = [torch.tensor([pos_to_idx[p] for p in tr["act_q_pos"]], dtype=torch.long) for tr in turns]

    for lid in range(num_layers):
        k_l = cache.layers[lid].keys[0]  # [H_kv, L_run, D] on device
        q_l_cpu = q_buf[lid]             # [H_q, N_q, D] on CPU
        q_buf[lid] = None
        H_kv, _, D = k_l.shape
        H_q = int(q_l_cpu.shape[0])
        G = H_q // H_kv
        scale = 1.0 / math.sqrt(D)
        k_f = k_l.float()  # [H_kv, L_run, D] on device (for 20K: 8*20480*128*4 = 84 MB!)

        # Gather per-turn mean obs8 Q & last1 Q on this layer for exact T x T RefreshKV cosine drift
        q_obs8_turn_vecs = torch.empty((H_q, T, D), dtype=torch.float32, device=device)
        q_last1_turn_vecs = torch.empty((H_q, T, D), dtype=torch.float32, device=device)

        for ti, tr in enumerate(turns):
            L_t = int(tr["prompt_end"])
            # 1) Online obs8 attention scores over [0 .. L_t)
            q_obs = q_l_cpu.index_select(1, obs_slot_t[ti]).to(device=device, dtype=torch.float32)  # [H_q, T_obs, D]
            q_obs8_turn_vecs[:, ti, :] = q_obs.mean(dim=1)
            q_last1_turn_vecs[:, ti, :] = q_obs[:, -1, :]

            q_obs_g = q_obs.view(H_kv, G, -1, D)
            k_sub = k_f[:, :L_t, :].unsqueeze(1)  # [H_kv, 1, L_t, D]
            logits_o = torch.matmul(q_obs_g, k_sub.transpose(-1, -2)) * scale  # [H_kv, G, T_obs, L_t]
            obs_pos_t = torch.tensor(tr["obs_q_pos"], device=device, dtype=torch.long).unsqueeze(1)  # [T_obs, 1]
            k_pos_t = torch.arange(L_t, device=device, dtype=torch.long).unsqueeze(0)  # [1, L_t]
            logits_o.masked_fill_((k_pos_t > obs_pos_t).view(1, 1, -1, L_t), float("-inf"))
            probs_o = torch.softmax(logits_o, dim=-1)
            obs8_tok_acc[ti] += probs_o.mean(dim=(0, 1, 2)).cpu().numpy()
            del q_obs, q_obs_g, logits_o, probs_o

            # 2) Offline referee act_q full-KV attention mass landing on [0 .. L_t)
            act_pos_list = tr["act_q_pos"]
            n_act = len(act_pos_list)
            q_act_all = q_l_cpu.index_select(1, act_slot_t[ti])  # CPU [H_q, n_act, D]
            act_sum_all = torch.zeros(L_t, dtype=torch.float32, device=device)
            act_sum_h32 = torch.zeros(L_t, dtype=torch.float32, device=device)
            n_h32 = min(32, n_act)

            for qs in range(0, n_act, q_subbatch):
                qe = min(n_act, qs + q_subbatch)
                q_sub = q_act_all[:, qs:qe, :].to(device=device, dtype=torch.float32)  # [H_q, Bq, D]
                q_sub_pos = torch.tensor(act_pos_list[qs:qe], device=device, dtype=torch.long)  # [Bq]
                max_k_len = int(q_sub_pos[-1].item()) + 1
                q_sub_g = q_sub.view(H_kv, G, qe - qs, D)
                k_act = k_f[:, :max_k_len, :].unsqueeze(1)  # [H_kv, 1, max_k_len, D]
                logits_a = torch.matmul(q_sub_g, k_act.transpose(-1, -2)) * scale  # [H_kv, G, Bq, max_k_len]
                k_pos_a = torch.arange(max_k_len, device=device, dtype=torch.long).unsqueeze(0)
                logits_a.masked_fill_((k_pos_a > q_sub_pos.unsqueeze(1)).view(1, 1, qe - qs, max_k_len), float("-inf"))
                probs_a = torch.softmax(logits_a, dim=-1)[..., :L_t]  # exact full-KV prob mass on [0 .. L_t)
                # Head-averaged per query: [Bq, L_t]
                p_q = probs_a.mean(dim=(0, 1))
                act_sum_all += p_q.sum(dim=0)
                if qs < n_h32:
                    take = min(qe, n_h32) - qs
                    act_sum_h32 += p_q[:take].sum(dim=0)
                del q_sub, q_sub_g, logits_a, probs_a, p_q

            act_all_tok_acc[ti] += (act_sum_all / float(n_act)).cpu().numpy()
            act_h32_tok_acc[ti] += (act_sum_h32 / float(n_h32)).cpu().numpy()
            del q_act_all, act_sum_all, act_sum_h32

        # Compute exact T x T Query cosine distance on this layer
        q_o_u = q_obs8_turn_vecs / q_obs8_turn_vecs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_1_u = q_last1_turn_vecs / q_last1_turn_vecs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        # [H_q, T, T]
        dist_o = (1.0 - torch.matmul(q_o_u, q_o_u.transpose(-1, -2))).clamp(0.0, 2.0)
        dist_1 = (1.0 - torch.matmul(q_1_u, q_1_u.transpose(-1, -2))).clamp(0.0, 2.0)

        dist_o_mean = dist_o.mean(dim=0).cpu().numpy()
        dist_1_mean = dist_1.mean(dim=0).cpu().numpy()
        dq_obs8_all_sum += dist_o_mean
        dq_last1_all_sum += dist_1_mean
        if lid >= midlate_start:
            dq_obs8_mid_sum += dist_o_mean
        per_lh_dist_list.append(dist_o.cpu().numpy().astype(np.float16))

        # Immediately release this layer's GPU key cache!
        cache.layers[lid].keys = None
        del k_l, k_f, q_l_cpu, q_obs8_turn_vecs, q_last1_turn_vecs, q_o_u, q_1_u, dist_o, dist_1

    del cache
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    gpu_ms = (time.perf_counter() - t0) * 1000.0

    # Aggregate token arrays -> exact p16 page arrays
    max_P = max(int(tr["P_t"]) for tr in turns)
    obs8_page_mean = np.zeros((T, max_P), dtype=np.float32)
    obs8_page_max = np.zeros((T, max_P), dtype=np.float32)
    act_page_mass_all = np.zeros((T, max_P), dtype=np.float32)
    act_page_mass_h32 = np.zeros((T, max_P), dtype=np.float32)

    for ti, tr in enumerate(turns):
        P_t = int(tr["P_t"])
        obs_t = (obs8_tok_acc[ti] / float(num_layers)).astype(np.float32)
        act_all_t = (act_all_tok_acc[ti] / float(num_layers)).astype(np.float32)
        act_h32_t = (act_h32_tok_acc[ti] / float(num_layers)).astype(np.float32)
        obs8_page_mean[ti, :P_t] = _aggregate_tokens_to_pages(obs_t, page_size, "mean")
        obs8_page_max[ti, :P_t] = _aggregate_tokens_to_pages(obs_t, page_size, "max")
        act_page_mass_all[ti, :P_t] = _aggregate_tokens_to_pages(act_all_t, page_size, "sum")
        act_page_mass_h32[ti, :P_t] = _aggregate_tokens_to_pages(act_h32_t, page_size, "sum")

    dq_obs8_all = (dq_obs8_all_sum / float(num_layers)).astype(np.float32)
    dq_obs8_mid = (dq_obs8_mid_sum / float(num_midlate)).astype(np.float32)
    dq_last1_all = (dq_last1_all_sum / float(num_layers)).astype(np.float32)
    all_lh_d = np.concatenate(per_lh_dist_list, axis=0).astype(np.float32)  # [L*H_q, T, T]
    dq_obs8_p90head = np.percentile(all_lh_d, 90, axis=0).astype(np.float32)
    del all_lh_d, per_lh_dist_list

    # Compute exact 47D features & frozen MLP probability on EVERY message [sys_off .. len(msg_spans)-1]
    sys_off = int(plan["sys_off"])
    st_47d = MultiScaleInvariantState(include_is_tool=True)
    msg_feat_47d: dict[int, np.ndarray | None] = {}
    msg_prob_47d: dict[int, float] = {}
    for mi in range(sys_off, len(plan["msg_spans"])):
        ms, me = plan["msg_spans"][mi]
        feat, _ = st_47d.step_features(msg_vecs[mi], plan["msg_roles"][mi], max(1, me - ms))
        msg_feat_47d[mi] = feat
        msg_prob_47d[mi] = score_47d_prob(mlp_47d, mean_47d, std_47d, feat)

    # Extract per-turn 47D vectors, frozen probabilities, and T x T hidden-state cosine drift
    feat_47d_asst = np.zeros((T, 47), dtype=np.float32)
    feat_47d_tool = np.zeros((T, 47), dtype=np.float32)
    p47_asst = np.zeros(T, dtype=np.float32)
    p47_tool_last = np.zeros(T, dtype=np.float32)
    p47_tool_max = np.zeros(T, dtype=np.float32)

    n_depths = len(SEM_REL_DEPTHS)
    H_dim = int(msg_vecs[turns[0]["prev_asst_msg_idx"]][0].shape[0])
    h_asst_stack = np.zeros((n_depths, T, H_dim), dtype=np.float32)
    h_tool_stack = np.zeros((n_depths, T, H_dim), dtype=np.float32)

    for ti, tr in enumerate(turns):
        pa = int(tr["prev_asst_msg_idx"])
        t_idxs = [int(j) for j in tr["tool_msg_idxs"]]
        tl = t_idxs[-1]
        if msg_feat_47d.get(pa) is not None:
            feat_47d_asst[ti] = msg_feat_47d[pa]
        if msg_feat_47d.get(tl) is not None:
            feat_47d_tool[ti] = msg_feat_47d[tl]
        p47_asst[ti] = float(msg_prob_47d.get(pa, 0.0))
        p47_tool_last[ti] = float(msg_prob_47d.get(tl, 0.0))
        p47_tool_max[ti] = float(max(msg_prob_47d.get(j, 0.0) for j in t_idxs))

        for d in range(n_depths):
            h_asst_stack[d, ti] = _l2_normalize(msg_vecs[pa][d])
            if len(t_idxs) == 1:
                h_tool_stack[d, ti] = _l2_normalize(msg_vecs[tl][d])
            else:
                h_tool_stack[d, ti] = _l2_normalize(np.mean([msg_vecs[j][d] for j in t_idxs], axis=0))

    # Pairwise T x T mid-late hidden-state cosine drift (averaged over 3 semantic depths)
    dh_asst = np.zeros((T, T), dtype=np.float32)
    dh_tool = np.zeros((T, T), dtype=np.float32)
    for d in range(n_depths):
        dh_asst += np.clip(1.0 - (h_asst_stack[d] @ h_asst_stack[d].T), 0.0, 2.0)
        dh_tool += np.clip(1.0 - (h_tool_stack[d] @ h_tool_stack[d].T), 0.0, 2.0)
    dh_asst /= float(n_depths)
    dh_tool /= float(n_depths)

    # Compact turn metadata (drop raw token index lists)
    turn_meta: list[dict[str, Any]] = []
    for ti, tr in enumerate(turns):
        turn_meta.append({
            "turn_idx": ti,
            "asst_msg_idx": tr["asst_msg_idx"],
            "prev_asst_msg_idx": tr["prev_asst_msg_idx"],
            "prompt_end": tr["prompt_end"],
            "P_t": tr["P_t"],
            "p_sys_end": tr["p_sys_end"],
            "p_new_start": tr["p_new_start"],
            "n_cand_pages": tr["n_cand_pages"],
            "n_act_q_used": len(tr["act_q_pos"]),
            "n_act_q_total": tr["n_act_q_total"],
            "prev_asst_toks": tr["prev_asst_toks"],
            "tool_resp_toks": tr["tool_resp_toks"],
            "prev_mode": tr["prev_mode"],
            "prev_modes": tr["prev_modes"],
            "prev_tool_names": tr["prev_tool_names"],
            "prev_targets": tr["prev_targets"],
            "prev_explicit_commit": tr["prev_explicit_commit"],
            "tool_resp_is_error": tr["tool_resp_is_error"],
            "tool_resp_nonzero": tr["tool_resp_nonzero"],
            "tool_resp_is_pass": tr["tool_resp_is_pass"],
            "p47_asst": float(p47_asst[ti]),
            "p47_tool_last": float(p47_tool_last[ti]),
            "p47_tool_max": float(p47_tool_max[ti]),
        })

    arrays = {
        "obs8_page_mean": obs8_page_mean,
        "obs8_page_max": obs8_page_max,
        "act_page_mass_all": act_page_mass_all,
        "act_page_mass_h32": act_page_mass_h32,
        "dq_obs8_all": dq_obs8_all,
        "dq_obs8_mid": dq_obs8_mid,
        "dq_last1_all": dq_last1_all,
        "dq_obs8_p90head": dq_obs8_p90head,
        "dh_asst": dh_asst,
        "dh_tool": dh_tool,
        "feat_47d_asst": feat_47d_asst,
        "feat_47d_tool": feat_47d_tool,
        "p47_asst": p47_asst,
        "p47_tool_last": p47_tool_last,
        "p47_tool_max": p47_tool_max,
    }
    meta = {
        "L_run": L_run,
        "num_layers": num_layers,
        "num_turns": T,
        "max_P": max_P,
        "p_sys_end": int(plan["p_sys_end"]),
        "gpu_ms": round(gpu_ms, 1),
        "turns": turn_meta,
    }
    return meta, arrays


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--corpus-path", type=str, required=True)
    ap.add_argument("--annot-path", type=str, required=True)
    ap.add_argument("--ckpt-47d", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--max-traj-tokens", type=int, default=20480)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--obs-window", type=int, default=8)
    ap.add_argument("--max-act-q", type=int, default=128)
    ap.add_argument("--min-recent-tokens", type=int, default=256)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-trials", type=int, default=0)
    ap.add_argument("--min-free-gb", type=float, default=18.0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    trials_dir = out_dir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)
    shard_manifest = out_dir / f"refresh_manifest_shard{args.shard_id}_of_{args.num_shards}.jsonl"

    done_ids: set[str] = set()
    if args.resume and shard_manifest.exists():
        with open(shard_manifest, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if (out_dir / rec["npz_rel"]).exists():
                        done_ids.add(rec["trial_id"])
        print(f"[Resume] Loaded {len(done_ids)} completed trajectories from {shard_manifest}", flush=True)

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
    mlp_47d, mean_47d, std_47d, _ = load_frozen_47d_mlp(Path(args.ckpt_47d))

    # Build deterministic list of eligible trajectories across train / val / eval_ood
    eligible: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for idx_all, a in enumerate(annots):
        tid = a["trial_id"]
        plan = build_turn_plan(
            tokenizer,
            corpus[tid]["messages"],
            max_traj_tokens=args.max_traj_tokens,
            obs_window=args.obs_window,
            max_act_q=args.max_act_q,
            min_recent_tokens=args.min_recent_tokens,
            page_size=args.page_size,
        )
        if plan is not None and len(plan["turns"]) >= 3:
            eligible.append((idx_all, a, plan))

    shard_items = [x for pos, x in enumerate(eligible) if pos % args.num_shards == args.shard_id]
    if args.max_trials > 0:
        shard_items = shard_items[: args.max_trials]

    print(
        f"Total eligible trajectories={len(eligible)}, shard {args.shard_id}/{args.num_shards} has {len(shard_items)} trials "
        f"(max_traj_tokens={args.max_traj_tokens})",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device).eval()

    with open(shard_manifest, "a", encoding="utf-8") as writer:
        for local_i, (idx_all, a, plan) in enumerate(shard_items):
            tid = a["trial_id"]
            if tid in done_ids:
                continue
            meta, arrays = extract_single_trajectory(
                model=model,
                plan=plan,
                mlp_47d=mlp_47d,
                mean_47d=mean_47d,
                std_47d=std_47d,
                device=device,
                chunk_size=args.chunk_size,
                page_size=args.page_size,
            )
            npz_rel = f"trials/trial_{idx_all:03d}.npz"
            np.savez_compressed(out_dir / npz_rel, **arrays)

            record = {
                "trial_idx": idx_all,
                "trial_id": tid,
                "domain": a["domain"],
                "split": a["split"],
                "npz_rel": npz_rel,
                **meta,
            }
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            writer.flush()

            max_cand = max(t["n_cand_pages"] for t in meta["turns"])
            print(
                f"[Shard {args.shard_id}] {local_i + 1}/{len(shard_items)} {tid[:36]} ({a['split']}) | "
                f"L={meta['L_run']} T={meta['num_turns']} max_cand_pg={max_cand} | {meta['gpu_ms']:.0f}ms",
                flush=True,
            )
            del arrays
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"[Shard {args.shard_id}] Done -> {shard_manifest}", flush=True)


if __name__ == "__main__":
    main()
