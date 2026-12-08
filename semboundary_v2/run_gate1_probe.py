#!/usr/bin/env python3
"""Gate 1: Cross-Architecture Trajectory-Geometry Separability & Scope Resolution Test.

Evaluates coordinate-free, rotation-invariant hidden-state trajectory geometry (local shifts,
same-role trajectory shifts, global loop-closure / return-to-anchor, branch stagnation /
tortuosity / cluster-escape / turning curvature, and cross-depth mid-vs-late divergence)
strictly trained on Qwen3-8B train (80 trials), validated on Qwen3-8B val (20 trials), and
evaluated ZERO-SHOT on held-out eval_ood (20 trials) across 4 heterogeneous architectures:
  - Qwen3-8B   (4096D Full Attention)
  - Qwen3.5-9B (4096D Hybrid Linear Attention)
  - Qwen3.5-4B (2560D Hybrid Linear Attention)
  - Qwen3.5-2B (2048D Hybrid Linear Attention)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Exact Mann-Whitney U with tie handling (matches sklearn roc_auc_score identically)
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def average_precision_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    n_pos = int(y_sorted.sum())
    if n_pos == 0:
        return float("nan")
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float(prec[y_sorted == 1].sum() / n_pos)


class StandardScaler:
    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        self.mu = x.mean(axis=0, keepdims=True)
        self.sd = np.maximum(x.std(axis=0, keepdims=True), 1e-6)
        return (x - self.mu) / self.sd

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) / self.sd

ANNOT_PATH = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp_p16/runs/semboundary_v2_gates/corpus_120_lifecycle_annotations.jsonl")
HIDDEN_DIR = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step2_native_mlp")
OUT_DIR = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp_p16/runs/semboundary_v2_gates")

MODEL_FILES = {
    "qwen3_8b": HIDDEN_DIR / "hidden_qwen3_8b.npz",
    "qwen35_9b": HIDDEN_DIR / "hidden_qwen35_9b.npz",
    "qwen35_4b": HIDDEN_DIR / "hidden_qwen35_4b.npz",
    "qwen35_2b": HIDDEN_DIR / "hidden_qwen35_2b.npz",
}


def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(n > 1e-12, x / np.maximum(n, 1e-12), 0.0).astype(np.float32)


def online_stats(val: float, hist: list[float]) -> tuple[float, float, float]:
    """Causal online z-score, ratio, and percentile relative to past scalar history."""
    if not hist:
        return 0.0, 1.0, 0.5
    arr = np.asarray(hist, dtype=np.float32)
    mu = float(arr.mean())
    sd = float(arr.std())
    z = (val - mu) / max(sd, 1e-4)
    z = float(np.clip(z, -6.0, 6.0))
    ratio = float(np.clip(val / max(mu, 1e-4), 0.0, 6.0))
    pct = float(np.mean(arr <= val))
    return z, ratio, pct


def extract_old_local_47d(vecs: np.ndarray, roles: list[str], tok_lens: list[int]) -> np.ndarray:
    """Reproduce original local-window 47D rotation-invariant feature extractor (depths 0.50/0.67/0.75)."""
    # vecs: [N, 4, D], first 3 depths are 0.50, 0.67, 0.75
    n = vecs.shape[0]
    v = l2_norm_rows(vecs[:, :3, :].astype(np.float32))  # [N, 3, D]
    windows = (1, 2, 4, 8)
    feats = np.zeros((n, 47), dtype=np.float32)
    hist_d: list[list[list[float]]] = [[[] for _ in windows] for _ in range(3)]
    len_hist: list[float] = []

    for i in range(n):
        row: list[float] = []
        for d in range(3):
            w_vals: list[float] = []
            for wi, w in enumerate(windows):
                if i == 0:
                    dist = 0.0
                    z, rat, pct = 0.0, 1.0, 0.5
                else:
                    s = max(0, i - w)
                    c = v[s:i, d].mean(axis=0)
                    cn = float(np.linalg.norm(c))
                    c = c / max(cn, 1e-12)
                    dist = float(1.0 - np.dot(v[i, d], c))
                    z, rat, pct = online_stats(dist, hist_d[d][wi])
                    hist_d[d][wi].append(dist)
                w_vals.append(dist)
                row.extend([z, rat, pct])
            # 2 multi-scale contrast ratios
            row.append(float(np.clip(w_vals[0] / max(w_vals[2], 1e-4), 0.0, 6.0)))
            row.append(float(np.clip(w_vals[1] / max(w_vals[3], 1e-4), 0.0, 6.0)))

        # 3 length dims + role_changed + is_tool = 5 dims -> 42 + 5 = 47
        lt = math.log1p(max(0, tok_lens[i]))
        lz, lrat, lpct = online_stats(lt, len_hist)
        len_hist.append(lt)
        role_changed = 1.0 if (i > 0 and roles[i] != roles[i - 1]) else 0.0
        is_tool = 1.0 if roles[i] == "tool" else 0.0
        row.extend([lz, lrat, lpct, role_changed, is_tool])
        feats[i] = np.asarray(row, dtype=np.float32)
    return feats


def extract_trajectory_geometry(
    vecs: np.ndarray,
    roles: list[str],
    tok_lens: list[int],
    mode: str = "at_turn",
) -> dict[str, np.ndarray]:
    """Compute modular coordinate-free trajectory-geometry feature groups per message.

    mode == 'at_turn': causal prefix [0..i] using h_i (online decode/commit time).
    mode == 'pre_turn': causal prefix [0..i-1] evaluated at i-1 (strictly predictive before generating msg i).

    Returns dict mapping group_name -> array [N, F_g] so we can run clean group ablations!
    """
    n, n_depths, _ = vecs.shape
    assert n_depths == 4, f"Expected 4 depths [0.50, 0.67, 0.75, 1.00], got {n_depths}"
    v = l2_norm_rows(vecs.astype(np.float32))  # [N, 4, D]

    # Precompute pairwise cosine matrix per depth: S[d, i, j] = <v[i, d], v[j, d]>
    S = np.zeros((n_depths, n, n), dtype=np.float32)
    for d in range(n_depths):
        S[d] = v[:, d, :] @ v[:, d, :].T

    # Helper to extract features at effective observation index t (t = i for at_turn, max(0, i-1) for pre_turn)
    # Build causal stream features for EVERY t in 0..n-1 first, then index by t_obs(i)
    f_local_all = np.zeros((n, 4 * 12), dtype=np.float32)       # 4 depths x 4 windows x (z, pct, raw_norm)
    f_local_role = np.zeros((n, 4 * 9), dtype=np.float32)       # 4 depths x 3 same-role windows x (z, pct, dist_ratio)
    f_loop = np.zeros((n, 4 * 12), dtype=np.float32)            # global & same-role loop-closure / return-to-anchor / goal-return
    f_stag = np.zeros((n, 4 * 10), dtype=np.float32)            # tortuosity, intra-coherence, cluster-escape, turning angle
    f_xdepth = np.zeros((n, 16), dtype=np.float32)              # mid-vs-late cross-depth divergence

    # Causal histories for online normalization
    hist_all = [[[] for _ in range(4)] for _ in range(4)]
    hist_role = [[[] for _ in range(3)] for _ in range(4)]
    hist_loop_m = [[[] for _ in range(4)] for _ in range(4)]    # 4 loop scalars per depth
    hist_escape = [[[] for _ in range(3)] for _ in range(4)]

    # Track same-role indices causally (specifically assistant indices AND tool indices)
    role_idxs: dict[str, list[int]] = {"user": [], "assistant": [], "tool": []}
    # Keep track of raw per-depth signals for cross-depth divergence
    raw_local1 = np.zeros((n, 4), dtype=np.float32)
    raw_local4 = np.zeros((n, 4), dtype=np.float32)
    raw_role1 = np.zeros((n, 4), dtype=np.float32)
    raw_loop_margin = np.zeros((n, 4), dtype=np.float32)
    raw_goal_jump = np.zeros((n, 4), dtype=np.float32)
    raw_escape = np.zeros((n, 4), dtype=np.float32)
    raw_turn_cos = np.zeros((n, 4), dtype=np.float32)
    raw_role_loop_margin = np.zeros((n, 4), dtype=np.float32)

    all_wins = (1, 2, 4, 8)
    role_wins = (1, 2, 4)
    stag_wins = (3, 5, 8)

    for t in range(n):
        r_t = roles[t]
        prev_same = role_idxs.get(r_t, [])  # strictly < t

        for d in range(4):
            # --- 1. Local multi-scale shift (all messages) ---
            loc_feats: list[float] = []
            w_dists = []
            for wi, w in enumerate(all_wins):
                if t == 0:
                    dist = 0.0
                    z, rat, pct = 0.0, 1.0, 0.5
                else:
                    s = max(0, t - w)
                    c = v[s:t, d].mean(axis=0)
                    c = c / max(float(np.linalg.norm(c)), 1e-12)
                    dist = float(1.0 - np.dot(v[t, d], c))
                    z, rat, pct = online_stats(dist, hist_all[d][wi])
                    hist_all[d][wi].append(dist)
                w_dists.append(dist)
                loc_feats.extend([z, rat, pct])
            f_local_all[t, d * 12 : (d + 1) * 12] = loc_feats
            raw_local1[t, d] = w_dists[0]
            raw_local4[t, d] = w_dists[2]

            # --- 2. Same-role local shift (eliminates assistant<->tool alternation!) ---
            rloc_feats: list[float] = []
            rw_dists = []
            for wi, w in enumerate(role_wins):
                if not prev_same:
                    dist = 0.0
                    z, rat, pct = 0.0, 1.0, 0.5
                else:
                    sub_idx = prev_same[-w:]
                    c = v[sub_idx, d].mean(axis=0)
                    c = c / max(float(np.linalg.norm(c)), 1e-12)
                    dist = float(1.0 - np.dot(v[t, d], c))
                    z, rat, pct = online_stats(dist, hist_role[d][wi])
                    hist_role[d][wi].append(dist)
                rw_dists.append(dist)
                rloc_feats.extend([z, rat, pct])
            f_local_role[t, d * 9 : (d + 1) * 9] = rloc_feats
            raw_role1[t, d] = rw_dists[0]

            # --- 3. Global & Same-Role Loop-Closure / Return-to-Anchor Geometry ---
            # (a) All-message loop closure over k <= t - 3
            if t >= 3:
                best_margin = -2.0
                best_k = 0
                for k in range(0, t - 2):
                    sim_k = float(S[d, t, k])
                    # mean similarity to intervening branch (k+1 .. t-1)
                    inter_sim = float(S[d, t, k + 1 : t].mean())
                    m = sim_k - inter_sim
                    if m > best_margin:
                        best_margin = m
                        best_k = k
                max_old_sim = float(S[d, t, : t - 2].max())
                uturn = max_old_sim - float(S[d, t, t - 1])
                anchor_age_rel = float(t - best_k) / float(t)
            else:
                best_margin, uturn, anchor_age_rel = 0.0, 0.0, 0.0

            # (b) Same-role loop closure over earlier same-role turns k_pos <= len(prev_same)-2
            if len(prev_same) >= 3:
                best_rm = -2.0
                best_rk = 0
                for ki in range(0, len(prev_same) - 1):
                    k_msg = prev_same[ki]
                    inter_msgs = prev_same[ki + 1 :]
                    sim_k = float(S[d, t, k_msg])
                    inter_sim = float(S[d, t, inter_msgs].mean())
                    rm = sim_k - inter_sim
                    if rm > best_rm:
                        best_rm = rm
                        best_rk = ki
                max_rold = float(S[d, t, prev_same[:-1]].max())
                ruturn = max_rold - float(S[d, t, prev_same[-1]])
                r_age_rel = float(len(prev_same) - best_rk) / float(len(prev_same))
            else:
                best_rm, ruturn, r_age_rel = 0.0, 0.0, 0.0

            # (c) Task-goal (msg 0) return & jump
            goal_sim = float(S[d, t, 0])
            goal_jump = float(S[d, t, 0] - S[d, t - 1, 0]) if t >= 1 else 0.0
            role_goal_jump = float(S[d, t, 0] - S[d, prev_same[-1], 0]) if prev_same else 0.0

            # Online-normalize key loop scalars so cross-model baseline cosine shifts cancel out!
            z_bm, _, p_bm = online_stats(best_margin, hist_loop_m[d][0])
            z_rm, _, p_rm = online_stats(best_rm, hist_loop_m[d][1])
            z_ru, _, _ = online_stats(ruturn, hist_loop_m[d][2])
            z_gj, _, p_gj = online_stats(role_goal_jump, hist_loop_m[d][3])
            if t >= 3:
                hist_loop_m[d][0].append(best_margin)
            if len(prev_same) >= 3:
                hist_loop_m[d][1].append(best_rm)
                hist_loop_m[d][2].append(ruturn)
            if prev_same:
                hist_loop_m[d][3].append(role_goal_jump)

            f_loop[t, d * 12 : (d + 1) * 12] = [
                z_bm, p_bm, uturn, anchor_age_rel,
                z_rm, p_rm, z_ru, r_age_rel,
                goal_sim, goal_jump, z_gj, p_gj,
            ]
            raw_loop_margin[t, d] = best_margin
            raw_role_loop_margin[t, d] = best_rm
            raw_goal_jump[t, d] = role_goal_jump

            # --- 4. Branch Stagnation / Tortuosity / Cluster-Escape / Turning Curvature ---
            # Computed on same-role trajectory (much cleaner than alternating asst/tool)
            stag_vals: list[float] = []
            esc_last = 0.0
            for wi, L in enumerate(stag_wins):
                if len(prev_same) >= L:
                    sub = prev_same[-L:]
                    sub_v = v[sub, d]  # [L, D]
                    # Path tortuosity: net displacement / sum of step displacements
                    step_norms = np.linalg.norm(sub_v[1:] - sub_v[:-1], axis=-1)
                    path_len = float(step_norms.sum())
                    net_disp = float(np.linalg.norm(sub_v[-1] - sub_v[0]))
                    tort = net_disp / max(path_len, 1e-6)
                    # Intra-cluster mean pairwise cosine
                    sub_S = S[d][np.ix_(sub, sub)]
                    tri = sub_S[np.triu_indices(L, k=1)]
                    intra = float(tri.mean()) if len(tri) > 0 else 1.0
                    # Cluster escape: intra-cluster similarity minus current step's similarity to cluster
                    c = sub_v.mean(axis=0)
                    c = c / max(float(np.linalg.norm(c)), 1e-12)
                    esc = intra - float(np.dot(v[t, d], c))
                    z_esc, _, _ = online_stats(esc, hist_escape[d][wi])
                    hist_escape[d][wi].append(esc)
                    esc_last = esc
                    stag_vals.extend([tort, intra, z_esc])
                else:
                    stag_vals.extend([1.0, 0.5, 0.0])

            # Turning-angle cosine between (h_t - h_{a-1}) and (h_{a-1} - h_{a-2})
            if len(prev_same) >= 2:
                u1 = v[t, d] - v[prev_same[-1], d]
                u0 = v[prev_same[-1], d] - v[prev_same[-2], d]
                n1, n0 = float(np.linalg.norm(u1)), float(np.linalg.norm(u0))
                turn_cos = float(np.dot(u1, u0) / max(n1 * n0, 1e-6))
            else:
                turn_cos = 0.0
            stag_vals.append(turn_cos)
            f_stag[t, d * 10 : (d + 1) * 10] = stag_vals
            raw_escape[t, d] = esc_last
            raw_turn_cos[t, d] = turn_cos

        # --- 5. Cross-Depth Mid-vs-Late Divergence (d0=0.50, d1=0.67, d2=0.75 vs d3=1.00) ---
        xd = [
            raw_local1[t, 3] - raw_local1[t, 0],
            raw_local1[t, 3] - raw_local1[t, 1],
            raw_local4[t, 3] - raw_local4[t, 0],
            raw_local4[t, 3] - raw_local4[t, 1],
            raw_role1[t, 3] - raw_role1[t, 0],
            raw_role1[t, 3] - raw_role1[t, 1],
            raw_role1[t, 3] / max(raw_role1[t, 0], 1e-4) - 1.0,
            raw_loop_margin[t, 3] - raw_loop_margin[t, 0],
            raw_role_loop_margin[t, 3] - raw_role_loop_margin[t, 0],
            raw_role_loop_margin[t, 3] - raw_role_loop_margin[t, 1],
            raw_goal_jump[t, 3] - raw_goal_jump[t, 0],
            raw_goal_jump[t, 3] - raw_goal_jump[t, 1],
            raw_escape[t, 3] - raw_escape[t, 0],
            raw_escape[t, 3] - raw_escape[t, 1],
            raw_turn_cos[t, 3] - raw_turn_cos[t, 0],
            raw_turn_cos[t, 3] - raw_turn_cos[t, 1],
        ]
        f_xdepth[t] = np.clip(np.asarray(xd, dtype=np.float32), -6.0, 6.0)

        if r_t in role_idxs:
            role_idxs[r_t].append(t)

    if mode == "pre_turn":
        # Shift by +1 so message i only sees geometry up to i-1
        def shift1(a: np.ndarray) -> np.ndarray:
            out = np.zeros_like(a)
            out[1:] = a[:-1]
            return out

        return {
            "local_all": shift1(f_local_all),
            "local_role": shift1(f_local_role),
            "loop_closure": shift1(f_loop),
            "stagnation": shift1(f_stag),
            "cross_depth": shift1(f_xdepth),
        }

    return {
        "local_all": f_local_all,
        "local_role": f_local_role,
        "loop_closure": f_loop,
        "stagnation": f_stag,
        "cross_depth": f_xdepth,
    }


def extract_meta_features(annot: dict[str, Any]) -> np.ndarray:
    """5D structural metadata baseline (zero hidden states, zero text)."""
    n = annot["num_msgs"]
    roles = annot["roles"]
    toks = annot["tok_lens"]
    out = np.zeros((n, 5), dtype=np.float32)
    asst_cnt = 0
    for i in range(n):
        rel_pos = float(i) / max(1.0, float(n - 1))
        lt = math.log1p(max(0, toks[i]))
        # count preceding tool msgs and their total tokens
        j = i - 1
        n_prev_tools = 0
        prev_tool_toks = 0
        while j >= 0 and roles[j] == "tool":
            n_prev_tools += 1
            prev_tool_toks += toks[j]
            j -= 1
        out[i] = [
            lt,
            rel_pos,
            math.log1p(asst_cnt),
            float(n_prev_tools),
            math.log1p(prev_tool_toks),
        ]
        if roles[i] == "assistant":
            asst_cnt += 1
    return out


def extract_surface_rule_features(annot: dict[str, Any]) -> np.ndarray:
    """4D surface heuristic baseline (previous tool error/nonzero/pass + assistant text pivot regex)."""
    n = annot["num_msgs"]
    out = np.zeros((n, 4), dtype=np.float32)
    for i in range(n):
        out[i] = [
            1.0 - float(annot["prev_tool_clean"][i]),
            float(annot["prev_tool_nonzero"][i]),
            float(annot["prev_tool_pass"][i]),
            float(annot["has_asst_pivot_cue"][i]),
        ]
    return out


def extract_lychee_features(annot: dict[str, Any]) -> np.ndarray:
    n = annot["num_msgs"]
    out = np.zeros((n, 2), dtype=np.float32)
    for i in range(n):
        out[i] = [float(annot["lychee_prob"][i]), float(annot["lychee_surprise"][i])]
    return out


class SmallMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def fit_and_predict_logreg(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_evals: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], float]:
    """Exact convex L2-regularized balanced logistic regression via PyTorch L-BFGS."""
    scaler = StandardScaler()
    Xtr = torch.tensor(scaler.fit_transform(X_tr), dtype=torch.float64)
    ytr = torch.tensor(y_tr, dtype=torch.float64)
    Xva = torch.tensor(scaler.transform(X_va), dtype=torch.float64)
    n_samples, d = Xtr.shape
    pos_cnt = max(1.0, float((y_tr == 1).sum()))
    neg_cnt = max(1.0, float((y_tr == 0).sum()))
    w_sample = torch.where(ytr > 0.5, n_samples / (2.0 * pos_cnt), n_samples / (2.0 * neg_cnt))

    best_auc, best_wb = -1.0, None
    for c in (0.002, 0.01, 0.03, 0.1, 0.3, 1.0):
        w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
        lam = 1.0 / (c * n_samples)

        def closure():
            opt.zero_grad()
            logits = Xtr @ w + b
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, ytr, weight=w_sample, reduction="mean")
            loss = bce + 0.5 * lam * (w @ w)
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            p_va = torch.sigmoid(Xva @ w + b).numpy()
        auc = roc_auc_score(y_va, p_va) if len(np.unique(y_va)) > 1 else 0.5
        if auc > best_auc:
            best_auc = auc
            best_wb = (w.detach().clone(), b.detach().clone())

    w_best, b_best = best_wb
    preds = {}
    with torch.no_grad():
        for k, X in X_evals.items():
            Xt = torch.tensor(scaler.transform(X), dtype=torch.float64)
            preds[k] = torch.sigmoid(Xt @ w_best + b_best).numpy()
    return preds, best_auc


def fit_and_predict_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_evals: dict[str, np.ndarray], seed: int = 42
) -> tuple[dict[str, np.ndarray], float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    scaler = StandardScaler()
    Xtr = torch.tensor(scaler.fit_transform(X_tr), dtype=torch.float32)
    ytr = torch.tensor(y_tr, dtype=torch.float32)
    Xva = torch.tensor(scaler.transform(X_va), dtype=torch.float32)

    pos_w = float((y_tr == 0).sum()) / max(1.0, float((y_tr == 1).sum()))
    model = SmallMLP(X_tr.shape[1], hidden=64, dropout=0.30)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w]))

    best_auc, best_state = -1.0, None
    for ep in range(80):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(Xtr), ytr)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(model(Xva)).numpy()
        auc = roc_auc_score(y_va, p_va) if len(np.unique(y_va)) > 1 else 0.5
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    preds = {}
    with torch.no_grad():
        for k, X in X_evals.items():
            Xt = torch.tensor(scaler.transform(X), dtype=torch.float32)
            preds[k] = torch.sigmoid(model(Xt)).numpy()
    return preds, best_auc


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def load_model_vecs(npz_path: Path) -> dict[str, np.ndarray]:
    z = np.load(npz_path, allow_pickle=True)
    meta = json.loads(str(z["meta_json"]))
    vecs = z["vecs"]
    offs = z["offsets"]
    out = {}
    for idx, m in enumerate(meta):
        out[m["trial_id"]] = vecs[offs[idx] : offs[idx + 1]]
    return out


def eval_scope_resolution(
    annots: list[dict[str, Any]],
    model_vecs: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Unsupervised Scope Resolution Test: given t_pivot of a closed multi-step episode (>=3 msgs),
    localize t_fork using pure Loop-Closure Geometry vs Baselines across all 4 models."""
    ood_annots = [a for a in annots if a["split"] == "eval_ood"]

    # Collect unique multi-step episodes (error_episodes + phase_episodes) with span >= 4 msgs and >= 2 asst turns
    eps_list = []
    for a in ood_annots:
        seen = set()
        for ep in a["error_episodes"] + a["phase_episodes"]:
            key = (ep["t_fork"], ep["t_pivot"])
            if key in seen:
                continue
            seen.add(key)
            if ep["span_msgs"] >= 4 and ep["t_fork"] >= 1:
                eps_list.append((a, ep))

    def span_iou(p_start: int, g_start: int, end: int) -> float:
        inter = max(0, end - max(p_start, g_start))
        union = max(1, end - min(p_start, g_start))
        return inter / union

    results: dict[str, Any] = {"n_episodes": len(eps_list), "methods": {}}

    # Baselines (model-independent)
    for name, fn in [
        ("fixed_back_4msgs", lambda a, tp: max(1, tp - 4)),
        ("fixed_back_8msgs", lambda a, tp: max(1, tp - 8)),
        ("fixed_back_12msgs", lambda a, tp: max(1, tp - 12)),
        ("halfway_midpoint", lambda a, tp: max(1, tp // 2)),
        ("prev_lychee_cut", lambda a, tp: max([1] + [j for j in range(1, tp - 1) if a["lychee_cut"][j] == 1])),
    ]:
        ious, err_msgs, hit2, hit4 = [], [], [], []
        for a, ep in eps_list:
            pred = fn(a, ep["t_pivot"])
            gt = ep["t_fork"]
            ious.append(span_iou(pred, gt, ep["t_pivot"]))
            d = abs(pred - gt)
            err_msgs.append(d)
            hit2.append(1.0 if d <= 2 else 0.0)
            hit4.append(1.0 if d <= 4 else 0.0)
        results["methods"][name] = {
            "mean_iou": round(float(np.mean(ious)), 4),
            "med_abs_err": round(float(np.median(err_msgs)), 2),
            "hit_le2": round(float(np.mean(hit2)), 4),
            "hit_le4": round(float(np.mean(hit4)), 4),
        }

    # Loop-Closure Geometry scope resolver across all 4 heterogeneous models (ZERO training!)
    for mtag, vmap in model_vecs.items():
        ious_lc, err_lc, h2_lc, h4_lc = [], [], [], []
        ious_jump, err_jump, h2_jump, h4_jump = [], [], [], []
        for a, ep in eps_list:
            tp = ep["t_pivot"]
            gt = ep["t_fork"]
            vecs = l2_norm_rows(vmap[a["trial_id"]].astype(np.float32))  # [N, 4, D]
            roles = a["roles"]
            asst_before = [j for j in range(1, tp) if roles[j] == "assistant"]
            if len(asst_before) < 2:
                pred_lc = max(1, tp - 4)
                pred_jump = max(1, tp - 4)
            else:
                # Method 1: Unsupervised Loop-Closure Return Argmax
                # Find earlier assistant k where h_tp has max return-to-anchor margin over intervening branch (k+1..tp-1)
                # Using multi-depth average across [0.50, 0.67, 0.75, 1.00]
                best_sc, best_k = -1e9, asst_before[0]
                for idx_k, k in enumerate(asst_before[:-1]):
                    inter = asst_before[idx_k + 1 :]
                    sc = 0.0
                    for d in range(4):
                        sim_k = float(np.dot(vecs[tp, d], vecs[k, d]))
                        inter_sim = float(np.mean(vecs[inter, d] @ vecs[tp, d]))
                        sc += (sim_k - inter_sim)
                    # Note: the dead-end branch starts AFTER the fork anchor k (i.e. next assistant turn),
                    # or at k itself for phase boundaries; test candidate k directly & k_next
                    if sc > best_sc:
                        best_sc = sc
                        best_k = asst_before[min(idx_k + 1, len(asst_before) - 1)]
                pred_lc = best_k

                # Method 2: Max Prior Same-Role Shift Peak (largest prior semantic transition before tp)
                best_j_sc, best_j = -1e9, asst_before[0]
                for idx_k in range(1, len(asst_before)):
                    k = asst_before[idx_k]
                    prev_k = asst_before[idx_k - 1]
                    sc = sum(1.0 - float(np.dot(vecs[k, d], vecs[prev_k, d])) for d in range(4))
                    if sc > best_j_sc:
                        best_j_sc = sc
                        best_j = k
                pred_jump = best_j

            for pred, il, el, hl2, hl4 in [
                (pred_lc, ious_lc, err_lc, h2_lc, h4_lc),
                (pred_jump, ious_jump, err_jump, h2_jump, h4_jump),
            ]:
                il.append(span_iou(pred, gt, tp))
                d_err = abs(pred - gt)
                el.append(d_err)
                hl2.append(1.0 if d_err <= 2 else 0.0)
                hl4.append(1.0 if d_err <= 4 else 0.0)

        results["methods"][f"loop_closure_{mtag}"] = {
            "mean_iou": round(float(np.mean(ious_lc)), 4),
            "med_abs_err": round(float(np.median(err_lc)), 2),
            "hit_le2": round(float(np.mean(h2_lc)), 4),
            "hit_le4": round(float(np.mean(h4_lc)), 4),
        }
        results["methods"][f"prior_shift_peak_{mtag}"] = {
            "mean_iou": round(float(np.mean(ious_jump)), 4),
            "med_abs_err": round(float(np.median(err_jump)), 2),
            "hit_le2": round(float(np.mean(h2_jump)), 4),
            "hit_le4": round(float(np.mean(h4_jump)), 4),
        }
    return results


def main() -> None:
    with open(ANNOT_PATH) as f:
        annots = [json.loads(line) for line in f]

    model_vecs = {tag: load_model_vecs(p) for tag, p in MODEL_FILES.items()}

    # Precompute all feature tables per model & mode (at_turn and pre_turn)
    # Only score ASSISTANT turns at index >= 2 (skipping initial prompt & very first action turn 0/1)
    def build_split_arrays(mode: str):
        data: dict[str, dict[str, Any]] = {}
        for split_key, mtag in [
            ("train_8b", "qwen3_8b"),
            ("val_8b", "qwen3_8b"),
            ("ood_8b", "qwen3_8b"),
            ("ood_35_9b", "qwen35_9b"),
            ("ood_35_4b", "qwen35_4b"),
            ("ood_35_2b", "qwen35_2b"),
        ]:
            sp_name = "train" if split_key == "train_8b" else ("val" if split_key == "val_8b" else "eval_ood")
            sub = [a for a in annots if a["split"] == sp_name]
            vmap = model_vecs[mtag]

            bags: dict[str, list[np.ndarray]] = {
                "B0_meta": [],
                "B1_surface": [],
                "B2_lychee": [],
                "B3_local_47d": [],
                "g_local_all": [],
                "g_local_role": [],
                "g_loop": [],
                "g_stag": [],
                "g_xdepth": [],
            }
            ys: dict[str, list[int]] = {
                "T1_err_piv": [],
                "T2_phase": [],
                "T3_union": [],
                "clean_prev": [],
                "text_empty": [],
            }
            for a in sub:
                vecs = vmap[a["trial_id"]]
                roles = a["roles"]
                toks = a["tok_lens"]
                old47 = extract_old_local_47d(vecs, roles, toks)
                if mode == "pre_turn":
                    tmp = np.zeros_like(old47)
                    tmp[1:] = old47[:-1]
                    old47 = tmp
                tg = extract_trajectory_geometry(vecs, roles, toks, mode=mode)
                meta_f = extract_meta_features(a)
                surf_f = extract_surface_rule_features(a)
                lyc_f = extract_lychee_features(a)

                # Filter to assistant turns with index >= 3 (after at least 1 prior assistant turn)
                for i in range(3, a["num_msgs"]):
                    if roles[i] != "assistant":
                        continue
                    bags["B0_meta"].append(meta_f[i])
                    bags["B1_surface"].append(surf_f[i])
                    bags["B2_lychee"].append(lyc_f[i])
                    bags["B3_local_47d"].append(old47[i])
                    bags["g_local_all"].append(tg["local_all"][i])
                    bags["g_local_role"].append(tg["local_role"][i])
                    bags["g_loop"].append(tg["loop_closure"][i])
                    bags["g_stag"].append(tg["stagnation"][i])
                    bags["g_xdepth"].append(tg["cross_depth"][i])

                    ys["T1_err_piv"].append(a["y_error_pivot"][i])
                    ys["T2_phase"].append(a["y_phase_boundary"][i])
                    ys["T3_union"].append(a["y_lifecycle_event"][i])
                    ys["clean_prev"].append(a["prev_tool_clean"][i])
                    ys["text_empty"].append(a["text_empty"][i])

            X_dict = {k: np.stack(v, axis=0) for k, v in bags.items()}
            X_dict["M1_geom_pure"] = np.concatenate(
                [X_dict["g_local_all"], X_dict["g_local_role"], X_dict["g_loop"], X_dict["g_stag"], X_dict["g_xdepth"]],
                axis=1,
            )
            X_dict["M1_no_local_all"] = np.concatenate(
                [X_dict["g_local_role"], X_dict["g_loop"], X_dict["g_stag"], X_dict["g_xdepth"]],
                axis=1,
            )
            X_dict["M2_geom_plus_meta"] = np.concatenate([X_dict["M1_geom_pure"], X_dict["B0_meta"]], axis=1)
            X_dict["M3_geom_plus_surface"] = np.concatenate([X_dict["M1_geom_pure"], X_dict["B1_surface"]], axis=1)
            data[split_key] = {"X": X_dict, "y": {k: np.asarray(v, dtype=np.int64) for k, v in ys.items()}}
        return data

    full_report: dict[str, Any] = {}

    for mode in ("at_turn", "pre_turn"):
        print(f"\n{'='*92}\nGATE 1 EVALUATION | MODE = {mode.upper()}\n{'='*92}")
        data = build_split_arrays(mode)
        mode_rep: dict[str, Any] = {}

        eval_keys = ["ood_8b", "ood_35_9b", "ood_35_4b", "ood_35_2b"]
        feat_names = [
            "B0_meta",
            "B1_surface",
            "B2_lychee",
            "B3_local_47d",
            "g_local_all",
            "g_local_role",
            "g_loop",
            "g_stag",
            "g_xdepth",
            "M1_geom_pure",
            "M2_geom_plus_meta",
            "M3_geom_plus_surface",
        ]

        for target in ("T1_err_piv", "T2_phase", "T3_union"):
            y_tr = data["train_8b"]["y"][target]
            y_va = data["val_8b"]["y"][target]
            y_ood = data["ood_8b"]["y"][target]
            clean_mask = data["ood_8b"]["y"]["clean_prev"] == 1
            empty_mask = data["ood_8b"]["y"]["text_empty"] == 1
            hard_mask = clean_mask & empty_mask

            print(
                f"\n--- Target: {target} (train pos={y_tr.sum()}/{len(y_tr)}, val pos={y_va.sum()}/{len(y_va)}, "
                f"ood pos={y_ood.sum()}/{len(y_ood)}, clean_prev pos={y_ood[clean_mask].sum()}/{clean_mask.sum()}, "
                f"empty_text pos={y_ood[empty_mask].sum()}/{empty_mask.sum()}) ---"
            )
            hdr = f"{'Feature Set':22s} | {'Dim':3s} | {'Val8B':5s} | {'OOD8B':5s} | {'3.5-9B':6s} | {'3.5-4B':6s} | {'3.5-2B':6s} | {'XModAvg':7s} | {'Clean8B':7s} | {'Empty8B':7s} | {'MLP_XAvg':8s}"
            print(hdr)
            print("-" * len(hdr))
            t_rep: dict[str, Any] = {}

            for fn in feat_names:
                X_tr = data["train_8b"]["X"][fn]
                X_va = data["val_8b"]["X"][fn]
                X_evals = {k: data[k]["X"][fn] for k in eval_keys}

                preds_lr, val_auc_lr = fit_and_predict_logreg(X_tr, y_tr, X_va, y_va, X_evals)
                preds_mlp, val_auc_mlp = fit_and_predict_mlp(X_tr, y_tr, X_va, y_va, X_evals)

                aucs_lr = {k: safe_auc(y_ood, preds_lr[k]) for k in eval_keys}
                aucs_mlp = {k: safe_auc(y_ood, preds_mlp[k]) for k in eval_keys}
                xmod_lr = float(np.mean([aucs_lr["ood_35_9b"], aucs_lr["ood_35_4b"], aucs_lr["ood_35_2b"]]))
                xmod_mlp = float(np.mean([aucs_mlp["ood_35_9b"], aucs_mlp["ood_35_4b"], aucs_mlp["ood_35_2b"]]))
                clean_auc = safe_auc(y_ood[clean_mask], preds_lr["ood_8b"][clean_mask])
                empty_auc = safe_auc(y_ood[empty_mask], preds_lr["ood_8b"][empty_mask])
                clean_xavg = float(
                    np.mean([safe_auc(y_ood[clean_mask], preds_lr[k][clean_mask]) for k in eval_keys[1:]])
                )
                empty_xavg = float(
                    np.mean([safe_auc(y_ood[empty_mask], preds_lr[k][empty_mask]) for k in eval_keys[1:]])
                )

                print(
                    f"{fn:22s} | {X_tr.shape[1]:3d} | {val_auc_lr:5.3f} | {aucs_lr['ood_8b']:5.3f} | "
                    f"{aucs_lr['ood_35_9b']:6.3f} | {aucs_lr['ood_35_4b']:6.3f} | {aucs_lr['ood_35_2b']:6.3f} | "
                    f"{xmod_lr:7.3f} | {clean_auc:7.3f} | {empty_auc:7.3f} | {xmod_mlp:8.3f}"
                )
                t_rep[fn] = {
                    "dim": int(X_tr.shape[1]),
                    "logreg": {
                        "val_8b": round(val_auc_lr, 4),
                        **{k: round(v, 4) for k, v in aucs_lr.items()},
                        "xmod_avg": round(xmod_lr, 4),
                        "clean_8b": round(clean_auc, 4),
                        "clean_xmod_avg": round(clean_xavg, 4),
                        "empty_8b": round(empty_auc, 4),
                        "empty_xmod_avg": round(empty_xavg, 4),
                    },
                    "mlp": {
                        "val_8b": round(val_auc_mlp, 4),
                        **{k: round(v, 4) for k, v in aucs_mlp.items()},
                        "xmod_avg": round(xmod_mlp, 4),
                    },
                }
            mode_rep[target] = t_rep
        full_report[mode] = mode_rep

    # Run Scope Resolution (t_fork localization)
    print(f"\n{'='*92}\nGATE 1B: UNSUPERVISED SCOPE RESOLUTION (t_fork Localization on eval_ood)\n{'='*92}")
    scope_res = eval_scope_resolution(annots, model_vecs)
    print(f"Total multi-step closed episodes (>=4 msgs): {scope_res['n_episodes']}")
    print(f"{'Method':30s} | {'Mean IoU':8s} | {'Med |err|':9s} | {'Hit<=2m':7s} | {'Hit<=4m':7s}")
    print("-" * 74)
    for name, st in scope_res["methods"].items():
        print(f"{name:30s} | {st['mean_iou']:8.4f} | {st['med_abs_err']:9.2f} | {st['hit_le2']:7.4f} | {st['hit_le4']:7.4f}")
    full_report["scope_resolution"] = scope_res

    out_json = OUT_DIR / "gate1_separability_report.json"
    with open(out_json, "w") as w:
        json.dump(full_report, w, indent=2)
    print(f"\nSaved full Gate 1 report to {out_json}")


if __name__ == "__main__":
    main()
