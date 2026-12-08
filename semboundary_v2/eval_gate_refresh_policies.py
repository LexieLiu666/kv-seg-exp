#!/usr/bin/env python3
"""Gate Refresh (Direction 4) Stage 2: Stateful Working-Set Refresh Policy Simulator & Go/No-Go Evaluator.

Evaluates 4+ refresh trigger families strictly on held-out trajectories (zero leakage):
  1. Fixed Interval (`fixed_turns`, `fixed_toks`)
  2. Tool + Args Rules (`tool_mode_rule`, `tool_args_fitted`)
  3. RefreshKV (ACL 2025) Query Cosine Drift (`refreshkv_obs8_all`, `refreshkv_last1`, `refreshkv_p90head`, `refreshkv_fitted`)
  4. Strongest Simple Baseline (`simple_all`: interval + tool_args + refreshkv, fit strictly on train)
  5. Strongest Simple + 47D (`simple_all_plus_47d_frozen`, `simple_all_plus_47d_full`, `best_single_plus_47d`)
  6. Diagnostics (`47d_only_frozen`, `47d_only_dh`, `oracle_regret`)

Measures exact stateful multi-turn Pareto curves (Refresh Rate vs Critical-Action Attention-Mass Loss)
across 3 fixed p16 historical page budgets (K_hist in {64, 128, 256} pages = 1K / 2K / 4K tokens)
and computes 10,000-resample paired trajectory-level Bootstrap 95% CIs at matched attention-mass loss!

Automatic Go/No-Go Verdict (exact preset engineering investment bar):
  GO iff adding 47D onto the strongest simple baseline cuts refresh rate by >= 20% at matched
  critical-action attention-mass loss on held-out trajectories, with paired 95% CI lower bound > 0%.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Data Loading & Precomputed Per-Turn Fresh Working Sets
# ---------------------------------------------------------------------------

def load_extracted_trials(out_dir: Path) -> list[dict[str, Any]]:
    by_tid: dict[str, dict[str, Any]] = {}
    for p in sorted(glob.glob(str(out_dir / "refresh_manifest_shard*.jsonl"))):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    npz_path = out_dir / rec["npz_rel"]
                    if npz_path.exists():
                        by_tid[rec["trial_id"]] = rec
    trials: list[dict[str, Any]] = []
    for tid in sorted(by_tid.keys(), key=lambda k: by_tid[k]["trial_idx"]):
        rec = by_tid[tid]
        arrs = dict(np.load(out_dir / rec["npz_rel"]))
        rec["arrs"] = arrs
        trials.append(rec)
    return trials


def precompute_budget_tables(
    trial: dict[str, Any],
    k_hist: int,
    referee_key: str = "act_page_mass_all",
    selector_key: str = "obs8_page_mean",
) -> dict[str, Any] | None:
    """Precompute exact W_fresh(t) and pairwise reuse loss matrix L[t_last, t] for one trial & budget."""
    turns = trial["turns"]
    T = len(turns)
    arrs = trial["arrs"]
    sel_scores = arrs[selector_key]    # [T, max_P]
    ref_mass = arrs[referee_key]       # [T, max_P]

    active_idxs = [ti for ti, tr in enumerate(turns) if int(tr["n_cand_pages"]) > k_hist]
    if len(active_idxs) < 2:
        return None

    m = len(active_idxs)
    w_fresh: list[np.ndarray] = []
    m_fresh = np.zeros(m, dtype=np.float64)
    m_cand = np.zeros(m, dtype=np.float64)
    m_oracle = np.zeros(m, dtype=np.float64)

    for i, ti in enumerate(active_idxs):
        tr = turns[ti]
        ps = int(tr["p_sys_end"])
        pe = int(tr["p_new_start"])
        cand_scores = sel_scores[ti, ps:pe]
        cand_ref = ref_mass[ti, ps:pe]
        # Top-k_hist pages by online obs8 score (deterministic tie-break via mergesort)
        order = np.argsort(-cand_scores, kind="mergesort")[:k_hist]
        chosen_pages = ps + order
        w_fresh.append(chosen_pages)
        m_fresh[i] = float(ref_mass[ti, chosen_pages].sum())
        m_cand[i] = float(cand_ref.sum())
        ora_idx = np.argsort(-cand_ref, kind="mergesort")[:k_hist]
        m_oracle[i] = float(cand_ref[ora_idx].sum())

    # Exact pairwise reuse loss matrices [m, m] for (i_last < i)
    loss_abs = np.zeros((m, m), dtype=np.float64)  # signed M_fresh(i) - M_reuse(i_last -> i)
    loss_pos = np.zeros((m, m), dtype=np.float64)  # max(0, M_fresh(i) - M_reuse)
    loss_rel = np.zeros((m, m), dtype=np.float64)  # loss_abs / max(M_cand, 1e-6)

    for i_last in range(m):
        pages_old = w_fresh[i_last]
        for i in range(i_last + 1, m):
            ti = active_idxs[i]
            # Every page in pages_old is strictly inside [p_sys_end, p_new_start(i_last)) <= p_new_start(i)
            m_reuse = float(ref_mass[ti, pages_old].sum())
            diff = m_fresh[i] - m_reuse
            loss_abs[i_last, i] = diff
            loss_pos[i_last, i] = max(0.0, diff)
            loss_rel[i_last, i] = diff / max(m_cand[i], 1e-6)

    return {
        "trial_id": trial["trial_id"],
        "split": trial["split"],
        "domain": trial["domain"],
        "active_idxs": active_idxs,
        "m": m,
        "n_decisions": m - 1,
        "m_fresh": m_fresh,
        "m_cand": m_cand,
        "m_oracle": m_oracle,
        "loss_abs": loss_abs,
        "loss_pos": loss_pos,
        "loss_rel": loss_rel,
        "turns": turns,
        "arrs": arrs,
    }


# ---------------------------------------------------------------------------
# Zero-Leakage Pairwise Feature Builder for (i_last -> i)
# ---------------------------------------------------------------------------

def build_pair_features(bt: dict[str, Any]) -> dict[str, np.ndarray]:
    """Build exact frozen-point pairwise feature tensors [m, m, ...] for every (i_last < i)."""
    active = bt["active_idxs"]
    m = bt["m"]
    turns = bt["turns"]
    arrs = bt["arrs"]

    # Feature blocks:
    #   interval (3): log1p(turn_gap), log1p(tok_gap/1000), log1p(cand_pg_gap/16)
    #   tool_args (7): mode_chg_ref, mode_chg_prev, name_chg_ref, tgt_chg_ref,
    #                  any_commit_ref, any_err_ref, log_cum_tool_toks
    #   refreshkv (4): dq_obs8_all, dq_obs8_mid, dq_last1_all, dq_obs8_p90head
    #   f47_frozen (4): p47_asst[t], p47_tool_max[t], cum_max_p47_ref, dh_avg[t_last, t]
    #   f47_extra (6): dh_asst[t_last, t], dh_tool[t_last, t], p47_tool_last[t],
    #                  sum_p47_ref, max_z_d1_w2_tool, max_ratio_d1_w2_tool
    X_int = np.zeros((m, m, 3), dtype=np.float32)
    X_tool = np.zeros((m, m, 7), dtype=np.float32)
    X_q = np.zeros((m, m, 4), dtype=np.float32)
    X_47_froz = np.zeros((m, m, 4), dtype=np.float32)
    X_47_ext = np.zeros((m, m, 6), dtype=np.float32)

    # Raw scalar trigger matrices [m, m] for zero-training rule/threshold baselines
    S_fixed_turns = np.zeros((m, m), dtype=np.float32)
    S_fixed_toks = np.zeros((m, m), dtype=np.float32)
    S_tool_rule = np.zeros((m, m), dtype=np.float32)
    S_rq_obs8 = np.zeros((m, m), dtype=np.float32)
    S_rq_last1 = np.zeros((m, m), dtype=np.float32)
    S_rq_p90 = np.zeros((m, m), dtype=np.float32)
    S_47_prob = np.zeros((m, m), dtype=np.float32)
    S_47_dh = np.zeros((m, m), dtype=np.float32)

    dq_obs8_all = arrs["dq_obs8_all"]
    dq_obs8_mid = arrs["dq_obs8_mid"]
    dq_last1_all = arrs["dq_last1_all"]
    dq_obs8_p90 = arrs["dq_obs8_p90head"]
    dh_asst = arrs["dh_asst"]
    dh_tool = arrs["dh_tool"]
    p47_asst = arrs["p47_asst"]
    p47_tool_max = arrs["p47_tool_max"]
    p47_tool_last = arrs["p47_tool_last"]
    feat_47_tool = arrs["feat_47d_tool"]  # [T, 47]
    feat_47_asst = arrs["feat_47d_asst"]  # [T, 47]

    # Note: in native_segmenter.py, depth1 (0.67) w2 (idx=1) is at offset 14 + 3 = 17 (z), 18 (ratio)
    for i_last in range(m):
        tl = active[i_last]
        tr_l = turns[tl]
        for i in range(i_last + 1, m):
            t = active[i]
            tr_t = turns[t]
            tr_prev = turns[active[i - 1]]

            turn_gap = float(t - tl)
            tok_gap = float(max(0, tr_t["prompt_end"] - tr_l["prompt_end"]))
            pg_gap = float(max(0, tr_t["n_cand_pages"] - tr_l["n_cand_pages"]))
            X_int[i_last, i] = [
                math.log1p(turn_gap),
                math.log1p(tok_gap / 1000.0),
                math.log1p(pg_gap / 16.0),
            ]
            S_fixed_turns[i_last, i] = turn_gap
            S_fixed_toks[i_last, i] = tok_gap

            # Tool + Args features strictly observable at frozen decision point t
            mode_chg_ref = 1.0 if tr_t["prev_mode"] != tr_l["prev_mode"] else 0.0
            mode_chg_prev = 1.0 if tr_t["prev_mode"] != tr_prev["prev_mode"] else 0.0
            name_chg_ref = 1.0 if tr_t["prev_tool_names"] != tr_l["prev_tool_names"] else 0.0
            tgt_chg_ref = 1.0 if tr_t["prev_targets"] != tr_l["prev_targets"] else 0.0
            span_u = range(tl + 1, t + 1)
            any_commit = 1.0 if any(turns[u]["prev_explicit_commit"] or turns[u]["tool_resp_is_pass"] for u in span_u) else 0.0
            any_err = 1.0 if any(turns[u]["tool_resp_is_error"] or turns[u]["tool_resp_nonzero"] for u in span_u) else 0.0
            cum_tool_toks = float(sum(turns[u]["tool_resp_toks"] for u in span_u))
            X_tool[i_last, i] = [
                mode_chg_ref,
                mode_chg_prev,
                name_chg_ref,
                tgt_chg_ref,
                any_commit,
                any_err,
                math.log1p(cum_tool_toks / 500.0),
            ]
            # Zero-training graded tool+args trigger score (hierarchical: mode/commit > target > err > turn_gap tie-break)
            S_tool_rule[i_last, i] = (
                2.0 * mode_chg_ref
                + 1.5 * any_commit
                + 1.0 * tgt_chg_ref
                + 0.5 * any_err
                + 0.1 * turn_gap
            )

            # RefreshKV Query cosine drift
            q_all = float(dq_obs8_all[tl, t])
            q_mid = float(dq_obs8_mid[tl, t])
            q_l1 = float(dq_last1_all[tl, t])
            q_p90 = float(dq_obs8_p90[tl, t])
            X_q[i_last, i] = [q_all, q_mid, q_l1, q_p90]
            S_rq_obs8[i_last, i] = q_all
            S_rq_last1[i_last, i] = q_l1
            S_rq_p90[i_last, i] = q_p90

            # 47D frozen features + mid-late hidden drift since t_last
            p_a = float(p47_asst[t])
            p_tm = float(p47_tool_max[t])
            p_tl = float(p47_tool_last[t])
            p_step_vals = [max(float(p47_asst[u]), float(p47_tool_max[u])) for u in span_u]
            cum_max_p47 = float(max(p_step_vals))
            sum_p47 = float(sum(p_step_vals))
            dha = float(dh_asst[tl, t])
            dht = float(dh_tool[tl, t])
            dh_avg = 0.5 * (dha + dht)

            X_47_froz[i_last, i] = [p_a, p_tm, cum_max_p47, dh_avg]
            z_max = float(max(feat_47_tool[t, 17], feat_47_asst[t, 17]))
            r_max = float(max(feat_47_tool[t, 18], feat_47_asst[t, 18]))
            X_47_ext[i_last, i] = [dha, dht, p_tl, sum_p47, z_max, r_max]

            S_47_prob[i_last, i] = cum_max_p47
            S_47_dh[i_last, i] = dh_avg

    return {
        "X_int": X_int,
        "X_tool": X_tool,
        "X_q": X_q,
        "X_47_froz": X_47_froz,
        "X_47_ext": X_47_ext,
        "S_fixed_turns": S_fixed_turns,
        "S_fixed_toks": S_fixed_toks,
        "S_tool_rule": S_tool_rule,
        "S_rq_obs8": S_rq_obs8,
        "S_rq_last1": S_rq_last1,
        "S_rq_p90": S_rq_p90,
        "S_47_prob": S_47_prob,
        "S_47_dh": S_47_dh,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy L2 Ridge Regression with Inner-CV Alpha Selection (Zero sklearn!)
# ---------------------------------------------------------------------------

def fit_ridge_with_inner_cv(
    train_bts: list[dict[str, Any]],
    train_feats: list[dict[str, np.ndarray]],
    block_names: list[str],
    max_lag: int = 8,
    alphas: tuple[float, ...] = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit L2-regularized Ridge strictly on train trajectories predicting staleness regret."""
    xs_list, ys_list, grp_list = [], [], []
    for gi, (bt, fdict) in enumerate(zip(train_bts, train_feats)):
        m = bt["m"]
        loss_p = bt["loss_pos"]
        loss_r = bt["loss_rel"]
        mats = [fdict[b] for b in block_names]
        for i_last in range(m):
            for i in range(i_last + 1, min(m, i_last + 1 + max_lag)):
                x = np.concatenate([mat[i_last, i] for mat in mats], axis=0)
                # Predict smooth combined regret magnitude (log-scaled positive attention loss)
                y = math.log1p(100.0 * float(loss_p[i_last, i])) + 0.5 * math.log1p(10.0 * max(0.0, float(loss_r[i_last, i])))
                xs_list.append(x)
                ys_list.append(y)
                grp_list.append(gi)

    X = np.stack(xs_list, axis=0).astype(np.float64)
    y = np.asarray(ys_list, dtype=np.float64)
    grps = np.asarray(grp_list, dtype=np.int32)
    n, d = X.shape

    # 4-fold grouped inner CV over train trajectories to select optimal L2 alpha
    n_folds = min(4, max(2, len(train_bts)))
    best_alpha = alphas[len(alphas) // 2]
    best_mse = float("inf")
    for alpha in alphas:
        se_sum = 0.0
        cnt = 0
        for fold in range(n_folds):
            va_mask = (grps % n_folds) == fold
            tr_mask = ~va_mask
            if tr_mask.sum() < d + 2 or va_mask.sum() == 0:
                continue
            Xtr, ytr = X[tr_mask], y[tr_mask]
            Xva, yva = X[va_mask], y[va_mask]
            mu = Xtr.mean(axis=0)
            sd = np.maximum(Xtr.std(axis=0), 1e-6)
            Ztr = (Xtr - mu) / sd
            Zva = (Xva - mu) / sd
            y_mu = ytr.mean()
            A = Ztr.T @ Ztr + alpha * np.eye(d, dtype=np.float64)
            b = Ztr.T @ (ytr - y_mu)
            w = np.linalg.solve(A, b)
            pred = y_mu + Zva @ w
            se_sum += float(((pred - yva) ** 2).sum())
            cnt += int(va_mask.sum())
        mse = se_sum / max(1, cnt)
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    # Final refit on all train pairs with best_alpha
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    Z = (X - mu) / sd
    y_mu = y.mean()
    w = np.linalg.solve(Z.T @ Z + best_alpha * np.eye(d, dtype=np.float64), Z.T @ (y - y_mu))
    return w.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32), float(best_alpha)


def apply_linear_score_matrix(
    fdict: dict[str, np.ndarray],
    block_names: list[str],
    w: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
) -> np.ndarray:
    X = np.concatenate([fdict[b] for b in block_names], axis=-1).astype(np.float32)  # [m, m, d]
    Z = (X - mu.reshape(1, 1, -1)) / sd.reshape(1, 1, -1)
    return np.tensordot(Z, w, axes=([-1], [0])).astype(np.float32)  # [m, m]


# ---------------------------------------------------------------------------
# Stateful Online Replay & Exact Pareto Curve + Paired Trajectory Bootstrap
# ---------------------------------------------------------------------------

def simulate_trial_at_threshold(
    bt: dict[str, Any],
    score_mat: np.ndarray,
    tau: float,
) -> tuple[int, int, float, float, float]:
    """Stateful online replay on one trajectory at threshold tau.
    Returns (n_refreshes, n_decisions, sum_loss_abs, sum_loss_pos, sum_loss_rel).
    """
    m = bt["m"]
    loss_abs = bt["loss_abs"]
    loss_pos = bt["loss_pos"]
    loss_rel = bt["loss_rel"]

    i_last = 0  # mandatory initial working-set load at first active paging turn
    n_ref = 0
    s_abs = 0.0
    s_pos = 0.0
    s_rel = 0.0
    for i in range(1, m):
        if float(score_mat[i_last, i]) >= tau:
            n_ref += 1
            i_last = i
        else:
            s_abs += float(loss_abs[i_last, i])
            s_pos += float(loss_pos[i_last, i])
            s_rel += float(loss_rel[i_last, i])
    return n_ref, m - 1, s_abs, s_pos, s_rel


def build_threshold_grid(
    bts: list[dict[str, Any]],
    score_mats: list[np.ndarray],
    n_grid: int = 80,
) -> np.ndarray:
    vals = []
    for bt, sm in zip(bts, score_mats):
        m = bt["m"]
        iu = np.triu_indices(m, k=1)
        vals.append(sm[iu])
    all_v = np.concatenate(vals, axis=0)
    qs = np.linspace(0.0, 1.0, n_grid)
    taus = np.unique(np.quantile(all_v, qs))
    # Prepend -inf (100% refresh) and append +inf (0% refresh)
    return np.concatenate([[-1e9], taus, [1e9]])


def eval_policy_grid_per_trial(
    bts: list[dict[str, Any]],
    score_mats: list[np.ndarray],
    taus: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return per-trial arrays of shape [N_trials, N_taus] for fast exact Bootstrap."""
    N = len(bts)
    G = len(taus)
    ref_cnt = np.zeros((N, G), dtype=np.float64)
    dec_cnt = np.zeros(N, dtype=np.float64)
    sum_abs = np.zeros((N, G), dtype=np.float64)
    sum_pos = np.zeros((N, G), dtype=np.float64)
    sum_rel = np.zeros((N, G), dtype=np.float64)

    for ni, (bt, sm) in enumerate(zip(bts, score_mats)):
        dec_cnt[ni] = float(bt["n_decisions"])
        for gi, tau in enumerate(taus):
            nr, nd, sa, sp, sr = simulate_trial_at_threshold(bt, sm, float(tau))
            ref_cnt[ni, gi] = float(nr)
            sum_abs[ni, gi] = sa
            sum_pos[ni, gi] = sp
            sum_rel[ni, gi] = sr

    return {
        "taus": taus,
        "ref_cnt": ref_cnt,
        "dec_cnt": dec_cnt,
        "sum_abs": sum_abs,
        "sum_pos": sum_pos,
        "sum_rel": sum_rel,
    }


def _curve_from_trial_weights(grid: dict[str, np.ndarray], weights: np.ndarray, loss_key: str = "sum_abs") -> tuple[np.ndarray, np.ndarray]:
    """Compute step-weighted (refresh_rate, mean_loss) curve across taus for trajectory weights."""
    tot_dec = float((grid["dec_cnt"] * weights).sum())
    if tot_dec <= 0:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0])
    rates = (weights[:, None] * grid["ref_cnt"]).sum(axis=0) / tot_dec
    losses = (weights[:, None] * grid[loss_key]).sum(axis=0) / tot_dec
    return rates, losses


def min_refresh_at_target_loss(rates: np.ndarray, losses: np.ndarray, target_loss: float) -> float:
    """Linearly interpolate exact lower Pareto envelope to find min refresh rate achieving loss <= target_loss."""
    # Sort by increasing refresh rate
    order = np.argsort(rates)
    r = rates[order]
    l = losses[order]
    # Construct lower-monotone envelope: best (minimum) loss achievable with <= r refresh rate
    env_l = np.minimum.accumulate(l)
    # Find smallest r where env_l <= target_loss
    if env_l[0] <= target_loss:
        return float(r[0])
    if env_l[-1] > target_loss:
        return 1.0
    # First index where env_l <= target_loss
    idx = int(np.argmax(env_l <= target_loss))
    if idx == 0:
        return float(r[0])
    r0, r1 = float(r[idx - 1]), float(r[idx])
    l0, l1 = float(env_l[idx - 1]), float(env_l[idx])
    if abs(l0 - l1) < 1e-12:
        return r1
    frac = (l0 - target_loss) / (l0 - l1)
    frac = max(0.0, min(1.0, frac))
    return r0 + frac * (r1 - r0)


def min_loss_at_target_refresh(rates: np.ndarray, losses: np.ndarray, target_rate: float) -> float:
    order = np.argsort(rates)
    r = rates[order]
    l = np.minimum.accumulate(losses[order])
    return float(np.interp(target_rate, r, l))


def area_under_refresh_loss_curve(rates: np.ndarray, losses: np.ndarray) -> float:
    """AURLC over [0, 1] refresh rate (lower is better!)."""
    order = np.argsort(rates)
    r = rates[order]
    l = np.minimum.accumulate(losses[order])
    # Ensure endpoints 0 and 1
    r_pad = np.concatenate([[0.0], r, [1.0]])
    l_pad = np.concatenate([[l[0]], l, [l[-1]]])
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz_fn(l_pad, r_pad))


def paired_trajectory_bootstrap(
    grid_base: dict[str, np.ndarray],
    grid_cand: dict[str, np.ndarray],
    target_loss: float,
    target_rate: float = 0.50,
    loss_key: str = "sum_abs",
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired trajectory-level bootstrap for relative refresh reduction at matched loss & AURLC delta."""
    N = len(grid_base["dec_cnt"])
    w_all = np.ones(N, dtype=np.float64)

    rb_pt, lb_pt = _curve_from_trial_weights(grid_base, w_all, loss_key)
    rc_pt, lc_pt = _curve_from_trial_weights(grid_cand, w_all, loss_key)
    r_base_pt = min_refresh_at_target_loss(rb_pt, lb_pt, target_loss)
    r_cand_pt = min_refresh_at_target_loss(rc_pt, lc_pt, target_loss)
    rel_red_pt = (r_base_pt - r_cand_pt) / max(r_base_pt, 1e-6)

    aurlc_base_pt = area_under_refresh_loss_curve(rb_pt, lb_pt)
    aurlc_cand_pt = area_under_refresh_loss_curve(rc_pt, lc_pt)
    aurlc_red_pt = (aurlc_base_pt - aurlc_cand_pt) / max(aurlc_base_pt, 1e-9)

    loss50_base_pt = min_loss_at_target_refresh(rb_pt, lb_pt, target_rate)
    loss50_cand_pt = min_loss_at_target_refresh(rc_pt, lc_pt, target_rate)

    rng = np.random.default_rng(seed)
    rel_reds = np.empty(n_boot, dtype=np.float64)
    aurlc_reds = np.empty(n_boot, dtype=np.float64)
    loss50_deltas = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idxs = rng.integers(0, N, size=N)
        w = np.bincount(idxs, minlength=N).astype(np.float64)
        rb, lb = _curve_from_trial_weights(grid_base, w, loss_key)
        rc, lc = _curve_from_trial_weights(grid_cand, w, loss_key)
        # Re-anchor target_loss to base's matched operating point OR fixed target_loss:
        # Keeping fixed target_loss directly evaluates matched-loss refresh reduction!
        r_b = min_refresh_at_target_loss(rb, lb, target_loss)
        r_c = min_refresh_at_target_loss(rc, lc, target_loss)
        rel_reds[b] = (r_b - r_c) / max(r_b, 1e-6)
        ab = area_under_refresh_loss_curve(rb, lb)
        ac = area_under_refresh_loss_curve(rc, lc)
        aurlc_reds[b] = (ab - ac) / max(ab, 1e-9)
        loss50_deltas[b] = min_loss_at_target_refresh(rb, lb, target_rate) - min_loss_at_target_refresh(rc, lc, target_rate)

    ci_lo, ci_hi = np.percentile(rel_reds, [2.5, 97.5])
    au_lo, au_hi = np.percentile(aurlc_reds, [2.5, 97.5])
    l50_lo, l50_hi = np.percentile(loss50_deltas, [2.5, 97.5])
    return {
        "r_base": float(r_base_pt),
        "r_cand": float(r_cand_pt),
        "rel_refresh_reduction": float(rel_red_pt),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "aurlc_base": float(aurlc_base_pt),
        "aurlc_cand": float(aurlc_cand_pt),
        "aurlc_rel_reduction": float(aurlc_red_pt),
        "aurlc_ci95_lo": float(au_lo),
        "aurlc_ci95_hi": float(au_hi),
        "loss50_base": float(loss50_base_pt),
        "loss50_cand": float(loss50_cand_pt),
        "loss50_delta": float(loss50_base_pt - loss50_cand_pt),
        "loss50_ci95_lo": float(l50_lo),
        "loss50_ci95_hi": float(l50_hi),
    }


# ---------------------------------------------------------------------------
# Main Evaluation Runner (Strict Train -> Held-Out + 5-Fold Trajectory CV)
# ---------------------------------------------------------------------------

def evaluate_split_protocol(
    train_bts: list[dict[str, Any]],
    train_feats: list[dict[str, np.ndarray]],
    test_bts: list[dict[str, Any]],
    test_feats: list[dict[str, np.ndarray]],
    label: str,
    n_boot: int = 10000,
    loss_key: str = "sum_abs",
) -> dict[str, Any]:
    """Fit all learned triggers strictly on train_bts, evaluate stateful replay on test_bts."""
    # Fit L2 Ridge models strictly on train
    fitted_specs = {
        "tool_args_fitted": ["X_int", "X_tool"],
        "refreshkv_fitted": ["X_int", "X_q"],
        "simple_all": ["X_int", "X_tool", "X_q"],
        "simple_all_plus_47d_frozen": ["X_int", "X_tool", "X_q", "X_47_froz"],
        "simple_all_plus_47d_full": ["X_int", "X_tool", "X_q", "X_47_froz", "X_47_ext"],
        "refreshkv_plus_47d_frozen": ["X_int", "X_q", "X_47_froz"],
        "47d_fitted": ["X_int", "X_47_froz", "X_47_ext"],
    }
    models: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for name, blocks in fitted_specs.items():
        models[name] = fit_ridge_with_inner_cv(train_bts, train_feats, blocks)

    # Assemble all score matrices on test_bts
    policy_scores: dict[str, list[np.ndarray]] = {
        "fixed_turns": [f["S_fixed_turns"] for f in test_feats],
        "fixed_toks": [f["S_fixed_toks"] for f in test_feats],
        "tool_args_rule": [f["S_tool_rule"] for f in test_feats],
        "refreshkv_obs8_all": [f["S_rq_obs8"] for f in test_feats],
        "refreshkv_last1": [f["S_rq_last1"] for f in test_feats],
        "refreshkv_p90head": [f["S_rq_p90"] for f in test_feats],
        "47d_only_frozen": [f["S_47_prob"] for f in test_feats],
        "47d_only_dh": [f["S_47_dh"] for f in test_feats],
        "oracle_regret": [bt["loss_pos"].astype(np.float32) for bt in test_bts],
    }
    for name, blocks in fitted_specs.items():
        w, mu, sd, _ = models[name]
        policy_scores[name] = [apply_linear_score_matrix(f, blocks, w, mu, sd) for f in test_feats]

    # Evaluate exact stateful grid on test_bts
    grids: dict[str, dict[str, np.ndarray]] = {}
    summary: dict[str, dict[str, float]] = {}
    N = len(test_bts)
    tot_dec = int(sum(bt["n_decisions"] for bt in test_bts))
    w_all = np.ones(N, dtype=np.float64)

    for pname, smats in policy_scores.items():
        taus = build_threshold_grid(test_bts, smats, n_grid=80)
        g = eval_policy_grid_per_trial(test_bts, smats, taus)
        grids[pname] = g
        r, l = _curve_from_trial_weights(g, w_all, loss_key)
        summary[pname] = {
            "aurlc": area_under_refresh_loss_curve(r, l),
            "loss_at_r70": min_loss_at_target_refresh(r, l, 0.70),
            "loss_at_r50": min_loss_at_target_refresh(r, l, 0.50),
            "loss_at_r30": min_loss_at_target_refresh(r, l, 0.30),
            "loss_at_r0": float(l[np.argmin(r)]),
        }

    # Identify strongest simple (non-47D) baseline by AURLC
    simple_candidates = [
        "fixed_turns", "fixed_toks", "tool_args_rule", "tool_args_fitted",
        "refreshkv_obs8_all", "refreshkv_last1", "refreshkv_p90head", "refreshkv_fitted", "simple_all",
    ]
    strongest_simple = min(simple_candidates, key=lambda k: summary[k]["aurlc"])
    r_ss, l_ss = _curve_from_trial_weights(grids[strongest_simple], w_all, loss_key)

    # Set 3 matched-loss targets calibrated directly to strongest_simple at R=70% (Tight), R=50% (Med), R=30% (Loose)
    op_points = {
        "tight_r70": min_loss_at_target_refresh(r_ss, l_ss, 0.70),
        "med_r50": min_loss_at_target_refresh(r_ss, l_ss, 0.50),
        "loose_r30": min_loss_at_target_refresh(r_ss, l_ss, 0.30),
    }

    # Paired bootstrap comparisons against strongest_simple (and against simple_all & refreshkv_obs8_all)
    comparisons: dict[str, Any] = {}
    for op_name, l_tgt in op_points.items():
        comparisons[op_name] = {
            "target_loss": float(l_tgt),
            "vs_strongest_simple__refreshkv_plus_47d_frozen": paired_trajectory_bootstrap(
                grids[strongest_simple], grids["refreshkv_plus_47d_frozen"], l_tgt, n_boot=n_boot, loss_key=loss_key
            ),
            "vs_strongest_simple__plus_47d_frozen": paired_trajectory_bootstrap(
                grids[strongest_simple], grids["simple_all_plus_47d_frozen"], l_tgt, n_boot=n_boot, loss_key=loss_key
            ),
            "vs_strongest_simple__plus_47d_full": paired_trajectory_bootstrap(
                grids[strongest_simple], grids["simple_all_plus_47d_full"], l_tgt, n_boot=n_boot, loss_key=loss_key
            ),
            "vs_simple_all__plus_47d_frozen": paired_trajectory_bootstrap(
                grids["simple_all"], grids["simple_all_plus_47d_frozen"], l_tgt, n_boot=n_boot, loss_key=loss_key
            ),
            "vs_refreshkv_obs8__plus_47d_frozen": paired_trajectory_bootstrap(
                grids["refreshkv_obs8_all"], grids["refreshkv_plus_47d_frozen"], l_tgt, n_boot=n_boot, loss_key=loss_key
            ),
        }

    # Evaluate GO criterion strictly on strongest_simple vs any +47D model at med_r50
    med_cands = [
        comparisons["med_r50"]["vs_strongest_simple__refreshkv_plus_47d_frozen"],
        comparisons["med_r50"]["vs_strongest_simple__plus_47d_frozen"],
        comparisons["med_r50"]["vs_strongest_simple__plus_47d_full"],
    ]
    best_47d_med = max(med_cands, key=lambda c: c["rel_refresh_reduction"])
    go_pass = (best_47d_med["rel_refresh_reduction"] >= 0.20) and (best_47d_med["ci95_lo"] > 0.0)

    return {
        "label": label,
        "n_test_trials": N,
        "n_test_decisions": tot_dec,
        "mean_m_cand": float(np.mean([bt["m_cand"][1:].mean() for bt in test_bts])),
        "mean_m_fresh": float(np.mean([bt["m_fresh"][1:].mean() for bt in test_bts])),
        "mean_m_oracle": float(np.mean([bt["m_oracle"][1:].mean() for bt in test_bts])),
        "strongest_simple": strongest_simple,
        "summary": summary,
        "op_points": op_points,
        "comparisons": comparisons,
        "go_pass": bool(go_pass),
        "best_47d_med": best_47d_med,
    }


def evaluate_5fold_oof_cv(
    all_bts: list[dict[str, Any]],
    all_feats: list[dict[str, np.ndarray]],
    n_boot: int = 10000,
    loss_key: str = "sum_abs",
) -> dict[str, Any]:
    """5-fold trajectory-grouped out-of-fold CV across ALL eligible trajectories (high-power check)."""
    N = len(all_bts)
    n_folds = 5
    fitted_specs = {
        "tool_args_fitted": ["X_int", "X_tool"],
        "refreshkv_fitted": ["X_int", "X_q"],
        "simple_all": ["X_int", "X_tool", "X_q"],
        "simple_all_plus_47d_frozen": ["X_int", "X_tool", "X_q", "X_47_froz"],
        "simple_all_plus_47d_full": ["X_int", "X_tool", "X_q", "X_47_froz", "X_47_ext"],
        "refreshkv_plus_47d_frozen": ["X_int", "X_q", "X_47_froz"],
    }
    oof_scores: dict[str, list[np.ndarray | None]] = {k: [None] * N for k in fitted_specs}

    for fold in range(n_folds):
        tr_idx = [i for i in range(N) if (i % n_folds) != fold]
        va_idx = [i for i in range(N) if (i % n_folds) == fold]
        tr_bts = [all_bts[i] for i in tr_idx]
        tr_fs = [all_feats[i] for i in tr_idx]
        for name, blocks in fitted_specs.items():
            w, mu, sd, _ = fit_ridge_with_inner_cv(tr_bts, tr_fs, blocks)
            for vi in va_idx:
                oof_scores[name][vi] = apply_linear_score_matrix(all_feats[vi], blocks, w, mu, sd)

    policy_scores: dict[str, list[np.ndarray]] = {
        "fixed_turns": [f["S_fixed_turns"] for f in all_feats],
        "tool_args_rule": [f["S_tool_rule"] for f in all_feats],
        "refreshkv_obs8_all": [f["S_rq_obs8"] for f in all_feats],
        "refreshkv_last1": [f["S_rq_last1"] for f in all_feats],
        "refreshkv_p90head": [f["S_rq_p90"] for f in all_feats],
        "47d_only_frozen": [f["S_47_prob"] for f in all_feats],
        "47d_only_dh": [f["S_47_dh"] for f in all_feats],
        "oracle_regret": [bt["loss_pos"].astype(np.float32) for bt in all_bts],
    }
    for name in fitted_specs:
        policy_scores[name] = [x for x in oof_scores[name] if x is not None]

    grids: dict[str, dict[str, np.ndarray]] = {}
    summary: dict[str, dict[str, float]] = {}
    w_all = np.ones(N, dtype=np.float64)
    for pname, smats in policy_scores.items():
        taus = build_threshold_grid(all_bts, smats, n_grid=80)
        g = eval_policy_grid_per_trial(all_bts, smats, taus)
        grids[pname] = g
        r, l = _curve_from_trial_weights(g, w_all, loss_key)
        summary[pname] = {
            "aurlc": area_under_refresh_loss_curve(r, l),
            "loss_at_r70": min_loss_at_target_refresh(r, l, 0.70),
            "loss_at_r50": min_loss_at_target_refresh(r, l, 0.50),
            "loss_at_r30": min_loss_at_target_refresh(r, l, 0.30),
            "loss_at_r0": float(l[np.argmin(r)]),
        }

    simple_candidates = [
        "fixed_turns", "tool_args_rule", "tool_args_fitted",
        "refreshkv_obs8_all", "refreshkv_last1", "refreshkv_p90head", "refreshkv_fitted", "simple_all",
    ]
    strongest_simple = min(simple_candidates, key=lambda k: summary[k]["aurlc"])
    r_ss, l_ss = _curve_from_trial_weights(grids[strongest_simple], w_all, loss_key)
    l_med = min_loss_at_target_refresh(r_ss, l_ss, 0.50)
    l_tight = min_loss_at_target_refresh(r_ss, l_ss, 0.70)

    comp_med_froz = paired_trajectory_bootstrap(
        grids[strongest_simple], grids["simple_all_plus_47d_frozen"], l_med, n_boot=n_boot, loss_key=loss_key
    )
    comp_med_full = paired_trajectory_bootstrap(
        grids[strongest_simple], grids["simple_all_plus_47d_full"], l_med, n_boot=n_boot, loss_key=loss_key
    )
    comp_tight_froz = paired_trajectory_bootstrap(
        grids[strongest_simple], grids["simple_all_plus_47d_frozen"], l_tight, n_boot=n_boot, loss_key=loss_key
    )
    return {
        "n_trials": N,
        "n_decisions": int(sum(bt["n_decisions"] for bt in all_bts)),
        "strongest_simple": strongest_simple,
        "summary": summary,
        "med_vs_strongest_plus_47d_frozen": comp_med_froz,
        "med_vs_strongest_plus_47d_full": comp_med_full,
        "tight_vs_strongest_plus_47d_frozen": comp_tight_froz,
    }


def print_block_report(rep: dict[str, Any]) -> None:
    print("=" * 116)
    print(
        f"{rep['label']} | N={rep['n_test_trials']} trials ({rep['n_test_decisions']} decisions) | "
        f"M_cand={rep['mean_m_cand']:.4f}, M_fresh={rep['mean_m_fresh']:.4f}, M_oracle={rep['mean_m_oracle']:.4f}"
    )
    print(f"Strongest Simple Baseline (lowest AURLC): {rep['strongest_simple']}")
    print("=" * 116)
    hdr = f"{'Policy':<28} | {'AURLC ↓':>9} | {'Loss@R70 ↓':>10} | {'Loss@R50 ↓':>10} | {'Loss@R30 ↓':>10} | {'Loss@R0 ↓':>10}"
    print(hdr)
    print("-" * len(hdr))
    order = [
        "fixed_turns", "fixed_toks", "tool_args_rule", "tool_args_fitted",
        "refreshkv_obs8_all", "refreshkv_last1", "refreshkv_p90head", "refreshkv_fitted",
        "simple_all", "47d_only_frozen", "47d_only_dh", "47d_fitted",
        "refreshkv_plus_47d_frozen", "simple_all_plus_47d_frozen", "simple_all_plus_47d_full",
        "oracle_regret",
    ]
    for pname in order:
        if pname not in rep["summary"]:
            continue
        s = rep["summary"][pname]
        star = " *" if pname == rep["strongest_simple"] else ""
        print(
            f"{pname + star:<28} | {s['aurlc']:9.6f} | {s['loss_at_r70']:10.6f} | "
            f"{s['loss_at_r50']:10.6f} | {s['loss_at_r30']:10.6f} | {s['loss_at_r0']:10.6f}"
        )

    print("\n--- Matched-Loss Refresh Reduction (Paired Trajectory Bootstrap 95% CI) ---")
    for op_name in ("tight_r70", "med_r50", "loose_r30"):
        op = rep["comparisons"][op_name]
        print(f"  Operating point {op_name} (Target Loss <= {op['target_loss']:.6f}):")
        for ck in (
            "vs_strongest_simple__refreshkv_plus_47d_frozen",
            "vs_strongest_simple__plus_47d_frozen",
            "vs_strongest_simple__plus_47d_full",
            "vs_simple_all__plus_47d_frozen",
            "vs_refreshkv_obs8__plus_47d_frozen",
        ):
            c = op[ck]
            print(
                f"    {ck:<38}: R_base={c['r_base']:.3f} -> R_cand={c['r_cand']:.3f} | "
                f"Red={c['rel_refresh_reduction']*100:+6.2f}% [95% CI: {c['ci95_lo']*100:+6.2f}%, {c['ci95_hi']*100:+6.2f}%] | "
                f"AURLC_red={c['aurlc_rel_reduction']*100:+5.2f}% [{c['aurlc_ci95_lo']*100:+5.2f}%, {c['aurlc_ci95_hi']*100:+5.2f}%]"
            )
    verdict = "GO (>=20% refresh reduction & 95% CI > 0)" if rep["go_pass"] else "NO-GO (failed >=20% or 95% CI includes 0)"
    b = rep["best_47d_med"]
    print(
        f"  ==> VERDICT [{rep['label']}]: {verdict} "
        f"(med_r50 best Red={b['rel_refresh_reduction']*100:+.2f}%, CI=[{b['ci95_lo']*100:+.2f}%, {b['ci95_hi']*100:+.2f}%])\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--budgets", type=str, default="64,128,256", help="Fixed historical p16 page budgets")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--referee", type=str, default="act_page_mass_all", choices=["act_page_mass_all", "act_page_mass_h32"])
    ap.add_argument("--selector", type=str, default="obs8_page_mean", choices=["obs8_page_mean", "obs8_page_max"])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    trials = load_extracted_trials(out_dir)
    if not trials:
        raise SystemExit(f"No extracted trajectories found in {out_dir}")

    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    print(f"Loaded {len(trials)} extracted trajectories from {out_dir} | referee={args.referee} | selector={args.selector}")

    full_report: dict[str, Any] = {
        "n_loaded_trials": len(trials),
        "referee": args.referee,
        "selector": args.selector,
        "budgets": {},
    }

    for k_hist in budgets:
        all_bts, all_feats = [], []
        for tr in trials:
            bt = precompute_budget_tables(tr, k_hist=k_hist, referee_key=args.referee, selector_key=args.selector)
            if bt is not None:
                all_bts.append(bt)
                all_feats.append(build_pair_features(bt))

        tr_idx = [i for i, bt in enumerate(all_bts) if bt["split"] == "train"]
        ho_all_idx = [i for i, bt in enumerate(all_bts) if bt["split"] in ("val", "eval_ood")]
        ood_idx = [i for i, bt in enumerate(all_bts) if bt["split"] == "eval_ood"]

        print(
            f"\n####################################################################################################################"
            f"\nBUDGET K_hist = {k_hist} p16 pages ({k_hist * 16} older-history tokens) | "
            f"active trials: train={len(tr_idx)}, val+eval_ood={len(ho_all_idx)}, eval_ood={len(ood_idx)}"
            f"\n####################################################################################################################"
        )

        bud_rep: dict[str, Any] = {}
        if len(tr_idx) >= 5 and len(ho_all_idx) >= 5:
            rep_ho = evaluate_split_protocol(
                [all_bts[i] for i in tr_idx],
                [all_feats[i] for i in tr_idx],
                [all_bts[i] for i in ho_all_idx],
                [all_feats[i] for i in ho_all_idx],
                label=f"K={k_hist}pg | Held-Out (val+eval_ood)",
                n_boot=args.n_boot,
            )
            print_block_report(rep_ho)
            bud_rep["heldout_val_ood"] = rep_ho

        if len(tr_idx) >= 5 and len(ood_idx) >= 5:
            rep_ood = evaluate_split_protocol(
                [all_bts[i] for i in tr_idx],
                [all_feats[i] for i in tr_idx],
                [all_bts[i] for i in ood_idx],
                [all_feats[i] for i in ood_idx],
                label=f"K={k_hist}pg | Strict eval_ood",
                n_boot=args.n_boot,
            )
            print_block_report(rep_ood)
            bud_rep["eval_ood"] = rep_ood

        if len(all_bts) >= 15:
            rep_cv = evaluate_5fold_oof_cv(all_bts, all_feats, n_boot=args.n_boot)
            print(
                f"--- 5-Fold Trajectory-Grouped OOF CV (ALL N={rep_cv['n_trials']} trials, {rep_cv['n_decisions']} decisions) ---\n"
                f"  Strongest Simple: {rep_cv['strongest_simple']} (AURLC={rep_cv['summary'][rep_cv['strongest_simple']]['aurlc']:.6f})\n"
                f"  med_r50 vs strongest (+47d_frozen): R {rep_cv['med_vs_strongest_plus_47d_frozen']['r_base']:.3f} -> "
                f"{rep_cv['med_vs_strongest_plus_47d_frozen']['r_cand']:.3f} | "
                f"Red={rep_cv['med_vs_strongest_plus_47d_frozen']['rel_refresh_reduction']*100:+.2f}% "
                f"[{rep_cv['med_vs_strongest_plus_47d_frozen']['ci95_lo']*100:+.2f}%, {rep_cv['med_vs_strongest_plus_47d_frozen']['ci95_hi']*100:+.2f}%]\n"
                f"  med_r50 vs strongest (+47d_full):   R {rep_cv['med_vs_strongest_plus_47d_full']['r_base']:.3f} -> "
                f"{rep_cv['med_vs_strongest_plus_47d_full']['r_cand']:.3f} | "
                f"Red={rep_cv['med_vs_strongest_plus_47d_full']['rel_refresh_reduction']*100:+.2f}% "
                f"[{rep_cv['med_vs_strongest_plus_47d_full']['ci95_lo']*100:+.2f}%, {rep_cv['med_vs_strongest_plus_47d_full']['ci95_hi']*100:+.2f}%]\n"
                f"  tight_r70 vs strongest (+47d_froz): R {rep_cv['tight_vs_strongest_plus_47d_frozen']['r_base']:.3f} -> "
                f"{rep_cv['tight_vs_strongest_plus_47d_frozen']['r_cand']:.3f} | "
                f"Red={rep_cv['tight_vs_strongest_plus_47d_frozen']['rel_refresh_reduction']*100:+.2f}% "
                f"[{rep_cv['tight_vs_strongest_plus_47d_frozen']['ci95_lo']*100:+.2f}%, {rep_cv['tight_vs_strongest_plus_47d_frozen']['ci95_hi']*100:+.2f}%]"
            )
            bud_rep["cv5_all"] = rep_cv

        full_report["budgets"][str(k_hist)] = bud_rep

    out_json = out_dir / f"gate_refresh_summary_{args.referee}.json"
    with open(out_json, "w", encoding="utf-8") as w:
        json.dump(full_report, w, indent=2)
    print(f"\nSaved full evaluation JSON -> {out_json}")


if __name__ == "__main__":
    main()
