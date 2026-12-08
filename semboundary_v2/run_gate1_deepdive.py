#!/usr/bin/env python3
"""Gate 1 Deep-Dive Diagnostic:
1. Check compact non-overfitting geometric subsets (Local-Role + Cross-Depth + Stagnation/Loop)
   vs Old 47D / Lychee / Meta / Surface across all 4 models.
2. Check a 100% ZERO-REGEX purely structural target T0 (major phase switches + TaskUpdate completed).
3. Check Span-State Detection: while INSIDE a dead-end/retry loop vs productive work, does
   stagnation/cross-depth geometry distinguish struggling loops?
4. Separate Scope Resolution into (a) Sequential Phase Episodes (testing prev-predicted-boundary!)
   vs (b) Error/Retry Dead-End Episodes (testing loop-closure & stagnation onset).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from run_gate1_probe import (
    ANNOT_PATH,
    MODEL_FILES,
    OUT_DIR,
    extract_lychee_features,
    extract_meta_features,
    extract_old_local_47d,
    extract_surface_rule_features,
    extract_trajectory_geometry,
    fit_and_predict_logreg,
    fit_and_predict_mlp,
    l2_norm_rows,
    load_model_vecs,
    roc_auc_score,
    safe_auc,
)


def main() -> None:
    with open(ANNOT_PATH) as f:
        annots = [json.loads(line) for line in f]
    model_vecs = {tag: load_model_vecs(p) for tag, p in MODEL_FILES.items()}

    # Build data for AT_TURN (online commit-time)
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

        bags: dict[str, list[np.ndarray]] = {k: [] for k in [
            "B0_meta", "B1_surface", "B2_lychee", "B3_local_47d",
            "g_local_all", "g_local_role", "g_loop", "g_stag", "g_xdepth",
        ]}
        ys: dict[str, list[int]] = {
            "T1_err_piv": [], "T2_phase": [], "T3_union": [],
            "T_in_dead_end": [], "T_obsolete": [],
            "clean_prev": [], "text_empty": [],
        }
        meta_rows: list[tuple[str, int]] = []

        for a in sub:
            vecs = vmap[a["trial_id"]]
            roles = a["roles"]
            toks = a["tok_lens"]
            old47 = extract_old_local_47d(vecs, roles, toks)
            tg = extract_trajectory_geometry(vecs, roles, toks, mode="at_turn")
            meta_f = extract_meta_features(a)
            surf_f = extract_surface_rule_features(a)
            lyc_f = extract_lychee_features(a)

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
                ys["T_in_dead_end"].append(a["y_in_dead_end_span"][i])
                ys["T_obsolete"].append(a["y_obsolete_span"][i])
                ys["clean_prev"].append(a["prev_tool_clean"][i])
                ys["text_empty"].append(a["text_empty"][i])
                meta_rows.append((a["trial_id"], i))

        X = {k: np.stack(v, axis=0) for k, v in bags.items()}
        X["C1_role_xdepth"] = np.concatenate([X["g_local_role"], X["g_xdepth"]], axis=1)                       # 52D
        X["C2_role_xdepth_stag"] = np.concatenate([X["g_local_role"], X["g_xdepth"], X["g_stag"]], axis=1)     # 92D
        X["C3_47d_plus_xdepth"] = np.concatenate([X["B3_local_47d"], X["g_xdepth"]], axis=1)                   # 63D
        X["C4_47d_role_xdepth"] = np.concatenate([X["B3_local_47d"], X["g_local_role"], X["g_xdepth"]], axis=1)# 99D
        X["C5_role_xdepth_meta"] = np.concatenate([X["g_local_role"], X["g_xdepth"], X["B0_meta"]], axis=1)    # 57D
        data[split_key] = {
            "X": X,
            "y": {k: np.asarray(v, dtype=np.int64) for k, v in ys.items()},
            "meta_rows": meta_rows,
        }

    eval_keys = ["ood_8b", "ood_35_9b", "ood_35_4b", "ood_35_2b"]
    feat_sets = [
        "B0_meta", "B1_surface", "B2_lychee", "B3_local_47d",
        "g_local_role", "g_xdepth", "g_stag",
        "C1_role_xdepth", "C2_role_xdepth_stag", "C3_47d_plus_xdepth", "C4_47d_role_xdepth", "C5_role_xdepth_meta",
    ]

    # Store predictions for T2_phase to evaluate Sequential Phase Scope Resolution!
    t2_preds_by_feat: dict[str, dict[str, np.ndarray]] = {}
    t2_val_preds_by_feat: dict[str, np.ndarray] = {}

    for target in ("T2_phase", "T3_union", "T_in_dead_end", "T_obsolete"):
        y_tr = data["train_8b"]["y"][target]
        y_va = data["val_8b"]["y"][target]
        y_ood = data["ood_8b"]["y"][target]
        clean_mask = data["ood_8b"]["y"]["clean_prev"] == 1
        empty_mask = data["ood_8b"]["y"]["text_empty"] == 1

        print(f"\n=== TARGET: {target} (tr={y_tr.sum()}/{len(y_tr)}, va={y_va.sum()}/{len(y_va)}, ood={y_ood.sum()}/{len(y_ood)}) ===")
        hdr = f"{'Feature Set':22s} | {'Dim':3s} | {'Val8B':5s} | {'OOD8B':5s} | {'3.5-9B':6s} | {'3.5-4B':6s} | {'3.5-2B':6s} | {'XModAvg':7s} | {'CleanX':6s} | {'EmptyX':6s} | {'MLP_X':5s}"
        print(hdr)
        print("-" * len(hdr))
        for fn in feat_sets:
            X_tr = data["train_8b"]["X"][fn]
            X_va = data["val_8b"]["X"][fn]
            X_evals = {k: data[k]["X"][fn] for k in eval_keys}
            X_evals_plus_val = {"val_8b": X_va, **X_evals}
            preds_lr, val_auc_lr = fit_and_predict_logreg(X_tr, y_tr, X_va, y_va, X_evals_plus_val)
            preds_mlp, _ = fit_and_predict_mlp(X_tr, y_tr, X_va, y_va, X_evals)

            aucs = {k: safe_auc(y_ood, preds_lr[k]) for k in eval_keys}
            xmod = float(np.mean([aucs[k] for k in eval_keys[1:]]))
            clean_x = float(np.mean([safe_auc(y_ood[clean_mask], preds_lr[k][clean_mask]) for k in eval_keys[1:]]))
            empty_x = float(np.mean([safe_auc(y_ood[empty_mask], preds_lr[k][empty_mask]) for k in eval_keys[1:]]))
            mlp_x = float(np.mean([safe_auc(y_ood, preds_mlp[k]) for k in eval_keys[1:]]))
            print(
                f"{fn:22s} | {X_tr.shape[1]:3d} | {val_auc_lr:5.3f} | {aucs['ood_8b']:5.3f} | "
                f"{aucs['ood_35_9b']:6.3f} | {aucs['ood_35_4b']:6.3f} | {aucs['ood_35_2b']:6.3f} | "
                f"{xmod:7.3f} | {clean_x:6.3f} | {empty_x:6.3f} | {mlp_x:5.3f}"
            )
            if target == "T2_phase":
                t2_preds_by_feat[fn] = {k: preds_lr[k] for k in eval_keys}
                t2_val_preds_by_feat[fn] = preds_lr["val_8b"]

    # Separated Scope Resolution: (A) PHASE episodes vs (B) ERR_EP dead-end episodes
    ood_annots = [a for a in annots if a["split"] == "eval_ood"]

    # Map (trial_id, msg_idx) -> T2_phase probability for C1_role_xdepth & B3_local_47d across all 4 models
    def build_prob_map(fn: str, eval_key: str) -> dict[tuple[str, int], float]:
        pmap = {}
        for (tid, i), pr in zip(data[eval_key]["meta_rows"], t2_preds_by_feat[fn][eval_key]):
            pmap[(tid, i)] = float(pr)
        return pmap

    # Pick threshold on val_8b matching true T2_phase rate (~24%)
    y_va_t2 = data["val_8b"]["y"]["T2_phase"]
    def val_threshold(fn: str) -> float:
        p = t2_val_preds_by_feat[fn]
        return float(np.quantile(p, 1.0 - float(y_va_t2.mean())))

    def span_iou(p_start: int, g_start: int, end: int) -> float:
        inter = max(0, end - max(p_start, g_start))
        union = max(1, end - min(p_start, g_start))
        return inter / union

    for group_name, ep_field in [("PHASE_EPISODES (>=4 msgs)", "phase_episodes"), ("ERROR_DEAD_END_EPISODES (>=4 msgs)", "error_episodes")]:
        eps = []
        for a in ood_annots:
            for ep in a[ep_field]:
                if ep["span_msgs"] >= 4 and ep["t_fork"] >= 1:
                    eps.append((a, ep))
        print(f"\n=== SCOPE RESOLUTION: {group_name} (N={len(eps)}) ===")
        print(f"{'Method':34s} | {'Mean IoU':8s} | {'Med |err|':9s} | {'Hit<=2m':7s} | {'Hit<=4m':7s}")
        print("-" * 78)

        def eval_fn(name: str, pred_fn) -> None:
            ious, errs, h2, h4 = [], [], [], []
            for a, ep in eps:
                p = pred_fn(a, ep["t_pivot"])
                g = ep["t_fork"]
                ious.append(span_iou(p, g, ep["t_pivot"]))
                d = abs(p - g)
                errs.append(d)
                h2.append(1.0 if d <= 2 else 0.0)
                h4.append(1.0 if d <= 4 else 0.0)
            print(f"{name:34s} | {np.mean(ious):8.4f} | {np.median(errs):9.2f} | {np.mean(h2):7.4f} | {np.mean(h4):7.4f}")

        eval_fn("fixed_back_4msgs", lambda a, tp: max(1, tp - 4))
        eval_fn("fixed_back_8msgs", lambda a, tp: max(1, tp - 8))
        eval_fn("fixed_back_12msgs", lambda a, tp: max(1, tp - 12))
        eval_fn("prev_lychee_cut", lambda a, tp: max([1] + [j for j in range(1, tp - 1) if a["lychee_cut"][j] == 1]))

        for fn in ("B3_local_47d", "C1_role_xdepth", "C5_role_xdepth_meta"):
            th = val_threshold(fn)
            for ek in ("ood_8b", "ood_35_9b", "ood_35_4b"):
                pmap = build_prob_map(fn, ek)
                def _prev_pred(a, tp, _pmap=pmap, _th=th):
                    cands = [j for j in range(1, tp - 1) if a["roles"][j] == "assistant" and _pmap.get((a["trial_id"], j), 0.0) >= _th]
                    return cands[-1] if cands else 1
                eval_fn(f"prev_{fn}_{ek}", _prev_pred)

        # Also test loop-closure argmax on ERR_EP specifically
        for mtag in ("qwen3_8b", "qwen35_9b"):
            vmap = model_vecs[mtag]
            def _lc(a, tp, _vmap=vmap):
                vecs = l2_norm_rows(_vmap[a["trial_id"]].astype(np.float32))
                asst_b = [j for j in range(1, tp) if a["roles"][j] == "assistant"]
                if len(asst_b) < 2:
                    return 1
                best_sc, best_k = -1e9, asst_b[0]
                for idx_k, k in enumerate(asst_b[:-1]):
                    inter = asst_b[idx_k + 1 :]
                    sc = sum(float(np.dot(vecs[tp, d], vecs[k, d])) - float(np.mean(vecs[inter, d] @ vecs[tp, d])) for d in range(4))
                    if sc > best_sc:
                        best_sc = sc
                        best_k = asst_b[min(idx_k + 1, len(asst_b) - 1)]
                return best_k
            eval_fn(f"loop_closure_{mtag}", _lc)


if __name__ == "__main__":
    main()
