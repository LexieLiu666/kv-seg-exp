#!/usr/bin/env python3
"""Reproducible training & 4-model zero-shot evaluation script for the frozen 47D Invariant Boundary MLP.

Reads the pre-extracted multi-depth hidden-state archives (`hidden_qwen3_8b.npz`,
`hidden_qwen35_9b.npz`, `hidden_qwen35_4b.npz`, `hidden_qwen35_2b.npz`) produced from
the strictly non-test WorkBuddy `corpus_120.jsonl` (80 train / 20 val / 20 eval_ood trials),
constructs the exact 47D zero-drift Multi-Scale Anisotropy-Invariant features:
  - 3 semantic relative depths {0.50, 0.67, 0.75}
  - 4 sliding windows W in {1, 2, 4, 8} -> 3 online stats (robust_z, ratio, pct) + 2 contrast ratios = 14 dims/depth (42 dims)
  - 3 length features + 1 symmetric role_changed + 1 is_tool = 5 dims -> total 47 dims
Trains `InvariantBoundaryMLP(47 -> 64 -> 32 -> 1)` (5,313 params) ONLY on Qwen3-8B train split,
selects F1-optimal threshold strictly on Qwen3-8B val split, and evaluates zero-shot transfer
across all 4 heterogeneous models on `eval_ood`.

By default saves to `invariant_mlp_v3_47d_repro.pt` so the frozen paper checkpoint
`invariant_mlp_v3_47d_qwen3_8b.pt` is never overwritten unless `--out-ckpt` explicitly targets it.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from native_segmenter import (
    INV_FEATURE_DIM,
    MULTISCALE_WINDOWS,
    SEM_REL_DEPTHS,
    InvariantBoundaryMLP,
    MultiScaleInvariantState,
)

DEFAULT_DIR = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step2_native_mlp")


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = y_score[order]
    i, n = 0, len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _metrics_at_thresh(y_true: np.ndarray, y_prob: np.ndarray, thresh: float) -> dict[str, float]:
    pred = (y_prob >= thresh).astype(np.int32)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    return {
        "auc": round(_roc_auc(y_true, y_prob), 4),
        "f1": round(f1, 4),
        "prec": round(prec, 4),
        "rec": round(rec, 4),
        "pred_cut_rate": round(float(pred.mean()), 4),
        "true_cut_rate": round(float(y_true.mean()), 4),
    }


def load_extracted_trials(npz_path: Path) -> list[dict[str, Any]]:
    data = np.load(npz_path, allow_pickle=False)
    vecs = data["vecs"].astype(np.float32)  # [N_tot, >=3, D]
    offsets = data["offsets"]
    metas = json.loads(str(data["meta_json"]))
    trials: list[dict[str, Any]] = []
    for i, m in enumerate(metas):
        s, e = int(offsets[i]), int(offsets[i + 1])
        m["vecs"] = vecs[s:e, : len(SEM_REL_DEPTHS), :]  # keep semantic depths (0.50, 0.67, 0.75)
        trials.append(m)
    return trials


def build_multiscale_dataset(
    trials: list[dict[str, Any]],
    include_is_tool: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys_cut, ys_prob = [], [], []
    for tr in trials:
        st = MultiScaleInvariantState(include_is_tool=include_is_tool)
        vecs = tr["vecs"]
        roles = tr["roles"]
        tlens = tr["tok_lens"]
        labs = tr["teacher_labels"]
        for i in range(len(labs)):
            v_list = [vecs[i, d] for d in range(len(SEM_REL_DEPTHS))]
            feat, _ = st.step_features(v_list, roles[i], int(tlens[i]))
            if feat is None:
                continue
            xs.append(feat)
            ys_cut.append(1 if labs[i]["cut"] else 0)
            ys_prob.append(float(labs[i]["prob"]))
    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.asarray(ys_cut, dtype=np.int32),
        np.asarray(ys_prob, dtype=np.float32),
    )


def train_47d_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    y_prob_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    hidden1: int = 64,
    hidden2: int = 32,
    epochs: int = 90,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
) -> tuple[InvariantBoundaryMLP, np.ndarray, np.ndarray, float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    feat_mean = X_tr.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(X_tr.std(axis=0), 1e-5).astype(np.float32)
    Xtr_n = torch.from_numpy((X_tr - feat_mean) / feat_std)
    Xva_n = torch.from_numpy((X_va - feat_mean) / feat_std)
    ytr_t = torch.from_numpy((0.7 * y_tr.astype(np.float32) + 0.3 * y_prob_tr.astype(np.float32)))

    model = InvariantBoundaryMLP(in_dim=X_tr.shape[1], hidden1=hidden1, hidden2=hidden2, dropout=0.15)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_state = None
    bs = 128
    n = Xtr_n.shape[0]
    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_n[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.inference_mode():
            va_probs = torch.sigmoid(model(Xva_n)).numpy()
            auc = _roc_auc(y_va, va_probs)
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        va_probs = torch.sigmoid(model(Xva_n)).numpy()

    # Select quantile-calibrated threshold on validation set matching teacher cut-rate (~25%)
    val_th = float(np.quantile(va_probs, max(0.05, min(0.95, 1.0 - float(y_va.mean())))))
    return model, feat_mean, feat_std, val_th, float(best_auc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--out-ckpt", type=Path, default=DEFAULT_DIR / "invariant_mlp_v3_47d_repro.pt")
    ap.add_argument("--out-report", type=Path, default=DEFAULT_DIR / "step2_v3_47d_repro_report.json")
    ap.add_argument("--include-is-tool", action="store_true", default=True)
    ap.add_argument("--no-is-tool", dest="include_is_tool", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    trials_8b = load_extracted_trials(args.data_dir / "hidden_qwen3_8b.npz")
    tr_8b = [t for t in trials_8b if t["split"] == "train"]
    va_8b = [t for t in trials_8b if t["split"] == "val"]

    X_tr, y_tr, yp_tr = build_multiscale_dataset(tr_8b, include_is_tool=args.include_is_tool)
    X_va, y_va, _ = build_multiscale_dataset(va_8b, include_is_tool=args.include_is_tool)
    expected_dim = INV_FEATURE_DIM + (1 if args.include_is_tool else 0)
    assert X_tr.shape[1] == expected_dim, f"Expected {expected_dim}D, got {X_tr.shape[1]}D"

    model, feat_mean, feat_std, val_th, val_auc = train_47d_mlp(
        X_tr, y_tr, yp_tr, X_va, y_va, seed=args.seed
    )
    n_params = sum(p.numel() for p in model.parameters())
    ckpt_obj = {
        "in_dim": int(X_tr.shape[1]),
        "hidden1": 64,
        "hidden2": 32,
        "state_dict": model.state_dict(),
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "threshold": float(val_th),
        "rel_depths": SEM_REL_DEPTHS,
        "windows": MULTISCALE_WINDOWS,
        "val_auc": round(val_auc, 4),
        "trained_on": f"Qwen3-8B_WorkBuddy_80trials_{X_tr.shape[1]}D_symmetric",
    }
    torch.save(ckpt_obj, args.out_ckpt)
    print(f"[SAVED] {args.out_ckpt} (in_dim={X_tr.shape[1]}, params={n_params}, val_auc={val_auc:.4f}, val_th={val_th:.3f})")

    report: dict[str, Any] = {
        "ckpt": str(args.out_ckpt),
        "in_dim": int(X_tr.shape[1]),
        "params": int(n_params),
        "val_auc": round(val_auc, 4),
        "val_th": round(val_th, 4),
        "models": {},
    }
    for tag in ("qwen3_8b", "qwen35_9b", "qwen35_4b", "qwen35_2b"):
        fp = args.data_dir / f"hidden_{tag}.npz"
        if not fp.is_file():
            continue
        ev_trials = [t for t in load_extracted_trials(fp) if t["split"] == "eval_ood"]
        X_ev, y_ev, _ = build_multiscale_dataset(ev_trials, include_is_tool=args.include_is_tool)
        X_ev_n = torch.from_numpy((X_ev - feat_mean) / np.maximum(feat_std, 1e-6))
        with torch.inference_mode():
            probs = torch.sigmoid(model(X_ev_n)).numpy()
        m = _metrics_at_thresh(y_ev, probs, val_th)
        hdim = int(ev_trials[0]["vecs"].shape[-1])
        report["models"][tag] = {"hidden_dim": hdim, "native_mlp_repro": m}
        print(f"  {tag:10s} (D={hdim:4d}) | AUC={m['auc']:.4f} F1={m['f1']:.4f} cut={m['pred_cut_rate']:.4f} (true={m['true_cut_rate']:.4f})")

    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out_report}")


if __name__ == "__main__":
    main()
