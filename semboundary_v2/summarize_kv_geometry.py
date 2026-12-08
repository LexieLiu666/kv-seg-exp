#!/usr/bin/env python3
"""Aggregate and run exact paired statistical tests on KV-Tensor Distribution Physics Audit."""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def exact_sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def summarize_scale1(rows: list[dict[str, Any]], sem_key: str, ctrl_keys: list[str], title: str) -> dict[str, Any]:
    sub = [r for r in rows if sem_key in next(iter(r["scale1"].values()))]
    if not sub:
        print(f"\n=== {title}: NO ROWS ===")
        return {}
    layers = sorted(next(iter(sub))["scale1"].keys(), key=lambda x: int(x))
    metrics = [
        ("disp_pre", "lower"),
        ("disp_post", "lower"),
        ("aabb_pre", "lower"),
        ("aabb_post", "lower"),
        ("svd_err_kpre", "lower"),
        ("svd_err_kpost", "lower"),
        ("svd_err_v", "lower"),
        ("erank_kpre", "lower"),
        ("cent_mass10", "higher"),
        ("cent_rec10", "higher"),
        ("cent_mass20", "higher"),
        ("cent_rec20", "higher"),
        ("quest_mass20", "higher"),
        ("quest_rec20", "higher"),
        ("q4_rmse_post", "lower"),
        ("q4_kl_post", "lower"),
        ("q4_rmse_pre", "lower"),
        ("q4_kl_pre", "lower"),
    ]

    print(f"\n{'='*116}\n{title} (N={len(sub)} trials, avg across {len(layers)} layers {layers})\n{'='*116}")
    hdr = f"{'Metric':14s} | {'Dir':3s} | {sem_key:11s} | " + " | ".join(f"{ck:11s}" for ck in ctrl_keys) + f" | {'vs perm (rel%, W-L, p)':26s}"
    print(hdr)
    print("-" * len(hdr))

    out: dict[str, Any] = {"n_trials": len(sub), "metrics": {}}
    perm_key = ctrl_keys[0]
    for mk, direction in metrics:
        def trial_vals(pk: str) -> np.ndarray:
            return np.array([np.mean([r["scale1"][l][pk][mk] for l in layers]) for r in sub], dtype=np.float64)

        v_sem = trial_vals(sem_key)
        ctrls_v = {ck: trial_vals(ck) for ck in ctrl_keys}
        v_prm = ctrls_v[perm_key]
        if direction == "lower":
            wins = int(np.sum(v_sem < v_prm - 1e-7))
            losses = int(np.sum(v_sem > v_prm + 1e-7))
            rel_gain = 100.0 * (v_prm.mean() - v_sem.mean()) / max(abs(v_prm.mean()), 1e-8)
        else:
            wins = int(np.sum(v_sem > v_prm + 1e-7))
            losses = int(np.sum(v_sem < v_prm - 1e-7))
            rel_gain = 100.0 * (v_sem.mean() - v_prm.mean()) / max(abs(v_prm.mean()), 1e-8)
        pv = exact_sign_p(wins, losses)
        star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
        c_str = " | ".join(f"{ctrls_v[ck].mean():11.5f}" for ck in ctrl_keys)
        print(f"{mk:14s} | {'↓' if direction=='lower' else '↑':3s} | {v_sem.mean():11.5f} | {c_str} | {rel_gain:+6.2f}% {wins:2d}W-{losses:2d}L p={pv:.4f} {star}")
        out["metrics"][mk] = {
            "direction": direction,
            sem_key: round(float(v_sem.mean()), 6),
            **{ck: round(float(ctrls_v[ck].mean()), 6) for ck in ctrl_keys},
            "rel_gain_vs_perm_pct": round(float(rel_gain), 3),
            "wins_vs_perm": wins,
            "losses_vs_perm": losses,
            "p_val": round(float(pv), 6),
        }
    return out


def summarize_scale2(rows: list[dict[str, Any]], field: str, title: str) -> dict[str, Any]:
    sub = [r for r in rows if next(iter(r[field].values())).get("n_pairs", 0) > 0]
    if not sub:
        print(f"\n=== {title}: NO PAIRS ===")
        return {}
    layers = sorted(next(iter(sub))[field].keys(), key=lambda x: int(x))
    tot_pairs = sum(r[field][layers[0]]["n_pairs"] for r in sub)
    keys = list(sub[0][field][layers[0]]["straddle"].keys())

    print(f"\n{'='*104}\n{title} (N={len(sub)} trials, {tot_pairs} paired 64-tok boundary blocks, avg across layers {layers})\n{'='*104}")
    print(f"{'Metric (lower=tighter/cleaner)':30s} | {'Interior64':10s} | {'Straddle64':10s} | {'Penalty%':9s} | {'Interior Wins (W-L, p)':24s}")
    print("-" * 96)
    out: dict[str, Any] = {"n_trials": len(sub), "tot_pairs": int(tot_pairs), "metrics": {}}
    for mk in keys:
        v_in = np.array([np.mean([r[field][l]["interior"][mk] for l in layers]) for r in sub], dtype=np.float64)
        v_st = np.array([np.mean([r[field][l]["straddle"][mk] for l in layers]) for r in sub], dtype=np.float64)
        wins = int(np.sum(v_in < v_st - 1e-7))
        losses = int(np.sum(v_in > v_st + 1e-7))
        pv = exact_sign_p(wins, losses)
        pen_pct = 100.0 * (v_st.mean() - v_in.mean()) / max(abs(v_in.mean()), 1e-8)
        star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
        print(f"{mk:30s} | {v_in.mean():10.5f} | {v_st.mean():10.5f} | {pen_pct:+8.2f}% | {wins:2d}W-{losses:2d}L p={pv:.4f} {star}")
        out["metrics"][mk] = {
            "interior": round(float(v_in.mean()), 6),
            "straddle": round(float(v_st.mean()), 6),
            "straddle_penalty_pct": round(float(pen_pct), 3),
            "interior_wins": wins,
            "interior_losses": losses,
            "p_val": round(float(pv), 6),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    seen: dict[str, dict[str, Any]] = {}
    for p in sorted(glob.glob(str(out_dir / "kv_geom_shard*.jsonl"))):
        with open(p) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    seen[d["trial_id"]] = d
    rows = list(seen.values())
    print(f"Loaded {len(rows)} unique audited trials from {out_dir}")

    rep = {
        "n_trials": len(rows),
        "scale1_lychee": summarize_scale1(
            rows, "sem_lychee", ["ctrl_perm_lychee", "ctrl_shift_lychee", "ctrl_equal_lychee"],
            "SCALE 1A: MACRO SEMANTIC SEGMENTS (LYCHEE) vs STRICT LENGTH-MATCHED CONTROLS",
        ),
        "scale1_phase": summarize_scale1(
            rows, "sem_phase", ["ctrl_perm_phase", "ctrl_shift_phase", "ctrl_equal_phase"],
            "SCALE 1B: MACRO OPERATIONAL PHASES (T2_PHASE) vs STRICT LENGTH-MATCHED CONTROLS",
        ),
        "scale2_lychee_64": summarize_scale2(
            rows, "scale2_lychee_64",
            "SCALE 2A: MICRO 64-TOKEN BLOCKS — INTERIOR vs CROSSING LYCHEE SEMANTIC BOUNDARY (ZERO LENGTH/POS BIAS)",
        ),
        "scale2_phase_64": summarize_scale2(
            rows, "scale2_phase_64",
            "SCALE 2B: MICRO 64-TOKEN BLOCKS — INTERIOR vs CROSSING PHASE BOUNDARY (ZERO LENGTH/POS BIAS)",
        ),
    }

    with open(out_dir / "kv_geom_summary.json", "w") as w:
        json.dump(rep, w, indent=2)
    print(f"\nSaved merged summary to {out_dir / 'kv_geom_summary.json'}")


if __name__ == "__main__":
    main()
