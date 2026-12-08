#!/usr/bin/env python3
"""Summarize sharded Gate 2 JSONL results with exact paired sign-test p-values & latency comparisons."""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def exact_sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    # Two-sided exact binomial test p-value
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * prob)


def summarize_group(title: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        print(f"\n=== {title}: NO CASES ===")
        return {}

    arm_order = [
        "full_kv",
        "text_delete_reprefill",
        "kv_excise_hard_p16",
        "kv_excise_anchored_p16",
        "attn_obs8_p16_top4",
        "attn_obs8_p16_mean",
        "random_p16",
    ]
    print(f"\n{'='*118}\n{title} (N={len(rows)} cases, mean L={np.mean([r['L_prefix'] for r in rows]):.0f} tok, mean excised={np.mean([r['excised_raw_tokens'] for r in rows]):.0f} tok)\n{'='*118}")
    hdr = (
        f"{'Arm':23s} | {'Keep%':5s} | {'AllNLL':6s} | {'dNLL':7s} | {'ToolNLL':7s} | {'dTool':7s} | "
        f"{'Top1':5s} | {'T_Top1':6s} | {'KL_Full':7s} | {'T_KL':6s} | {'vs Obs4 (W-L, p)':18s} | {'PrepMs':7s}"
    )
    print(hdr)
    print("-" * len(hdr))

    summary: dict[str, Any] = {"n_cases": len(rows), "arms": {}}
    full_all = np.array([r["arms"]["full_kv"]["all_nll"] for r in rows])
    obs4_all = np.array([r["arms"]["attn_obs8_p16_top4"]["all_nll"] for r in rows])
    tool_rows = [r for r in rows if r["arms"]["full_kv"]["tool_nll"] is not None]
    full_tool = np.array([r["arms"]["full_kv"]["tool_nll"] for r in tool_rows]) if tool_rows else np.array([])
    obs4_tool = np.array([r["arms"]["attn_obs8_p16_top4"]["tool_nll"] for r in tool_rows]) if tool_rows else np.array([])

    for arm in arm_order:
        a_nll = np.array([r["arms"][arm]["all_nll"] for r in rows])
        a_top1 = np.array([r["arms"][arm]["all_top1"] for r in rows])
        a_kl = np.array([r["arms"][arm]["kl_vs_full"] for r in rows])
        keep_r = np.array([r["arms"][arm].get("kept_ratio", r["arms"][arm]["kept_tokens"] / max(1, r["L_prefix"])) for r in rows])

        if tool_rows:
            t_nll = np.array([r["arms"][arm]["tool_nll"] for r in tool_rows])
            t_top1 = np.array([r["arms"][arm]["tool_top1"] for r in tool_rows])
            t_kl = np.array([r["arms"][arm]["tool_kl_vs_full"] for r in tool_rows])
            mean_tnll = float(t_nll.mean())
            d_tnll = float((t_nll - full_tool).mean())
            mean_ttop1 = float(t_top1.mean())
            mean_tkl = float(t_kl.mean())
        else:
            mean_tnll = d_tnll = mean_ttop1 = mean_tkl = float("nan")

        if arm == "attn_obs8_p16_top4":
            wl_str = "anchor"
            w_cnt = l_cnt = 0
            p_val = 1.0
        else:
            # Lower NLL = win!
            w_cnt = int(np.sum(a_nll < obs4_all - 1e-6))
            l_cnt = int(np.sum(a_nll > obs4_all + 1e-6))
            p_val = exact_sign_test_p(w_cnt, l_cnt)
            wl_str = f"{w_cnt:2d}W-{l_cnt:2d}L p={p_val:.4f}"

        prep_ms = (
            float(np.mean([r["arms"][arm]["reprefill_ms"] for r in rows]))
            if arm == "text_delete_reprefill"
            else float(np.mean([r["arms"][arm].get("slice_ms", 0.0) for r in rows]))
        )

        print(
            f"{arm:23s} | {100*keep_r.mean():4.1f}% | {a_nll.mean():6.4f} | {(a_nll - full_all).mean():+7.4f} | "
            f"{mean_tnll:7.4f} | {d_tnll:+7.4f} | {a_top1.mean():5.3f} | {mean_ttop1:6.3f} | "
            f"{a_kl.mean():7.4f} | {mean_tkl:6.4f} | {wl_str:18s} | {prep_ms:7.1f}"
        )

        # Also compute paired tool_nll wins vs obs4
        tw_cnt = int(np.sum(t_nll < obs4_tool - 1e-6)) if tool_rows and arm != "attn_obs8_p16_top4" else 0
        tl_cnt = int(np.sum(t_nll > obs4_tool + 1e-6)) if tool_rows and arm != "attn_obs8_p16_top4" else 0
        summary["arms"][arm] = {
            "keep_pct": round(100.0 * float(keep_r.mean()), 2),
            "all_nll": round(float(a_nll.mean()), 5),
            "delta_nll_vs_full": round(float((a_nll - full_all).mean()), 5),
            "tool_nll": round(mean_tnll, 5) if not math.isnan(mean_tnll) else None,
            "delta_tool_nll_vs_full": round(d_tnll, 5) if not math.isnan(d_tnll) else None,
            "all_top1": round(float(a_top1.mean()), 5),
            "tool_top1": round(mean_ttop1, 5) if not math.isnan(mean_ttop1) else None,
            "kl_vs_full": round(float(a_kl.mean()), 5),
            "tool_kl_vs_full": round(mean_tkl, 5) if not math.isnan(mean_tkl) else None,
            "vs_obs4_all_nll": {"wins": w_cnt, "losses": l_cnt, "p": round(p_val, 5)},
            "vs_obs4_tool_nll": {"wins": tw_cnt, "losses": tl_cnt, "p": round(exact_sign_test_p(tw_cnt, tl_cnt), 5)},
            "prep_ms": round(prep_ms, 2),
        }

    if tool_rows:
        tw_anch = summary["arms"]["kv_excise_anchored_p16"]["vs_obs4_tool_nll"]
        tw_hard = summary["arms"]["kv_excise_hard_p16"]["vs_obs4_tool_nll"]
        print(
            f"  [Tool-Call NLL Subset N={len(tool_rows)}] "
            f"kv_excise_anchored vs obs4: {tw_anch['wins']}W-{tw_anch['losses']}L (p={tw_anch['p']:.4f}) | "
            f"kv_excise_hard vs obs4: {tw_hard['wins']}W-{tw_hard['losses']}L (p={tw_hard['p']:.4f})"
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    seen: dict[str, dict[str, Any]] = {}
    for p in sorted(glob.glob(str(out_dir / "results_shard*.jsonl"))):
        with open(p) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    seen[d["case_id"]] = d
    rows = list(seen.values())
    print(f"Loaded {len(rows)} unique evaluated Gate 2 cases from {out_dir}")

    report = {
        "total_cases": len(rows),
        "all": summarize_group("ALL GATE 2 CASES", rows),
        "single_dead_end": summarize_group(
            "REGIME A1: SINGLE CLOSED DEAD-END / RETRY EPISODES",
            [r for r in rows if r["regime"] == "single_dead_end"],
        ),
        "single_phase": summarize_group(
            "REGIME A2: SINGLE CLOSED PHASE / MILESTONE EPISODES",
            [r for r in rows if r["regime"] == "single_phase"],
        ),
        "cumulative_tight": summarize_group(
            "REGIME B: CUMULATIVE MULTI-PHASE TIGHT COMPRESSION (>=25% OBSOLETE)",
            [r for r in rows if r["regime"] == "cumulative_tight"],
        ),
    }

    summary_path = out_dir / "gate2_summary.json"
    with open(summary_path, "w") as w:
        json.dump(report, w, indent=2)
    print(f"\nSaved merged summary to {summary_path}")


if __name__ == "__main__":
    main()
