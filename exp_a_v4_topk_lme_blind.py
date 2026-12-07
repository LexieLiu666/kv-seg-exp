#!/usr/bin/env python3
"""Experiment A v4 (Blind Zero-Tuning): Top-K High-Confidence Intact Opening-Turn Frame-Needle Coupling on LongMemEval_S.

Evaluates ALL 10 methods on 100% unseen `LongMemEval_S` (N=120 stratified across all 6 memory categories:
20 each of knowledge-update, temporal-reasoning, multi-session, single-session-user,
single-session-assistant, single-session-preference) at B=2048 and B=4096 in a single prefill pass per item!

Supports multi-GPU sharding via `--start-idx` / `--end-idx` and exact pooled statistical merging via `--merge-dirs`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/mnt/docker-data/liuxiaoyu/kv_seg_exp")
from exp_a_frame_needle_gate import (
    compute_boundary_alignment,
    map_turns_to_segments,
    score_units_h_cent_aniso,
    select_flat_whole_units,
)
from exp_a_v2_adaptive_frame_gate import run_online_centered_segments
from exp_a_v3_intact_frame import build_seg_opening_turn_frames
from exp_a_v4_topk_locomo_blind import select_topk_intact_frame_needle
from gate_e2e_recall_gen import (
    extract_standalone_query_h,
    greedy_generate_from_sliced_kv,
    paired_bootstrap_p,
    prefill_full_kv_and_hidden,
)
from gate_recall_locomo10 import (
    MODEL_PATH,
    build_fixed_spans,
    build_random_msg_spans,
    run_47d_segments,
)
from gate_recall_longmemeval import build_lme_with_spans
from native_segmenter import resolve_depth_layer_indices
from run_locomo_minisgl import strip_think, token_f1
from run_longmemeval_minisgl import LME_PATH, select_stratified_lme_subset

METHODS = [
    "Full_KV",
    "StreamingLLM",
    "Flat_47D_WholeSeg",
    "Pure_Turn_NoFrame",
    "Fixed256_FramePin",
    "FixedMatched_FramePin",
    "RandomMatched_FramePin",
    "SemSeg47D_FramePin",
    "SemSegCent_FramePin",
    "OracleSession_FramePin",
]

QTYPES_ORDER = [
    "temporal-reasoning",
    "knowledge-update",
    "multi-session",
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
]


def summarize_lme_rows(
    rows: list[dict[str, Any]],
    budgets: list[int],
    boundary_rows: list[dict[str, Any]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Build complete transparent summary (ALL 10 methods, ALL 6 categories + Factual-5, paired p-values)."""
    out: dict[str, Any] = {
        **meta,
        "num_qas": len(rows),
        "category_counts": {
            qt: sum(1 for r in rows if r["question_type"] == qt) for qt in QTYPES_ORDER
        },
        "boundary_alignment": {},
        "by_budget": {},
    }

    if boundary_rows:
        for bname in ["47D_semseg", "Cent_semseg", "fixed_256", "fixed_matched", "random_matched"]:
            lst = [br[bname] for br in boundary_rows if bname in br]
            if lst:
                out["boundary_alignment"][bname] = {
                    "mean_precision_pct": round(float(np.mean([x["precision"] for x in lst])), 2),
                    "mean_recall_pct": round(float(np.mean([x["recall"] for x in lst])), 2),
                    "mean_f1_pct": round(float(np.mean([x["f1"] for x in lst])), 2),
                    "total_gold_hits": int(sum(x["gold_hits"] for x in lst)),
                    "total_gold_n": int(sum(x["gold_n"] for x in lst)),
                }

    qtypes_arr = np.array([r["question_type"] for r in rows])
    fact5_m = qtypes_arr != "single-session-preference"
    temp_m = qtypes_arr == "temporal-reasoning"
    ku_m = qtypes_arr == "knowledge-update"
    ms_m = qtypes_arr == "multi-session"

    for B in budgets:
        bk = str(B)
        b_summary: dict[str, Any] = {
            "methods": {},
            "significance_cent_vs": {},
            "significance_47d_vs": {},
        }
        print(f"\n================ EXP A v4 BLIND LONGMEMEVAL_S (N={len(rows)}, B={B}) ================")
        print(
            f"  {'Method':23s} | {'All6':6s} | {'Fact5':6s} | {'Temp':6s} | {'KUpd':6s} | "
            f"{'Multi':6s} | {'EvInt':6s} | {'EvHdr':6s} | {'FTok':5s}"
        )
        f1_map: dict[str, np.ndarray] = {}
        for m in METHODS:
            f1a = np.array([r["budgets"][bk][m]["f1"] for r in rows], dtype=np.float64)
            ema = np.array([r["budgets"][bk][m]["em"] for r in rows], dtype=np.float64)
            cta = np.array([r["budgets"][bk][m]["contain"] for r in rows], dtype=np.float64)
            eva = np.array([r["budgets"][bk][m]["ev_intact"] for r in rows], dtype=np.float64)
            hda = np.array([r["budgets"][bk][m]["ev_hdr"] for r in rows], dtype=np.float64)
            ftk = np.array([r["budgets"][bk][m]["frame_tokens"] for r in rows], dtype=np.float64)
            utk = np.array([r["budgets"][bk][m]["used_tokens"] for r in rows], dtype=np.float64)
            f1_map[m] = f1a

            per_cat = {
                qt: round(float(f1a[qtypes_arr == qt].mean()), 2) if (qtypes_arr == qt).any() else 0.0
                for qt in QTYPES_ORDER
            }
            fact5_f1 = float(f1a[fact5_m].mean()) if fact5_m.any() else 0.0
            b_summary["methods"][m] = {
                "f1_pct": round(float(f1a.mean()), 2),
                "factual5_f1_pct": round(fact5_f1, 2),
                "em_pct": round(float(ema.mean()), 2),
                "contain_pct": round(float(cta.mean()), 2),
                "ev_intact_pct": round(float(eva.mean()), 2),
                "ev_plus_hdr_pct": round(float(hda.mean()), 2),
                "mean_tokens": round(float(utk.mean()), 1),
                "mean_frame_tokens": round(float(ftk.mean()), 1),
                "by_category_f1": per_cat,
            }
            print(
                f"  {m:23s} | {f1a.mean():5.2f}% | {fact5_f1:5.2f}% | "
                f"{per_cat['temporal-reasoning']:5.2f}% | {per_cat['knowledge-update']:5.2f}% | "
                f"{per_cat['multi-session']:5.2f}% | {eva.mean():5.1f}% | {hda.mean():5.1f}% | {ftk.mean():5.1f}"
            )

        for anchor_key, out_key in [("SemSegCent_FramePin", "significance_cent_vs"), ("SemSeg47D_FramePin", "significance_47d_vs")]:
            print(f"\n--- [B={B}] Paired Bootstrap: {anchor_key} vs ALL ---")
            aa = f1_map[anchor_key]
            for cmp_m in METHODS:
                if cmp_m == anchor_key:
                    continue
                b = f1_map[cmp_m]
                diff = float((aa - b).mean())
                pv = paired_bootstrap_p(aa, b)
                f5d = float((aa[fact5_m] - b[fact5_m]).mean()) if fact5_m.any() else 0.0
                f5p = paired_bootstrap_p(aa[fact5_m], b[fact5_m]) if fact5_m.any() else 1.0
                td = float((aa[temp_m] - b[temp_m]).mean()) if temp_m.any() else 0.0
                tp = paired_bootstrap_p(aa[temp_m], b[temp_m]) if temp_m.any() else 1.0
                kd = float((aa[ku_m] - b[ku_m]).mean()) if ku_m.any() else 0.0
                kp = paired_bootstrap_p(aa[ku_m], b[ku_m]) if ku_m.any() else 1.0
                b_summary[out_key][cmp_m] = {
                    "all_diff_pp": round(diff, 2),
                    "all_p": round(pv, 5),
                    "factual5_diff_pp": round(f5d, 2),
                    "factual5_p": round(f5p, 5),
                    "temp_diff_pp": round(td, 2),
                    "temp_p": round(tp, 5),
                    "ku_diff_pp": round(kd, 2),
                    "ku_p": round(kp, 5),
                }
                print(
                    f"  vs {cmp_m:22s}: ALL={diff:+6.2f}pp (p={pv:.4f}) | F5={f5d:+6.2f}pp (p={f5p:.4f}) | "
                    f"TEMP={td:+6.2f}pp (p={tp:.4f}) | KU={kd:+6.2f}pp (p={kp:.4f})"
                )

        out["by_budget"][bk] = b_summary
    return out


def merge_shards(shard_dirs: list[Path], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    boundary_rows: list[dict[str, Any]] = []
    budgets: list[int] = []
    meta_base: dict[str, Any] = {}
    seen_qids: set[str] = set()

    for sd in shard_dirs:
        res_p = sd / "results.jsonl"
        for line in res_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["question_id"] in seen_qids:
                continue
            seen_qids.add(r["question_id"])
            rows.append(r)
            if "boundary_alignment" in r:
                boundary_rows.append(r["boundary_alignment"])
        sp = sd / "summary.json"
        if sp.exists() and not meta_base:
            s = json.loads(sp.read_text(encoding="utf-8"))
            budgets = [int(b) for b in s.get("budgets", [2048, 4096])]
            meta_base = {
                "benchmark": s.get("benchmark", "ExpA_v4_Blind_LME"),
                "budgets": budgets,
                "max_pinned_frames": s.get("max_pinned_frames"),
                "max_frame_tokens": s.get("max_frame_tokens"),
                "frame_cap_frac": s.get("frame_cap_frac"),
                "target_tokens": s.get("target_tokens"),
                "merged_from": [str(x) for x in shard_dirs],
            }

    rows.sort(key=lambda r: r.get("item_idx", 0))
    summary = summarize_lme_rows(rows, budgets, boundary_rows, meta_base)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[MERGED] {len(rows)} items -> {out_dir / 'summary.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="4")
    ap.add_argument("--max-tasks", type=int, default=120)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=-1)
    ap.add_argument("--target-tokens", type=int, default=18000)
    ap.add_argument("--budgets", type=str, default="2048,4096")
    ap.add_argument("--recent", type=int, default=128)
    ap.add_argument("--max-frame-tokens", type=int, default=96)
    ap.add_argument("--max-pinned-frames", type=int, default=4)
    ap.add_argument("--frame-cap-frac", type=float, default=0.15)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--merge-dirs", type=str, default="")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if args.merge_dirs:
        merge_shards([Path(p.strip()) for p in args.merge_dirs.split(",") if p.strip()], out_dir)
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    out_dir.mkdir(parents=True, exist_ok=True)
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]

    t0 = time.perf_counter()
    raw = json.loads(LME_PATH.read_text(encoding="utf-8"))
    all_items = select_stratified_lme_subset(raw, args.max_tasks)
    end_idx = len(all_items) if args.end_idx < 0 else min(len(all_items), args.end_idx)
    shard_items = list(enumerate(all_items))[args.start_idx:end_idx]

    print(
        f"[ExpA-v4-Blind-LME] GPU={args.gpu} shard=[{args.start_idx}:{end_idx}] ({len(shard_items)}/{len(all_items)}) "
        f"budgets={budgets} K={args.max_pinned_frames} max_frame={args.max_frame_tokens} cap={args.frame_cap_frac:.0%}",
        flush=True,
    )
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

    res_path = out_dir / "results.jsonl"
    all_rows: list[dict[str, Any]] = []
    boundary_rows: list[dict[str, Any]] = []
    cache_hits = 0
    total_evals = 0

    with res_path.open("w", encoding="utf-8") as fout:
        for local_k, (item_idx, item) in enumerate(shard_items, 1):
            ti0 = time.perf_counter()
            built = build_lme_with_spans(item, tokenizer, target_tokens=args.target_tokens)
            input_ids = built["input_ids"]
            sys_end = built["sys_end"]
            msg_spans = built["msg_spans"]
            ev_spans = built["ev_turn_spans"]
            oracle_sessions = built["oracle_session_spans"]
            T = len(input_ids)
            if not ev_spans or T - sys_end < 512:
                continue

            # Identify oracle sessions containing evidence turns for Ev+Hdr measurement
            ev_hdr_spans: list[tuple[int, int]] = []
            seen_os: set[int] = set()
            for es, _ee in ev_spans:
                for oi, (os0, oe0) in enumerate(oracle_sessions):
                    if os0 <= es < oe0 and oi not in seen_os:
                        seen_os.add(oi)
                        ev_hdr_spans.append((os0, min(oe0, os0 + 28)))
                        break

            cpu_kv, h_depths = prefill_full_kv_and_hidden(model, input_ids, depth_layers, chunk_size=2048)
            hist_h_mean = h_depths[:, sys_end:, :].astype(np.float32).mean(axis=1)

            q_date = item.get("question_date", "")
            q_text = f"[Current Date: {q_date}] {item['question']}" if q_date else item["question"]
            q_h_mean = extract_standalone_query_h(model, tokenizer, built["sys_content"], [q_text], depth_layers)

            u_turn = [(s, e) for (r, s, e) in msg_spans if r != "system" and e > s]
            u_47d, cut_rate_47d, _ = run_47d_segments(h_depths, msg_spans)
            u_cent, cut_rate_cent = run_online_centered_segments(h_depths, msg_spans)
            mean_len_cent = (T - sys_end) / max(1, len(u_cent))
            u_fix256 = build_fixed_spans(sys_end, T, 256)
            u_fixm = build_fixed_spans(sys_end, T, int(round(mean_len_cent)))
            u_rnd = build_random_msg_spans(msg_spans, cut_rate_cent, seed=42 + item_idx * 7)

            b_al: dict[str, dict[str, float]] = {}
            for bname, bspans in [
                ("47D_semseg", u_47d),
                ("Cent_semseg", u_cent),
                ("fixed_256", u_fix256),
                ("fixed_matched", u_fixm),
                ("random_matched", u_rnd),
            ]:
                b_al[bname] = compute_boundary_alignment(bspans, oracle_sessions, tol_tokens=8)
            boundary_rows.append(b_al)

            turn_scores = score_units_h_cent_aniso(u_turn, h_depths, hist_h_mean, q_h_mean)[0]
            seg47d_scores = score_units_h_cent_aniso(u_47d, h_depths, hist_h_mean, q_h_mean)[0]
            del h_depths

            seg_map_by_m = {
                "Fixed256_FramePin": (
                    build_seg_opening_turn_frames(u_turn, u_fix256, args.max_frame_tokens),
                    map_turns_to_segments(u_turn, u_fix256),
                ),
                "FixedMatched_FramePin": (
                    build_seg_opening_turn_frames(u_turn, u_fixm, args.max_frame_tokens),
                    map_turns_to_segments(u_turn, u_fixm),
                ),
                "RandomMatched_FramePin": (
                    build_seg_opening_turn_frames(u_turn, u_rnd, args.max_frame_tokens),
                    map_turns_to_segments(u_turn, u_rnd),
                ),
                "SemSeg47D_FramePin": (
                    build_seg_opening_turn_frames(u_turn, u_47d, args.max_frame_tokens),
                    map_turns_to_segments(u_turn, u_47d),
                ),
                "SemSegCent_FramePin": (
                    build_seg_opening_turn_frames(u_turn, u_cent, args.max_frame_tokens),
                    map_turns_to_segments(u_turn, u_cent),
                ),
                "OracleSession_FramePin": (
                    build_seg_opening_turn_frames(u_turn, oracle_sessions, args.max_frame_tokens),
                    map_turns_to_segments(u_turn, oracle_sessions),
                ),
            }

            gold = str(item["answer"])
            user_prompt = (
                f"[Current Date: {q_date}]\n"
                "Based on our previous chat sessions, answer the following question concisely "
                "and directly (a short phrase, name, number, or date; no unnecessary explanation).\n"
                f"Question: {item['question']} /no_think"
            )
            suffix_str = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            q_prompt_ids = tokenizer(suffix_str, add_special_tokens=False)["input_ids"]

            # Shared deterministic decode cache across all methods AND budgets for this item!
            pred_cache: dict[bytes, str] = {}
            budgets_rec: dict[str, dict[str, Any]] = {}

            for B in budgets:
                bk = str(B)
                budgets_rec[bk] = {}
                for mname in METHODS:
                    ftok = 0
                    if mname == "Full_KV":
                        keep_idx = None
                    elif mname == "StreamingLLM":
                        rec_s = max(sys_end, T - (B - sys_end))
                        keep_idx = np.concatenate([
                            np.arange(0, sys_end, dtype=np.int64),
                            np.arange(rec_s, T, dtype=np.int64),
                        ])
                    elif mname == "Flat_47D_WholeSeg":
                        keep_idx = select_flat_whole_units(
                            u_47d, seg47d_scores, sys_end, T, B, args.recent
                        )
                    elif mname == "Pure_Turn_NoFrame":
                        keep_idx, _, _, ftok = select_topk_intact_frame_needle(
                            u_turn, turn_scores, None, None,
                            sys_end, T, B, args.recent,
                            max_pinned_frames=0, frame_cap_frac=0.0,
                        )
                    else:
                        s_frames, t2s = seg_map_by_m[mname]
                        keep_idx, _, _, ftok = select_topk_intact_frame_needle(
                            u_turn, turn_scores, s_frames, t2s,
                            sys_end, T, B, args.recent,
                            max_pinned_frames=args.max_pinned_frames,
                            frame_cap_frac=args.frame_cap_frac,
                        )

                    if keep_idx is None:
                        ev_ok, hdr_ok, used_n = 1.0, 1.0, T
                        ckey = b"FULL"
                    else:
                        used_n = int(keep_idx.size)
                        mask = np.zeros(T, dtype=np.bool_)
                        mask[keep_idx] = True
                        ev_ok = 1.0 if all(mask[es:ee].all() for es, ee in ev_spans) else 0.0
                        hdr_ok = 1.0 if (
                            ev_ok > 0.5
                            and all(mask[hs:he].mean() >= 0.85 for hs, he in ev_hdr_spans)
                        ) else 0.0
                        ckey = keep_idx.tobytes()

                    total_evals += 1
                    if ckey in pred_cache:
                        raw_pred = pred_cache[ckey]
                        cache_hits += 1
                    else:
                        raw_pred = greedy_generate_from_sliced_kv(
                            model, tokenizer, cpu_kv, keep_idx, T, q_prompt_ids, max_new_tokens=args.max_new_tokens
                        )
                        pred_cache[ckey] = raw_pred

                    pred = strip_think(raw_pred)
                    f1, em, ct = token_f1(pred, gold)
                    budgets_rec[bk][mname] = {
                        "pred": pred,
                        "f1": round(f1 * 100.0, 2),
                        "em": round(em * 100.0, 2),
                        "contain": round(ct * 100.0, 2),
                        "ev_intact": round(ev_ok * 100.0, 1),
                        "ev_hdr": round(hdr_ok * 100.0, 1),
                        "used_tokens": used_n,
                        "frame_tokens": ftok,
                    }

            row = {
                "item_idx": item_idx,
                "question_id": item["question_id"],
                "question_type": item["question_type"],
                "question": item["question"],
                "gold": gold,
                "T": T,
                "num_sessions": built["num_sessions"],
                "boundary_alignment": b_al,
                "budgets": budgets_rec,
            }
            all_rows.append(row)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            del cpu_kv
            torch.cuda.empty_cache()

            if local_k % 10 == 0 or local_k == len(shard_items):
                b0 = str(budgets[0])
                p_m = np.mean([r["budgets"][b0]["Pure_Turn_NoFrame"]["f1"] for r in all_rows])
                c_m = np.mean([r["budgets"][b0]["SemSegCent_FramePin"]["f1"] for r in all_rows])
                d_m = np.mean([r["budgets"][b0]["SemSeg47D_FramePin"]["f1"] for r in all_rows])
                o_m = np.mean([r["budgets"][b0]["OracleSession_FramePin"]["f1"] for r in all_rows])
                print(
                    f"  [LME {local_k:3d}/{len(shard_items)}] item={item_idx} T={T} ({time.perf_counter()-ti0:4.1f}s/item, "
                    f"elap={time.perf_counter()-t0:5.0f}s) | B={b0}: Pure={p_m:4.1f} 47D={d_m:4.1f} Cent={c_m:4.1f} Ora={o_m:4.1f}",
                    flush=True,
                )

    meta = {
        "benchmark": f"ExpA_v4_Blind_LME_N{len(all_rows)}_K{args.max_pinned_frames}_cap{int(args.frame_cap_frac*100)}",
        "budgets": budgets,
        "start_idx": args.start_idx,
        "end_idx": end_idx,
        "target_tokens": args.target_tokens,
        "max_pinned_frames": args.max_pinned_frames,
        "max_frame_tokens": args.max_frame_tokens,
        "frame_cap_frac": args.frame_cap_frac,
        "cache_hits": cache_hits,
        "total_evals": total_evals,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    summary = summarize_lme_rows(all_rows, budgets, boundary_rows, meta)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_dir / 'summary.json'} in {time.perf_counter()-t0:.1f}s (cache_hits={cache_hits}/{total_evals})", flush=True)


if __name__ == "__main__":
    main()
