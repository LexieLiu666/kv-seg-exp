#!/usr/bin/env python3
"""Experiment A v4 (Blind Zero-Tuning): Top-K High-Confidence Intact Opening-Turn Frame-Needle Coupling on LoCoMo.

Design (strictly zero-tuned on unseen conversations `3,4,5,6,8,9`, N=300 QAs):
  - Fixes the distractor-frame bloat diagnosed on dev convs `[0,1,2,7]` at B=4096 (where
    unconditional `frame_cap_frac=0.30` pinned ~25 distractor opening turns, dropping EvInt by 2.5 pp).
  - Top-K High-Confidence Scope Pinning: co-pin the syntactically intact opening turn
    (`max_frame_tokens=96`) ONLY for the Top-K (`K=4` at B>=2048, `K=2` at B=1024) highest-ranked
    unique hit segments, capped at `frame_cap_frac=0.15` of recall budget.
  - Strict apples-to-apples across ALL 10 methods (zero omitted rows, identical turn router,
    identical exact token budget B, zero data leakage, deterministic keep_idx decode cache).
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
from gate_e2e_recall_gen import (
    extract_standalone_query_h,
    greedy_generate_from_sliced_kv,
    paired_bootstrap_p,
    prefill_full_kv_and_hidden,
)
from gate_recall_locomo10 import (
    LOCOMO_PATH,
    MODEL_PATH,
    build_fixed_spans,
    build_locomo_with_spans,
    build_random_msg_spans,
    run_47d_segments,
)
from native_segmenter import resolve_depth_layer_indices
from run_locomo_minisgl import CAT_NAMES, strip_think, token_f1


def select_topk_intact_frame_needle(
    turn_spans: list[tuple[int, int]],
    turn_scores_1d: np.ndarray,
    seg_frames: list[tuple[int, int]] | None,
    turn_to_seg: list[int] | None,
    sys_end: int,
    T: int,
    budget: int,
    recent_tokens: int,
    max_pinned_frames: int = 4,
    frame_cap_frac: float = 0.15,
) -> tuple[np.ndarray, int, int, int]:
    """Select fine-grained turns + Top-K intact segment opening-turn frames within exact budget B.

    Returns (keep_idx, num_pinned_segs, turns_selected, frame_tokens_spent).
    """
    rec_start = max(sys_end, T - recent_tokens)
    kept = np.zeros(T, dtype=np.bool_)
    kept[:sys_end] = True
    kept[rec_start:T] = True
    recall_budget = max(0, budget - int(kept.sum()))
    rem = recall_budget
    frame_budget_rem = (
        int(round(frame_cap_frac * recall_budget))
        if (seg_frames is not None and max_pinned_frames > 0)
        else 0
    )

    order = np.argsort(-turn_scores_1d)
    pinned_segs: set[int] = set()
    turns_selected = 0
    frame_tokens_spent = 0

    for ti_raw in order:
        if rem <= 0:
            break
        ti = int(ti_raw)
        ts, te = turn_spans[ti]
        cs = max(sys_end, ts)
        ce = min(rec_start, te)
        if ce <= cs:
            continue

        turn_new = np.zeros(T, dtype=np.bool_)
        turn_new[cs:ce] = True
        turn_new &= ~kept
        turn_need = int(turn_new.sum())

        seg_id: int | None = None
        frame_new = np.zeros(T, dtype=np.bool_)
        frame_need = 0
        if (
            seg_frames is not None
            and turn_to_seg is not None
            and frame_budget_rem > 0
            and len(pinned_segs) < max_pinned_frames
        ):
            cand_seg = turn_to_seg[ti]
            if cand_seg not in pinned_segs:
                fs0, fe0 = seg_frames[cand_seg]
                fs = max(sys_end, fs0)
                fe = min(rec_start, fe0)
                if fe > fs:
                    frame_new[fs:fe] = True
                    frame_new &= ~kept
                    frame_new &= ~turn_new
                    frame_need = int(frame_new.sum())
                    if frame_need <= frame_budget_rem:
                        seg_id = cand_seg
                    else:
                        frame_new[:] = False
                        frame_need = 0

        total_need = turn_need + frame_need
        if total_need == 0:
            if seg_id is not None:
                pinned_segs.add(seg_id)
            turns_selected += 1
            continue

        if total_need <= rem:
            kept |= turn_new
            if frame_need > 0:
                kept |= frame_new
                frame_budget_rem -= frame_need
                frame_tokens_spent += frame_need
            if seg_id is not None:
                pinned_segs.add(seg_id)
            rem -= total_need
            turns_selected += 1
        elif turn_need <= rem:
            kept |= turn_new
            rem -= turn_need
            turns_selected += 1
        else:
            if rem >= 32:
                continue
            cand_pos = np.flatnonzero(turn_new)
            kept[cand_pos[:rem]] = True
            rem = 0
            break

    keep_idx = np.flatnonzero(kept).astype(np.int64)
    assert keep_idx.size <= budget, f"Budget violated: {keep_idx.size} > {budget}"
    return keep_idx, len(pinned_segs), turns_selected, frame_tokens_spent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="1")
    ap.add_argument("--conv-indices", type=str, default="3,4,5,6,8,9")
    ap.add_argument("--qa-per-conv", type=int, default=50)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--recent", type=int, default=128)
    ap.add_argument("--max-frame-tokens", type=int, default=96)
    ap.add_argument("--max-pinned-frames", type=int, default=4)
    ap.add_argument("--frame-cap-frac", type=float, default=0.15)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(
        f"[ExpA-v4-Blind-LoCoMo] GPU={args.gpu} convs={args.conv_indices} qa/conv={args.qa_per_conv} "
        f"B={args.budget} K={args.max_pinned_frames} max_frame={args.max_frame_tokens} cap={args.frame_cap_frac:.0%}",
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

    loco = json.loads(LOCOMO_PATH.read_text(encoding="utf-8"))
    conv_idxs = [int(x) for x in args.conv_indices.split(",") if x.strip()]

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

    f1_by_m: dict[str, list[float]] = defaultdict(list)
    em_by_m: dict[str, list[float]] = defaultdict(list)
    ct_by_m: dict[str, list[float]] = defaultdict(list)
    ev_cov_by_m: dict[str, list[float]] = defaultdict(list)
    ev_hdr_by_m: dict[str, list[float]] = defaultdict(list)
    tok_used_by_m: dict[str, list[int]] = defaultdict(list)
    ftok_by_m: dict[str, list[int]] = defaultdict(list)
    cat_list: list[int] = []
    all_rows: list[dict[str, Any]] = []
    boundary_audit: dict[str, list[dict[str, float]]] = defaultdict(list)
    cache_hits = 0
    total_evals = 0

    for ci in conv_idxs:
        tc = time.perf_counter()
        item = loco[ci]
        sid = item["sample_id"]
        built = build_locomo_with_spans(item, tokenizer)
        input_ids = built["input_ids"]
        sys_end = built["sys_end"]
        msg_spans = built["msg_spans"]
        dia_spans = built["dia_spans"]
        oracle_sessions = built["oracle_session_spans"]
        T = len(input_ids)

        sess_hdr_spans: dict[int, tuple[int, int]] = {}
        for did, sp in dia_spans.items():
            if did.startswith("D") and ":" in did:
                try:
                    sn, tn = int(did[1:].split(":")[0]), int(did[1:].split(":")[1])
                    if tn == 1:
                        sess_hdr_spans[sn] = sp
                except Exception:
                    pass

        valid_qas = []
        for qi, q in enumerate(item["qa"]):
            cat = int(q.get("category", 0))
            if cat == 5:
                continue
            raw_evs = []
            for e in q.get("evidence", []):
                for part in str(e).replace(",", ";").split(";"):
                    p = part.strip()
                    if p:
                        raw_evs.append(p)
            spans = [dia_spans[p] for p in raw_evs if p in dia_spans]
            if not raw_evs or len(spans) != len(raw_evs):
                continue
            ev_sess = []
            for p in raw_evs:
                if p.startswith("D") and ":" in p:
                    try:
                        ev_sess.append(int(p[1:].split(":")[0]))
                    except Exception:
                        pass
            valid_qas.append((qi, q, spans, sorted(set(ev_sess))))

        if len(valid_qas) > args.qa_per_conv:
            idxs = np.linspace(0, len(valid_qas) - 1, args.qa_per_conv, dtype=int)
            selected_qas = [valid_qas[int(k)] for k in idxs]
        else:
            selected_qas = valid_qas

        print(f"\n[LoCoMo-Blind] Conv {ci} ({sid}, T={T}, sessions={len(oracle_sessions)}, QAs={len(selected_qas)}): prefilling...", flush=True)
        cpu_kv, h_depths = prefill_full_kv_and_hidden(model, input_ids, depth_layers, chunk_size=2048)
        hist_h_mean = h_depths[:, sys_end:, :].astype(np.float32).mean(axis=1)

        q_texts = [q["question"] for _, q, _, _ in selected_qas]
        q_h_mean = extract_standalone_query_h(model, tokenizer, built["sys_content"], q_texts, depth_layers)

        u_turn = [(s, e) for (r, s, e) in msg_spans if r != "system" and e > s]
        u_47d, cut_rate_47d, _ = run_47d_segments(h_depths, msg_spans)
        u_cent, cut_rate_cent = run_online_centered_segments(h_depths, msg_spans)
        mean_len_cent = (T - sys_end) / max(1, len(u_cent))
        u_fix256 = build_fixed_spans(sys_end, T, 256)
        u_fixm = build_fixed_spans(sys_end, T, int(round(mean_len_cent)))
        u_rnd = build_random_msg_spans(msg_spans, cut_rate_cent, seed=42 + ci)

        for bname, bspans in [
            ("47D_semseg", u_47d),
            ("Cent_semseg", u_cent),
            ("fixed_256", u_fix256),
            ("fixed_matched", u_fixm),
            ("random_matched", u_rnd),
        ]:
            al = compute_boundary_alignment(bspans, oracle_sessions, tol_tokens=8)
            boundary_audit[bname].append(al)

        turn_scores = score_units_h_cent_aniso(u_turn, h_depths, hist_h_mean, q_h_mean)
        seg47d_scores = score_units_h_cent_aniso(u_47d, h_depths, hist_h_mean, q_h_mean)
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

        for local_i, (qi, q, ev_spans, ev_sess) in enumerate(selected_qas):
            cat = int(q["category"])
            cat_list.append(cat)
            gold = str(q.get("answer", ""))
            user_prompt = (
                "Based on the conversation above, answer the following question concisely "
                "(a short phrase, date, or entity, no extra explanation).\n"
                f"Question: {q['question']} /no_think"
            )
            suffix_str = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            q_prompt_ids = tokenizer(suffix_str, add_special_tokens=False)["input_ids"]

            row_rec: dict[str, Any] = {
                "conv_idx": ci,
                "sample_id": sid,
                "qa_idx": qi,
                "category": cat,
                "cat_name": CAT_NAMES.get(cat, str(cat)),
                "question": q["question"],
                "gold": gold,
                "preds": {},
                "f1": {},
            }

            pred_cache: dict[bytes, str] = {}
            for mname in METHODS:
                ftok = 0
                if mname == "Full_KV":
                    keep_idx = None
                elif mname == "StreamingLLM":
                    rec_s = max(sys_end, T - (args.budget - sys_end))
                    keep_idx = np.concatenate([
                        np.arange(0, sys_end, dtype=np.int64),
                        np.arange(rec_s, T, dtype=np.int64),
                    ])
                elif mname == "Flat_47D_WholeSeg":
                    keep_idx = select_flat_whole_units(
                        u_47d, seg47d_scores[local_i], sys_end, T, args.budget, args.recent
                    )
                elif mname == "Pure_Turn_NoFrame":
                    keep_idx, _, _, ftok = select_topk_intact_frame_needle(
                        u_turn, turn_scores[local_i], None, None,
                        sys_end, T, args.budget, args.recent,
                        max_pinned_frames=0, frame_cap_frac=0.0,
                    )
                else:
                    s_frames, t2s = seg_map_by_m[mname]
                    keep_idx, _, _, ftok = select_topk_intact_frame_needle(
                        u_turn, turn_scores[local_i], s_frames, t2s,
                        sys_end, T, args.budget, args.recent,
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
                    hdr_spans = [sess_hdr_spans[sn] for sn in ev_sess if sn in sess_hdr_spans]
                    hdr_ok = 1.0 if (
                        ev_ok > 0.5
                        and all(mask[hs : min(he, hs + 28)].mean() >= 0.85 for hs, he in hdr_spans)
                    ) else 0.0
                    ckey = keep_idx.tobytes()

                total_evals += 1
                if ckey in pred_cache:
                    raw_pred = pred_cache[ckey]
                    cache_hits += 1
                else:
                    raw_pred = greedy_generate_from_sliced_kv(
                        model, tokenizer, cpu_kv, keep_idx, T, q_prompt_ids, max_new_tokens=48
                    )
                    pred_cache[ckey] = raw_pred

                pred = strip_think(raw_pred)
                f1, em, ct = token_f1(pred, gold)
                f1_by_m[mname].append(f1 * 100.0)
                em_by_m[mname].append(em * 100.0)
                ct_by_m[mname].append(ct * 100.0)
                ev_cov_by_m[mname].append(ev_ok * 100.0)
                ev_hdr_by_m[mname].append(hdr_ok * 100.0)
                tok_used_by_m[mname].append(used_n)
                ftok_by_m[mname].append(ftok)
                row_rec["preds"][mname] = pred
                row_rec["f1"][mname] = round(f1 * 100.0, 2)

            all_rows.append(row_rec)
            if (local_i + 1) % 25 == 0 or (local_i + 1) == len(selected_qas):
                print(
                    f"  [{sid}] {local_i+1:2d}/{len(selected_qas)} ({time.perf_counter()-tc:5.1f}s) | "
                    f"Pure={np.mean(f1_by_m['Pure_Turn_NoFrame']):4.1f} FixM={np.mean(f1_by_m['FixedMatched_FramePin']):4.1f} "
                    f"Rnd={np.mean(f1_by_m['RandomMatched_FramePin']):4.1f} 47D={np.mean(f1_by_m['SemSeg47D_FramePin']):4.1f} "
                    f"Cent={np.mean(f1_by_m['SemSegCent_FramePin']):4.1f} Ora={np.mean(f1_by_m['OracleSession_FramePin']):4.1f}",
                    flush=True,
                )

        del cpu_kv
        torch.cuda.empty_cache()

    N_tot = len(cat_list)
    cats_arr = np.array(cat_list, dtype=np.int64)
    temp_m = cats_arr == 2
    mh_m = cats_arr == 1
    sh_m = cats_arr == 4
    od_m = cats_arr == 3

    summary: dict[str, Any] = {
        "benchmark": f"ExpA_v4_Blind_LoCoMo_N{N_tot}_B{args.budget}_K{args.max_pinned_frames}_cap{int(args.frame_cap_frac*100)}",
        "conv_indices": conv_idxs,
        "num_qas": N_tot,
        "budget": args.budget,
        "max_pinned_frames": args.max_pinned_frames,
        "max_frame_tokens": args.max_frame_tokens,
        "frame_cap_frac": args.frame_cap_frac,
        "cache_hits": cache_hits,
        "total_evals": total_evals,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "category_counts": {
            "multi_hop": int(mh_m.sum()),
            "temporal": int(temp_m.sum()),
            "open_domain": int(od_m.sum()),
            "single_hop": int(sh_m.sum()),
        },
        "boundary_alignment": {
            bname: {
                "mean_precision_pct": round(float(np.mean([x["precision"] for x in lst])), 2),
                "mean_recall_pct": round(float(np.mean([x["recall"] for x in lst])), 2),
                "mean_f1_pct": round(float(np.mean([x["f1"] for x in lst])), 2),
                "total_gold_hits": int(sum(x["gold_hits"] for x in lst)),
                "total_gold_n": int(sum(x["gold_n"] for x in lst)),
            }
            for bname, lst in boundary_audit.items()
        },
        "methods": {},
        "significance_cent_vs": {},
        "significance_47d_vs": {},
    }

    print(
        f"\n================ EXP A v4 BLIND LOCOMO (N={N_tot}, B={args.budget}, K={args.max_pinned_frames}, cap={args.frame_cap_frac:.0%}) ================"
    )
    print(
        f"  {'Method':23s} | {'F1%':6s} | {'EM%':5s} | {'EvInt%':6s} | {'Ev+Hdr%':7s} | "
        f"{'TempF1':6s} | {'MHF1':6s} | {'SHF1':6s} | {'FTok':5s}"
    )
    for m in METHODS:
        f1a = np.array(f1_by_m[m], dtype=np.float64)
        ema = np.array(em_by_m[m], dtype=np.float64)
        eva = np.array(ev_cov_by_m[m], dtype=np.float64)
        hda = np.array(ev_hdr_by_m[m], dtype=np.float64)
        temp_f1 = float(f1a[temp_m].mean()) if temp_m.any() else 0.0
        temp_em = float(ema[temp_m].mean()) if temp_m.any() else 0.0
        mh_f1 = float(f1a[mh_m].mean()) if mh_m.any() else 0.0
        sh_f1 = float(f1a[sh_m].mean()) if sh_m.any() else 0.0
        od_f1 = float(f1a[od_m].mean()) if od_m.any() else 0.0
        mean_ftok = float(np.mean(ftok_by_m[m]))
        summary["methods"][m] = {
            "f1_pct": round(float(f1a.mean()), 2),
            "em_pct": round(float(ema.mean()), 2),
            "contain_pct": round(float(np.mean(ct_by_m[m])), 2),
            "ev_intact_pct": round(float(eva.mean()), 2),
            "ev_plus_hdr_pct": round(float(hda.mean()), 2),
            "temporal_f1": round(temp_f1, 2),
            "temporal_em": round(temp_em, 2),
            "multi_hop_f1": round(mh_f1, 2),
            "single_hop_f1": round(sh_f1, 2),
            "open_domain_f1": round(od_f1, 2),
            "mean_tokens": round(float(np.mean(tok_used_by_m[m])), 1),
            "mean_frame_tokens": round(mean_ftok, 1),
        }
        print(
            f"  {m:23s} | {f1a.mean():5.2f}% | {ema.mean():4.1f}% | {eva.mean():5.1f}% | "
            f"{hda.mean():6.1f}% | {temp_f1:5.2f}% | {mh_f1:5.2f}% | {sh_f1:5.2f}% | {mean_ftok:5.1f}"
        )

    for anchor_key, out_key in [("SemSegCent_FramePin", "significance_cent_vs"), ("SemSeg47D_FramePin", "significance_47d_vs")]:
        print(f"\n--- Paired Bootstrap: {anchor_key} vs ALL ---")
        aa = np.array(f1_by_m[anchor_key], dtype=np.float64)
        for cmp_m in METHODS:
            if cmp_m == anchor_key:
                continue
            b = np.array(f1_by_m[cmp_m], dtype=np.float64)
            diff = float((aa - b).mean())
            pv = paired_bootstrap_p(aa, b)
            tdiff = float((aa[temp_m] - b[temp_m]).mean()) if temp_m.any() else 0.0
            tpv = paired_bootstrap_p(aa[temp_m], b[temp_m]) if temp_m.any() else 1.0
            summary[out_key][cmp_m] = {
                "all_diff_pp": round(diff, 2),
                "all_p": round(pv, 5),
                "temp_diff_pp": round(tdiff, 2),
                "temp_p": round(tpv, 5),
            }
            print(f"  vs {cmp_m:22s}: ALL={diff:+6.2f} pp (p={pv:.4f}) | TEMP={tdiff:+6.2f} pp (p={tpv:.4f})")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[DONE] Saved {out_dir / 'summary.json'} in {time.perf_counter()-t0:.1f}s (cache_hits={cache_hits}/{total_evals})", flush=True)


if __name__ == "__main__":
    main()
