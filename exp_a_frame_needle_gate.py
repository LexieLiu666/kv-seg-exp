#!/usr/bin/env python3
"""Experiment A (Gate A): Contextual Frame-Needle Coupling on LoCoMo10 (N=200 QAs).

Tests the core hypothesis of Boundary-Scoped Frame-Needle Coupling:
  - Old flat whole-segment selection (`Flat_47D_WholeSeg`) suffers from the Granularity-Packing
    Paradox (each ~650-token segment consumes too much budget).
  - Pure fine-grained selection (`Pure_Turn_NoFrame`) achieves high packing density, but strips
    away the episode's Contextual Frame (e.g., `[Session 5 | 8 May 2023]` date/topic header),
    causing temporal and multi-hop de-contextualization errors.
  - Contextual Frame-Needle Coupling selects fine-grained needle turns using an IDENTICAL
    zero-leakage router, and whenever a needle inside segment S_m is selected, automatically
    co-pins the segment's H-token Frame Header `F_m = [S_m.start, S_m.start + H)` within the
    EXACT same total token budget B (100% strict byte/token parity).

Controlled boundary comparison (ONLY the boundary partition changes):
  1. `Full_KV`                 : Full lossless KV cache (upper bound)
  2. `StreamingLLM`            : System + recent tokens (recency lower bound)
  3. `Flat_47D_WholeSeg`       : Old whole-segment paradigm (demonstrates Packing Paradox)
  4. `Pure_Turn_NoFrame`       : Fine-grained turn selection, NO frame co-pinning
  5. `Fixed256_FramePin`       : Fine-grained turn + H-tok frame of fixed-256 block
  6. `FixedMatched_FramePin`   : Fine-grained turn + H-tok frame of mean-matched fixed block
  7. `RandomMatched_FramePin`  : Fine-grained turn + H-tok frame of cut-rate-matched random seg
  8. `SemSeg47D_FramePin`      : OURS — fine-grained turn + H-tok frame of frozen 47D boundary
  9. `OracleSession_FramePin`  : Upper bound — fine-grained turn + H-tok frame of gold session

Zero data leakage: every question is encoded STANDALONE (zero access to history).
Zero unfair confounds: identical turn scoring, identical H, identical exact budget B.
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
    l2_norm_rows,
    run_47d_segments,
)
from native_segmenter import resolve_depth_layer_indices
from run_locomo_minisgl import CAT_NAMES, strip_think, token_f1


def score_units_h_cent_aniso(
    units: list[tuple[int, int]],
    h_depths: np.ndarray,      # [3, T, H] fp16
    hist_h_mean: np.ndarray,   # [3, H] fp32
    q_h_mean: np.ndarray,      # [Nq, 3, H] fp32
) -> np.ndarray:
    """Strictly causal zero-training anisotropy-centered 3-depth cosine score [Nq, U]."""
    D, _, H = h_depths.shape
    Nq = q_h_mean.shape[0]
    U = len(units)
    u_h = np.empty((U, D, H), dtype=np.float32)
    for ui, (s, e) in enumerate(units):
        u_h[ui] = h_depths[:, s:e, :].astype(np.float32).mean(axis=1)
    scores = np.zeros((Nq, U), dtype=np.float32)
    for d in range(D):
        mu = hist_h_mean[d][None, :]
        uh_c = l2_norm_rows(u_h[:, d, :] - mu)
        qh_c = l2_norm_rows(q_h_mean[:, d, :] - mu)
        scores += qh_c @ uh_c.T
    scores /= D
    return scores


def map_turns_to_segments(
    turn_spans: list[tuple[int, int]],
    seg_spans: list[tuple[int, int]],
) -> list[int]:
    """Map each fine-grained turn to the segment containing its start token."""
    seg_starts = np.array([s for s, _ in seg_spans], dtype=np.int64)
    mapping: list[int] = []
    for ts, _te in turn_spans:
        idx = int(np.searchsorted(seg_starts, ts, side="right")) - 1
        idx = max(0, min(len(seg_spans) - 1, idx))
        mapping.append(idx)
    return mapping


def compute_boundary_alignment(
    seg_spans: list[tuple[int, int]],
    oracle_sessions: list[tuple[int, int]],
    tol_tokens: int = 8,
) -> dict[str, float]:
    """Measure how accurately segment starts align with true human session starts."""
    # Exclude the very first boundary (sys_end) which every partition trivially shares
    pred_starts = [s for s, _ in seg_spans[1:]]
    gold_starts = [s for s, _ in oracle_sessions[1:]]
    if not gold_starts:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "hits": 0, "pred_n": len(pred_starts), "gold_n": 0}
    gold_hits = 0
    for g in gold_starts:
        if any(abs(p - g) <= tol_tokens for p in pred_starts):
            gold_hits += 1
    pred_hits = 0
    for p in pred_starts:
        if any(abs(p - g) <= tol_tokens for g in gold_starts):
            pred_hits += 1
    prec = pred_hits / max(1, len(pred_starts))
    rec = gold_hits / max(1, len(gold_starts))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
        "gold_hits": gold_hits,
        "pred_n": len(pred_starts),
        "gold_n": len(gold_starts),
    }


def select_flat_whole_units(
    units: list[tuple[int, int]],
    scores_1d: np.ndarray,
    sys_end: int,
    T: int,
    budget: int,
    recent_tokens: int,
) -> np.ndarray:
    """Old flat all-or-nothing unit selection within exact budget B."""
    rec_start = max(sys_end, T - recent_tokens)
    kept = np.zeros(T, dtype=np.bool_)
    kept[:sys_end] = True
    kept[rec_start:T] = True
    rem = max(0, budget - int(kept.sum()))

    order = np.argsort(-scores_1d)
    for ui in order:
        if rem <= 0:
            break
        us, ue = units[int(ui)]
        cs = max(sys_end, us)
        ce = min(rec_start, ue)
        if ce <= cs:
            continue
        new_pos = np.flatnonzero(~kept[cs:ce]) + cs
        if new_pos.size == 0:
            continue
        if new_pos.size <= rem:
            kept[new_pos] = True
            rem -= int(new_pos.size)
        else:
            kept[new_pos[:rem]] = True
            rem = 0
    return np.flatnonzero(kept).astype(np.int64)


def select_frame_needle_coupled(
    turn_spans: list[tuple[int, int]],
    turn_scores_1d: np.ndarray,
    seg_spans: list[tuple[int, int]] | None,
    turn_to_seg: list[int] | None,
    sys_end: int,
    T: int,
    budget: int,
    recent_tokens: int,
    frame_tokens: int,
) -> tuple[np.ndarray, int, int]:
    """Contextual Frame-Needle Coupling under STRICT exact token budget B.

    Selects fine-grained turns in descending score order. Whenever a turn inside
    segment `seg_id` is selected (and `seg_spans is not None`), automatically
    co-pins the segment's contextual frame `[seg_start, min(seg_end, seg_start + frame_tokens))`
    so the needle never loses its temporal/task scope header. Both frame tokens
    and needle tokens are charged against the exact same budget B.

    Returns: (sorted_keep_indices, num_frames_pinned, num_turns_selected)
    """
    rec_start = max(sys_end, T - recent_tokens)
    kept = np.zeros(T, dtype=np.bool_)
    kept[:sys_end] = True
    kept[rec_start:T] = True
    rem = max(0, budget - int(kept.sum()))

    order = np.argsort(-turn_scores_1d)
    pinned_segs: set[int] = set()
    turns_selected = 0

    for ti_raw in order:
        if rem <= 0:
            break
        ti = int(ti_raw)
        ts, te = turn_spans[ti]
        cs = max(sys_end, ts)
        ce = min(rec_start, te)
        if ce <= cs:
            continue

        # Collect net new tokens from turn + (optional) unpinned segment frame
        add_spans: list[tuple[int, int]] = []
        seg_id: int | None = None
        if seg_spans is not None and turn_to_seg is not None and frame_tokens > 0:
            seg_id = turn_to_seg[ti]
            if seg_id not in pinned_segs:
                ss, se = seg_spans[seg_id]
                fs = max(sys_end, ss)
                fe = min(rec_start, se, ss + frame_tokens)
                if fe > fs:
                    add_spans.append((fs, fe))
        add_spans.append((cs, ce))

        # Exact unique unkept token positions required for this coupled addition
        new_mask = np.zeros(T, dtype=np.bool_)
        for a0, a1 in add_spans:
            new_mask[a0:a1] = True
        new_mask &= ~kept
        need = int(new_mask.sum())
        if need == 0:
            if seg_id is not None:
                pinned_segs.add(seg_id)
            turns_selected += 1
            continue

        if need <= rem:
            kept |= new_mask
            rem -= need
            if seg_id is not None:
                pinned_segs.add(seg_id)
            turns_selected += 1
        else:
            # If the turn+frame doesn't fit completely, check if turn alone fits when frame already pinned,
            # or try subsequent shorter turns; at the very end pack remaining slots cleanly.
            if rem >= 32:
                continue
            # Tiny leftover budget (<32 tok): fill remaining slots from this top turn and stop
            cand_pos = np.flatnonzero(new_mask)
            kept[cand_pos[:rem]] = True
            rem = 0
            break

    keep_idx = np.flatnonzero(kept).astype(np.int64)
    assert keep_idx.size <= budget, f"Budget violated: {keep_idx.size} > {budget}"
    return keep_idx, len(pinned_segs), turns_selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="1")
    ap.add_argument("--conv-indices", type=str, default="0,1,2,7")
    ap.add_argument("--qa-per-conv", type=int, default=50)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--recent", type=int, default=128)
    ap.add_argument("--frame-tokens", type=int, default=32)
    ap.add_argument("--out", type=str, default="/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/exp_a_frame_needle_b2048")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(
        f"[ExpA-FrameNeedle] Loading Qwen3-8B on GPU {args.gpu} | "
        f"B={args.budget} recent={args.recent} frame_H={args.frame_tokens}",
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
        "OracleSession_FramePin",
    ]

    f1_by_m: dict[str, list[float]] = defaultdict(list)
    em_by_m: dict[str, list[float]] = defaultdict(list)
    ct_by_m: dict[str, list[float]] = defaultdict(list)
    ev_cov_by_m: dict[str, list[float]] = defaultdict(list)
    ev_hdr_by_m: dict[str, list[float]] = defaultdict(list)
    tok_used_by_m: dict[str, list[int]] = defaultdict(list)
    cat_list: list[int] = []
    all_rows: list[dict[str, Any]] = []
    boundary_audit: dict[str, list[dict[str, float]]] = defaultdict(list)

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

        # Locate each session's header token span (first turn of each session)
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

        print(
            f"\n[ExpA] Conv {sid} (T={T}, sessions={len(oracle_sessions)}, QAs={len(selected_qas)}): prefilling full KV...",
            flush=True,
        )
        cpu_kv, h_depths = prefill_full_kv_and_hidden(model, input_ids, depth_layers, chunk_size=2048)
        hist_h_mean = h_depths[:, sys_end:, :].astype(np.float32).mean(axis=1)

        q_texts = [q["question"] for _, q, _, _ in selected_qas]
        q_h_mean = extract_standalone_query_h(model, tokenizer, built["sys_content"], q_texts, depth_layers)

        # Build fine-grained turns + all coarse boundary partitions
        u_turn = [(s, e) for (r, s, e) in msg_spans if r != "system" and e > s]
        u_47d, cut_rate_47d, _ = run_47d_segments(h_depths, msg_spans)
        mean_len_47d = (T - sys_end) / max(1, len(u_47d))
        u_fix256 = build_fixed_spans(sys_end, T, 256)
        u_fixm = build_fixed_spans(sys_end, T, int(round(mean_len_47d)))
        u_rnd = build_random_msg_spans(msg_spans, cut_rate_47d, seed=42 + ci)

        # Audit boundary alignment against true human session starts!
        for bname, bspans in [
            ("47D_semseg", u_47d),
            ("fixed_256", u_fix256),
            ("fixed_matched", u_fixm),
            ("random_matched", u_rnd),
        ]:
            al = compute_boundary_alignment(bspans, oracle_sessions, tol_tokens=8)
            boundary_audit[bname].append(al)
            print(
                f"  [BoundaryAlign {sid}] {bname:15s}: units={len(bspans):3d} | "
                f"SessionBoundary Prec={al['precision']:5.1f}% Rec={al['recall']:5.1f}% F1={al['f1']:5.1f}% "
                f"({al['gold_hits']}/{al['gold_n']})",
                flush=True,
            )

        # Identical zero-leakage turn router for ALL FramePin & Pure_Turn methods
        turn_scores = score_units_h_cent_aniso(u_turn, h_depths, hist_h_mean, q_h_mean)  # [Nq, N_turn]
        seg47d_scores = score_units_h_cent_aniso(u_47d, h_depths, hist_h_mean, q_h_mean)
        del h_depths

        seg_map_by_m = {
            "Fixed256_FramePin": (u_fix256, map_turns_to_segments(u_turn, u_fix256)),
            "FixedMatched_FramePin": (u_fixm, map_turns_to_segments(u_turn, u_fixm)),
            "RandomMatched_FramePin": (u_rnd, map_turns_to_segments(u_turn, u_rnd)),
            "SemSeg47D_FramePin": (u_47d, map_turns_to_segments(u_turn, u_47d)),
            "OracleSession_FramePin": (oracle_sessions, map_turns_to_segments(u_turn, oracle_sessions)),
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
                "sample_id": sid,
                "qa_idx": qi,
                "category": cat,
                "cat_name": CAT_NAMES.get(cat, str(cat)),
                "question": q["question"],
                "gold": gold,
                "preds": {},
                "f1": {},
                "ev_hdr": {},
            }

            for mname in METHODS:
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
                    keep_idx, _, _ = select_frame_needle_coupled(
                        u_turn, turn_scores[local_i], None, None,
                        sys_end, T, args.budget, args.recent, frame_tokens=0,
                    )
                else:
                    s_spans, t2s = seg_map_by_m[mname]
                    keep_idx, _, _ = select_frame_needle_coupled(
                        u_turn, turn_scores[local_i], s_spans, t2s,
                        sys_end, T, args.budget, args.recent, frame_tokens=args.frame_tokens,
                    )

                if keep_idx is None:
                    ev_ok = 1.0
                    hdr_ok = 1.0
                    used_n = T
                else:
                    used_n = int(keep_idx.size)
                    mask = np.zeros(T, dtype=np.bool_)
                    mask[keep_idx] = True
                    ev_ok = 1.0 if all(mask[es:ee].all() for es, ee in ev_spans) else 0.0
                    hdr_spans = [sess_hdr_spans[sn] for sn in ev_sess if sn in sess_hdr_spans]
                    # Check whether the first 24 tokens (which carry `[Session X | Date]`) of each evidence session are retained!
                    hdr_ok = 1.0 if (
                        ev_ok > 0.5
                        and all(mask[hs : min(he, hs + 24)].mean() >= 0.75 for hs, he in hdr_spans)
                    ) else 0.0

                raw_pred = greedy_generate_from_sliced_kv(
                    model, tokenizer, cpu_kv, keep_idx, T, q_prompt_ids, max_new_tokens=48
                )
                pred = strip_think(raw_pred)
                f1, em, ct = token_f1(pred, gold)

                f1_by_m[mname].append(f1 * 100.0)
                em_by_m[mname].append(em * 100.0)
                ct_by_m[mname].append(ct * 100.0)
                ev_cov_by_m[mname].append(ev_ok * 100.0)
                ev_hdr_by_m[mname].append(hdr_ok * 100.0)
                tok_used_by_m[mname].append(used_n)
                row_rec["preds"][mname] = pred
                row_rec["f1"][mname] = round(f1 * 100.0, 2)
                row_rec["ev_hdr"][mname] = bool(hdr_ok > 0.5)

            all_rows.append(row_rec)
            if (local_i + 1) % 25 == 0 or (local_i + 1) == len(selected_qas):
                print(
                    f"  [{sid}] {local_i+1:2d}/{len(selected_qas)} ({time.perf_counter()-tc:5.1f}s) | "
                    f"Cum F1: Full={np.mean(f1_by_m['Full_KV']):4.1f} Flat47={np.mean(f1_by_m['Flat_47D_WholeSeg']):4.1f} "
                    f"PureTurn={np.mean(f1_by_m['Pure_Turn_NoFrame']):4.1f} Fix256F={np.mean(f1_by_m['Fixed256_FramePin']):4.1f} "
                    f"RndF={np.mean(f1_by_m['RandomMatched_FramePin']):4.1f} "
                    f"47D_F={np.mean(f1_by_m['SemSeg47D_FramePin']):4.1f} OraF={np.mean(f1_by_m['OracleSession_FramePin']):4.1f}",
                    flush=True,
                )

        del cpu_kv
        torch.cuda.empty_cache()

    N_tot = len(cat_list)
    cats_arr = np.array(cat_list, dtype=np.int64)
    summary: dict[str, Any] = {
        "benchmark": f"ExpA_FrameNeedle_LoCoMo_N{N_tot}_B{args.budget}_H{args.frame_tokens}",
        "num_qas": N_tot,
        "budget": args.budget,
        "recent": args.recent,
        "frame_tokens": args.frame_tokens,
        "wall_sec": round(time.perf_counter() - t0, 1),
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
        "significance_47d_frame_vs": {},
        "significance_47d_frame_temporal_vs": {},
    }

    print(f"\n================ EXP A: CONTEXTUAL FRAME-NEEDLE COUPLING (N={N_tot}, B={args.budget}, H={args.frame_tokens}) ================")
    print(f"  {'Method':23s} | {'F1%':6s} | {'EM%':5s} | {'EvInt%':6s} | {'Ev+Hdr%':7s} | {'TempF1':6s} | {'TempEM':6s} | {'MHF1':6s} | {'SHF1':6s} | {'MeanTok':7s}")
    for m in METHODS:
        f1a = np.array(f1_by_m[m], dtype=np.float64)
        ema = np.array(em_by_m[m], dtype=np.float64)
        cta = np.array(ct_by_m[m], dtype=np.float64)
        eva = np.array(ev_cov_by_m[m], dtype=np.float64)
        hda = np.array(ev_hdr_by_m[m], dtype=np.float64)
        tka = np.array(tok_used_by_m[m], dtype=np.float64)
        temp_m = cats_arr == 2
        mh_m = cats_arr == 1
        sh_m = cats_arr == 4
        temp_f1 = float(f1a[temp_m].mean()) if temp_m.any() else 0.0
        temp_em = float(ema[temp_m].mean()) if temp_m.any() else 0.0
        mh_f1 = float(f1a[mh_m].mean()) if mh_m.any() else 0.0
        sh_f1 = float(f1a[sh_m].mean()) if sh_m.any() else 0.0
        summary["methods"][m] = {
            "f1_pct": round(float(f1a.mean()), 2),
            "em_pct": round(float(ema.mean()), 2),
            "contain_pct": round(float(cta.mean()), 2),
            "ev_intact_pct": round(float(eva.mean()), 2),
            "ev_plus_hdr_pct": round(float(hda.mean()), 2),
            "temporal_f1": round(temp_f1, 2),
            "temporal_em": round(temp_em, 2),
            "multi_hop_f1": round(mh_f1, 2),
            "single_hop_f1": round(sh_f1, 2),
            "mean_tokens": round(float(tka.mean()), 1),
        }
        print(
            f"  {m:23s} | {f1a.mean():5.2f}% | {ema.mean():4.1f}% | {eva.mean():5.1f}% | "
            f"{hda.mean():6.1f}% | {temp_f1:5.2f}% | {temp_em:5.2f}% | {mh_f1:5.2f}% | {sh_f1:5.2f}% | {tka.mean():7.1f}"
        )

    print("\n================ PAIRED BOOTSTRAP SIGNIFICANCE (SemSeg47D_FramePin vs BASELINES) ================")
    a47 = np.array(f1_by_m["SemSeg47D_FramePin"], dtype=np.float64)
    temp_m = cats_arr == 2
    for cmp_m in [
        "StreamingLLM",
        "Flat_47D_WholeSeg",
        "Pure_Turn_NoFrame",
        "Fixed256_FramePin",
        "FixedMatched_FramePin",
        "RandomMatched_FramePin",
        "OracleSession_FramePin",
        "Full_KV",
    ]:
        b = np.array(f1_by_m[cmp_m], dtype=np.float64)
        diff = float((a47 - b).mean())
        pv = paired_bootstrap_p(a47, b)
        summary["significance_47d_frame_vs"][cmp_m] = {"diff_f1_pp": round(diff, 2), "p_value": round(pv, 5)}

        tdiff = float((a47[temp_m] - b[temp_m]).mean()) if temp_m.any() else 0.0
        tpv = paired_bootstrap_p(a47[temp_m], b[temp_m]) if temp_m.any() else 1.0
        summary["significance_47d_frame_temporal_vs"][cmp_m] = {"diff_f1_pp": round(tdiff, 2), "p_value": round(tpv, 5)}
        print(
            f"  47D_Frame vs {cmp_m:22s}: ALL={diff:+6.2f} pp (p={pv:.4f}) | "
            f"TEMP={tdiff:+6.2f} pp (p={tpv:.4f})"
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[DONE] Saved {out_dir / 'summary.json'} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

