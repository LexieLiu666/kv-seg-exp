#!/usr/bin/env python3
"""Experiment A v2: Compact Budget-Capped Frame-Needle Coupling + Online Shrinkage-Centered Boundaries.

Addresses all 3 empirical findings from Experiment A v1 (N=200 LoCoMo10):
  1. Compact Frame Header (H=16 tokens instead of H=32): captures exact `[Session X | Date]`
     or sub-task scope header at half the token overhead.
  2. Budget-Capped Frame Allocation (`frame_cap_frac = 0.20` of recall budget): guarantees >=80%
     of recall budget ALWAYS remains available for fine-grained needle turns even at tight B=1024,
     preventing frame overhead from starving single-hop needle recall.
  3. Zero-Training Online Shrinkage-Centered Boundary Detector (`SemSegCent_FramePin`): removes
     the static anisotropic hidden-state cone (`0.85 * lagged_running_mean`) on the exact same
     3 relative depths `{0.50, 0.67, 0.75}` (layers 17, 23, 26) captured in Mini-SGLang, with
     2-message peak debounce (`min_gap=2`), strictly causal and zero training weights!

100% Fair Apples-to-Apples Protocol (ALL 10 methods evaluated & reported without omission):
  1. Full_KV                (lossless upper bound)
  2. StreamingLLM           (recency baseline)
  3. Flat_47D_WholeSeg      (old whole-segment paradigm)
  4. Pure_Turn_NoFrame      (fine-grained turns, NO frame co-pinning)
  5. Fixed256_FramePin      (fine-grained turns + compact H/cap frame of fixed-256 block)
  6. FixedMatched_FramePin  (fine-grained turns + compact H/cap frame of mean-matched fixed block)
  7. RandomMatched_FramePin (fine-grained turns + compact H/cap frame of cut-rate-matched random seg)
  8. SemSeg47D_FramePin     (fine-grained turns + compact H/cap frame of frozen 47D MLP boundary)
  9. SemSegCent_FramePin    (fine-grained turns + compact H/cap frame of online-centered boundary)
 10. OracleSession_FramePin (fine-grained turns + compact H/cap frame of gold human session)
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


def run_online_centered_segments(
    h_depths: np.ndarray,               # [3, T, H] fp16
    msg_spans: list[tuple[str, int, int]],
    z_thresh: float = 1.25,
    shrinkage: float = 0.85,
    window: int = 4,
    min_gap: int = 2,
) -> tuple[list[tuple[int, int]], float]:
    """Strictly causal zero-training online shrinkage-centered boundary detector.

    Matches the exact online state machine implemented in Mini-SGLang `semseg_centered`.
    """
    non_sys = [(r, s, e) for (r, s, e) in msg_spans if r != "system" and e > s]
    if not non_sys:
        return [], 0.0

    D = h_depths.shape[0]
    mu: list[np.ndarray | None] = [None] * D
    hist: list[list[np.ndarray]] = [[] for _ in range(D)]
    surp_hist: list[float] = []
    since_cut = 0

    unit_spans: list[tuple[int, int]] = []
    cur_s, cur_e = non_sys[0][1], non_sys[0][2]
    cuts = 0

    for idx, (_role, s, e) in enumerate(non_sys):
        vecs: list[np.ndarray] = []
        for d in range(D):
            v = h_depths[d, s:e].astype(np.float32).mean(axis=0)
            n = float(np.linalg.norm(v))
            vecs.append((v / n) if n > 1e-12 else np.zeros_like(v))

        surp_sum = 0.0
        valid_d = 0
        for d in range(D):
            v = vecs[d]
            m = mu[d]
            hd = hist[d]
            if hd and m is not None:
                m_shift = shrinkage * m
                prev_w = hd[-window:]
                vc = v - m_shift
                vn = float(np.linalg.norm(vc))
                cc = np.mean(np.stack(prev_w, axis=0), axis=0) - m_shift
                cn = float(np.linalg.norm(cc))
                if vn > 1e-8 and cn > 1e-8:
                    surp_sum += max(0.0, 1.0 - float(np.dot(vc / vn, cc / cn)))
                    valid_d += 1
            mu[d] = v.copy() if m is None else ((m * float(idx) + v) / float(idx + 1))
            hd.append(v.copy())
            if len(hd) > 8:
                hd.pop(0)

        s_cur = (surp_sum / float(valid_d)) if valid_d > 0 else 0.0
        if idx == 0:
            cur_s, cur_e = s, e
            continue

        since_cut += 1
        cut = False
        if len(surp_hist) >= 3:
            arr = np.asarray(surp_hist, dtype=np.float32)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            scale = max(0.04, 1.4826 * mad)
            z = (s_cur - med) / scale
            if z >= z_thresh and since_cut >= min_gap:
                cut = True
                since_cut = 0
        surp_hist.append(s_cur)

        if cut:
            unit_spans.append((cur_s, cur_e))
            cur_s, cur_e = s, e
            cuts += 1
        else:
            cur_e = e

    unit_spans.append((cur_s, cur_e))
    cut_rate = cuts / max(1, len(non_sys) - 1)
    return unit_spans, cut_rate


def select_capped_frame_needle(
    turn_spans: list[tuple[int, int]],
    turn_scores_1d: np.ndarray,
    seg_spans: list[tuple[int, int]] | None,
    turn_to_seg: list[int] | None,
    sys_end: int,
    T: int,
    budget: int,
    recent_tokens: int,
    frame_tokens: int,
    frame_cap_frac: float = 0.20,
) -> tuple[np.ndarray, int, int]:
    """Budget-Capped Compact Frame-Needle Coupling under exact budget B.

    - Selects fine-grained turns in descending relevance order.
    - When a turn inside segment `seg_id` is selected, co-pins its compact `frame_tokens`-wide
      Contextual Frame ONLY while total frame overhead stays <= `frame_cap_frac * recall_budget`.
    - Once the frame cap is reached, remaining >=80% budget packs pure fine-grained turns,
      completely preventing frame overhead from starving needle recall at tight budgets (B=1024)!
    """
    rec_start = max(sys_end, T - recent_tokens)
    kept = np.zeros(T, dtype=np.bool_)
    kept[:sys_end] = True
    kept[rec_start:T] = True
    recall_budget = max(0, budget - int(kept.sum()))
    rem = recall_budget
    frame_budget_rem = int(round(frame_cap_frac * recall_budget)) if (seg_spans is not None and frame_tokens > 0) else 0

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

        # Turn net new tokens
        turn_new_mask = np.zeros(T, dtype=np.bool_)
        turn_new_mask[cs:ce] = True
        turn_new_mask &= ~kept
        turn_need = int(turn_new_mask.sum())

        # Optional frame net new tokens (disjoint from turn & already-kept)
        seg_id: int | None = None
        frame_new_mask = np.zeros(T, dtype=np.bool_)
        frame_need = 0
        if seg_spans is not None and turn_to_seg is not None and frame_tokens > 0 and frame_budget_rem > 0:
            seg_id = turn_to_seg[ti]
            if seg_id not in pinned_segs:
                ss, se = seg_spans[seg_id]
                fs = max(sys_end, ss)
                fe = min(rec_start, se, ss + frame_tokens)
                if fe > fs:
                    frame_new_mask[fs:fe] = True
                    frame_new_mask &= ~kept
                    frame_new_mask &= ~turn_new_mask
                    frame_need = int(frame_new_mask.sum())
                    if frame_need > frame_budget_rem:
                        frame_new_mask[:] = False
                        frame_need = 0

        total_need = turn_need + frame_need
        if total_need == 0:
            if seg_id is not None and frame_need == 0:
                pinned_segs.add(seg_id)
            turns_selected += 1
            continue

        if total_need <= rem:
            kept |= turn_new_mask
            if frame_need > 0:
                kept |= frame_new_mask
                frame_budget_rem -= frame_need
                assert seg_id is not None
                pinned_segs.add(seg_id)
            elif seg_id is not None:
                pinned_segs.add(seg_id)
            rem -= total_need
            turns_selected += 1
        elif turn_need <= rem:
            # Frame couldn't fit in leftover budget, still take the needle turn cleanly
            kept |= turn_new_mask
            rem -= turn_need
            turns_selected += 1
        else:
            if rem >= 24:
                continue
            cand_pos = np.flatnonzero(turn_new_mask)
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
    ap.add_argument("--frame-tokens", type=int, default=16)
    ap.add_argument("--frame-cap-frac", type=float, default=0.20)
    ap.add_argument("--out", type=str, default="/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/exp_a_v2_b2048_h16")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(
        f"[ExpA-v2] Loading Qwen3-8B on GPU {args.gpu} | B={args.budget} recent={args.recent} "
        f"H={args.frame_tokens} frame_cap={args.frame_cap_frac:.0%}",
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

        print(f"\n[ExpA-v2] Conv {sid} (T={T}, sessions={len(oracle_sessions)}, QAs={len(selected_qas)}): prefilling...", flush=True)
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
            print(
                f"  [BoundaryAlign {sid}] {bname:15s}: units={len(bspans):3d} | "
                f"Prec={al['precision']:5.1f}% Rec={al['recall']:5.1f}% F1={al['f1']:5.1f}% ({al['gold_hits']}/{al['gold_n']})",
                flush=True,
            )

        turn_scores = score_units_h_cent_aniso(u_turn, h_depths, hist_h_mean, q_h_mean)
        seg47d_scores = score_units_h_cent_aniso(u_47d, h_depths, hist_h_mean, q_h_mean)
        del h_depths

        seg_map_by_m = {
            "Fixed256_FramePin": (u_fix256, map_turns_to_segments(u_turn, u_fix256)),
            "FixedMatched_FramePin": (u_fixm, map_turns_to_segments(u_turn, u_fixm)),
            "RandomMatched_FramePin": (u_rnd, map_turns_to_segments(u_turn, u_rnd)),
            "SemSeg47D_FramePin": (u_47d, map_turns_to_segments(u_turn, u_47d)),
            "SemSegCent_FramePin": (u_cent, map_turns_to_segments(u_turn, u_cent)),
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
                    keep_idx, _, _ = select_capped_frame_needle(
                        u_turn, turn_scores[local_i], None, None,
                        sys_end, T, args.budget, args.recent, frame_tokens=0, frame_cap_frac=0.0,
                    )
                else:
                    s_spans, t2s = seg_map_by_m[mname]
                    keep_idx, _, _ = select_capped_frame_needle(
                        u_turn, turn_scores[local_i], s_spans, t2s,
                        sys_end, T, args.budget, args.recent,
                        frame_tokens=args.frame_tokens,
                        frame_cap_frac=args.frame_cap_frac,
                    )

                if keep_idx is None:
                    ev_ok, hdr_ok, used_n = 1.0, 1.0, T
                else:
                    used_n = int(keep_idx.size)
                    mask = np.zeros(T, dtype=np.bool_)
                    mask[keep_idx] = True
                    ev_ok = 1.0 if all(mask[es:ee].all() for es, ee in ev_spans) else 0.0
                    hdr_spans = [sess_hdr_spans[sn] for sn in ev_sess if sn in sess_hdr_spans]
                    hdr_ok = 1.0 if (
                        ev_ok > 0.5
                        and all(mask[hs : min(he, hs + 16)].mean() >= 0.75 for hs, he in hdr_spans)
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
    summary: dict[str, Any] = {
        "benchmark": f"ExpA_v2_LoCoMo_N{N_tot}_B{args.budget}_H{args.frame_tokens}_cap{int(args.frame_cap_frac*100)}",
        "num_qas": N_tot,
        "budget": args.budget,
        "frame_tokens": args.frame_tokens,
        "frame_cap_frac": args.frame_cap_frac,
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
        "significance_cent_vs": {},
        "significance_47d_vs": {},
    }

    print(f"\n================ EXP A v2 (N={N_tot}, B={args.budget}, H={args.frame_tokens}, cap={args.frame_cap_frac:.0%}) ================")
    print(f"  {'Method':23s} | {'F1%':6s} | {'EM%':5s} | {'EvInt%':6s} | {'Ev+Hdr%':7s} | {'TempF1':6s} | {'TempEM':6s} | {'MHF1':6s} | {'SHF1':6s}")
    temp_m = cats_arr == 2
    mh_m = cats_arr == 1
    sh_m = cats_arr == 4
    for m in METHODS:
        f1a = np.array(f1_by_m[m], dtype=np.float64)
        ema = np.array(em_by_m[m], dtype=np.float64)
        eva = np.array(ev_cov_by_m[m], dtype=np.float64)
        hda = np.array(ev_hdr_by_m[m], dtype=np.float64)
        temp_f1 = float(f1a[temp_m].mean()) if temp_m.any() else 0.0
        temp_em = float(ema[temp_m].mean()) if temp_m.any() else 0.0
        mh_f1 = float(f1a[mh_m].mean()) if mh_m.any() else 0.0
        sh_f1 = float(f1a[sh_m].mean()) if sh_m.any() else 0.0
        summary["methods"][m] = {
            "f1_pct": round(float(f1a.mean()), 2),
            "em_pct": round(float(ema.mean()), 2),
            "ev_intact_pct": round(float(eva.mean()), 2),
            "ev_plus_hdr_pct": round(float(hda.mean()), 2),
            "temporal_f1": round(temp_f1, 2),
            "temporal_em": round(temp_em, 2),
            "multi_hop_f1": round(mh_f1, 2),
            "single_hop_f1": round(sh_f1, 2),
            "mean_tokens": round(float(np.mean(tok_used_by_m[m])), 1),
        }
        print(
            f"  {m:23s} | {f1a.mean():5.2f}% | {ema.mean():4.1f}% | {eva.mean():5.1f}% | "
            f"{hda.mean():6.1f}% | {temp_f1:5.2f}% | {temp_em:5.2f}% | {mh_f1:5.2f}% | {sh_f1:5.2f}%"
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
                "all_diff_pp": round(diff, 2), "all_p": round(pv, 5),
                "temp_diff_pp": round(tdiff, 2), "temp_p": round(tpv, 5),
            }
            print(f"  vs {cmp_m:22s}: ALL={diff:+6.2f} pp (p={pv:.4f}) | TEMP={tdiff:+6.2f} pp (p={tpv:.4f})")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[DONE] Saved {out_dir / 'summary.json'} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
