#!/usr/bin/env python3
"""Large-N Gate Experiment (Stage 2): Stratified LongMemEval_S (N=200 questions across all 6 memory types).

Tests Reversible KV-Cache Recall Granularity on multi-session human-AI assistant conversations:
  47D_semseg (frozen invariant_mlp_v3_47d_qwen3_8b.pt) vs fixed_128/256/512/matched (DynamicKV),
  turn (StepKV), random_matched (5 seeds), and oracle_session under 5 strictly causal,
  zero-training native LLM routers at exact matched budgets B in {512, 1024, 2048, 4096}.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/mnt/docker-data/liuxiaoyu/kv_seg_exp")
from gate_recall_locomo10 import (
    BUDGETS,
    CKPT_47D,
    MODEL_PATH,
    PROBE_LAYERS,
    RANDOM_SEEDS,
    build_fixed_spans,
    build_random_msg_spans,
    evaluate_recall_and_integrity,
    extract_conv_representations,
    extract_standalone_queries,
    l2_norm_rows,
    mcnemar_p,
    run_47d_segments,
    score_granularity_all_routers,
)


def compute_subspan_scores(
    h_depths: np.ndarray,      # [3, T, H] fp16
    sys_end: int,
    hist_h_mean: np.ndarray,   # [3, H] fp32
    q_h_mean: np.ndarray,      # [Nq, 3, H] fp32
    sub_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute uniform 64-token probe scores [Nq, M] across [sys_end, T) so ALL granularities
    share the EXACT same fine-grained routing probe grid (zero centroid dilution confound!).
    Returns (sub_mids [M], sub_scores [Nq, M]).
    """
    D, T, H = h_depths.shape
    Nq = q_h_mean.shape[0]
    sub_spans = [(s, min(T, s + sub_size)) for s in range(sys_end, T, sub_size)]
    M = len(sub_spans)
    sub_h = np.empty((M, D, H), dtype=np.float32)
    sub_mids = np.empty(M, dtype=np.int64)
    for i, (s, e) in enumerate(sub_spans):
        sub_h[i] = h_depths[:, s:e, :].astype(np.float32).mean(axis=1)
        sub_mids[i] = (s + e) // 2

    scores = np.zeros((Nq, M), dtype=np.float32)
    for d in range(D):
        mu = hist_h_mean[d][None, :]
        sc = l2_norm_rows(sub_h[:, d, :] - mu)
        qc = l2_norm_rows(q_h_mean[:, d, :] - mu)
        scores += qc @ sc.T
    scores /= D
    return sub_mids, scores


def pool_subspan_to_units(
    units: list[tuple[int, int]],
    sub_mids: np.ndarray,
    sub_scores: np.ndarray,   # [Nq, M]
) -> np.ndarray:
    """Assign each storage unit the MAX probe score among uniform 64-tok probes inside it."""
    Nq = sub_scores.shape[0]
    U = len(units)
    out = np.full((Nq, U), -1e9, dtype=np.float32)
    for ui, (s, e) in enumerate(units):
        mask = (sub_mids >= s) & (sub_mids < e)
        if mask.any():
            out[:, ui] = sub_scores[:, mask].max(axis=1)
        else:
            # Nearest probe fallback for very short (<32 tok) turns
            mid = (s + e) // 2
            nearest = int(np.argmin(np.abs(sub_mids - mid)))
            out[:, ui] = sub_scores[:, nearest]
    return out
from native_segmenter import resolve_depth_layer_indices
from run_longmemeval_minisgl import LME_PATH, _approx_session_tokens, select_stratified_lme_subset


def build_lme_with_spans(item: dict[str, Any], tokenizer: Any, target_tokens: int = 20000) -> dict[str, Any]:
    """Deterministic 32K-native LongMemEval haystack preserving ALL gold answer_session_ids
    with exact token spans for every ChatML message, human session, and has_answer turn.
    """
    sids = item["haystack_session_ids"]
    dates = item["haystack_dates"]
    sessions = item["haystack_sessions"]
    ans_set = set(item.get("answer_session_ids", []))

    gold_idxs = [i for i, sid in enumerate(sids) if sid in ans_set]
    dist_idxs = [i for i, sid in enumerate(sids) if sid not in ans_set]

    rng = random.Random(zlib.crc32(str(item["question_id"]).encode("utf-8")) & 0xFFFFFFFF)
    rng.shuffle(dist_idxs)

    chosen = set(gold_idxs)
    used_toks = sum(_approx_session_tokens(sessions[i]) for i in gold_idxs)
    for idx in dist_idxs:
        st = _approx_session_tokens(sessions[idx])
        if used_toks + st > target_tokens and len(chosen) >= max(4, len(gold_idxs) + 2):
            continue
        chosen.add(idx)
        used_toks += st
        if used_toks >= target_tokens:
            break

    ordered_idxs = sorted(chosen)
    sys_content = (
        "You are a helpful assistant with long-term memory across multiple past chat sessions "
        "with the user. Pay close attention to session dates, user facts, updates, and preferences."
    )
    # Each msg stores: role, list of (s_rank, is_has_answer, text_piece)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "pieces": [(0, False, sys_content)]}
    ]
    gold_ranks: set[int] = set()

    for s_rank, idx in enumerate(ordered_idxs, 1):
        dt = dates[idx]
        sess = sessions[idx]
        if sids[idx] in ans_set:
            gold_ranks.add(s_rank)
        for t_i, m in enumerate(sess):
            role = "user" if m.get("role") == "user" else "assistant"
            content = (m.get("content") or "").strip()
            if not content:
                continue
            is_ans = bool(m.get("has_answer", False))
            if t_i == 0:
                content = f"[Session {s_rank} | Date: {dt}]\n{content}"
            if len(msgs) == 1:
                if role == "assistant":
                    msgs.append({"role": "user", "pieces": [(s_rank, False, f"[Session {s_rank} | Date: {dt}]")]})
                msgs.append({"role": role, "pieces": [(s_rank, is_ans, content)]})
            elif msgs[-1]["role"] == role:
                msgs[-1]["pieces"].append((s_rank, is_ans, content))
            else:
                msgs.append({"role": role, "pieces": [(s_rank, is_ans, content)]})

    if msgs[-1]["role"] == "user":
        msgs.append({"role": "assistant", "pieces": [(len(ordered_idxs), False, "Understood.")]})

    plain_msgs = [
        {"role": m["role"], "content": "\n".join(p[2] for p in m["pieces"])}
        for m in msgs
    ]
    full_str = tokenizer.apply_chat_template(plain_msgs, tokenize=False, add_generation_prompt=False)
    enc = tokenizer(full_str, add_special_tokens=False, return_offsets_mapping=True)
    all_ids: list[int] = enc["input_ids"]
    offs: list[tuple[int, int]] = enc["offset_mapping"]

    off_starts = np.array([o[0] for o in offs], dtype=np.int64)
    off_ends = np.array([o[1] for o in offs], dtype=np.int64)

    def char_to_tok_span(c0: int, c1: int) -> tuple[int, int]:
        t0 = int(np.searchsorted(off_ends, c0, side="right"))
        t1 = int(np.searchsorted(off_starts, c1, side="left"))
        t1 = max(t0 + 1, min(len(all_ids), t1))
        return t0, t1

    msg_spans: list[tuple[str, int, int]] = []
    ev_turn_spans: list[tuple[int, int]] = []
    sess_bounds: dict[int, list[int]] = {}

    cursor = 0
    for m in msgs:
        role = m["role"]
        tag_start = full_str.find(f"<|im_start|>{role}\n", cursor)
        tag_end = full_str.find("<|im_end|>", tag_start)
        msg_c1 = tag_end + len("<|im_end|>")
        if msg_c1 < len(full_str) and full_str[msg_c1] == "\n":
            msg_c1 += 1
        mt0, mt1 = char_to_tok_span(tag_start, msg_c1)
        msg_spans.append((role, mt0, mt1))

        if role != "system":
            p_cur = tag_start + len(f"<|im_start|>{role}\n")
            for s_rank, is_ans, txt in m["pieces"]:
                pc0 = full_str.find(txt, p_cur, tag_end + 1)
                pc1 = pc0 + len(txt)
                p_cur = pc1
                abs_t0, abs_t1 = char_to_tok_span(pc0, pc1)
                if is_ans:
                    ev_turn_spans.append((abs_t0, abs_t1))
                if s_rank > 0:
                    if s_rank not in sess_bounds:
                        sess_bounds[s_rank] = [abs_t0, abs_t1]
                    else:
                        sess_bounds[s_rank][0] = min(sess_bounds[s_rank][0], abs_t0)
                        sess_bounds[s_rank][1] = max(sess_bounds[s_rank][1], abs_t1)
        cursor = msg_c1

    sys_end = msg_spans[0][2]
    ordered_r = sorted(sess_bounds.keys())
    oracle_session_spans: list[tuple[int, int]] = []
    cur = sys_end
    for idx_r, rk in enumerate(ordered_r):
        s_end = sess_bounds[rk][1] if idx_r < len(ordered_r) - 1 else len(all_ids)
        if idx_r < len(ordered_r) - 1:
            next_start = sess_bounds[ordered_r[idx_r + 1]][0]
            s_end = max(s_end, next_start)
        s_end = min(len(all_ids), s_end)
        if s_end > cur:
            oracle_session_spans.append((cur, s_end))
            cur = s_end
    if cur < len(all_ids):
        if oracle_session_spans:
            oracle_session_spans[-1] = (oracle_session_spans[-1][0], len(all_ids))
        else:
            oracle_session_spans.append((cur, len(all_ids)))

    # Fallback if no has_answer turn found: use gold session spans
    if not ev_turn_spans:
        for rk in sorted(gold_ranks):
            if rk in sess_bounds:
                ev_turn_spans.append((sess_bounds[rk][0], sess_bounds[rk][1]))

    return {
        "input_ids": all_ids,
        "sys_end": sys_end,
        "msg_spans": msg_spans,
        "ev_turn_spans": ev_turn_spans,
        "oracle_session_spans": oracle_session_spans,
        "sys_content": sys_content,
        "num_sessions": len(ordered_r),
        "num_gold_sessions": len(gold_ranks),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="7")
    ap.add_argument("--max-tasks", type=int, default=180)
    ap.add_argument("--target-tokens", type=int, default=18000)
    ap.add_argument("--out", type=str, default="/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/gate_recall_longmemeval")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[Gate2-LME] Loading Qwen3-8B on GPU {args.gpu}...", flush=True)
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

    raw = json.loads(LME_PATH.read_text(encoding="utf-8"))
    items = select_stratified_lme_subset(raw, args.max_tasks)
    print(f"[Gate2-LME] Loaded in {time.perf_counter()-t0:.1f}s | N={len(items)} stratified questions, target_toks={args.target_tokens}", flush=True)

    GRAN_NAMES = ["47D_semseg", "fixed_128", "fixed_256", "fixed_512", "fixed_matched", "turn", "random_matched", "oracle_session"]
    ROUTERS = ["h_cent_aniso", "h_max_sub64", "kv_kmean_probe", "kv_quest_minmax"]

    global_hits_intact: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    global_hits_half: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    global_hits_any: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    q_types: list[str] = []

    struct_stats: dict[str, dict[str, float]] = {
        g: {"units": 0.0, "tok_sum": 0.0, "ev_turns": 0.0, "split_ev": 0.0, "multi_qa": 0.0, "coloc_qa": 0.0}
        for g in GRAN_NAMES
    }

    for idx, item in enumerate(items):
        built = build_lme_with_spans(item, tokenizer, target_tokens=args.target_tokens)
        input_ids = built["input_ids"]
        sys_end = built["sys_end"]
        msg_spans = built["msg_spans"]
        ev_spans = built["ev_turn_spans"]
        T = len(input_ids)
        if not ev_spans or T - sys_end < 512:
            continue

        q_types.append(item["question_type"])
        q_text = f"[Current Date: {item.get('question_date', '')}] {item['question']}" if item.get("question_date") else item["question"]

        h_depths, k_probe = extract_conv_representations(model, input_ids, depth_layers, PROBE_LAYERS, chunk_size=2048)
        hist_h_mean = h_depths[:, sys_end:, :].astype(np.float32).mean(axis=1)
        q_h_mean, q_h_last, q_q_mean = extract_standalone_queries(
            model, tokenizer, built["sys_content"], [q_text], depth_layers, PROBE_LAYERS
        )
        sub_mids, sub_scores = compute_subspan_scores(h_depths, sys_end, hist_h_mean, q_h_mean, sub_size=64)

        u_47d, cut_rate_47d, _ = run_47d_segments(h_depths, msg_spans)
        mean_len_47d = (T - sys_end) / max(1, len(u_47d))
        u_turn = [(s, e) for (r, s, e) in msg_spans if r != "system" and e > s]

        gran_units: dict[str, list[tuple[int, int]]] = {
            "47D_semseg": u_47d,
            "fixed_128": build_fixed_spans(sys_end, T, 128),
            "fixed_256": build_fixed_spans(sys_end, T, 256),
            "fixed_512": build_fixed_spans(sys_end, T, 512),
            "fixed_matched": build_fixed_spans(sys_end, T, int(round(mean_len_47d))),
            "turn": u_turn,
            "oracle_session": built["oracle_session_spans"],
        }

        for gname, units in gran_units.items():
            sc_map = score_granularity_all_routers(units, h_depths, k_probe, hist_h_mean, q_h_mean, q_h_last, q_q_mean)
            sc_map["h_max_sub64"] = pool_subspan_to_units(units, sub_mids, sub_scores)
            first_r = True
            for rname in ROUTERS:
                ev = evaluate_recall_and_integrity(units, sc_map[rname], [ev_spans], BUDGETS)
                if first_r:
                    struct_stats[gname]["units"] += ev["num_units"]
                    struct_stats[gname]["tok_sum"] += (T - sys_end)
                    struct_stats[gname]["ev_turns"] += ev["total_ev_turns"]
                    struct_stats[gname]["split_ev"] += ev["split_ev_turns"]
                    struct_stats[gname]["multi_qa"] += ev["multi_ev_qas"]
                    struct_stats[gname]["coloc_qa"] += ev["colocated_multi_qas"]
                    first_r = False
                for B in BUDGETS:
                    global_hits_intact[(gname, rname, B)].append(float(ev["by_budget"][B]["full_intact"][0]))
                    global_hits_half[(gname, rname, B)].append(float(ev["by_budget"][B]["full_half"][0]))
                    global_hits_any[(gname, rname, B)].append(float(ev["by_budget"][B]["any_half"][0]))

        # Random matched (5 seeds)
        r_i = {(r, B): 0.0 for r in ROUTERS for B in BUDGETS}
        r_h = {(r, B): 0.0 for r in ROUTERS for B in BUDGETS}
        r_a = {(r, B): 0.0 for r in ROUTERS for B in BUDGETS}
        for seed in RANDOM_SEEDS:
            u_rnd = build_random_msg_spans(msg_spans, cut_rate_47d, seed + idx * 7)
            sc_map = score_granularity_all_routers(u_rnd, h_depths, k_probe, hist_h_mean, q_h_mean, q_h_last, q_q_mean)
            sc_map["h_max_sub64"] = pool_subspan_to_units(u_rnd, sub_mids, sub_scores)
            first_r = True
            for rname in ROUTERS:
                ev = evaluate_recall_and_integrity(u_rnd, sc_map[rname], [ev_spans], BUDGETS)
                if first_r:
                    struct_stats["random_matched"]["units"] += ev["num_units"] / len(RANDOM_SEEDS)
                    struct_stats["random_matched"]["tok_sum"] += (T - sys_end) / len(RANDOM_SEEDS)
                    struct_stats["random_matched"]["ev_turns"] += ev["total_ev_turns"] / len(RANDOM_SEEDS)
                    struct_stats["random_matched"]["split_ev"] += ev["split_ev_turns"] / len(RANDOM_SEEDS)
                    struct_stats["random_matched"]["multi_qa"] += ev["multi_ev_qas"] / len(RANDOM_SEEDS)
                    struct_stats["random_matched"]["coloc_qa"] += ev["colocated_multi_qas"] / len(RANDOM_SEEDS)
                    first_r = False
                for B in BUDGETS:
                    r_i[(rname, B)] += float(ev["by_budget"][B]["full_intact"][0]) / len(RANDOM_SEEDS)
                    r_h[(rname, B)] += float(ev["by_budget"][B]["full_half"][0]) / len(RANDOM_SEEDS)
                    r_a[(rname, B)] += float(ev["by_budget"][B]["any_half"][0]) / len(RANDOM_SEEDS)
        for rname in ROUTERS:
            for B in BUDGETS:
                global_hits_intact[("random_matched", rname, B)].append(r_i[(rname, B)])
                global_hits_half[("random_matched", rname, B)].append(r_h[(rname, B)])
                global_hits_any[("random_matched", rname, B)].append(r_a[(rname, B)])

        del h_depths, k_probe
        if (idx + 1) % 20 == 0 or (idx + 1) == len(items):
            n_cur = len(q_types)
            p47 = 100.0 * np.mean(global_hits_intact[("47D_semseg", "h_max_sub64", 2048)])
            p256 = 100.0 * np.mean(global_hits_intact[("fixed_256", "h_max_sub64", 2048)])
            pm = 100.0 * np.mean(global_hits_intact[("fixed_matched", "h_max_sub64", 2048)])
            prnd = 100.0 * np.mean(global_hits_intact[("random_matched", "h_max_sub64", 2048)])
            ptrn = 100.0 * np.mean(global_hits_intact[("turn", "h_max_sub64", 2048)])
            pora = 100.0 * np.mean(global_hits_intact[("oracle_session", "h_max_sub64", 2048)])
            print(
                f"  [{idx+1:3d}/{len(items)}] n={n_cur:3d} ({time.perf_counter()-t0:5.1f}s) | "
                f"B=2048(sub64): 47D={p47:5.1f}% fix256={p256:5.1f}% fixM={pm:5.1f}% rnd={prnd:5.1f}% trn={ptrn:5.1f}% ora={pora:5.1f}%",
                flush=True,
            )

    N_total = len(q_types)
    summary: dict[str, Any] = {
        "benchmark": f"LongMemEval_S_n{N_total}_t{args.target_tokens}",
        "num_qas": N_total,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "structural": {},
        "results": {},
        "significance_vs_47d": {},
    }

    print(f"\n================ LME STRUCTURAL INTEGRITY (N={N_total}) ================")
    for g in GRAN_NAMES:
        st = struct_stats[g]
        avg_len = st["tok_sum"] / max(1.0, st["units"])
        split_pct = 100.0 * st["split_ev"] / max(1.0, st["ev_turns"])
        coloc_pct = 100.0 * st["coloc_qa"] / max(1.0, st["multi_qa"])
        summary["structural"][g] = {
            "mean_units_per_q": round(st["units"] / max(1, N_total), 1),
            "mean_unit_len": round(avg_len, 1),
            "ev_split_pct": round(split_pct, 2),
            "multi_ev_coloc_pct": round(coloc_pct, 2),
        }
        print(f"  {g:16s} | u/q={st['units']/max(1,N_total):5.1f} | avg_len={avg_len:6.1f} | EvSplit={split_pct:5.2f}% | MultiEv-CoLoc={coloc_pct:5.2f}%")

    for rname in ROUTERS:
        print(f"\n================ LME ROUTER: {rname} (Full-Evidence Intact / 50% Recall@B, N={N_total}) ================")
        summary["results"][rname] = {}
        for g in GRAN_NAMES:
            summary["results"][rname][g] = {}
            parts = []
            for B in BUDGETS:
                arr_i = np.array(global_hits_intact[(g, rname, B)], dtype=np.float64)
                arr_h = np.array(global_hits_half[(g, rname, B)], dtype=np.float64)
                arr_a = np.array(global_hits_any[(g, rname, B)], dtype=np.float64)
                mi, mh, ma = 100.0 * arr_i.mean(), 100.0 * arr_h.mean(), 100.0 * arr_a.mean()
                summary["results"][rname][g][str(B)] = {
                    "full_intact_pct": round(float(mi), 2),
                    "full_half_pct": round(float(mh), 2),
                    "any_half_pct": round(float(ma), 2),
                }
                parts.append(f"{mi:5.2f}%/{mh:5.2f}%")
            print(f"  {g:16s} | " + " | ".join(parts))

    print("\n================ LME PAIRED SIGNIFICANCE: 47D_semseg vs BASELINES (B=2048, Full-Intact) ================")
    for rname in ROUTERS:
        a47 = np.array(global_hits_intact[("47D_semseg", rname, 2048)], dtype=np.float64) >= 0.5
        summary["significance_vs_47d"][rname] = {}
        for cmp_g in ["fixed_128", "fixed_256", "fixed_512", "fixed_matched", "turn", "random_matched", "oracle_session"]:
            b_arr = np.array(global_hits_intact[(cmp_g, rname, 2048)], dtype=np.float64)
            diff_pp = 100.0 * float(a47.astype(np.float64).mean() - b_arr.mean())
            n10, n01, pv = mcnemar_p(a47, b_arr >= 0.5)
            summary["significance_vs_47d"][rname][cmp_g] = {
                "diff_pp": round(diff_pp, 2),
                "mcnemar_10_01": [n10, n01],
                "p_value": pv,
            }
            if rname in ("h_cent_aniso", "h_max_sub64", "kv_quest_minmax", "kv_kmean_probe"):
                print(f"  [{rname:15s}] 47D vs {cmp_g:14s}: diff={diff_pp:+6.2f} pp | +{n10}/-{n01} | p={pv:.2e}")

    out_json = out_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
