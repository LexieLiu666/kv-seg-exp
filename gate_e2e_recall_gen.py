#!/usr/bin/env python3
"""Large-N End-to-End Generation Gate (Stage 3): Real Qwen3-8B Lossless KV-Page Recall on LoCoMo10.

Directly tests whether recalled KV blocks actually translate into REAL Qwen3-8B answer F1 / EM!
Evaluates N=200 QAs (50 strided QAs x 4 diverse conversations spanning 19-32 sessions) at exact
GPU KV budget B=2048 (~10-13x compression) by slicing the exact pre-computed bf16 DynamicCache
with original RoPE logical positions preserved (100% mathematically equivalent to real lossless
BF16 CPU->GPU page recall in Mini-SGLang).

All 7 recall granularities share the EXACT SAME strictly causal, zero-training `h_max_sub64`
fine-grained routing grid (zero data leakage, zero centroid-dilution confound!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, "/mnt/docker-data/liuxiaoyu/kv_seg_exp")
from gate_recall_locomo10 import (
    CKPT_47D,
    LOCOMO_PATH,
    MODEL_PATH,
    build_fixed_spans,
    build_locomo_with_spans,
    build_random_msg_spans,
    l2_norm_rows,
    run_47d_segments,
)
from gate_recall_longmemeval import compute_subspan_scores, pool_subspan_to_units
from native_segmenter import resolve_depth_layer_indices
from run_locomo_minisgl import CAT_NAMES, strip_think, token_f1


@torch.no_grad()
def prefill_full_kv_and_hidden(
    model: Any,
    input_ids: list[int],
    depth_layers: list[int],
    chunk_size: int = 2048,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], np.ndarray]:
    """One causal prefill returning:
      - cpu_kv: list of (K_cpu [1, n_kv, T, hd], V_cpu [1, n_kv, T, hd]) in bf16 (pinned-ready CPU offload)
      - h_depths: [3, T, H] fp16 for 47D boundary prediction & sub64 routing
    """
    T = len(input_ids)
    H = model.config.hidden_size
    h_out = np.empty((len(depth_layers), T, H), dtype=np.float16)

    cur_slice = [0, 0]
    handles = []
    layers = model.model.layers
    for slot_i, li in enumerate(depth_layers):
        def _mh(s_idx: int):
            def _hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                c0, c1 = cur_slice
                h_out[s_idx, c0:c1] = hs[0].to(dtype=torch.float16).cpu().numpy()
            return _hook
        handles.append(layers[li].register_forward_hook(_mh(slot_i)))

    try:
        cache = DynamicCache()
        ids_t = torch.tensor(input_ids, dtype=torch.long, device=model.device).unsqueeze(0)
        for c0 in range(0, T, chunk_size):
            c1 = min(T, c0 + chunk_size)
            cur_slice[0], cur_slice[1] = c0, c1
            pos_ids = torch.arange(c0, c1, dtype=torch.long, device=model.device).unsqueeze(0)
            model(
                input_ids=ids_t[:, c0:c1],
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
            )
        cpu_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li in range(len(layers)):
            k_cpu = cache.layers[li].keys.detach().to("cpu", non_blocking=False)
            v_cpu = cache.layers[li].values.detach().to("cpu", non_blocking=False)
            cpu_kv.append((k_cpu, v_cpu))
        del cache
        torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()

    return cpu_kv, h_out


@torch.no_grad()
def extract_standalone_query_h(
    model: Any,
    tokenizer: Any,
    sys_content: str,
    questions: list[str],
    depth_layers: list[int],
) -> np.ndarray:
    """Strictly causal standalone query mean hidden state [Nq, 3, H] (ZERO history access!)."""
    N = len(questions)
    H = model.config.hidden_size
    q_h_mean = np.zeros((N, len(depth_layers), H), dtype=np.float32)

    sys_prefix = f"<|im_start|>system\n{sys_content}<|im_end|>\n<|im_start|>user\n"
    sys_prefix_len = len(tokenizer(sys_prefix, add_special_tokens=False)["input_ids"])

    buf_h: dict[int, torch.Tensor] = {}
    handles = []
    for slot_i, li in enumerate(depth_layers):
        def _mh(s_idx: int):
            def _hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                buf_h[s_idx] = hs.detach()
            return _hook
        handles.append(model.model.layers[li].register_forward_hook(_mh(slot_i)))

    try:
        bsz = 16
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        for b0 in range(0, N, bsz):
            b_qs = questions[b0 : b0 + bsz]
            seq_list, q_spans = [], []
            for q in b_qs:
                prompt = sys_prefix + q + "<|im_end|>\n"
                ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                seq_list.append(ids)
                q_s = min(sys_prefix_len, max(0, len(ids) - 3))
                q_e = max(q_s + 1, len(ids) - 2)
                q_spans.append((q_s, q_e))
            max_l = max(len(x) for x in seq_list)
            inp = torch.full((len(seq_list), max_l), pad_id, dtype=torch.long, device=model.device)
            attn = torch.zeros((len(seq_list), max_l), dtype=torch.long, device=model.device)
            for i, ids in enumerate(seq_list):
                inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=model.device)
                attn[i, : len(ids)] = 1
            buf_h.clear()
            model(input_ids=inp, attention_mask=attn, use_cache=False)
            for i, (q_s, q_e) in enumerate(q_spans):
                for slot_i in range(len(depth_layers)):
                    q_h_mean[b0 + i, slot_i] = buf_h[slot_i][i, q_s:q_e].float().mean(dim=0).cpu().numpy()
    finally:
        for h in handles:
            h.remove()
    return q_h_mean


def select_budget_indices(
    units: list[tuple[int, int]],
    scores_1d: np.ndarray,
    sys_end: int,
    T: int,
    budget: int,
    recent_tokens: int = 256,
) -> np.ndarray:
    """Return sorted exact token indices of length <= budget:
      [0..sys_end) + recalled cold units (exact remaining budget) + [T-recent_tokens..T)
    """
    rec_start = max(sys_end, T - recent_tokens)
    mand_len = sys_end + (T - rec_start)
    recall_rem = max(0, budget - mand_len)

    # Filter/clip units to cold region [sys_end, rec_start)
    order = np.argsort(-scores_1d)
    recalled_spans: list[tuple[int, int]] = []
    for ui in order:
        if recall_rem <= 0:
            break
        us, ue = units[int(ui)]
        cs = max(sys_end, us)
        ce = min(rec_start, ue)
        if ce <= cs:
            continue
        cl = ce - cs
        if cl <= recall_rem:
            recalled_spans.append((cs, ce))
            recall_rem -= cl
        else:
            recalled_spans.append((cs, cs + recall_rem))
            recall_rem = 0

    recalled_spans.sort()
    parts = [np.arange(0, sys_end, dtype=np.int64)]
    for cs, ce in recalled_spans:
        parts.append(np.arange(cs, ce, dtype=np.int64))
    parts.append(np.arange(rec_start, T, dtype=np.int64))
    return np.unique(np.concatenate(parts))


@torch.no_grad()
def greedy_generate_from_sliced_kv(
    model: Any,
    tokenizer: Any,
    cpu_kv: list[tuple[torch.Tensor, torch.Tensor]],
    keep_idx: np.ndarray | None,
    orig_hist_len: int,
    question_prompt_ids: list[int],
    max_new_tokens: int = 48,
) -> str:
    """Exact lossless BF16 KV-page recall + greedy decode preserving original logical RoPE positions."""
    device = model.device
    cache = DynamicCache()
    idx_t = None if keep_idx is None else torch.from_numpy(keep_idx).long()
    for li, (k_cpu, v_cpu) in enumerate(cpu_kv):
        if idx_t is None:
            k_g = k_cpu.to(device, non_blocking=True)
            v_g = v_cpu.to(device, non_blocking=True)
        else:
            k_g = k_cpu.index_select(2, idx_t).to(device, non_blocking=True)
            v_g = v_cpu.index_select(2, idx_t).to(device, non_blocking=True)
        cache.update(k_g, v_g, li)

    past_phys = cache.get_seq_length()
    Lq = len(question_prompt_ids)
    q_t = torch.tensor(question_prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    pos_ids = torch.arange(orig_hist_len, orig_hist_len + Lq, dtype=torch.long, device=device).unsqueeze(0)
    cache_pos = torch.arange(past_phys, past_phys + Lq, dtype=torch.long, device=device)

    out = model(
        input_ids=q_t,
        position_ids=pos_ids,
        cache_position=cache_pos,
        past_key_values=cache,
        use_cache=True,
    )
    next_tok = int(out.logits[0, -1].argmax().item())
    gen_ids: list[int] = []
    stop_ids = {tokenizer.eos_token_id, 151645, 151643}

    cur_phys = past_phys + Lq
    cur_log = orig_hist_len + Lq
    for _ in range(max_new_tokens):
        if next_tok in stop_ids:
            break
        gen_ids.append(next_tok)
        inp_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        p_t = torch.tensor([[cur_log]], dtype=torch.long, device=device)
        c_t = torch.tensor([cur_phys], dtype=torch.long, device=device)
        out = model(
            input_ids=inp_t,
            position_ids=p_t,
            cache_position=c_t,
            past_key_values=cache,
            use_cache=True,
        )
        next_tok = int(out.logits[0, -1].argmax().item())
        cur_phys += 1
        cur_log += 1

    del cache
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def paired_bootstrap_p(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    diff = a - b
    obs = float(diff.mean())
    if abs(obs) < 1e-12:
        return 1.0
    n = len(diff)
    # Centered bootstrap under null H0: mean(diff) == 0
    centered = diff - obs
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = centered[idx].mean(axis=1)
    return float((np.abs(boot_means) >= abs(obs)).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="7")
    ap.add_argument("--conv-indices", type=str, default="0,1,2,7")  # conv-26, 30, 41(32sess), 48(30sess)
    ap.add_argument("--qa-per-conv", type=int, default=50)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--recent", type=int, default=256)
    ap.add_argument("--out", type=str, default="/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/gate_e2e_recall_locomo200")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[Gate3-E2E] Loading Qwen3-8B on GPU {args.gpu} | budget={args.budget} recent={args.recent}", flush=True)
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
        "47D_semseg",
        "fixed_128",
        "fixed_256",
        "fixed_matched",
        "turn",
        "random_matched",
        "oracle_session",
    ]
    f1_by_m: dict[str, list[float]] = defaultdict(list)
    em_by_m: dict[str, list[float]] = defaultdict(list)
    ct_by_m: dict[str, list[float]] = defaultdict(list)
    ev_cov_by_m: dict[str, list[float]] = defaultdict(list)
    ev_hdr_by_m: dict[str, list[float]] = defaultdict(list)
    cat_list: list[int] = []
    all_rows: list[dict[str, Any]] = []

    for ci in conv_idxs:
        tc = time.perf_counter()
        item = loco[ci]
        sid = item["sample_id"]
        built = build_locomo_with_spans(item, tokenizer)
        input_ids = built["input_ids"]
        sys_end = built["sys_end"]
        msg_spans = built["msg_spans"]
        dia_spans = built["dia_spans"]
        T = len(input_ids)

        # Locate each session's header token span (first turn of each session!)
        sess_hdr_spans: dict[int, tuple[int, int]] = {}
        for did, sp in dia_spans.items():
            if did.startswith("D") and ":" in did:
                try:
                    sn, tn = int(did[1:].split(":")[0]), int(did[1:].split(":")[1])
                    if tn == 1:
                        sess_hdr_spans[sn] = sp
                except Exception:
                    pass

        # Select stratified strided non-adversarial QAs (args.qa_per_conv per conv -> 200 total!)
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

        # Uniformly strided selection to span early, mid, and late sessions evenly
        if len(valid_qas) > args.qa_per_conv:
            idxs = np.linspace(0, len(valid_qas) - 1, args.qa_per_conv, dtype=int)
            selected_qas = [valid_qas[int(k)] for k in idxs]
        else:
            selected_qas = valid_qas

        print(f"\n[Gate3-E2E] Conv {sid} (T={T}, sess={len(built['oracle_session_spans'])}, QAs={len(selected_qas)}): prefilling full KV...", flush=True)
        cpu_kv, h_depths = prefill_full_kv_and_hidden(model, input_ids, depth_layers, chunk_size=2048)
        hist_h_mean = h_depths[:, sys_end:, :].astype(np.float32).mean(axis=1)

        q_texts = [q["question"] for _, q, _, _ in selected_qas]
        q_h_mean = extract_standalone_query_h(model, tokenizer, built["sys_content"], q_texts, depth_layers)
        sub_mids, sub_scores = compute_subspan_scores(h_depths, sys_end, hist_h_mean, q_h_mean, sub_size=64)

        u_47d, cut_rate_47d, _ = run_47d_segments(h_depths, msg_spans)
        mean_len_47d = (T - sys_end) / max(1, len(u_47d))
        u_turn = [(s, e) for (r, s, e) in msg_spans if r != "system" and e > s]
        u_rnd = build_random_msg_spans(msg_spans, cut_rate_47d, seed=42 + ci)

        gran_units: dict[str, list[tuple[int, int]]] = {
            "47D_semseg": u_47d,
            "fixed_128": build_fixed_spans(sys_end, T, 128),
            "fixed_256": build_fixed_spans(sys_end, T, 256),
            "fixed_matched": build_fixed_spans(sys_end, T, int(round(mean_len_47d))),
            "turn": u_turn,
            "random_matched": u_rnd,
            "oracle_session": built["oracle_session_spans"],
        }
        gran_scores = {g: pool_subspan_to_units(u, sub_mids, sub_scores) for g, u in gran_units.items()}
        del h_depths

        # Evaluate each QA across all 9 methods
        for local_i, (qi, q, ev_spans, ev_sess) in enumerate(selected_qas):
            cat = int(q["category"])
            cat_list.append(cat)
            gold = str(q.get("answer", ""))
            user_prompt = (
                "Based on the conversation above, answer the following question concisely "
                "(a short phrase, date, or entity, no extra explanation).\n"
                f"Question: {q['question']} /no_think"
            )
            # Suffix appended directly after history ChatML (<|im_end|>\n)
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
                    kept_set_mask = None
                elif mname == "StreamingLLM":
                    rec_s = max(sys_end, T - (args.budget - sys_end))
                    keep_idx = np.concatenate([
                        np.arange(0, sys_end, dtype=np.int64),
                        np.arange(rec_s, T, dtype=np.int64),
                    ])
                else:
                    keep_idx = select_budget_indices(
                        gran_units[mname],
                        gran_scores[mname][local_i],
                        sys_end=sys_end,
                        T=T,
                        budget=args.budget,
                        recent_tokens=args.recent,
                    )

                # Compute exact evidence coverage & evidence+header joint coverage
                if keep_idx is None:
                    ev_ok = 1.0
                    hdr_ok = 1.0
                else:
                    mask = np.zeros(T, dtype=np.bool_)
                    mask[keep_idx] = True
                    ev_ok = 1.0 if all(mask[es:ee].all() for es, ee in ev_spans) else 0.0
                    hdr_spans = [sess_hdr_spans[sn] for sn in ev_sess if sn in sess_hdr_spans]
                    hdr_ok = 1.0 if (ev_ok > 0.5 and all(mask[hs:he].mean() >= 0.5 for hs, he in hdr_spans)) else 0.0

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
                row_rec["preds"][mname] = pred
                row_rec["f1"][mname] = round(f1 * 100.0, 2)

            all_rows.append(row_rec)
            if (local_i + 1) % 25 == 0 or (local_i + 1) == len(selected_qas):
                print(
                    f"  [{sid}] {local_i+1:2d}/{len(selected_qas)} ({time.perf_counter()-tc:5.1f}s) | "
                    f"Cum F1: Full={np.mean(f1_by_m['Full_KV']):4.1f} Stream={np.mean(f1_by_m['StreamingLLM']):4.1f} "
                    f"47D={np.mean(f1_by_m['47D_semseg']):4.1f} fix128={np.mean(f1_by_m['fixed_128']):4.1f} "
                    f"fix256={np.mean(f1_by_m['fixed_256']):4.1f} fixM={np.mean(f1_by_m['fixed_matched']):4.1f} "
                    f"trn={np.mean(f1_by_m['turn']):4.1f} rnd={np.mean(f1_by_m['random_matched']):4.1f} "
                    f"ora={np.mean(f1_by_m['oracle_session']):4.1f}",
                    flush=True,
                )

        del cpu_kv
        torch.cuda.empty_cache()

    N_tot = len(cat_list)
    cats_arr = np.array(cat_list, dtype=np.int64)
    summary: dict[str, Any] = {
        "benchmark": f"LoCoMo10_E2E_Recall_N{N_tot}_B{args.budget}",
        "num_qas": N_tot,
        "budget": args.budget,
        "recent": args.recent,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "methods": {},
        "significance_47d_vs": {},
    }

    print(f"\n================ END-TO-END QWEN3-8B GENERATION RESULTS (N={N_tot}, B={args.budget}, h_max_sub64) ================")
    print(f"  {'Method':16s} | {'F1%':6s} | {'EM%':5s} | {'CT%':5s} | {'EvIntact%':9s} | {'Ev+Hdr%':7s} | {'Temp F1':7s} | {'MH F1':6s} | {'SH F1':6s}")
    for m in METHODS:
        f1a = np.array(f1_by_m[m], dtype=np.float64)
        ema = np.array(em_by_m[m], dtype=np.float64)
        cta = np.array(ct_by_m[m], dtype=np.float64)
        eva = np.array(ev_cov_by_m[m], dtype=np.float64)
        hda = np.array(ev_hdr_by_m[m], dtype=np.float64)
        temp_f1 = float(f1a[cats_arr == 2].mean()) if (cats_arr == 2).any() else 0.0
        mh_f1 = float(f1a[cats_arr == 1].mean()) if (cats_arr == 1).any() else 0.0
        sh_f1 = float(f1a[cats_arr == 4].mean()) if (cats_arr == 4).any() else 0.0
        summary["methods"][m] = {
            "f1_pct": round(float(f1a.mean()), 2),
            "em_pct": round(float(ema.mean()), 2),
            "contain_pct": round(float(cta.mean()), 2),
            "ev_intact_pct": round(float(eva.mean()), 2),
            "ev_plus_hdr_pct": round(float(hda.mean()), 2),
            "temporal_f1": round(temp_f1, 2),
            "multi_hop_f1": round(mh_f1, 2),
            "single_hop_f1": round(sh_f1, 2),
        }
        print(
            f"  {m:16s} | {f1a.mean():5.2f}% | {ema.mean():4.1f}% | {cta.mean():4.1f}% | "
            f"{eva.mean():8.2f}% | {hda.mean():6.2f}% | {temp_f1:6.2f}% | {mh_f1:5.2f}% | {sh_f1:5.2f}%"
        )

    print("\n================ PAIRED BOOTSTRAP SIGNIFICANCE (47D_semseg vs BASELINES on E2E F1) ================")
    a47 = np.array(f1_by_m["47D_semseg"], dtype=np.float64)
    for cmp_m in ["StreamingLLM", "fixed_128", "fixed_256", "fixed_matched", "turn", "random_matched", "oracle_session", "Full_KV"]:
        b = np.array(f1_by_m[cmp_m], dtype=np.float64)
        diff = float((a47 - b).mean())
        pv = paired_bootstrap_p(a47, b)
        summary["significance_47d_vs"][cmp_m] = {"diff_f1_pp": round(diff, 2), "p_value": round(pv, 5)}
        print(f"  47D vs {cmp_m:15s}: diff={diff:+6.2f} pp | p={pv:.4f}")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[DONE] Saved {out_dir / 'summary.json'} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
