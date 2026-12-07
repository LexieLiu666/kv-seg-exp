#!/usr/bin/env python3
"""Step 2: Native hidden-state feature extraction, training-free probe, & Model-Agnostic Invariant MLP.

Pipeline stages (run via sub-flags so GPU 6 and GPU 7 can extract different models in parallel):
  1. --build-corpus   : Selects 120 balanced strictly non-test trajectories (30 each across code/web/security/office)
                        from WorkBuddy steps_full.jsonl, splits 80 train / 20 val / 20 eval_ood by trial_id,
                        and runs frozen teacher lychee_orig (Qwen3-Embedding-0.6B) to record exact teacher labels.
  2. --extract-model  : Runs single-pass chunked causal prefill with any LLM (Qwen3-8B / Qwen3.5-9B / Qwen3.5-4B)
                        using MultiDepthHiddenHook at relative depths (0.50, 0.67, 0.75, 1.00) and saves per-message
                        L2-normalized hidden states to .npz.
  3. --train-and-eval : Evaluates (a) Training-Free native hidden-state segmentation,
                        (b) Model-Agnostic 34-dim Invariant MLP (trained ONLY on Qwen3-8B train),
                        (c) Single-Model Raw-H_t (4096D) MLP baseline,
                        and measures ZERO-SHOT cross-model transfer (Qwen3-8B -> Qwen3.5-9B & Qwen3.5-4B)
                        under BOTH teacher-forced AND true closed-loop online rollout!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import transformers
from transformers import AutoConfig, AutoTokenizer

from kv_eviction import LocalLycheeChunkerWrapper
from native_segmenter import (
    INV_FEATURE_DIM,
    REL_DEPTHS,
    InvariantBoundaryMLP,
    MultiDepthHiddenHook,
    OnlineInvariantState,
    _l2_normalize,
)

LYCHEE_REPO = Path("/mnt/docker-data/liangke/lychee_step_data/src/LycheeMem")
DEFAULT_EMB = Path("/mnt/docker-data/liangke/models/Qwen3-Embedding-0.6B")
STEPS_FULL = Path("/mnt/docker-data/liangke/lychee_step_data/inputs/steps_full.jsonl")
DEFAULT_OUT = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step2_native_mlp")


def _normalize_tool_calls(raw_tcs: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out = []
    for tc in raw_tcs or []:
        if "function" in tc and isinstance(tc["function"], dict):
            fn = tc["function"]
            name = str(fn.get("name") or "tool")
            args = fn.get("arguments", {})
        else:
            name = str(tc.get("name") or "tool")
            args = tc.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {"value": args}
        out.append({"name": name, "arguments": args})
    return out


def msg_to_lychee_turns(msg: dict[str, Any]) -> list[dict[str, str]]:
    """Exact mirror of run_bfcl_kv_v3.message_to_lychee_turns."""
    turns = []
    if msg.get("content"):
        turns.append({"role": msg["role"], "content": str(msg["content"])})
    for tc in msg.get("tool_calls") or []:
        turns.append({
            "role": "assistant",
            "content": f"tool_call {tc['name']}({json.dumps(tc['arguments'], ensure_ascii=False, sort_keys=True)})",
        })
    return turns


def format_msg_chatml(msg: dict[str, Any]) -> str:
    """Format a normalized message into Qwen3 ChatML matching run_bfcl_kv_v3.py."""
    role = msg["role"]
    content = str(msg.get("content") or "")
    tcs = msg.get("tool_calls") or []
    if role == "system":
        return f"<|im_start|>system\n{content}<|im_end|>\n"
    if role == "user":
        return f"<|im_start|>user\n{content}<|im_end|>\n"
    if role == "tool":
        return f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
    # assistant
    body = content
    if tcs:
        tc_blocks = []
        for tc in tcs:
            tc_blocks.append(
                f'<tool_call>\n{json.dumps({"name": tc["name"], "arguments": tc["arguments"]}, ensure_ascii=False)}\n</tool_call>'
            )
        body = (body + "\n" if body else "") + "\n".join(tc_blocks)
    return f"<|im_start|>assistant\n{body}<|im_end|>\n"


# ---------------------------------------------------------------------------
# Stage 1: Build Balanced Strictly Non-Test Corpus + Teacher Labels
# ---------------------------------------------------------------------------

def build_corpus(out_dir: Path, per_domain: int = 30, max_chars_traj: int = 95000, emb_device: str = "cuda:0") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "corpus_120.jsonl"
    print(f"[STAGE 1] Scanning {STEPS_FULL} for complete multi-domain trajectories...", flush=True)
    t0 = time.perf_counter()

    # Keep the longest snapshot per trial_id (streaming so peak RAM stays tiny!)
    best_by_trial: dict[str, tuple[int, list[dict[str, Any]]]] = {}
    with STEPS_FULL.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            tid = str(row.get("trial_id") or "")
            msgs = row.get("messages") or []
            prev = best_by_trial.get(tid)
            if prev is None or len(msgs) > prev[0]:
                best_by_trial[tid] = (len(msgs), msgs)

    print(f"[STAGE 1] Scanned {len(best_by_trial)} unique trials in {time.perf_counter() - t0:.1f}s", flush=True)

    by_domain: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    for tid in sorted(best_by_trial.keys()):
        dom = tid.split("/")[0]
        _, raw_msgs = best_by_trial[tid]
        norm_msgs = []
        total_chars = 0
        for m in raw_msgs:
            role = str(m.get("role") or "").lower()
            if role not in ("system", "user", "assistant", "tool"):
                continue
            content = str(m.get("content") or "")
            # Cap single ultra-huge system/tool text at 16K chars (~4K tok) so trajectory fits cleanly in 28K tok
            if role == "system" and len(content) > 6000:
                content = content[:6000]
            elif len(content) > 12000:
                content = content[:6000] + "\n...\n" + content[-6000:]
            tcs = _normalize_tool_calls(m.get("tool_calls")) if role == "assistant" else []
            if role != "system" and not content.strip() and not tcs:
                continue
            norm_msgs.append({"role": role, "content": content, "tool_calls": tcs})
            total_chars += len(content)
        non_sys = [m for m in norm_msgs if m["role"] != "system"]
        if len(non_sys) < 10:
            continue
        # Truncate very long trajectories to first 55 non-system messages & max_chars_traj
        kept = []
        acc_c = 0
        non_sys_cnt = 0
        for m in norm_msgs:
            if m["role"] == "system":
                kept.append(m)
                acc_c += len(m["content"])
                continue
            if non_sys_cnt >= 55 or (non_sys_cnt >= 12 and acc_c + len(m["content"]) > max_chars_traj):
                break
            kept.append(m)
            acc_c += len(m["content"])
            non_sys_cnt += 1
        if non_sys_cnt >= 10:
            by_domain[dom].append((tid, kept))

    # Deterministic balanced selection: train (20/dom), val (5/dom), eval_ood (5/dom)
    selected: list[dict[str, Any]] = []
    for dom in sorted(by_domain.keys()):
        cands = by_domain[dom]
        # Sort stably by length-stratified stride so train/val/eval_ood share similar length distributions
        cands.sort(key=lambda x: (len(x[1]), x[0]))
        if len(cands) > per_domain:
            idxs = np.linspace(0, len(cands) - 1, num=per_domain).round().astype(int).tolist()
            picked = [cands[i] for i in idxs]
        else:
            picked = cands
        for rank_i, (tid, msgs) in enumerate(picked):
            # Strided split: every 6th -> eval_ood, every 6th+3 -> val, rest -> train (20/5/5 per 30)
            mod = rank_i % 6
            if mod == 5:
                split = "eval_ood"
            elif mod == 2:
                split = "val"
            else:
                split = "train"
            selected.append({"trial_id": tid, "domain": dom, "split": split, "messages": msgs})

    print(
        f"[STAGE 1] Selected {len(selected)} trials: "
        + ", ".join(f"{sp}={sum(1 for x in selected if x['split']==sp)}" for sp in ("train", "val", "eval_ood")),
        flush=True,
    )

    # Label every non-system message with exact frozen lychee_orig teacher on GPU
    print(f"[STAGE 1] Running frozen teacher lychee_orig ({DEFAULT_EMB}) on {emb_device}...", flush=True)
    chunker = LocalLycheeChunkerWrapper(
        lychee_repo=LYCHEE_REPO,
        embedding_model_path=DEFAULT_EMB,
        mode="lychee_orig",
        cut_probability=0.50,
        device=emb_device,
    )
    t_lab = time.perf_counter()
    tot_scored = 0
    tot_cuts = 0
    with corpus_path.open("w", encoding="utf-8") as fout:
        for idx, item in enumerate(selected):
            tid = item["trial_id"]
            chunker.reset(tid)
            teacher_labels = []
            non_sys_msgs = [m for m in item["messages"] if m["role"] != "system"]
            for m_i, m in enumerate(non_sys_msgs):
                dec = chunker.step(tid, msg_to_lychee_turns(m))
                is_first = m_i == 0
                cut = False if is_first else bool(dec.get("cut", False))
                prob = 0.0 if is_first else float(dec.get("probability") or 0.0)
                surp = 0.0 if is_first else float(dec.get("semantic_surprise") or 0.0)
                teacher_labels.append({"cut": cut, "prob": prob, "surprise": surp, "scored": not is_first})
                if not is_first:
                    tot_scored += 1
                    if cut:
                        tot_cuts += 1
            item["teacher_labels"] = teacher_labels
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            if (idx + 1) % 30 == 0:
                print(f"  Labeled {idx+1}/{len(selected)} trials ({tot_cuts}/{tot_scored} cuts = {100*tot_cuts/max(1,tot_scored):.1f}%)", flush=True)

    print(
        f"[STAGE 1] Done in {time.perf_counter() - t_lab:.1f}s -> {corpus_path} "
        f"(total scored={tot_scored}, cuts={tot_cuts} [{100*tot_cuts/max(1,tot_scored):.1f}%])",
        flush=True,
    )
    return corpus_path


# ---------------------------------------------------------------------------
# Stage 2: Extract Multi-Depth Native Hidden States for Any LLM
# ---------------------------------------------------------------------------

def load_any_llm(model_dir: Path, device: str):
    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    arch = (cfg.architectures or ["AutoModelForCausalLM"])[0]
    cls = getattr(transformers, arch, transformers.AutoModelForCausalLM)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = cls.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=device,
        local_files_only=True,
    ).eval()
    return model, tokenizer


@torch.inference_mode()
def extract_model_features(
    corpus_path: Path,
    model_dir: Path,
    model_tag: str,
    out_dir: Path,
    splits: set[str] | None = None,
    chunk_size: int = 2048,
    device: str = "cuda:0",
) -> Path:
    print(f"[STAGE 2] Loading {model_dir} ({model_tag}) on {device}...", flush=True)
    t0 = time.perf_counter()
    model, tok = load_any_llm(model_dir, device=device)
    print(f"[STAGE 2] Loaded {model_tag} in {time.perf_counter() - t0:.1f}s", flush=True)

    rows = [json.loads(l) for l in corpus_path.open("r", encoding="utf-8") if l.strip()]
    if splits is not None:
        rows = [r for r in rows if r["split"] in splits]

    # Store per-trajectory packed arrays cleanly in a single compressed/uncompressed npz
    records_meta: list[dict[str, Any]] = []
    all_vecs: list[np.ndarray] = []  # each [M_i, 4, D] float16
    t_ext = time.perf_counter()

    with MultiDepthHiddenHook(model, rel_depths=REL_DEPTHS) as hook:
        print(f"[STAGE 2] Hooked relative depths {REL_DEPTHS} -> layers {hook.layer_indices} on {len(rows)} trials", flush=True)
        for idx, item in enumerate(rows):
            msgs = item["messages"]
            # Tokenize entire trajectory and track exact [start, end) spans of non-system messages
            full_ids: list[int] = []
            non_sys_spans: list[tuple[int, int]] = []
            non_sys_roles: list[str] = []
            non_sys_tok_lens: list[int] = []

            for m in msgs:
                txt = format_msg_chatml(m)
                m_ids = tok.encode(txt, add_special_tokens=False)
                s = len(full_ids)
                full_ids.extend(m_ids)
                e = len(full_ids)
                if m["role"] != "system":
                    non_sys_spans.append((s, e))
                    non_sys_roles.append(m["role"])
                    non_sys_tok_lens.append(max(1, e - s))

            assert len(non_sys_spans) == len(item["teacher_labels"]), (
                f"Span mismatch on {item['trial_id']}: {len(non_sys_spans)} vs {len(item['teacher_labels'])}"
            )

            # Single streaming chunked prefill pass with KV cache (logits_to_keep=1 saves ~1.2GB/chunk)
            seq_len = len(full_ids)
            eff_chunk = 1024 if seq_len > 18000 else chunk_size
            inp_all = torch.tensor([full_ids], dtype=torch.long, device=device)
            hook.begin_multi_spans(len(non_sys_spans))
            pkv = None
            pos = 0
            while pos < seq_len:
                nxt = min(pos + eff_chunk, seq_len)
                # Compute local [s_loc, e_loc) slice within [pos, nxt) for each message span
                chunk_slices = []
                for s_g, e_g in non_sys_spans:
                    s_l = max(0, s_g - pos)
                    e_l = max(s_l, min(nxt, e_g) - pos)
                    chunk_slices.append((s_l, e_l))
                hook.set_chunk_span_slices(chunk_slices)
                pos_ids = torch.arange(pos, nxt, dtype=torch.long, device=device).unsqueeze(0)
                out = model(
                    input_ids=inp_all[:, pos:nxt],
                    position_ids=pos_ids,
                    past_key_values=pkv,
                    use_cache=True,
                    logits_to_keep=1,
                )
                pkv = out.past_key_values
                del out
                pos = nxt
            span_vecs = hook.finish_multi_spans()  # list[M_i] of list[4] of [D]
            del pkv, inp_all
            if seq_len >= 10000:
                torch.cuda.empty_cache()

            arr = np.stack([np.stack(v4, axis=0) for v4 in span_vecs], axis=0).astype(np.float16)  # [M_i, 4, D]
            all_vecs.append(arr)
            records_meta.append({
                "trial_id": item["trial_id"],
                "domain": item["domain"],
                "split": item["split"],
                "seq_len": seq_len,
                "num_msgs": len(non_sys_spans),
                "roles": non_sys_roles,
                "tok_lens": non_sys_tok_lens,
                "teacher_labels": item["teacher_labels"],
            })
            if (idx + 1) % 20 == 0 or (idx + 1) == len(rows):
                print(
                    f"  [{model_tag}] Extracted {idx+1}/{len(rows)} trials "
                    f"(last seq_len={seq_len}, shape={arr.shape}, elapsed={time.perf_counter()-t_ext:.1f}s)",
                    flush=True,
                )

    out_path = out_dir / f"hidden_{model_tag}.npz"
    offsets = np.zeros(len(all_vecs) + 1, dtype=np.int64)
    for i, a in enumerate(all_vecs):
        offsets[i + 1] = offsets[i] + a.shape[0]
    cat_vecs = np.concatenate(all_vecs, axis=0)  # [TotalMsgs, 4, D] float16
    np.savez(
        out_path,
        vecs=cat_vecs,
        offsets=offsets,
        meta_json=np.array(json.dumps(records_meta, ensure_ascii=False)),
        model_tag=np.array(model_tag),
        rel_depths=np.array(REL_DEPTHS, dtype=np.float32),
    )
    print(f"[STAGE 2] Saved {out_path} ({cat_vecs.shape}, {out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 3: Training-Free Probe + Invariant MLP + Raw-H_t Baseline + Zero-Shot Transfer
# ---------------------------------------------------------------------------

def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    # Average ties cleanly
    sorted_s = y_score[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    sum_pos_ranks = ranks[pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _metrics_at_thresh(y_true: np.ndarray, y_prob: np.ndarray, thresh: float) -> dict[str, float]:
    pred = (y_prob >= thresh).astype(np.int32)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "auc": round(_roc_auc(y_true, y_prob), 4),
        "f1": round(f1, 4),
        "prec": round(prec, 4),
        "rec": round(rec, 4),
        "pred_cut_rate": round(float(pred.mean()), 4),
        "true_cut_rate": round(float(y_true.mean()), 4),
    }


def load_extracted(npz_path: Path) -> list[dict[str, Any]]:
    data = np.load(npz_path, allow_pickle=False)
    vecs = data["vecs"].astype(np.float32)  # [N_tot, 4, D]
    offsets = data["offsets"]
    metas = json.loads(str(data["meta_json"]))
    trials = []
    for i, m in enumerate(metas):
        s, e = int(offsets[i]), int(offsets[i + 1])
        m["vecs"] = vecs[s:e]  # [M_i, 4, D]
        trials.append(m)
    return trials


def build_teacher_forced_dataset(trials: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (X_inv [N,34], X_raw_d2 [N,D], y_cut [N], y_prob [N]) using teacher-forced states."""
    xs_inv, xs_raw, ys_cut, ys_prob = [], [], [], []
    for tr in trials:
        st = OnlineInvariantState()
        vecs = tr["vecs"]
        roles = tr["roles"]
        tlens = tr["tok_lens"]
        labs = tr["teacher_labels"]
        for i in range(len(labs)):
            v_list = [vecs[i, d] for d in range(len(REL_DEPTHS))]
            if i == 0:
                st.update(v_list, roles[i], tlens[i], cut=False, surprises=[0.0] * len(REL_DEPTHS))
                continue
            x_inv, meta = st.compute_features(v_list, roles[i], tlens[i])
            xs_inv.append(x_inv)
            xs_raw.append(_l2_normalize(vecs[i, 2]))  # depth 0.75 raw H_t
            ys_cut.append(1 if labs[i]["cut"] else 0)
            ys_prob.append(float(labs[i]["prob"]))
            st.update(v_list, roles[i], tlens[i], cut=bool(labs[i]["cut"]), surprises=meta["surprises"])
    return (
        np.stack(xs_inv, axis=0).astype(np.float32),
        np.stack(xs_raw, axis=0).astype(np.float32),
        np.asarray(ys_cut, dtype=np.int32),
        np.asarray(ys_prob, dtype=np.float32),
    )


@torch.inference_mode()
def eval_closed_loop_mlp(
    trials: list[dict[str, Any]],
    model: nn.Module,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    threshold: float,
    mode: str = "invariant",
) -> dict[str, float]:
    """True online closed-loop evaluation where the MLP's OWN cut decisions update the running segment state!"""
    model.eval()
    ys_true, ys_prob = [], []
    t0 = time.perf_counter()
    n_steps = 0
    for tr in trials:
        st = OnlineInvariantState()
        vecs = tr["vecs"]
        roles = tr["roles"]
        tlens = tr["tok_lens"]
        labs = tr["teacher_labels"]
        for i in range(len(labs)):
            v_list = [vecs[i, d] for d in range(len(REL_DEPTHS))]
            if i == 0:
                st.update(v_list, roles[i], tlens[i], cut=False, surprises=[0.0] * len(REL_DEPTHS))
                continue
            x_inv, meta = st.compute_features(v_list, roles[i], tlens[i])
            x_in = x_inv if mode == "invariant" else _l2_normalize(vecs[i, 2])
            x_norm = (x_in - feat_mean) / np.maximum(feat_std, 1e-6)
            logit = float(model(torch.from_numpy(x_norm).unsqueeze(0)).item())
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
            cut = prob >= threshold
            st.update(v_list, roles[i], tlens[i], cut=cut, surprises=meta["surprises"])
            ys_true.append(1 if labs[i]["cut"] else 0)
            ys_prob.append(prob)
            n_steps += 1
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / max(1, n_steps)
    m = _metrics_at_thresh(np.asarray(ys_true), np.asarray(ys_prob), threshold)
    m["ms_per_step"] = round(ms_per_step, 4)
    return m


def train_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    y_prob_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    hidden1: int = 64,
    hidden2: int = 32,
    epochs: int = 80,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
) -> tuple[InvariantBoundaryMLP, np.ndarray, np.ndarray, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = np.maximum(X_tr.std(axis=0), 1e-5).astype(np.float32)
    Xtr_n = torch.from_numpy((X_tr - mean) / std)
    Xva_n = torch.from_numpy((X_va - mean) / std)
    # Soft + hard hybrid target (0.7 hard cut + 0.3 soft teacher prob) improves calibration!
    ytr_t = torch.from_numpy((0.7 * y_tr.astype(np.float32) + 0.3 * y_prob_tr.astype(np.float32)))

    model = InvariantBoundaryMLP(in_dim=X_tr.shape[1], hidden1=hidden1, hidden2=hidden2, dropout=0.15)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_state = None
    bs = 128
    n = Xtr_n.shape[0]
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            opt.zero_grad()
            logits = model(Xtr_n[idx])
            loss = loss_fn(logits, ytr_t[idx])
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

    model.load_state_dict(best_state)
    model.eval()
    # Select clean F1-optimal threshold strictly on validation set
    with torch.inference_mode():
        va_probs = torch.sigmoid(model(Xva_n)).numpy()
    best_th, best_f1 = 0.50, -1.0
    for th in np.linspace(0.20, 0.80, 61):
        f1 = _metrics_at_thresh(y_va, va_probs, float(th))["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return model, mean, std, best_th


def train_and_eval_all(out_dir: Path) -> None:
    p_8b = out_dir / "hidden_qwen3_8b.npz"
    trials_8b = load_extracted(p_8b)
    tr_8b = [t for t in trials_8b if t["split"] == "train"]
    va_8b = [t for t in trials_8b if t["split"] == "val"]
    ev_8b = [t for t in trials_8b if t["split"] == "eval_ood"]

    Xtr_inv, Xtr_raw, ytr, yptr = build_teacher_forced_dataset(tr_8b)
    Xva_inv, Xva_raw, yva, _ = build_teacher_forced_dataset(va_8b)
    Xev_inv, Xev_raw, yev, _ = build_teacher_forced_dataset(ev_8b)
    print(f"\n[STAGE 3] Qwen3-8B dataset: train={len(ytr)} (pos={ytr.mean():.3f}), val={len(yva)}, eval_ood={len(yev)}", flush=True)

    # --- 3.1 Training-Free Native Hidden-State Probe (each depth + multi-depth average) ---
    print("\n=== [Step 2.1] Training-Free Native Qwen3-8B Hidden-State Cosine Probe (eval_ood) ===")
    tf_report = {}
    for d_i, depth in enumerate(REL_DEPTHS):
        # feature indices per depth: [prev_sim, centroid_sim, tail_sim, surprise, robust_z, coh_drop]
        surp_va = Xva_inv[:, d_i * 6 + 3]
        surp_ev = Xev_inv[:, d_i * 6 + 3]
        rz_ev = Xev_inv[:, d_i * 6 + 4]
        coh_ev = Xev_inv[:, d_i * 6 + 5]
        auc_surp = _roc_auc(yev, surp_ev)
        auc_rz = _roc_auc(yev, rz_ev)
        # Simple zero-training combo score (normalized online z + cohesion)
        combo_va = 0.75 * Xva_inv[:, d_i * 6 + 4] + 6.0 * Xva_inv[:, d_i * 6 + 5]
        combo_ev = 0.75 * rz_ev + 6.0 * coh_ev
        # Pick threshold on val only
        best_th, best_f1 = 0.5, -1.0
        for th in np.linspace(-1.0, 3.0, 81):
            f1 = _metrics_at_thresh(yva, combo_va, float(th))["f1"]
            if f1 > best_f1:
                best_f1, best_th = f1, float(th)
        m_ev = _metrics_at_thresh(yev, combo_ev, best_th)
        tf_report[f"depth_{depth:.2f}"] = {"auc_surprise": round(auc_surp, 4), "auc_robust_z": round(auc_rz, 4), **m_ev, "val_th": round(best_th, 3)}
        print(f"  depth={depth:.2f} | surprise AUC={auc_surp:.4f} | robust_z AUC={auc_rz:.4f} | combo AUC={m_ev['auc']:.4f} F1={m_ev['f1']:.4f} cut_rate={m_ev['pred_cut_rate']:.3f}", flush=True)

    # Multi-depth mean surprise
    mean_surp_ev = np.mean([Xev_inv[:, d * 6 + 3] for d in range(len(REL_DEPTHS))], axis=0)
    mean_combo_va = np.mean([0.75 * Xva_inv[:, d * 6 + 4] + 6.0 * Xva_inv[:, d * 6 + 5] for d in range(len(REL_DEPTHS))], axis=0)
    mean_combo_ev = np.mean([0.75 * Xev_inv[:, d * 6 + 4] + 6.0 * Xev_inv[:, d * 6 + 5] for d in range(len(REL_DEPTHS))], axis=0)
    best_th_m, best_f1_m = 0.5, -1.0
    for th in np.linspace(-1.0, 3.0, 81):
        f1 = _metrics_at_thresh(yva, mean_combo_va, float(th))["f1"]
        if f1 > best_f1_m:
            best_f1_m, best_th_m = f1, float(th)
    m_multi = _metrics_at_thresh(yev, mean_combo_ev, best_th_m)
    tf_report["multi_depth_mean"] = {"auc_surprise": round(_roc_auc(yev, mean_surp_ev), 4), **m_multi, "val_th": round(best_th_m, 3)}
    print(f"  multi-depth | surprise AUC={_roc_auc(yev, mean_surp_ev):.4f} | combo AUC={m_multi['auc']:.4f} F1={m_multi['f1']:.4f} cut_rate={m_multi['pred_cut_rate']:.3f}", flush=True)

    # --- 3.2 Train Model-Agnostic Invariant MLP (34D) vs Single-Model Raw-H_t MLP (4096D) ---
    print("\n=== [Step 2.2] Training Model-Agnostic Invariant MLP (34D) vs Raw-H_t MLP (4096D) on Qwen3-8B ===")
    inv_mlp, inv_mean, inv_std, inv_th = train_mlp(Xtr_inv, ytr, yptr, Xva_inv, yva, hidden1=64, hidden2=32, epochs=90, lr=2e-3)
    raw_mlp, raw_mean, raw_std, raw_th = train_mlp(Xtr_raw, ytr, yptr, Xva_raw, yva, hidden1=128, hidden2=64, epochs=40, lr=5e-4, weight_decay=1e-2)

    ckpt_path = out_dir / "invariant_mlp_qwen3_8b.pt"
    torch.save({
        "in_dim": INV_FEATURE_DIM,
        "hidden1": 64,
        "hidden2": 32,
        "state_dict": inv_mlp.state_dict(),
        "feat_mean": inv_mean,
        "feat_std": inv_std,
        "threshold": inv_th,
        "rel_depths": REL_DEPTHS,
        "trained_on": "Qwen3-8B_WorkBuddy_80trials",
    }, ckpt_path)
    print(f"Saved Invariant MLP checkpoint -> {ckpt_path} (params={sum(p.numel() for p in inv_mlp.parameters())}, val_th={inv_th:.3f})", flush=True)

    # --- 3.3 Evaluate In-Model AND Zero-Shot Cross-Model Transfer (Closed-Loop!) ---
    transfer_report: dict[str, Any] = {"training_free_8b": tf_report, "models": {}}
    print("\n=== [Step 2.2] CLOSED-LOOP ZERO-SHOT CROSS-MODEL TRANSFER TABLE (trained ONLY on Qwen3-8B) ===")
    for tag in ("qwen3_8b", "qwen35_9b", "qwen35_4b", "qwen35_2b"):
        fp = out_dir / f"hidden_{tag}.npz"
        if not fp.exists():
            continue
        trs = [t for t in load_extracted(fp) if t["split"] == "eval_ood"]
        inv_m = eval_closed_loop_mlp(trs, inv_mlp, inv_mean, inv_std, inv_th, mode="invariant")
        if trs[0]["vecs"].shape[-1] == Xtr_raw.shape[-1]:
            raw_m = eval_closed_loop_mlp(trs, raw_mlp, raw_mean, raw_std, raw_th, mode="raw")
        else:
            raw_m = {"status": f"INCOMPATIBLE_DIM ({trs[0]['vecs'].shape[-1]} != {Xtr_raw.shape[-1]})"}
        transfer_report["models"][tag] = {"invariant_mlp_34d": inv_m, "raw_ht_mlp_4096d": raw_m}
        raw_str = (
            f"AUC={raw_m['auc']:.4f} F1={raw_m['f1']:.4f} cut={raw_m['pred_cut_rate']:.3f}"
            if "auc" in raw_m else raw_m["status"]
        )
        print(
            f"  {tag:10s} (D={trs[0]['vecs'].shape[-1]:4d}) | "
            f"Invariant-34D: AUC={inv_m['auc']:.4f} F1={inv_m['f1']:.4f} cut={inv_m['pred_cut_rate']:.3f} ({inv_m['ms_per_step']:.3f}ms) | "
            f"Raw-4096D: {raw_str}",
            flush=True,
        )

    rep_path = out_dir / "step2_offline_report.json"
    rep_path.write_text(json.dumps(transfer_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full Step 2 offline report -> {rep_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--build-corpus", action="store_true")
    ap.add_argument("--extract-model", type=Path, default=None)
    ap.add_argument("--model-tag", type=str, default=None)
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--train-and-eval", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    corpus_path = args.out / "corpus_120.jsonl"
    if args.build_corpus:
        build_corpus(args.out, emb_device=args.device)
    if args.extract_model is not None:
        tag = args.model_tag or args.extract_model.name.lower().replace("-", "_").replace(".", "")
        splits = set(args.splits) if args.splits else None
        extract_model_features(corpus_path, args.extract_model, tag, args.out, splits=splits, device=args.device)
    if args.train_and_eval:
        train_and_eval_all(args.out)


if __name__ == "__main__":
    main()
