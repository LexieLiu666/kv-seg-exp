#!/usr/bin/env python3
"""Zero-Shot Cross-Family Transfer Benchmark for Frozen 47D Invariant MLP -> Spark-X2.5-4B.

Evaluates our frozen Qwen3-8B-trained 47D Invariant Boundary MLP (5,313 params, trained
exclusively on WorkBuddy OOD) ZERO-SHOT on a completely different non-Qwen architecture family:
  - Model: /mnt/docker-data/liuxiaoyu/models/Spark-X2.5-4B
  - Architecture: Spark2_5ForCausalLM (hidden_size=2560, 36L, head_dim=256, GELU,
    headwise sigmoid attn gate, 3:1 sliding+full attention — zero shared weights or tokenizer
    with Qwen3!).

Metrics reported on WorkBuddy corpus_120.jsonl (val + eval_ood splits):
  - ROC-AUC, Optimal-F1, Fixed-Threshold (0.50) F1 / Precision / Recall / Cut-Rate
  - Compares against Teacher Cut-Rate and Training-Free depth_0.67 baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from native_segmenter import MultiDepthHiddenHook, NativeHiddenSegmenter, resolve_depth_layer_indices


def format_msg_chatml(msg: dict[str, Any]) -> str:
    """Format a normalized message into ChatML matching step2_build_and_train.py."""
    role = msg["role"]
    content = str(msg.get("content") or "")
    tcs = msg.get("tool_calls") or []
    if role == "system":
        return f"<|im_start|>system\n{content}<|im_end|>\n"
    if role == "user":
        return f"<|im_start|>user\n{content}<|im_end|>\n"
    if role == "tool":
        return f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
    body = content
    if tcs:
        tc_blocks = [
            f'<tool_call>\n{json.dumps({"name": tc["name"], "arguments": tc["arguments"]}, ensure_ascii=False)}\n</tool_call>'
            for tc in tcs
        ]
        body = (body + "\n" if body else "") + "\n".join(tc_blocks)
    return f"<|im_start|>assistant\n{body}<|im_end|>\n"

DEFAULT_MODEL = Path("/mnt/docker-data/liuxiaoyu/models/Spark-X2.5-4B")
DEFAULT_CORPUS = ROOT / "runs" / "step2_native_mlp" / "corpus_120.jsonl"
DEFAULT_CKPT = ROOT / "runs" / "step2_native_mlp" / "invariant_mlp_v3_47d_qwen3_8b.pt"
DEFAULT_OUT = ROOT / "runs" / "step2_native_mlp" / "spark_x25_4b_zeroshot.json"


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = y_score[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _prf1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "pred_cut_rate": round(float(y_pred.mean()), 4),
        "true_cut_rate": round(float(y_true.mean()), 4),
    }


def format_msg_spark(msg: dict[str, Any]) -> str:
    """Format a normalized message using Spark-X2.5 native special tokens."""
    role = str(msg.get("role", "user")).lower()
    content = str(msg.get("content") or "")
    tcs = msg.get("tool_calls") or []
    if role == "system":
        return f"<｜start▁of▁sentence｜><|System|>\n{content}<｜end▁of▁sentence｜>"
    if role == "user":
        return f"<｜start▁of▁sentence｜><|User|>{content}<｜end▁of▁sentence｜>"
    if role == "tool":
        return f"<｜start▁of▁sentence｜><|User|><tool_response>\n{content}\n</tool_response><｜end▁of▁sentence｜>"
    body = content
    if tcs:
        tc_blocks = [
            f'<tool_call>\n{json.dumps({"name": tc["name"], "arguments": tc["arguments"]}, ensure_ascii=False)}\n</tool_call>'
            for tc in tcs
        ]
        body = (body + "\n" if body else "") + "\n".join(tc_blocks)
    return f"<｜start▁of▁sentence｜><|Bot|></think>{body}<｜end▁of▁sentence｜>"


def resolve_global_depth_layers(config: Any, rel_depths: tuple[float, ...] = (0.50, 0.67, 0.75)) -> list[int]:
    """Snap target relative depths to nearest full_attention layers for hybrid sliding+full models."""
    n_layers = int(getattr(config, "num_hidden_layers", 36))
    raw = resolve_depth_layer_indices(n_layers, rel_depths)
    layer_types = getattr(config, "layer_types", None)
    if not layer_types or len(layer_types) != n_layers:
        return raw
    full_idxs = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    if not full_idxs:
        return raw
    snapped: list[int] = []
    for idx in raw:
        best = min(full_idxs, key=lambda fi: (abs(fi - idx), -fi))
        snapped.append(best)
    return snapped


@torch.inference_mode()
def extract_traj_hidden(
    model: torch.nn.Module,
    tokenizer: Any,
    messages: list[dict[str, Any]],
    chunk_size: int = 2048,
    device: str = "cuda:0",
    use_native_template: bool = True,
    layer_indices_override: list[int] | None = None,
) -> tuple[list[list[np.ndarray]], list[int]]:
    """Chunked causal forward extracting 3-depth mean-pooled vectors per message."""
    full_ids: list[int] = []
    spans: list[tuple[int, int]] = []
    msg_lens: list[int] = []
    fmt_fn = format_msg_spark if use_native_template else format_msg_chatml
    for m in messages:
        txt = fmt_fn(m)
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if not ids:
            ids = [tokenizer.eos_token_id or 1]
        s = len(full_ids)
        full_ids.extend(ids)
        e = len(full_ids)
        spans.append((s, e))
        msg_lens.append(e - s)

    hook = MultiDepthHiddenHook(model)
    if layer_indices_override is not None:
        hook.layer_indices = list(layer_indices_override)
        hook._sums = [None] * len(hook.layer_indices)
        hook._counts = [0] * len(hook.layer_indices)
    with hook:
        hook.begin_multi_spans(len(spans))
        past_key_values = None
        pos = 0
        total = len(full_ids)
        while pos < total:
            end = min(total, pos + chunk_size)
            chunk_slices = []
            for s, e in spans:
                cs = max(0, s - pos)
                ce = min(end - pos, e - pos)
                chunk_slices.append((cs, ce) if ce > cs else (0, 0))
            hook.set_chunk_span_slices(chunk_slices)
            inp = torch.tensor([full_ids[pos:end]], dtype=torch.long, device=device)
            out = model(input_ids=inp, past_key_values=past_key_values, use_cache=True, logits_to_keep=1)
            past_key_values = out.past_key_values
            pos = end
        vecs = hook.finish_multi_spans()
    del past_key_values
    torch.cuda.empty_cache()
    return vecs, msg_lens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--splits", nargs="+", default=["eval_ood", "val"])
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--snap-full-attn", action="store_true", default=False)
    ap.add_argument("--use-native-template", action="store_true", default=False)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.perf_counter()
    with args.corpus.open("r", encoding="utf-8") as f:
        corpus = [json.loads(line) for line in f if line.strip()]
    target_rows = [r for r in corpus if r.get("split") in set(args.splits)]
    print(f"Loaded {len(target_rows)} trajectories from splits={args.splits}", flush=True)

    print(f"Loading non-Qwen model {args.model} (trust_remote_code=True)...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="eager",
        trust_remote_code=True,
    )
    model.eval()
    n_layers = int(getattr(model.config, "num_hidden_layers", 36))
    tap_layers = (
        resolve_global_depth_layers(model.config)
        if args.snap_full_attn
        else resolve_depth_layer_indices(n_layers)
    )
    print(
        f"Loaded {type(model).__name__} | hidden={model.config.hidden_size} | "
        f"layers={n_layers} | tap_layers={tap_layers} | native_tpl={args.use_native_template}",
        flush=True,
    )

    seg_mlp = NativeHiddenSegmenter(mode="native_mlp", ckpt_path=args.ckpt)
    seg_tf = NativeHiddenSegmenter(mode="native_tf")

    by_split: dict[str, dict[str, list[Any]]] = {
        sp: {"y": [], "p_mlp": [], "c_mlp": [], "p_tf": [], "c_tf": [], "x_raw": []}
        for sp in args.splits
    }

    for idx, row in enumerate(target_rows):
        sp = row["split"]
        msgs = row["messages"]
        t_labels = row["teacher_labels"]
        vecs_all, lens_all = extract_traj_hidden(
            model,
            tok,
            msgs,
            chunk_size=args.chunk_size,
            device="cuda:0",
            use_native_template=args.use_native_template,
            layer_indices_override=tap_layers,
        )
        non_sys = [
            (m, v, l)
            for m, v, l in zip(msgs, vecs_all, lens_all)
            if str(m.get("role", "")).lower() != "system"
        ]
        assert len(non_sys) == len(t_labels), (
            f"Alignment mismatch on {row['trial_id']}: non_sys={len(non_sys)} vs labels={len(t_labels)}"
        )
        seg_mlp.reset()
        seg_tf.reset()
        # Capture raw 47D features for online self-calibration check too
        from native_segmenter import MultiScaleInvariantState
        raw_state = MultiScaleInvariantState(include_is_tool=seg_mlp.state.include_is_tool)
        for (m, v, l), lbl in zip(non_sys, t_labels):
            role = str(m.get("role", "user")).lower()
            d_mlp = seg_mlp.step(v, role, l)
            d_tf = seg_tf.step(v, role, l)
            x_r, _ = raw_state.step_features(v, role, l)
            if lbl.get("scored", True):
                by_split[sp]["y"].append(1 if lbl["cut"] else 0)
                by_split[sp]["p_mlp"].append(float(d_mlp.get("probability", 0.0)))
                by_split[sp]["c_mlp"].append(1 if d_mlp.get("cut", False) else 0)
                by_split[sp]["p_tf"].append(float(d_tf.get("probability", 0.0)))
                by_split[sp]["c_tf"].append(1 if d_tf.get("cut", False) else 0)
                by_split[sp]["x_raw"].append(
                    x_r if x_r is not None else np.zeros(len(seg_mlp.feat_mean), dtype=np.float32)
                )
        if (idx + 1) % 5 == 0 or (idx + 1) == len(target_rows):
            print(f"  processed {idx + 1}/{len(target_rows)} trajectories ({time.perf_counter() - t0:.1f}s)", flush=True)

    summary: dict[str, Any] = {
        "model": str(args.model),
        "architecture": type(model).__name__,
        "hidden_size": int(model.config.hidden_size),
        "num_layers": n_layers,
        "tap_layers": tap_layers,
        "snap_full_attn": bool(args.snap_full_attn),
        "use_native_template": bool(args.use_native_template),
        "ckpt": str(args.ckpt),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "splits": {},
    }
    for sp, d in by_split.items():
        y = np.asarray(d["y"], dtype=np.int32)
        p_mlp = np.asarray(d["p_mlp"], dtype=np.float64)
        c_mlp = np.asarray(d["c_mlp"], dtype=np.int32)
        p_tf = np.asarray(d["p_tf"], dtype=np.float64)
        c_tf = np.asarray(d["c_tf"], dtype=np.int32)
        # Self-calibrated zero-shot (removing source Qwen3 feat_mean/feat_std offset, keeping frozen MLP weights)
        X = np.stack(d["x_raw"], axis=0).astype(np.float32)
        mu = X.mean(axis=0)
        sd = np.maximum(X.std(axis=0), 1e-6)
        with torch.inference_mode():
            logits_sc = seg_mlp.mlp(torch.from_numpy((X - mu) / sd)).squeeze(-1).numpy()
        p_sc = 1.0 / (1.0 + np.exp(-np.clip(logits_sc, -20.0, 20.0)))
        c_sc = (p_sc >= seg_mlp.threshold).astype(np.int32)
        summary["splits"][sp] = {
            "n_scored_msgs": int(len(y)),
            "mlp_47d_zeroshot": {
                "auc": round(_roc_auc(y, p_mlp), 4),
                **_prf1(y, c_mlp),
            },
            "mlp_47d_self_calibrated": {
                "auc": round(_roc_auc(y, p_sc), 4),
                **_prf1(y, c_sc),
            },
            "training_free_depth067": {
                "auc": round(_roc_auc(y, p_tf), 4),
                **_prf1(y, c_tf),
            },
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
