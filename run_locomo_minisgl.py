#!/usr/bin/env python3
"""Deterministic Multi-Episode LoCoMo10 Evaluation on Mini-SGLang.

Evaluates online semantic-boundary KV cache compression (47D Native SemSeg) vs
Full KV (`none`), per-head `AgentKV`, `StreamingLLM`, and shared-index zero-copy
controls (`token`, `token_bimodal_stageq`, `turn_bimodal_stageq`, `random_bimodal_stageq`)
on real multi-session, multi-topic conversations (19-32 sessions, 11K-22K tokens,
100% inside Qwen3-8B's native 32K RoPE window, zero LLM user-simulator noise).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import string
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from openai import OpenAI

ROOT = Path(os.environ.get("KV_SEG_ROOT", str(Path(__file__).resolve().parent)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from step3b_minisgl_bench import MODEL_PATH, _stop_server, launch_server
from step3b_longctx_stress import parse_compact_events_detailed

LOCOMO_PATH = ROOT / "data" / "locomo" / "locomo10.json"

CAT_NAMES = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}


def strip_think(text: str) -> str:
    if not text:
        return ""
    # Strip complete <think>...</think> blocks
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # If truncated inside <think>, strip everything from <think> onward
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0].strip()
    return cleaned


def normalize_answer(s: str) -> str:
    s = str(s).lower().replace(",", " ")
    # Remove punctuation
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    # Remove articles
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> tuple[float, float, float]:
    """Return (f1, em, recall_contain) matching standard LoCoMo / SQuAD evaluation."""
    p_norm = normalize_answer(pred)
    g_norm = normalize_answer(gold)
    if not g_norm:
        return (1.0 if not p_norm else 0.0), float(p_norm == g_norm), float(p_norm == g_norm)
    if not p_norm:
        return 0.0, 0.0, 0.0
    em = float(p_norm == g_norm)
    contain = float(g_norm in p_norm)
    p_toks = p_norm.split()
    g_toks = g_norm.split()
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, em, contain
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    f1 = 2 * prec * rec / (prec + rec)
    return f1, em, contain


def build_locomo_history_messages(conv_item: dict[str, Any]) -> list[dict[str, str]]:
    """Convert a LoCoMo conversation into strictly alternating ChatML (user/assistant) messages."""
    c = conv_item["conversation"]
    speaker_a = c["speaker_a"]
    speaker_b = c["speaker_b"]
    sess_keys = sorted(
        [k for k in c if k.startswith("session_") and not k.endswith("_date_time")],
        key=lambda x: int(x.split("_")[1]),
    )

    msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                f"You are reading a multi-session conversation between {speaker_a} and {speaker_b}. "
                "Pay close attention to dates, times, names, places, events, and preferences."
            ),
        }
    ]

    for sk in sess_keys:
        s_num = sk.split("_")[1]
        dt = c.get(f"{sk}_date_time", "")
        turns = c[sk]
        for t_idx, turn in enumerate(turns):
            spk = turn["speaker"]
            role = "user" if spk == speaker_a else "assistant"
            txt = turn.get("text", "").strip()
            cap = turn.get("blip_caption", "").strip()
            if cap:
                txt = f"{txt} [shared image: {cap}]" if txt else f"[shared image: {cap}]"
            prefix = f"[Session {s_num} | {dt}] " if t_idx == 0 else ""
            line = f"{prefix}{spk}: {txt}"

            # Enforce strict user/assistant alternation after system message
            if len(msgs) == 1:
                if role == "assistant":
                    msgs.append({"role": "user", "content": f"[Conversation start between {speaker_a} and {speaker_b}]"})
                msgs.append({"role": role, "content": line})
            elif msgs[-1]["role"] == role:
                msgs[-1]["content"] = msgs[-1]["content"] + "\n" + line
            else:
                msgs.append({"role": role, "content": line})

    # Ensure history ends with assistant so the final user question is strictly alternating
    if msgs[-1]["role"] == "user":
        msgs.append({"role": "assistant", "content": "Understood."})
    return msgs


def build_locomo_session_chunks(conv_item: dict[str, Any]) -> tuple[dict[str, str], list[list[dict[str, str]]]]:
    """Return (system_msg, [session_1_msgs, ..., session_S_msgs]) for true online streaming."""
    c = conv_item["conversation"]
    speaker_a = c["speaker_a"]
    speaker_b = c["speaker_b"]
    sess_keys = sorted(
        [k for k in c if k.startswith("session_") and not k.endswith("_date_time")],
        key=lambda x: int(x.split("_")[1]),
    )
    sys_msg = {
        "role": "system",
        "content": (
            f"You are reading a multi-session conversation between {speaker_a} and {speaker_b}. "
            "Pay close attention to dates, times, names, places, events, and preferences."
        ),
    }
    chunks: list[list[dict[str, str]]] = []
    for sk in sess_keys:
        s_num = sk.split("_")[1]
        dt = c.get(f"{sk}_date_time", "")
        turns = c[sk]
        s_msgs: list[dict[str, str]] = []
        for t_idx, turn in enumerate(turns):
            spk = turn["speaker"]
            role = "user" if spk == speaker_a else "assistant"
            txt = turn.get("text", "").strip()
            cap = turn.get("blip_caption", "").strip()
            if cap:
                txt = f"{txt} [shared image: {cap}]" if txt else f"[shared image: {cap}]"
            prefix = f"[Session {s_num} | {dt}] " if t_idx == 0 else ""
            line = f"{prefix}{spk}: {txt}"
            if not s_msgs:
                if role == "assistant":
                    s_msgs.append({"role": "user", "content": f"[Session {s_num} | {dt}]"})
                s_msgs.append({"role": role, "content": line})
            elif s_msgs[-1]["role"] == role:
                s_msgs[-1]["content"] = s_msgs[-1]["content"] + "\n" + line
            else:
                s_msgs.append({"role": role, "content": line})
        # Ensure chunk ends with a user turn so the server produces a 1-token ack & compacts online
        if s_msgs[-1]["role"] == "assistant":
            s_msgs.append({"role": "user", "content": f"[End of Session {s_num}] /no_think"})
        else:
            s_msgs[-1]["content"] = s_msgs[-1]["content"] + " /no_think"
        chunks.append(s_msgs)
    return sys_msg, chunks


def _min_evidence_session(ev_list: list[Any]) -> int:
    nums = []
    for e in ev_list or []:
        part = str(e).split(":")[0].lstrip("D")
        if part.isdigit():
            nums.append(int(part))
    return min(nums) if nums else 0


def run_locomo_eval(
    *,
    gpu: str,
    port: int,
    plan: str,
    out_dir: Path,
    conv_indices: list[int],
    categories: set[int],
    max_qa_per_conv: int,
    qa_stride: int = 1,
    max_tokens: int,
    max_seq_len: int,
    memory_ratio: float,
    zero_kv_copy: bool,
    compact_after_prefill: bool,
    use_think: bool,
    mode: str = "prefill_compact",
) -> dict[str, Any]:
    loco = json.loads(LOCOMO_PATH.read_text(encoding="utf-8"))
    run_label = f"{plan}_{mode}_c1" if mode != "prefill_compact" else f"{plan}_c1"
    run_dir = out_dir / run_label
    run_dir.mkdir(parents=True, exist_ok=True)
    res_path = run_dir / "results.jsonl"
    debug_dir = run_dir / "compact_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "server.log"

    # Build deterministic task list
    tasks: list[dict[str, Any]] = []
    conv_histories: dict[int, list[dict[str, str]]] = {}
    conv_chunks: dict[int, tuple[dict[str, str], list[list[dict[str, str]]]]] = {}
    for ci in conv_indices:
        item = loco[ci]
        conv_histories[ci] = build_locomo_history_messages(item)
        conv_chunks[ci] = build_locomo_session_chunks(item)
        qas = [
            (qi, q)
            for qi, q in enumerate(item["qa"])
            if int(q.get("category", 0)) in categories
        ]
        if qa_stride > 1:
            qas = qas[::qa_stride]
        if max_qa_per_conv > 0:
            qas = qas[:max_qa_per_conv]
        for qi, q in qas:
            gold = q.get("answer", q.get("adversarial_answer", ""))
            ev = q.get("evidence", [])
            tasks.append(
                {
                    "task_id": f"{item['sample_id']}_q{qi:03d}",
                    "conv_idx": ci,
                    "sample_id": item["sample_id"],
                    "qa_idx": qi,
                    "category": int(q["category"]),
                    "question": q["question"],
                    "gold": str(gold),
                    "evidence": ev,
                    "min_ev_sess": _min_evidence_session(ev),
                }
            )

    # Load existing results for resume
    done_rows: dict[str, dict[str, Any]] = {}
    if res_path.exists():
        for line in res_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_rows[r["task_id"]] = r

    todo = [t for t in tasks if t["task_id"] not in done_rows]
    print(
        f"[LOCOMO] plan={plan} gpu={gpu} port={port} total={len(tasks)} "
        f"done={len(done_rows)} todo={len(todo)} zkc={zero_kv_copy} cap={compact_after_prefill}",
        flush=True,
    )

    t_suite_start = time.perf_counter()
    if todo:
        proc = launch_server(
            gpu=gpu,
            port=port,
            eviction_plan=plan,
            compact_interval=128,
            compact_after_prefill=compact_after_prefill,
            zero_kv_copy=zero_kv_copy,
            debug_dir=debug_dir,
            log_path=log_path,
            memory_ratio=memory_ratio,
            max_seq_len=max_seq_len,
            max_extend_length=max_seq_len,
            max_running_requests=4,
            cuda_graph_max_bs=4,
        )
        try:
            client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", timeout=180.0)
            think_suffix = "" if use_think else " /no_think"
            with res_path.open("a", encoding="utf-8") as fout:
                for idx, t in enumerate(todo, 1):
                    q_prompt = (
                        "Based on the conversation above, answer the following question as concisely "
                        "as possible (just the exact short phrase, date, or name, with no explanation).\n"
                        f"Question: {t['question']}{think_suffix}"
                    )

                    sid = f"locomo:{mode}:{plan}:{t['task_id']}"
                    t0 = time.perf_counter()
                    err = None
                    raw_out = ""
                    prompt_tokens = 0
                    comp_tokens = 0
                    try:
                        if mode == "stream_sessions":
                            sys_msg, s_chunks = conv_chunks[t["conv_idx"]]
                            msgs: list[dict[str, str]] = [sys_msg]
                            for s_chunk in s_chunks:
                                msgs.extend(s_chunk)
                                ack_resp = client.chat.completions.create(
                                    model=str(MODEL_PATH),
                                    messages=msgs,
                                    temperature=0.0,
                                    max_tokens=1,
                                    extra_body={"session_id": sid, "top_k": 1},
                                )
                                ack_obj = ack_resp.choices[0].message
                                ack_ex = getattr(ack_obj, "model_extra", None) or {}
                                ack_raw = ack_ex.get("raw_content") if ack_ex.get("raw_content") is not None else (ack_obj.content or "")
                                msgs.append({"role": "assistant", "content": ack_raw})
                            msgs.append({"role": "user", "content": q_prompt})
                        else:
                            msgs = list(conv_histories[t["conv_idx"]])
                            msgs.append({"role": "user", "content": q_prompt})

                        resp = client.chat.completions.create(
                            model=str(MODEL_PATH),
                            messages=msgs,
                            temperature=0.0,
                            max_tokens=max_tokens,
                            extra_body={"session_id": sid, "top_k": 1},
                        )
                        msg_obj = resp.choices[0].message
                        extra = getattr(msg_obj, "model_extra", None) or {}
                        raw_out = extra.get("raw_content") if extra.get("raw_content") is not None else (msg_obj.content or "")
                        if resp.usage:
                            prompt_tokens = int(resp.usage.prompt_tokens or 0)
                            comp_tokens = int(resp.usage.completion_tokens or 0)
                    except Exception as e:
                        err = f"{type(e).__name__}: {e}"
                    finally:
                        try:
                            client.chat.completions.create(
                                model=str(MODEL_PATH),
                                messages=[{"role": "user", "content": "close"}],
                                max_tokens=1,
                                extra_body={"session_id": sid, "close_session": True},
                            )
                        except Exception:
                            pass
                    dt_ms = (time.perf_counter() - t0) * 1000.0

                    pred = strip_think(raw_out)
                    f1, em, contain = token_f1(pred, t["gold"])
                    row = {
                        "task_id": t["task_id"],
                        "sample_id": t["sample_id"],
                        "category": t["category"],
                        "cat_name": CAT_NAMES.get(t["category"], str(t["category"])),
                        "min_ev_sess": t.get("min_ev_sess", 0),
                        "question": t["question"],
                        "gold": t["gold"],
                        "pred": pred,
                        "raw_out": raw_out,
                        "f1": round(f1, 4),
                        "em": round(em, 4),
                        "contain": round(contain, 4),
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                        "latency_ms": round(dt_ms, 1),
                        "error": err,
                    }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_rows[t["task_id"]] = row

                    if idx % 20 == 0 or idx == len(todo):
                        cur_f1 = sum(r["f1"] for r in done_rows.values()) / len(done_rows)
                        cur_ct = sum(r["contain"] for r in done_rows.values()) / len(done_rows)
                        print(
                            f"  [{plan}] {len(done_rows):3d}/{len(tasks)} "
                            f"mean_F1={100*cur_f1:5.2f}% contain={100*cur_ct:5.2f}% "
                            f"last={dt_ms:5.0f}ms ({t['task_id']})",
                            flush=True,
                        )
        finally:
            _stop_server(proc)

    wall_s = time.perf_counter() - t_suite_start
    all_rows = [done_rows[t["task_id"]] for t in tasks if t["task_id"] in done_rows]
    by_cat: dict[str, dict[str, Any]] = {}
    for c_id in sorted(categories):
        sub = [r for r in all_rows if r["category"] == c_id]
        if not sub:
            continue
        by_cat[CAT_NAMES.get(c_id, str(c_id))] = {
            "n": len(sub),
            "f1_pct": round(100.0 * sum(r["f1"] for r in sub) / len(sub), 2),
            "em_pct": round(100.0 * sum(r["em"] for r in sub) / len(sub), 2),
            "contain_pct": round(100.0 * sum(r["contain"] for r in sub) / len(sub), 2),
        }

    compact_stats = parse_compact_events_detailed(debug_dir) if plan != "none" else {"num_compactions": 0}
    summary = {
        "benchmark": "locomo10",
        "plan": plan,
        "zero_kv_copy": zero_kv_copy,
        "compact_after_prefill": compact_after_prefill,
        "conv_indices": conv_indices,
        "num_tasks": len(all_rows),
        "errors": sum(1 for r in all_rows if r.get("error")),
        "overall": {
            "f1_pct": round(100.0 * sum(r["f1"] for r in all_rows) / max(len(all_rows), 1), 2),
            "em_pct": round(100.0 * sum(r["em"] for r in all_rows) / max(len(all_rows), 1), 2),
            "contain_pct": round(100.0 * sum(r["contain"] for r in all_rows) / max(len(all_rows), 1), 2),
            "mean_latency_ms": round(sum(r["latency_ms"] for r in all_rows) / max(len(all_rows), 1), 1),
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in all_rows) / max(len(all_rows), 1), 1),
            "wall_sec": round(wall_s, 1),
        },
        "by_category": by_cat,
        "compact": compact_stats,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[LOCOMO DONE] {plan}: overall={summary['overall']} by_cat={by_cat}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--port", type=int, default=30470)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "pilot_locomo_minisgl")
    ap.add_argument("--conv-indices", default="0,1,2", help="Comma-separated conversation indices (0..9)")
    ap.add_argument("--categories", default="1,2,3,4", help="QA categories (1..4 answerable, 5 adversarial)")
    ap.add_argument("--max-qa-per-conv", type=int, default=0, help="0 = all matching QAs in each selected conv")
    ap.add_argument("--qa-stride", type=int, default=1, help="Subsample stride for balanced session coverage")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--memory-ratio", type=float, default=0.78)
    ap.add_argument("--no-zero-kv-copy", action="store_true")
    ap.add_argument("--no-compact-after-prefill", action="store_true")
    ap.add_argument("--use-think", action="store_true")
    ap.add_argument("--mode", choices=["prefill_compact", "stream_sessions"], default="prefill_compact")
    args = ap.parse_args()

    conv_indices = [int(x) for x in args.conv_indices.split(",") if x.strip()]
    categories = {int(x) for x in args.categories.split(",") if x.strip()}
    run_locomo_eval(
        gpu=args.gpu,
        port=args.port,
        plan=args.plan,
        out_dir=args.out,
        conv_indices=conv_indices,
        categories=categories,
        max_qa_per_conv=args.max_qa_per_conv,
        qa_stride=args.qa_stride,
        max_tokens=args.max_tokens,
        max_seq_len=args.max_seq_len,
        memory_ratio=args.memory_ratio,
        zero_kv_copy=not args.no_zero_kv_copy,
        compact_after_prefill=not args.no_compact_after_prefill,
        use_think=args.use_think,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
