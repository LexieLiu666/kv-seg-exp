#!/usr/bin/env python3
"""Deterministic Multi-Session LongMemEval_S Evaluation on Mini-SGLang.

Constructs a deterministic 32K-native multi-session haystack per question (preserving
ALL gold `answer_session_ids` plus deterministically sampled distractor sessions in
their original chronological order up to `--target-tokens`, default 22,000 tokens —
100% inside Qwen3-8B's native 32K RoPE window) and evaluates online semantic-boundary
KV compression vs Full KV (`none`), `AgentKV`, `Token`, `Turn`, and `Random`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zlib
from pathlib import Path
from typing import Any

from openai import OpenAI

ROOT = Path(os.environ.get("KV_SEG_ROOT", str(Path(__file__).resolve().parent)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from run_locomo_minisgl import strip_think, token_f1
from step3b_longctx_stress import parse_compact_events_detailed
from step3b_minisgl_bench import MODEL_PATH, _stop_server, launch_server

LME_PATH = ROOT / "data" / "longmemeval" / "longmemeval_s_cleaned.json"


def _approx_session_tokens(sess: list[dict[str, str]]) -> int:
    return sum(max(1, len(m.get("content", "")) // 4) + 8 for m in sess)


def build_lme_messages(item: dict[str, Any], target_tokens: int = 22000) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Select all answer sessions + deterministic distractor sessions up to `target_tokens` in chronological order."""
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
    msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with long-term memory across multiple past chat sessions "
                "with the user. Pay close attention to session dates, user facts, updates, and preferences."
            ),
        }
    ]

    for s_rank, idx in enumerate(ordered_idxs, 1):
        dt = dates[idx]
        sess = sessions[idx]
        for t_i, m in enumerate(sess):
            role = "user" if m.get("role") == "user" else "assistant"
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if t_i == 0:
                content = f"[Session {s_rank} | Date: {dt}]\n{content}"
            if len(msgs) == 1:
                if role == "assistant":
                    msgs.append({"role": "user", "content": f"[Session {s_rank} | Date: {dt}]"})
                msgs.append({"role": role, "content": content})
            elif msgs[-1]["role"] == role:
                msgs[-1]["content"] = msgs[-1]["content"] + "\n" + content
            else:
                msgs.append({"role": role, "content": content})

    if msgs[-1]["role"] == "user":
        msgs.append({"role": "assistant", "content": "Understood."})

    meta = {
        "num_sessions": len(ordered_idxs),
        "num_gold_sessions": len(gold_idxs),
        "est_history_tokens": used_toks,
        "num_messages": len(msgs),
    }
    return msgs, meta


def select_stratified_lme_subset(data: list[dict[str, Any]], max_tasks: int) -> list[dict[str, Any]]:
    if max_tasks <= 0 or max_tasks >= len(data):
        return data
    # Deterministic stratified sampling across question_types
    by_type: dict[str, list[dict[str, Any]]] = {}
    for x in data:
        by_type.setdefault(x["question_type"], []).append(x)
    types = sorted(by_type.keys())
    selected: list[dict[str, Any]] = []
    # Round-robin across question types so every category is proportionally represented
    ptrs = {t: 0 for t in types}
    while len(selected) < max_tasks:
        added = False
        for t in types:
            if len(selected) >= max_tasks:
                break
            if ptrs[t] < len(by_type[t]):
                selected.append(by_type[t][ptrs[t]])
                ptrs[t] += 1
                added = True
        if not added:
            break
    return selected


def run_lme_eval(
    *,
    gpu: str,
    port: int,
    plan: str,
    out_dir: Path,
    max_tasks: int,
    target_tokens: int,
    max_tokens: int,
    max_seq_len: int,
    memory_ratio: float,
    zero_kv_copy: bool,
    compact_after_prefill: bool,
    use_think: bool,
) -> dict[str, Any]:
    raw = json.loads(LME_PATH.read_text(encoding="utf-8"))
    items = select_stratified_lme_subset(raw, max_tasks)

    run_label = f"{plan}_t{target_tokens}_n{len(items)}_c1"
    run_dir = out_dir / run_label
    run_dir.mkdir(parents=True, exist_ok=True)
    res_path = run_dir / "results.jsonl"
    debug_dir = run_dir / "compact_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "server.log"

    done_rows: dict[str, dict[str, Any]] = {}
    if res_path.exists():
        for line in res_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_rows[r["question_id"]] = r

    todo = [x for x in items if x["question_id"] not in done_rows]
    print(
        f"[LME] plan={plan} gpu={gpu} port={port} total={len(items)} done={len(done_rows)} "
        f"todo={len(todo)} target_toks={target_tokens} zkc={zero_kv_copy}",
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
                for idx, item in enumerate(todo, 1):
                    msgs, meta = build_lme_messages(item, target_tokens=target_tokens)
                    q_date = item.get("question_date", "")
                    q_prompt = (
                        f"[Current Date: {q_date}]\n"
                        "Based on our previous chat sessions, answer the following question concisely "
                        "and directly (a short phrase, name, number, or date; no unnecessary explanation).\n"
                        f"Question: {item['question']}{think_suffix}"
                    )
                    msgs.append({"role": "user", "content": q_prompt})

                    sid = f"lme:{plan}:{item['question_id']}"
                    t0 = time.perf_counter()
                    err = None
                    raw_out = ""
                    prompt_tokens = 0
                    comp_tokens = 0
                    try:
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
                    gold = str(item["answer"])
                    f1, em, contain = token_f1(pred, gold)
                    row = {
                        "question_id": item["question_id"],
                        "question_type": item["question_type"],
                        "question": item["question"],
                        "gold": gold,
                        "pred": pred,
                        "raw_out": raw_out,
                        "f1": round(f1, 4),
                        "em": round(em, 4),
                        "contain": round(contain, 4),
                        "num_sessions": meta["num_sessions"],
                        "num_messages": meta["num_messages"],
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                        "latency_ms": round(dt_ms, 1),
                        "error": err,
                    }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_rows[item["question_id"]] = row

                    if idx % 15 == 0 or idx == len(todo):
                        cur_f1 = sum(r["f1"] for r in done_rows.values()) / len(done_rows)
                        cur_ct = sum(r["contain"] for r in done_rows.values()) / len(done_rows)
                        print(
                            f"  [{plan}] {len(done_rows):3d}/{len(items)} "
                            f"mean_F1={100*cur_f1:5.2f}% contain={100*cur_ct:5.2f}% "
                            f"toks={prompt_tokens} last={dt_ms:5.0f}ms",
                            flush=True,
                        )
        finally:
            _stop_server(proc)

    wall_s = time.perf_counter() - t_suite_start
    all_rows = [done_rows[x["question_id"]] for x in items if x["question_id"] in done_rows]
    by_type: dict[str, dict[str, Any]] = {}
    for qt in sorted({r["question_type"] for r in all_rows}):
        sub = [r for r in all_rows if r["question_type"] == qt]
        by_type[qt] = {
            "n": len(sub),
            "f1_pct": round(100.0 * sum(r["f1"] for r in sub) / len(sub), 2),
            "em_pct": round(100.0 * sum(r["em"] for r in sub) / len(sub), 2),
            "contain_pct": round(100.0 * sum(r["contain"] for r in sub) / len(sub), 2),
        }

    compact_stats = parse_compact_events_detailed(debug_dir) if plan != "none" else {"num_compactions": 0}
    summary = {
        "benchmark": "longmemeval_s_32k",
        "plan": plan,
        "target_tokens": target_tokens,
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
        "by_type": by_type,
        "compact": compact_stats,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[LME DONE] {plan}: overall={summary['overall']}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--port", type=int, default=30470)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "pilot_lme_minisgl")
    ap.add_argument("--max-tasks", type=int, default=60)
    ap.add_argument("--target-tokens", type=int, default=22000)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-seq-len", type=int, default=36000)
    ap.add_argument("--memory-ratio", type=float, default=0.78)
    ap.add_argument("--no-zero-kv-copy", action="store_true")
    ap.add_argument("--no-compact-after-prefill", action="store_true")
    ap.add_argument("--use-think", action="store_true")
    args = ap.parse_args()

    run_lme_eval(
        gpu=args.gpu,
        port=args.port,
        plan=args.plan,
        out_dir=args.out,
        max_tasks=args.max_tasks,
        target_tokens=args.target_tokens,
        max_tokens=args.max_tokens,
        max_seq_len=args.max_seq_len,
        memory_ratio=args.memory_ratio,
        zero_kv_copy=not args.no_zero_kv_copy,
        compact_after_prefill=not args.no_compact_after_prefill,
        use_think=args.use_think,
    )


if __name__ == "__main__":
    main()
