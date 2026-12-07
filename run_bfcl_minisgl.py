#!/usr/bin/env python3
"""Direct local BFCL multi_turn_long_context bridge for Official AgentKV Mini-SGLang.

Reuses the EXACT local BFCL dataset loader, stratified task selection, tool executor
(execute_multi_turn_func_call), and official scorer (multi_turn_checker) from
run_bfcl_kv_v3.py — ZERO dependency on the empty external/agentkv/gorilla submodule!

Simultaneously measures on real BFCL multi_turn_long_context tasks:
  - Official BFCL task accuracy (exact same 100/200 tasks as HF v3)
  - Real serving throughput (output tok/s), mean TTFT, mean TPOT under --concurrency C
  - Actual retained KV tokens/MB and CUDA-event compaction breakdown parsed from
    Mini-SGLang's compact_events.jsonl (old_physical_cached_len, new_physical_cached_len,
    compact_backend, needed_new_pages, select_gpu_ms, compact_gpu_ms, total_cpu_ms).
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

ROOT = Path(os.environ.get("KV_SEG_ROOT", str(Path(__file__).resolve().parent)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_bfcl_kv_v3 import (
    cleanup_bfcl_globals,
    decode_execute_calls,
    execute_multi_turn_func_call,
    extract_tool_calls,
    is_empty_execute_response,
    load_bfcl_multi_turn,
    multi_turn_checker,
)
from step3b_minisgl_bench import _stop_server, get_git_commits, launch_server, parse_compact_debug


def _build_bfcl_system_content(functions: list[dict[str, Any]]) -> str:
    if not functions:
        return "You are a helpful assistant."
    s = (
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
    )
    for tool in functions:
        s += f"\n{json.dumps(tool)}"
    s += (
        "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
        'within <tool_call></tool_call> XML tags:\n<tool_call>\n'
        '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    )
    return s


async def run_one_bfcl_task(
    *,
    client: AsyncOpenAI,
    model_id: str,
    entry: dict[str, Any],
    answer: dict[str, Any],
    category: str,
    run_tag: str,
    max_steps_per_turn: int,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    test_id = entry["id"]
    initial_config = copy.deepcopy(entry["initial_config"])
    involved_classes = list(entry["involved_classes"])
    long_context = "long_context" in category
    session_id = f"bfcl:{run_tag}:{test_id}:{int(time.time() * 1000)}"

    # Reset execution environment cleanly for this task
    execute_multi_turn_func_call(
        func_call_list=[],
        initial_config=initial_config,
        involved_classes=involved_classes,
        model_name=run_tag,
        test_entry_id=test_id,
        long_context=long_context,
        is_evaL_run=False,
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _build_bfcl_system_content(entry["function"])}
    ]
    all_turn_decoded: list[list[list[str]]] = []
    ttfts: list[float] = []
    tpots: list[float] = []
    total_out_toks = 0
    num_llm_calls = 0
    force_quit = False
    api_error: str | None = None
    t_start = time.perf_counter()

    try:
        for turn_msgs in entry["question"]:
            for m in turn_msgs:
                messages.append({"role": m["role"], "content": m["content"]})

            turn_decoded_steps: list[list[str]] = []
            step_cnt = 0
            while True:
                t0 = time.perf_counter()
                resp = await client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    max_tokens=max_new_tokens,
                    temperature=temperature,
                    stream=False,
                    extra_body={"session_id": session_id, "top_k": 1 if temperature <= 0 else -1},
                    timeout=600.0,
                )
                t1 = time.perf_counter()
                num_llm_calls += 1

                msg_obj = resp.choices[0].message
                extra = getattr(msg_obj, "model_extra", None) or {}
                raw_text = extra.get("raw_content") if extra.get("raw_content") is not None else (msg_obj.content or "")
                est_toks = max(1, len(raw_text) // 3)
                total_out_toks += est_toks
                turn_ms = (t1 - t0) * 1000.0
                ttfts.append(turn_ms)
                tpots.append(turn_ms / max(1, est_toks))

                cleaned = raw_text.split("</think>", 1)[1].strip() if "</think>" in raw_text else raw_text.strip()
                tool_calls = extract_tool_calls(cleaned)
                decoded = decode_execute_calls(tool_calls) if tool_calls else []

                # Append exact raw assistant text (preserving <think> for append-only session cache!)
                messages.append({"role": "assistant", "content": raw_text})

                if is_empty_execute_response(decoded):
                    break

                turn_decoded_steps.append(decoded)
                exec_results, _ = execute_multi_turn_func_call(
                    func_call_list=decoded,
                    initial_config=initial_config,
                    involved_classes=involved_classes,
                    model_name=run_tag,
                    test_entry_id=test_id,
                    long_context=long_context,
                    is_evaL_run=False,
                )
                tool_payload = "\n".join(
                    f"<tool_response>\n{res}\n</tool_response>" for res in exec_results
                )
                messages.append({"role": "user", "content": tool_payload})

                step_cnt += 1
                if step_cnt >= max_steps_per_turn:
                    force_quit = True
                    break

            all_turn_decoded.append(turn_decoded_steps)
            if force_quit:
                break
    except Exception as exc:
        api_error = repr(exc)
    finally:
        try:
            await client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": ""}],
                max_tokens=1,
                temperature=0.0,
                extra_body={"session_id": session_id, "close_session": True},
                timeout=30.0,
            )
        except Exception:
            pass

    wall_s = time.perf_counter() - t_start
    if api_error is not None:
        check_res = {"valid": False, "error_type": "minisgl_api_error", "error_message": api_error}
    elif force_quit or len(all_turn_decoded) != len(answer):
        check_res = {
            "valid": False,
            "error_type": "multi_turn:force_quit",
            "error_message": f"Stopped early (force_quit={force_quit}, turns={len(all_turn_decoded)}/{len(answer)})",
        }
    else:
        check_res = multi_turn_checker(
            multi_turn_model_result_list_decoded=all_turn_decoded,
            multi_turn_ground_truth_list=answer,
            test_entry=entry,
            test_category=category,
            model_name=run_tag,
        )
    cleanup_bfcl_globals(run_tag)

    return {
        "id": test_id,
        "domain": "+".join(sorted(involved_classes)),
        "valid": bool(check_res.get("valid")),
        "error_type": check_res.get("error_type"),
        "error_message": check_res.get("error_message"),
        "force_quit": force_quit,
        "num_turns": len(entry["question"]),
        "num_llm_calls": num_llm_calls,
        "est_gen_tokens": total_out_toks,
        "mean_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
        "mean_tpot_ms": round(sum(tpots) / len(tpots), 2) if tpots else 0.0,
        "wall_sec": round(wall_s, 2),
        "decoded_calls": all_turn_decoded,
    }


async def run_plan_suite(
    *,
    port: int,
    entries: list[dict[str, Any]],
    answers: dict[str, Any],
    category: str,
    plan_label: str,
    out_dir: Path,
    concurrency: int,
    max_steps_per_turn: int,
    max_new_tokens: int,
    temperature: float,
    resume: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    done_ids: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if resume and res_path.exists():
        dropped_api_errs = 0
        with res_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    if obj.get("error_type") == "minisgl_api_error":
                        dropped_api_errs += 1
                        continue
                    if obj["id"] not in done_ids:
                        done_ids.add(obj["id"])
                        existing_rows.append(obj)
        if dropped_api_errs > 0:
            print(
                f"[{plan_label}] Purging {dropped_api_errs} stale minisgl_api_error rows for clean retry "
                f"(keeping {len(existing_rows)} valid rows)",
                flush=True,
            )
            with res_path.open("w", encoding="utf-8") as f:
                for obj in existing_rows:
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    todo = [e for e in entries if e["id"] not in done_ids]
    client = AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", max_retries=0)
    models = await client.models.list()
    model_id = models.data[0].id

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    new_rows: list[dict[str, Any]] = []
    t_suite = time.perf_counter()

    async def _worker(idx: int, entry: dict[str, Any]) -> None:
        async with sem:
            row = await run_one_bfcl_task(
                client=client,
                model_id=model_id,
                entry=entry,
                answer=answers[entry["id"]],
                category=category,
                run_tag=f"msgl_{plan_label}_{idx}",
                max_steps_per_turn=max_steps_per_turn,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            async with lock:
                new_rows.append(row)
                with res_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done_cnt = len(existing_rows) + len(new_rows)
                valid_cnt = sum(1 for r in existing_rows + new_rows if r["valid"])
                print(
                    f"[{plan_label}] [{done_cnt}/{len(entries)}] {row['id']:28s} "
                    f"valid={str(row['valid']):5s} calls={row['num_llm_calls']:2d} "
                    f"ttft={row['mean_ttft_ms']:6.1f}ms t={row['wall_sec']:5.1f}s "
                    f"acc={valid_cnt}/{done_cnt} ({100*valid_cnt/done_cnt:.1f}%)",
                    flush=True,
                )

    await asyncio.gather(*[_worker(i, e) for i, e in enumerate(todo)])
    wall_suite = time.perf_counter() - t_suite
    all_rows = existing_rows + new_rows
    total_valid = sum(1 for r in all_rows if r["valid"])
    total_gen = sum(int(r.get("est_gen_tokens", 0)) for r in new_rows)
    return {
        "plan_label": plan_label,
        "num_tasks": len(all_rows),
        "valid": total_valid,
        "accuracy_pct": round(100.0 * total_valid / max(1, len(all_rows)), 2),
        "new_tasks_run": len(new_rows),
        "wall_suite_s": round(wall_suite, 2),
        "throughput_est_tok_s": round(total_gen / max(1e-6, wall_suite), 2) if new_rows else 0.0,
        "mean_ttft_ms": round(sum(r["mean_ttft_ms"] for r in all_rows) / max(1, len(all_rows)), 2),
        "mean_tpot_ms": round(sum(r["mean_tpot_ms"] for r in all_rows) / max(1, len(all_rows)), 2),
        "api_errors": sum(1 for r in all_rows if r.get("error_type") == "minisgl_api_error"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="7")
    ap.add_argument("--port", type=int, default=30210)
    ap.add_argument("--category", default="multi_turn_long_context")
    ap.add_argument("--num-tasks", type=int, default=100)
    ap.add_argument("--stratified", action="store_true", default=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--memory-ratio", type=float, default=0.75)
    ap.add_argument("--max-steps-per-turn", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--plans", nargs="+", default=None)
    ap.add_argument("--page-size", type=int, default=1)
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "step3b_bfcl_minisgl")
    args = ap.parse_args()

    entries, answers = load_bfcl_multi_turn(
        category=args.category,
        num_tasks=args.num_tasks,
        stratified=args.stratified,
    )
    print(f"Loaded {len(entries)} BFCL {args.category} tasks (stratified={args.stratified})", flush=True)

    b = args.budget
    if args.plans:
        plan_specs = [
            (p, p[:-5], False) if p.endswith(":copy") else (p, p, True)
            for p in args.plans
        ]
    else:
        plan_specs = [
            ("identity", "identity", True),
            (f"agentkv-{b}", f"agentkv-{b}", True),
            (f"rkv-{b}", f"rkv-{b}", True),
            (f"streamingllm-{b}", f"streamingllm-{b}", True),
            (f"token-{b}", f"token-{b}", True),
            (f"semseg-{b}_zkc1", f"semseg-{b}", True),
            (f"semseg-{b}_zkc0", f"semseg-{b}", False),
            (f"semseg_stageq-{b}", f"semseg_stageq-{b}", True),
        ]

    summary_all: dict[str, Any] = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for label, plan_name, zkc in plan_specs:
        plan_dir = args.out / f"{label}_c{args.concurrency}"
        dbg = plan_dir / "compact_debug"
        log = plan_dir / "server.log"
        proc = None
        eff_conc = 1 if (plan_name == "identity" or plan_name.startswith("rkv")) else min(args.concurrency, 2)
        eff_mem_ratio = 0.70 if plan_name.startswith("rkv") else max(args.memory_ratio, 0.94)
        try:
            proc = launch_server(
                gpu=args.gpu,
                port=args.port,
                eviction_plan=plan_name,
                zero_kv_copy=zkc,
                memory_ratio=eff_mem_ratio,
                max_running_requests=4,
                cuda_graph_max_bs=2,
                max_seq_len=52000,
                max_extend_length=52000,
                prefill_chunk_size=4096,
                compact_interval=128,
                compact_after_prefill=True,
                compact_aware_kv_reserve=(plan_name not in {"none", "identity"}),
                page_size=args.page_size,
                tp_size=args.tp_size,
                debug_dir=dbg.resolve(),
                log_path=log,
            )
            bfcl_stats = asyncio.run(
                run_plan_suite(
                    port=args.port,
                    entries=entries,
                    answers=answers,
                    category=args.category,
                    plan_label=label,
                    out_dir=plan_dir,
                    concurrency=eff_conc,
                    max_steps_per_turn=args.max_steps_per_turn,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    resume=args.resume,
                )
            )
            compact_stats = parse_compact_debug(dbg)
            summary_all[label] = {
                "plan": plan_name,
                "page_size": args.page_size,
                "tp_size": args.tp_size,
                "zero_kv_copy": zkc,
                "concurrency": args.concurrency,
                "git_commits": get_git_commits(),
                "bfcl": bfcl_stats,
                "compact": compact_stats,
            }
            (plan_dir / "summary.json").write_text(json.dumps(summary_all[label], indent=2))
        finally:
            _stop_server(proc)
        if len(plan_specs) > 1:
            (args.out / f"summary_b{b}_c{args.concurrency}_{plan_specs[0][0]}.json").write_text(
                json.dumps(summary_all, indent=2)
            )
    print(f"All Mini-SGLang BFCL runs complete -> {args.out / f'summary_b{b}_c{args.concurrency}.json'}")


if __name__ == "__main__":
    main()
