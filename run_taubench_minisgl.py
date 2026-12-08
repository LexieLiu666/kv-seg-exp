#!/usr/bin/env python3
"""Official tau-bench (airline / retail) bridge for Mini-SGLang KV Eviction Evaluation.

Connects the local offline tau-bench environment (MockAirlineDomainEnv / MockRetailDomainEnv)
and local HTTP User Simulator (user_sim_server.py) to Mini-SGLang's OpenAI-compatible
/v1/chat/completions endpoint with persistent cross-turn `session_id` KV reuse.

Key verification & anti-card-mixing telemetry recorded per run:
  - Exact hardware & serving config: gpu_name, gpu, tp_size, page_size, memory_ratio,
    prefill_chunk_size, max_seq_len, git_commits.
  - Per-task telemetry: reward, done, end_reason, num_user_turns, num_llm_calls,
    num_tool_calls, prompt_tokens (turn 0 & peak), completion_tokens, agent_wall_s,
    user_sim_wall_s, user_sim_calls, api_error, session_id.
  - Compaction telemetry parsed from compact_events.jsonl (global + per-session_id):
    num_compactions, compact_backends, needed_new_pages, est_kv_copied_mb,
    mean_page16_bloat, select_gpu_ms, compact_gpu_ms, total_cpu_ms, integrity_failed.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import types
import urllib.request
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI
from transformers import AutoTokenizer

ROOT = Path(os.environ.get("KV_SEG_ROOT", str(Path(__file__).resolve().parent)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TAUBENCH_ROOT = Path(
    os.environ.get(
        "TAUBENCH_ROOT",
        "/mnt/benchmark-data/wangmingxuan/benchmark/tau-bench/source",
    )
)
if str(TAUBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(TAUBENCH_ROOT))
# Stub litellm cleanly since we inject LocalHTTPUserSimulationEnv (100% offline, zero external API)
if "litellm" not in sys.modules:
    _stub = types.ModuleType("litellm")
    _stub.completion = None
    sys.modules["litellm"] = _stub

from tau_bench.envs.airline.env import MockAirlineDomainEnv
from tau_bench.envs.retail.env import MockRetailDomainEnv
from tau_bench.envs.user import BaseUserSimulationEnv, LLMUserSimulationEnv, UserStrategy
from tau_bench.types import Action, RESPOND_ACTION_NAME

from run_bfcl_kv_v3 import extract_tool_calls
from step3b_longctx_stress import parse_compact_events_detailed
from step3b_minisgl_bench import (
    MODEL_PATH,
    _stop_server,
    get_git_commits,
    launch_server,
)


class LocalHTTPUserSimulationEnv(BaseUserSimulationEnv):
    """Official tau-bench LLMUserSimulationEnv prompt backed by local user_sim_server.py."""

    def __init__(self, server_url: str, max_new_tokens: int = 256, temperature: float = 0.0):
        self.server_url = server_url.rstrip("/")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.messages: list[dict[str, str]] = []
        self._prompt_builder = LLMUserSimulationEnv.build_system_prompt
        self.call_latencies_ms: list[float] = []

    def _call_server(self) -> str:
        t0 = time.perf_counter()
        payload = json.dumps(
            {
                "messages": self.messages,
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.server_url}/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self.call_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        content = (data.get("content") or "").strip()
        self.messages.append({"role": "assistant", "content": content})
        return content

    def reset(self, instruction: str | None = None) -> str:
        self.call_latencies_ms = []
        sys_prompt = self._prompt_builder(self, instruction=instruction)
        self.messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Hi! How can I help you today?"},
        ]
        return self._call_server()

    def step(self, content: str) -> str:
        self.messages.append({"role": "user", "content": content})
        return self._call_server()

    def get_total_cost(self) -> float:
        return 0.0


def build_taubench_system_content(wiki: str, tools_info: list[dict[str, Any]]) -> str:
    """Build system prompt body matching run_taubench_kv_v3.py (chat template adds im_start/end)."""
    sys_block = f"{wiki}\n\n"
    if tools_info:
        sys_block += (
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        )
        for tool in tools_info:
            sys_block += f"\n{json.dumps(tool)}"
        sys_block += (
            "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
            'within <tool_call></tool_call> XML tags:\n<tool_call>\n'
            '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
        )
    return sys_block


def make_taubench_env(
    domain: str,
    task_split: str,
    user_sim_url: str,
    user_temp: float,
    task_index: int = 0,
):
    if domain == "airline":
        env = MockAirlineDomainEnv(
            user_strategy=UserStrategy.HUMAN, task_split=task_split, task_index=task_index
        )
    elif domain == "retail":
        env = MockRetailDomainEnv(
            user_strategy=UserStrategy.HUMAN, task_split=task_split, task_index=task_index
        )
    else:
        raise ValueError(f"Unsupported tau-bench domain: {domain}")
    env.user = LocalHTTPUserSimulationEnv(server_url=user_sim_url, temperature=user_temp)
    return env


def _normalize_tool_calls(raw_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    norm: list[dict[str, Any]] = []
    for tc in raw_calls:
        if not isinstance(tc, dict):
            continue
        name = tc.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        args = tc.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if not isinstance(args, dict):
            args = {}
        norm.append({"name": name.strip(), "arguments": args})
    return norm


def _detect_gpu_name(gpu: str) -> str:
    try:
        import torch

        idx = int(gpu.split(",")[0].strip())
        if idx < torch.cuda.device_count():
            return str(torch.cuda.get_device_name(idx))
    except Exception:
        pass
    return f"cuda:{gpu}"


def _parse_compactions_by_session(debug_dir: Path) -> dict[str, dict[str, Any]]:
    target = debug_dir / "compact_events.jsonl"
    if not target.exists():
        return {}
    by_sid: dict[str, list[dict[str, Any]]] = {}
    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if obj.get("event") == "session_cache_compact" and obj.get("status") == "committed":
            sid = str(obj.get("session_id", ""))
            by_sid.setdefault(sid, []).append(obj)
    out: dict[str, dict[str, Any]] = {}
    for sid, evs in by_sid.items():
        old_lens = [int(e.get("old_physical_cached_len", 0)) for e in evs]
        new_lens = [int(e.get("new_physical_cached_len", 0)) for e in evs]
        needed = sum(int(e.get("needed_new_pages", 0)) for e in evs)
        bloats = [float(e["page16_bloat"]) for e in evs if isinstance(e.get("page16_bloat"), (int, float))]
        backends: dict[str, int] = {}
        for e in evs:
            b = str(e.get("compact_backend", "unknown"))
            backends[b] = backends.get(b, 0) + 1
        out[sid] = {
            "num_compactions": len(evs),
            "max_old_physical_len": max(old_lens) if old_lens else 0,
            "mean_new_physical_len": round(sum(new_lens) / len(new_lens), 1) if new_lens else 0.0,
            "needed_new_pages": needed,
            "mean_page16_bloat": round(sum(bloats) / len(bloats), 4) if bloats else 0.0,
            "compact_backends": backends,
        }
    return out


async def run_one_taubench_task(
    *,
    client: AsyncOpenAI,
    tok: Any,
    model_id: str,
    domain: str,
    task_split: str,
    task_idx: int,
    user_sim_url: str,
    user_temp: float,
    run_tag: str,
    max_steps: int,
    max_new_tokens: int,
    temperature: float,
    single_tool_per_step: bool,
) -> dict[str, Any]:
    task_id = f"{domain}_{task_idx}"
    session_id = f"tau:{run_tag}:{task_id}:{int(time.time() * 1000)}"
    env = make_taubench_env(domain, task_split, user_sim_url, user_temp, task_index=task_idx)
    sys_content = build_taubench_system_content(env.wiki, env.tools_info)
    sys_tokens = len(
        tok.encode(f"<|im_start|>system\n{sys_content}<|im_end|>\n", add_special_tokens=False)
    )

    t_start = time.perf_counter()
    reset_res = await asyncio.to_thread(env.reset, task_index=task_idx)
    first_user_obs = str(reset_res.observation)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": first_user_obs},
    ]

    reward = 0.0
    done = False
    end_reason = "max_steps"
    api_error: str | None = None
    num_user_turns = 1
    num_llm_calls = 0
    num_tool_calls = 0
    agent_llm_s = 0.0
    total_completion_tokens = 0
    turn0_prompt_tokens = 0
    peak_prompt_tokens = 0
    step_latencies_ms: list[float] = []

    try:
        for _step_idx in range(max_steps):
            t0 = time.perf_counter()
            resp = await client.chat.completions.create(
                model=model_id,
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=temperature,
                stream=False,
                extra_body={
                    "session_id": session_id,
                    "top_k": 1 if temperature <= 0.0 else -1,
                },
                timeout=600.0,
            )
            dt = time.perf_counter() - t0
            agent_llm_s += dt
            step_latencies_ms.append(dt * 1000.0)
            num_llm_calls += 1

            msg_obj = resp.choices[0].message
            extra = getattr(msg_obj, "model_extra", None) or {}
            raw_text = (
                extra.get("raw_content")
                if extra.get("raw_content") is not None
                else (msg_obj.content or "")
            )
            usage = getattr(resp, "usage", None)
            p_toks = getattr(usage, "prompt_tokens", None) if usage is not None else None
            c_toks = getattr(usage, "completion_tokens", None) if usage is not None else None
            if not c_toks or c_toks <= 0:
                c_toks = max(1, len(tok.encode(raw_text, add_special_tokens=False)))
            total_completion_tokens += int(c_toks)
            if p_toks and p_toks > 0:
                if num_llm_calls == 1:
                    turn0_prompt_tokens = int(p_toks)
                peak_prompt_tokens = max(peak_prompt_tokens, int(p_toks))

            cleaned = (
                raw_text.split("</think>", 1)[1].strip()
                if "</think>" in raw_text
                else raw_text.strip()
            )
            tool_calls = _normalize_tool_calls(extract_tool_calls(cleaned))

            # Append raw_text (preserving <think> for append-only Mini-SGLang session KV cache!)
            messages.append({"role": "assistant", "content": raw_text})

            if tool_calls:
                exec_calls = tool_calls[:1] if single_tool_per_step else tool_calls
                tool_obs_list: list[str] = []
                for tc in exec_calls:
                    num_tool_calls += 1
                    act = Action(name=tc["name"], kwargs=tc["arguments"])
                    env_res = await asyncio.to_thread(env.step, act)
                    tool_obs_list.append(str(env_res.observation))
                    if env_res.done:
                        done = True
                        reward = float(env_res.reward)
                        end_reason = f"terminate_tool:{tc['name']}"
                        break
                if done:
                    break
                tool_payload = "\n".join(
                    f"<tool_response>\n{obs}\n</tool_response>" for obs in tool_obs_list
                )
                messages.append({"role": "user", "content": tool_payload})
            else:
                env_res = await asyncio.to_thread(
                    env.step, Action(name=RESPOND_ACTION_NAME, kwargs={"content": cleaned})
                )
                user_obs = str(env_res.observation)
                if env_res.done:
                    done = True
                    reward = float(env_res.reward)
                    end_reason = "user_stop"
                    break
                num_user_turns += 1
                messages.append({"role": "user", "content": user_obs})
    except Exception as exc:
        api_error = repr(exc)
        end_reason = "minisgl_api_error"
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
    sim_lats = list(env.user.call_latencies_ms)
    sim_wall_s = sum(sim_lats) / 1000.0
    # Compute exact logical total tokens rendered for the full conversation
    est_logical_tokens = sum(
        len(tok.encode(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n", add_special_tokens=False))
        for m in messages
    )

    return {
        "id": task_id,
        "domain": domain,
        "task_idx": task_idx,
        "session_id": session_id,
        "valid": bool(reward >= 1.0 - 1e-6) and api_error is None,
        "reward": round(float(reward), 4),
        "done": done,
        "end_reason": end_reason,
        "api_error": api_error,
        "system_prefix_tokens": sys_tokens,
        "turn0_prompt_tokens": turn0_prompt_tokens,
        "peak_prompt_tokens": peak_prompt_tokens,
        "logical_total_tokens": est_logical_tokens,
        "num_user_turns": num_user_turns,
        "num_llm_calls": num_llm_calls,
        "num_tool_calls": num_tool_calls,
        "total_completion_tokens": total_completion_tokens,
        "mean_step_ms": round(sum(step_latencies_ms) / max(1, len(step_latencies_ms)), 1),
        "agent_llm_s": round(agent_llm_s, 2),
        "user_sim_calls": len(sim_lats),
        "user_sim_wall_s": round(sim_wall_s, 2),
        "mean_user_sim_ms": round(sum(sim_lats) / max(1, len(sim_lats)), 1),
        "max_user_sim_ms": round(max(sim_lats), 1) if sim_lats else 0.0,
        "wall_sec": round(wall_s, 2),
    }


async def run_plan_suite(
    *,
    port: int,
    tok: Any,
    domain: str,
    task_split: str,
    task_indices: list[int],
    user_sim_url: str,
    user_temp: float,
    plan_label: str,
    out_dir: Path,
    concurrency: int,
    max_steps: int,
    max_new_tokens: int,
    temperature: float,
    single_tool_per_step: bool,
    resume: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    done_ids: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if resume and res_path.exists():
        with res_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("api_error"):
                    continue
                if obj["id"] not in done_ids:
                    done_ids.add(obj["id"])
                    existing_rows.append(obj)

    todo = [idx for idx in task_indices if f"{domain}_{idx}" not in done_ids]
    client = AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", max_retries=0)
    models = await client.models.list()
    model_id = models.data[0].id

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    new_rows: list[dict[str, Any]] = []
    t_suite = time.perf_counter()

    async def _worker(tidx: int) -> None:
        async with sem:
            row = await run_one_taubench_task(
                client=client,
                tok=tok,
                model_id=model_id,
                domain=domain,
                task_split=task_split,
                task_idx=tidx,
                user_sim_url=user_sim_url,
                user_temp=user_temp,
                run_tag=f"{plan_label}",
                max_steps=max_steps,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                single_tool_per_step=single_tool_per_step,
            )
            async with lock:
                new_rows.append(row)
                with res_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                all_so_far = existing_rows + new_rows
                done_cnt = len(all_so_far)
                valid_cnt = sum(1 for r in all_so_far if r["valid"])
                print(
                    f"[{domain}:{plan_label}] [{done_cnt}/{len(task_indices)}] {row['id']:12s} "
                    f"valid={str(row['valid']):5s} end={row['end_reason']:20s} "
                    f"turns={row['num_user_turns']:2d} calls={row['num_llm_calls']:2d} "
                    f"log_tok={row['logical_total_tokens']:6d} "
                    f"agent={row['agent_llm_s']:5.1f}s sim={row['user_sim_wall_s']:4.1f}s "
                    f"acc={valid_cnt}/{done_cnt} ({100*valid_cnt/done_cnt:.1f}%)",
                    flush=True,
                )

    await asyncio.gather(*[_worker(tidx) for tidx in todo])
    wall_suite = time.perf_counter() - t_suite
    all_rows = existing_rows + new_rows
    total_valid = sum(1 for r in all_rows if r["valid"])
    total_gen = sum(int(r.get("total_completion_tokens", 0)) for r in new_rows)
    total_agent_s = sum(float(r.get("agent_llm_s", 0.0)) for r in all_rows)
    total_sim_s = sum(float(r.get("user_sim_wall_s", 0.0)) for r in all_rows)
    total_sim_calls = sum(int(r.get("user_sim_calls", 0)) for r in all_rows)
    return {
        "domain": domain,
        "task_split": task_split,
        "plan_label": plan_label,
        "num_tasks": len(all_rows),
        "valid": total_valid,
        "accuracy_pct": round(100.0 * total_valid / max(1, len(all_rows)), 2),
        "mean_reward": round(sum(float(r["reward"]) for r in all_rows) / max(1, len(all_rows)), 4),
        "new_tasks_run": len(new_rows),
        "wall_suite_s": round(wall_suite, 2),
        "total_agent_llm_s": round(total_agent_s, 2),
        "total_user_sim_wall_s": round(total_sim_s, 2),
        "mean_user_sim_call_ms": round(1000.0 * total_sim_s / max(1, total_sim_calls), 1),
        "throughput_tok_s": round(total_gen / max(1e-6, wall_suite), 2) if new_rows else 0.0,
        "api_errors": sum(1 for r in all_rows if r.get("api_error")),
        "max_steps_hits": sum(1 for r in all_rows if r.get("end_reason") == "max_steps"),
        "mean_logical_tokens": round(
            sum(int(r.get("logical_total_tokens", 0)) for r in all_rows) / max(1, len(all_rows)), 1
        ),
        "max_logical_tokens": max((int(r.get("logical_total_tokens", 0)) for r in all_rows), default=0),
        "system_prefix_tokens": all_rows[0]["system_prefix_tokens"] if all_rows else 0,
        "rows_session_ids": {r["id"]: r["session_id"] for r in all_rows},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--port", type=int, default=30530)
    ap.add_argument("--domain", required=True, choices=["airline", "retail"])
    ap.add_argument("--task-split", default="test", choices=["test", "dev", "train"])
    ap.add_argument("--task-indices", nargs="+", type=int, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--num-tasks", type=int, default=50)
    ap.add_argument("--user-sim-url", default="http://127.0.0.1:18960")
    ap.add_argument("--user-temp", type=float, default=0.0)
    ap.add_argument("--plans", nargs="+", required=True)
    ap.add_argument("--page-size", type=int, default=1)
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--memory-ratio", type=float, default=0.88)
    ap.add_argument("--max-seq-len", type=int, default=52000)
    ap.add_argument("--prefill-chunk-size", type=int, default=4096)
    ap.add_argument("--compact-interval", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--single-tool-per-step", action="store_true", default=False)
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # Check user simulator health upfront
    with urllib.request.urlopen(f"{args.user_sim_url.rstrip('/')}/health", timeout=15) as r:
        health = json.loads(r.read().decode("utf-8"))
    print(f"[INFO] Connected to local User Simulator: {health}", flush=True)

    # Determine task indices
    probe_env = make_taubench_env(args.domain, args.task_split, args.user_sim_url, args.user_temp)
    total_avail = len(probe_env.tasks)
    if args.task_indices is not None:
        task_indices = [int(i) for i in args.task_indices]
    else:
        end_idx = min(total_avail, args.start_idx + args.num_tasks)
        task_indices = list(range(args.start_idx, end_idx))
    del probe_env

    tok = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    gpu_name = _detect_gpu_name(args.gpu)
    print(
        f"[INFO] tau-bench Mini-SGLang | gpu={args.gpu} ({gpu_name}) domain={args.domain} "
        f"split={args.task_split} tasks={len(task_indices)}/{total_avail} ({task_indices[:10]}) "
        f"plans={args.plans} page_size={args.page_size} mem_ratio={args.memory_ratio}",
        flush=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    summary_all: dict[str, Any] = {}
    for raw_plan in args.plans:
        if raw_plan.endswith(":copy"):
            label, plan_name, zkc = raw_plan, raw_plan[:-5], False
        else:
            label, plan_name, zkc = raw_plan, raw_plan, True

        plan_dir = args.out / f"{args.domain}_{label}_p{args.page_size}_c{args.concurrency}"
        dbg = plan_dir / "compact_debug"
        log = plan_dir / "server.log"
        proc = None
        try:
            proc = launch_server(
                gpu=args.gpu,
                port=args.port,
                eviction_plan=plan_name,
                zero_kv_copy=zkc,
                memory_ratio=args.memory_ratio,
                max_running_requests=max(4, args.concurrency + 2),
                cuda_graph_max_bs=max(2, args.concurrency),
                max_seq_len=args.max_seq_len,
                max_extend_length=args.max_seq_len,
                prefill_chunk_size=args.prefill_chunk_size,
                compact_interval=args.compact_interval,
                compact_after_prefill=True,
                compact_aware_kv_reserve=(plan_name not in {"none", "identity"}),
                page_size=args.page_size,
                tp_size=args.tp_size,
                debug_dir=dbg.resolve(),
                log_path=log,
            )
            tau_stats = asyncio.run(
                run_plan_suite(
                    port=args.port,
                    tok=tok,
                    domain=args.domain,
                    task_split=args.task_split,
                    task_indices=task_indices,
                    user_sim_url=args.user_sim_url,
                    user_temp=args.user_temp,
                    plan_label=label,
                    out_dir=plan_dir,
                    concurrency=args.concurrency,
                    max_steps=args.max_steps,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    single_tool_per_step=args.single_tool_per_step,
                    resume=args.resume,
                )
            )
            compact_stats = parse_compact_events_detailed(dbg)
            per_sid = _parse_compactions_by_session(dbg)
            sid_map = tau_stats.pop("rows_session_ids", {})
            per_task_compact = {
                tid: per_sid.get(sid, {"num_compactions": 0}) for tid, sid in sid_map.items()
            }
            tasks_evicted = sum(1 for v in per_task_compact.values() if v.get("num_compactions", 0) > 0)
            log_txt = log.read_text(errors="replace") if log.exists() else ""
            integrity_failed = "CacheManager integrity check failed" in log_txt
            session_errors = log_txt.count("SessionError")

            summary_all[label] = {
                "gpu": args.gpu,
                "gpu_name": gpu_name,
                "tp_size": args.tp_size,
                "memory_ratio": args.memory_ratio,
                "prefill_chunk_size": args.prefill_chunk_size,
                "max_seq_len": args.max_seq_len,
                "page_size": args.page_size,
                "plan": plan_name,
                "zero_kv_copy": zkc,
                "concurrency": args.concurrency,
                "git_commits": get_git_commits(),
                "task_indices": task_indices,
                "user_sim_url": args.user_sim_url,
                "integrity_failed": integrity_failed,
                "session_errors": session_errors,
                "tasks_evicted": tasks_evicted,
                "taubench": tau_stats,
                "compact": compact_stats,
                "per_task_compact": per_task_compact,
            }
            (plan_dir / "summary.json").write_text(
                json.dumps(summary_all[label], indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(
                f"[DONE] {args.domain} {label} (p{args.page_size}): "
                f"acc={tau_stats['valid']}/{tau_stats['num_tasks']} ({tau_stats['accuracy_pct']}%) | "
                f"evicted_tasks={tasks_evicted}/{tau_stats['num_tasks']} "
                f"cmp_n={compact_stats.get('num_compactions', 0)} "
                f"copied={compact_stats.get('est_kv_copied_mb', 0.0):.1f}MB "
                f"p16_bloat={compact_stats.get('mean_page16_bloat', 0.0):.3f}x "
                f"integrity_failed={integrity_failed} session_errors={session_errors}",
                flush=True,
            )
        finally:
            _stop_server(proc)
            time.sleep(2.0)

    out_summary = args.out / f"summary_{args.domain}_p{args.page_size}_{args.plans[0]}.json"
    out_summary.write_text(json.dumps(summary_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"All tau-bench Mini-SGLang runs complete -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
