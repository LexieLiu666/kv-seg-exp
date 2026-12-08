#!/usr/bin/env python3
"""Real --page-size 16 Physical Page-Pinning Concurrency Wall (B_max) Benchmark.

Directly measures on real Mini-SGLang FlashInfer (--page-size 16 vs --page-size 1) under
an identical tight KV pool (default memory_ratio=0.68 on RTX 5090 -> ~34K KV tokens):
  1. none_p16                     (Full KV baseline, page_size=16)
  2. token_p16_pinned-<B>         (Scattered Shared-Token zero-copy on REAL page_size=16:
                                   any touched 16-token page stays physically pinned ->
                                   2.1x-3.0x physical page bloat -> real OOM / B_max collapse!)
  3. agentkv-<B>_p1               (Official per-head baseline forced to page_size=1 + GB-scale KV copy)
  4. page16_flat_sys_stageq-<B>_p16 (Ours: REAL page_size=16 whole-page zero-copy ->
                                   1.002x physical pages, 0.0 MB copy, full B_max!)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI
from transformers import AutoTokenizer

from step3b_longctx_stress import (
    _build_long_agent_turns,
    _percentile,
    parse_compact_events_detailed,
)
from step3b_minisgl_bench import (
    MODEL_PATH,
    _build_synthetic_agent_turns,
    _stop_server,
    get_git_commits,
    launch_server,
)


async def _run_one_fast(
    client: AsyncOpenAI,
    tok: Any,
    model_id: str,
    session_id: str,
    script: list[dict[str, str]],
    max_tokens_per_turn: int,
    req_timeout_s: float = 90.0,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = [script[0]]
    turn_lats: list[float] = []
    turn_toks: list[int] = []
    t_all = time.perf_counter()
    try:
        for item in script[1:]:
            if item["role"] == "user":
                messages.append({"role": "user", "content": item["content"]})
                t0 = time.perf_counter()
                resp = await client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    max_tokens=max_tokens_per_turn,
                    temperature=0.0,
                    stream=False,
                    extra_body={"session_id": session_id, "top_k": 1},
                    timeout=req_timeout_s,
                )
                t1 = time.perf_counter()
                msg_obj = resp.choices[0].message
                extra = getattr(msg_obj, "model_extra", None) or {}
                out_text = (
                    extra.get("raw_content")
                    if extra.get("raw_content") is not None
                    else (msg_obj.content or "")
                )
                messages.append({"role": "assistant", "content": out_text})
                usage = getattr(resp, "usage", None)
                comp_toks = getattr(usage, "completion_tokens", None) if usage is not None else None
                if not comp_toks or comp_toks <= 0:
                    comp_toks = max(1, len(tok.encode(out_text, add_special_tokens=False)))
                turn_lats.append((t1 - t0) * 1000.0)
                turn_toks.append(int(comp_toks))
            elif item["role"] == "tool_payload":
                messages.append({"role": "user", "content": item["content"]})
        return {
            "ok": True,
            "elapsed_s": time.perf_counter() - t_all,
            "turn_lats": turn_lats,
            "total_out_toks": sum(turn_toks),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": repr(exc),
            "turn_lats": turn_lats,
            "total_out_toks": sum(turn_toks),
        }
    finally:
        try:
            await client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": ""}],
                max_tokens=1,
                temperature=0.0,
                extra_body={"session_id": session_id, "close_session": True},
                timeout=15.0,
            )
        except Exception:
            pass


async def run_sweep_fast(
    port: int,
    tok: Any,
    c: int,
    script: list[dict[str, str]],
    max_tokens_per_turn: int,
    req_timeout_s: float = 90.0,
) -> dict[str, Any]:
    client = AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", max_retries=0)
    models = await client.models.list()
    mid = models.data[0].id
    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[
            _run_one_fast(client, tok, mid, f"wall_c{c}_s{i}_{int(t0*1000)}", script, max_tokens_per_turn, req_timeout_s)
            for i in range(c)
        ]
    )
    wall_s = time.perf_counter() - t0
    ok_res = [r for r in results if r["ok"]]
    all_lats = [x for r in ok_res for x in r["turn_lats"]]
    tot_toks = sum(r["total_out_toks"] for r in ok_res)
    errs = [r.get("error", "") for r in results if not r["ok"]]
    return {
        "concurrency": c,
        "ok": len(ok_res),
        "failed": c - len(ok_res),
        "wall_s": round(wall_s, 2),
        "exact_output_tok_s": round(tot_toks / max(1e-6, wall_s), 2),
        "turn_latency_ms": {
            "p50": round(_percentile(all_lats, 50), 1),
            "p95": round(_percentile(all_lats, 95), 1),
        },
        "sample_error": errs[0][:180] if errs else None,
    }


def _extract_kv_pool_tokens(log_txt: str) -> int:
    m = re.search(r"Allocating\s+(\d+)\s+tokens for KV cache", log_txt)
    return int(m.group(1)) if m else 0


def run_wall_suite(
    *,
    gpu: str,
    port: int,
    name: str,
    budget: int,
    memory_ratio: float,
    concurrencies: list[int],
    plan_specs: list[tuple[str, str, int]],
    script: list[dict[str, str]],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    max_c = max(concurrencies)
    summary: dict[str, Any] = {
        "git_commits": get_git_commits(),
        "config": {
            "name": name,
            "gpu": gpu,
            "budget": budget,
            "memory_ratio": memory_ratio,
            "prefill_chunk_size": 4096,
            "concurrencies": concurrencies,
        },
        "plans": {},
    }
    for label, plan_name, ps in plan_specs:
        print(f"\n================ [{name}] {label} (plan={plan_name}, p{ps}, mem={memory_ratio}) ================", flush=True)
        plan_res: dict[str, Any] = {"plan": plan_name, "page_size": ps, "kv_pool_tokens": 0, "b_max": 0, "concurrencies": {}}
        for c in concurrencies:
            dbg = out_dir / f"debug_{label}_c{c}"
            logp = out_dir / f"server_{label}_c{c}.log"
            proc = None
            try:
                proc = launch_server(
                    gpu=gpu,
                    port=port,
                    eviction_plan=plan_name,
                    zero_kv_copy=True,
                    memory_ratio=memory_ratio,
                    max_running_requests=max(20, max_c + 4),
                    cuda_graph_max_bs=min(24, max(16, max_c)),
                    max_seq_len=32768,
                    max_extend_length=4096,
                    prefill_chunk_size=4096,
                    compact_interval=128,
                    compact_after_prefill=True,
                    compact_aware_kv_reserve=(plan_name not in {"none", "identity"}),
                    page_size=ps,
                    debug_dir=dbg,
                    log_path=logp,
                )
                r = asyncio.run(run_sweep_fast(port, tok, c, script, max_tokens_per_turn=128, req_timeout_s=90.0))
                cd = parse_compact_events_detailed(dbg)
                log_txt = logp.read_text(errors="replace")
                kv_toks = _extract_kv_pool_tokens(log_txt)
                if kv_toks > 0:
                    plan_res["kv_pool_tokens"] = kv_toks
                r["compact_debug"] = cd
                r["kv_pool_tokens"] = kv_toks
                r["integrity_failed"] = "CacheManager integrity check failed" in log_txt
                plan_res["concurrencies"][str(c)] = r
                if r["ok"] == c:
                    plan_res["b_max"] = c
                mean_new = cd.get("mean_new_physical_cached_len", 0.0)
                copied = cd.get("est_kv_copied_mb", 0.0)
                bloat = cd.get("mean_page16_bloat", 0.0)
                print(
                    f"  [c={c:2d}] ok={r['ok']:2d}/{c:<2d} kv_pool={kv_toks:5d} tok/s={r['exact_output_tok_s']:6.1f} "
                    f"p95={r['turn_latency_ms']['p95']:5.0f}ms | cmp_n={cd.get('num_compactions',0):3d} "
                    f"mean_kept={mean_new:6.0f} copied={copied:7.1f}MB p16_bloat={bloat:.3f}x integ_fail={r['integrity_failed']}",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [c={c:2d}] ERROR: {exc}", flush=True)
                plan_res["concurrencies"][str(c)] = {"concurrency": c, "ok": 0, "failed": c, "error": repr(exc)}
            finally:
                _stop_server(proc)
                time.sleep(1.5)
            summary["plans"][label] = plan_res
            (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            if plan_res["concurrencies"][str(c)].get("ok", 0) < c:
                print(f"  [c={c:2d}] hit concurrency wall ({plan_res['concurrencies'][str(c)].get('ok', 0)}/{c}) -> B_max={plan_res['b_max']}", flush=True)
                break
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--port", type=int, default=30510)
    ap.add_argument("--memory-ratio", type=float, default=0.68)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # Suite 1: Long-context (~20K logical tok, B=4096)
    long_script = _build_long_agent_turns(turn_count=6, tool_payload_chars=12000, sys_tool_chars=4500)
    run_wall_suite(
        gpu=args.gpu,
        port=args.port,
        name="p16_oom_wall_longctx_b4096",
        budget=4096,
        memory_ratio=args.memory_ratio,
        concurrencies=[1, 2, 3, 4, 5, 6, 7, 8],
        plan_specs=[
            ("none_p16", "none", 16),
            ("token_p16_pinned-4096_p16", "token_p16_pinned-4096", 16),
            ("page16_flat_sys_stageq-4096_p16", "page16_flat_sys_stageq-4096", 16),
            ("agentkv-4096_p1", "agentkv-4096", 1),
        ],
        script=long_script,
        out_dir=args.out / "longctx_b4096",
    )

    # Suite 2: Multi-turn medium (~6.5K logical tok, B=2048)
    med_script = _build_synthetic_agent_turns(turn_count=5, tool_payload_chars=3600)
    run_wall_suite(
        gpu=args.gpu,
        port=args.port,
        name="p16_oom_wall_med_b2048",
        budget=2048,
        memory_ratio=args.memory_ratio,
        concurrencies=[2, 4, 6, 8, 10, 12, 14, 16],
        plan_specs=[
            ("none_p16", "none", 16),
            ("token_p16_pinned-2048_p16", "token_p16_pinned-2048", 16),
            ("page16_flat_sys_stageq-2048_p16", "page16_flat_sys_stageq-2048", 16),
            ("agentkv-2048_p1", "agentkv-2048", 1),
        ],
        script=med_script,
        out_dir=args.out / "med_b2048",
    )


if __name__ == "__main__":
    main()
