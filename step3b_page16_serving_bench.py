#!/usr/bin/env python3
"""A2 Real --page-size 16 End-to-End High-Concurrency Serving & Long-Context Benchmark.

Measures real Mini-SGLang (FlashInfer backend on RTX 4090 / 5090) serving throughput (tok/s),
turn latency (P50/P95), compaction stall (select_gpu_ms, compact_gpu_ms, total_cpu_ms P50/P95),
KV copy traffic (MB), and real physical page16 bloat across:
  - Full KV `none` (page_size=16)
  - Official Per-Head `agentkv` (page_size=1, Triton KV-copy)
  - Shared-Index `token` (page_size=1, zero-copy, reports pinned page16 bloat)
  - Ours `page16_flat_sys_stageq` (page_size=1 vs REAL page_size=16 zero-copy physical page reclamation!)
  - Ours `page16_flat_sys_obs` (REAL page_size=16 zero-copy without StageQ-max)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from step3b_longctx_stress import (
    _build_long_agent_turns,
    parse_compact_events_detailed,
    run_sweep_point,
)
from step3b_minisgl_bench import (
    MODEL_PATH,
    _build_synthetic_agent_turns,
    _stop_server,
    get_git_commits,
    launch_server,
)


def run_suite(
    *,
    gpu: str,
    port: int,
    budget: int,
    memory_ratio: float,
    compact_after_prefill: bool,
    concurrencies: list[int],
    plan_specs: list[tuple[str, str, int, bool]],  # (label, plan_name, page_size, zkc)
    script: list[dict[str, str]],
    max_seq_len: int,
    prefill_chunk_size: int,
    max_tokens_per_turn: int,
    out_dir: Path,
    summary_name: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    prompt_toks = sum(len(tok.encode(m["content"], add_special_tokens=False)) for m in script)
    summary: dict[str, Any] = {
        "git_commits": get_git_commits(),
        "config": {
            "gpu": gpu,
            "budget": budget,
            "memory_ratio": memory_ratio,
            "compact_after_prefill": compact_after_prefill,
            "max_seq_len": max_seq_len,
            "prefill_chunk_size": prefill_chunk_size,
            "approx_prompt_tokens_per_session": prompt_toks,
            "max_tokens_per_turn": max_tokens_per_turn,
            "concurrencies": concurrencies,
        },
        "plans": {},
    }
    max_c = max(concurrencies)
    for label, plan_name, ps, zkc in plan_specs:
        print(
            f"\n================ [{summary_name}] {label} "
            f"(plan={plan_name}, page_size={ps}, zkc={zkc}, cap={compact_after_prefill}) ================",
            flush=True,
        )
        plan_res: dict[str, Any] = {
            "plan": plan_name,
            "page_size": ps,
            "zero_kv_copy": zkc,
            "concurrencies": {},
        }
        for c in concurrencies:
            dbg = out_dir / f"debug_{label}_c{c}"
            logp = out_dir / f"server_{label}_c{c}.log"
            proc = None
            try:
                proc = launch_server(
                    gpu=gpu,
                    port=port,
                    eviction_plan=plan_name,
                    zero_kv_copy=zkc,
                    memory_ratio=memory_ratio,
                    max_running_requests=max(16, max_c + 4),
                    cuda_graph_max_bs=min(24, max(16, max_c)),
                    max_seq_len=max_seq_len,
                    max_extend_length=prefill_chunk_size if prefill_chunk_size > 0 else 4096,
                    prefill_chunk_size=prefill_chunk_size,
                    compact_interval=128,
                    compact_after_prefill=compact_after_prefill,
                    compact_aware_kv_reserve=(plan_name not in {"none", "identity"}),
                    page_size=ps,
                    debug_dir=dbg,
                    log_path=logp,
                )
                r = asyncio.run(run_sweep_point(port, tok, c, script, max_tokens_per_turn))
                cd = parse_compact_events_detailed(dbg)
                log_txt = logp.read_text(errors="replace")
                r["compact_debug"] = cd
                r["integrity_failed"] = "CacheManager integrity check failed" in log_txt
                plan_res["concurrencies"][str(c)] = r
                cmp_m = cd.get("compact_gpu_ms", {}).get("mean", 0.0) if cd.get("num_compactions") else 0.0
                cpu_p95 = cd.get("total_cpu_ms", {}).get("p95", 0.0) if cd.get("num_compactions") else 0.0
                copied = cd.get("est_kv_copied_mb", 0.0)
                bloat = cd.get("mean_page16_bloat", 0.0)
                print(
                    f"  [c={c:2d}] ok={r['ok']:2d}/{c:<2d} wall={r['wall_s']:5.1f}s "
                    f"tok/s={r['exact_output_tok_s']:6.1f} "
                    f"turn_p50={r['turn_latency_ms']['p50']:5.0f}ms "
                    f"turn_p95={r['turn_latency_ms']['p95']:5.0f}ms | "
                    f"cmp_n={cd.get('num_compactions',0):3d} cmp_gpu={cmp_m:5.2f}ms "
                    f"cpu_p95={cpu_p95:5.1f}ms copied={copied:7.1f}MB p16_bloat={bloat:.3f}x",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [c={c:2d}] ERROR: {exc}", flush=True)
                plan_res["concurrencies"][str(c)] = {
                    "concurrency": c,
                    "ok": 0,
                    "failed": c,
                    "error": repr(exc),
                }
            finally:
                _stop_server(proc)
                time.sleep(2.0)

            summary["plans"][label] = plan_res
            (out_dir / f"{summary_name}.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if plan_res["concurrencies"][str(c)].get("ok", 0) == 0:
                print(f"  [c={c:2d}] 0/{c} succeeded -> stopping sweep for {label}.", flush=True)
                break
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--port", type=int, default=30478)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "runs" / "a2_page16_serving_4090")
    ap.add_argument("--suite", choices=["all", "table2_cap", "table2_nocap", "longctx"], default="all")
    args = ap.parse_args()

    if args.suite in ("all", "table2_cap"):
        B = 2048
        script = _build_synthetic_agent_turns(turn_count=5, tool_payload_chars=3600)
        specs = [
            ("none_p16", "none", 16, True),
            (f"agentkv-{B}_p1", f"agentkv-{B}", 1, True),
            (f"token-{B}_p1", f"token-{B}", 1, True),
            (f"page16_flat_sys_stageq-{B}_p1", f"page16_flat_sys_stageq-{B}", 1, True),
            (f"page16_flat_sys_stageq-{B}_p16", f"page16_flat_sys_stageq-{B}", 16, True),
            (f"page16_flat_sys_obs-{B}_p16", f"page16_flat_sys_obs-{B}", 16, True),
        ]
        run_suite(
            gpu=args.gpu,
            port=args.port,
            budget=B,
            memory_ratio=0.88,
            compact_after_prefill=True,
            concurrencies=[1, 4, 8, 12, 16],
            plan_specs=specs,
            script=script,
            max_seq_len=32768,
            prefill_chunk_size=4096,
            max_tokens_per_turn=128,
            out_dir=args.out / "table2_cap",
            summary_name=f"table2_page16_cap_b{B}",
        )

    if args.suite in ("all", "table2_nocap"):
        B = 2048
        script = _build_synthetic_agent_turns(turn_count=5, tool_payload_chars=3600)
        specs = [
            ("none_p16", "none", 16, True),
            (f"agentkv-{B}_p1", f"agentkv-{B}", 1, True),
            (f"token-{B}_p1", f"token-{B}", 1, True),
            (f"page16_flat_sys_stageq-{B}_p16", f"page16_flat_sys_stageq-{B}", 16, True),
            (f"page16_flat_sys_obs-{B}_p16", f"page16_flat_sys_obs-{B}", 16, True),
        ]
        run_suite(
            gpu=args.gpu,
            port=args.port,
            budget=B,
            memory_ratio=0.88,
            compact_after_prefill=False,
            concurrencies=[1, 4, 8, 12, 16],
            plan_specs=specs,
            script=script,
            max_seq_len=32768,
            prefill_chunk_size=4096,
            max_tokens_per_turn=128,
            out_dir=args.out / "table2_nocap",
            summary_name=f"table2_page16_nocap_b{B}",
        )

    if args.suite in ("all", "longctx"):
        B = 4096
        script = _build_long_agent_turns(turn_count=6, tool_payload_chars=12000, sys_tool_chars=4500)
        specs = [
            ("none_p16", "none", 16, True),
            (f"agentkv-{B}_p1", f"agentkv-{B}", 1, True),
            (f"token-{B}_p1", f"token-{B}", 1, True),
            (f"page16_flat_sys_stageq-{B}_p1", f"page16_flat_sys_stageq-{B}", 1, True),
            (f"page16_flat_sys_stageq-{B}_p16", f"page16_flat_sys_stageq-{B}", 16, True),
        ]
        run_suite(
            gpu=args.gpu,
            port=args.port,
            budget=B,
            memory_ratio=0.88,
            compact_after_prefill=True,
            concurrencies=[1, 4, 8],
            plan_specs=specs,
            script=script,
            max_seq_len=32768,
            prefill_chunk_size=4096,
            max_tokens_per_turn=128,
            out_dir=args.out / "longctx_b4096",
            summary_name=f"longctx_page16_b{B}",
        )


if __name__ == "__main__":
    main()
