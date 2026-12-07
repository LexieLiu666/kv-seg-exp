#!/usr/bin/env python3
"""Reviewer-Aligned Serving Benchmark on Official AgentKV Mini-SGLang.

Addresses two critical alignment verifications:
  1. Replaces debug `--eviction-plan identity` with the TRUE official Full KV baseline
     `--eviction-plan none` (`EvictionManager.disabled = True`: 0 compactions, 0.0 MB copy).
  2. Benchmarks the exact frozen champion methods (`semseg_bimodal` and
     `semseg_bimodal_stageq`) alongside `none`, `agentkv`, and `token` under BOTH:
       - `--compact-after-prefill` (matching our Gate 2 & BFCL table), AND
       - `--no-compact-after-prefill` (matching official AgentKV `bfcl.py` default!).
  3. Optionally benchmarks TRUE `none` on the exact 20K long-context stress workload.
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
    launch_server,
)


def run_benchmark_suite(
    *,
    gpu: str,
    port: int,
    budget: int,
    memory_ratio: float,
    compact_after_prefill: bool,
    concurrencies: list[int],
    plans: list[tuple[str, str, bool]],
    script: list[dict[str, str]],
    max_seq_len: int,
    max_tokens_per_turn: int,
    out_dir: Path,
    summary_name: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    prompt_toks = sum(len(tok.encode(m["content"], add_special_tokens=False)) for m in script)
    summary: dict[str, Any] = {
        "config": {
            "gpu": gpu,
            "budget": budget,
            "memory_ratio": memory_ratio,
            "compact_after_prefill": compact_after_prefill,
            "max_seq_len": max_seq_len,
            "approx_prompt_tokens_per_session": prompt_toks,
            "max_tokens_per_turn": max_tokens_per_turn,
            "concurrencies": concurrencies,
        },
        "plans": {},
    }
    max_c = max(concurrencies)
    for label, plan_name, zkc in plans:
        print(
            f"\n================ [{summary_name}] Plan={label} "
            f"(plan={plan_name}, zkc={zkc}, cap={compact_after_prefill}) ================",
            flush=True,
        )
        plan_res: dict[str, Any] = {"plan": plan_name, "zero_kv_copy": zkc, "concurrencies": {}}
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
                    cuda_graph_max_bs=max(16, max_c),
                    max_seq_len=max_seq_len,
                    compact_interval=128,
                    compact_after_prefill=compact_after_prefill,
                    debug_dir=dbg,
                    log_path=logp,
                )
                r = asyncio.run(run_sweep_point(port, tok, c, script, max_tokens_per_turn))
                cd = parse_compact_events_detailed(dbg)
                r["compact_debug"] = cd
                plan_res["concurrencies"][str(c)] = r
                cmp_m = cd.get("compact_gpu_ms", {}).get("mean", 0.0) if cd.get("num_compactions") else 0.0
                cpu_m = cd.get("total_cpu_ms", {}).get("mean", 0.0) if cd.get("num_compactions") else 0.0
                copied = cd.get("est_kv_copied_mb", 0.0)
                print(
                    f"  [c={c:2d}] ok={r['ok']}/{c} wall={r['wall_s']:5.1f}s "
                    f"tok/s={r['exact_output_tok_s']:6.1f} "
                    f"turn_p50={r['turn_latency_ms']['p50']:5.0f}ms "
                    f"turn_p95={r['turn_latency_ms']['p95']:5.0f}ms | "
                    f"cmp_n={cd.get('num_compactions',0):3d} "
                    f"cmp_gpu={cmp_m:5.2f}ms cpu={cpu_m:5.2f}ms copied={copied:7.1f}MB",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [c={c:2d}] ERROR: {exc}", flush=True)
                plan_res["concurrencies"][str(c)] = {"concurrency": c, "ok": 0, "failed": c, "error": repr(exc)}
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
    ap.add_argument("--mode", choices=["gate2_cap", "gate2_nocap", "longctx_none"], required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--out", type=Path, default=Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step3b_aligned_gate2"))
    args = ap.parse_args()

    B = args.budget
    if args.mode == "gate2_cap":
        script = _build_synthetic_agent_turns(turn_count=5, tool_payload_chars=3600)
        plans = [
            ("none", "none", True),
            (f"agentkv-{B}", f"agentkv-{B}", True),
            (f"token-{B}", f"token-{B}", True),
            (f"semseg_bimodal-{B}_zkc1", f"semseg_bimodal-{B}", True),
            (f"semseg_bimodal_stageq-{B}_zkc1", f"semseg_bimodal_stageq-{B}", True),
            (f"semseg_bimodal_stageq-{B}_zkc0", f"semseg_bimodal_stageq-{B}", False),
        ]
        run_benchmark_suite(
            gpu=args.gpu,
            port=args.port,
            budget=B,
            memory_ratio=0.75,
            compact_after_prefill=True,
            concurrencies=[1, 4, 8, 16, 24],
            plans=plans,
            script=script,
            max_seq_len=32768,
            max_tokens_per_turn=128,
            out_dir=args.out / "gate2_cap",
            summary_name=f"gate2_aligned_cap_b{B}",
        )
    elif args.mode == "gate2_nocap":
        script = _build_synthetic_agent_turns(turn_count=5, tool_payload_chars=3600)
        plans = [
            ("none", "none", True),
            (f"agentkv-{B}", f"agentkv-{B}", True),
            (f"token-{B}", f"token-{B}", True),
            (f"semseg_bimodal-{B}_zkc1", f"semseg_bimodal-{B}", True),
            (f"semseg_bimodal_stageq-{B}_zkc1", f"semseg_bimodal_stageq-{B}", True),
        ]
        run_benchmark_suite(
            gpu=args.gpu,
            port=args.port,
            budget=B,
            memory_ratio=0.75,
            compact_after_prefill=False,
            concurrencies=[1, 4, 8, 16, 24],
            plans=plans,
            script=script,
            max_seq_len=32768,
            max_tokens_per_turn=128,
            out_dir=args.out / "gate2_nocap",
            summary_name=f"gate2_official_nocap_b{B}",
        )
    elif args.mode == "longctx_none":
        script = _build_long_agent_turns(turn_count=6, tool_payload_chars=7500, sys_tool_chars=4500)
        run_benchmark_suite(
            gpu=args.gpu,
            port=args.port,
            budget=4096,
            memory_ratio=0.72,
            compact_after_prefill=True,
            concurrencies=[1, 4, 8],
            plans=[("none", "none", True)],
            script=script,
            max_seq_len=28672,
            max_tokens_per_turn=128,
            out_dir=args.out / "longctx_none",
            summary_name="longctx_true_none",
        )


if __name__ == "__main__":
    main()
