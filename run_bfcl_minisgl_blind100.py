#!/usr/bin/env python3
"""Run TRUE Unseen Blind-100 BFCL multi_turn_long_context on Official Mini-SGLang.

Strictly disjoint from Original N=100 (stratified=True) used in step3b_bfcl_minisgl.
Uses identical hyperparameters & official BFCL multi_turn_checker as run_bfcl_minisgl.py,
and uses the TRUE official Full KV baseline `--plan none` (0 compactions, 0 GB copy).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from run_bfcl_minisgl import load_bfcl_multi_turn, run_plan_suite
from step3b_minisgl_bench import _stop_server, get_git_commits, launch_server, parse_compact_debug

ROOT = Path(os.environ.get("KV_SEG_ROOT", str(Path(__file__).resolve().parent)))
ORIG100_REF = Path(
    os.environ.get(
        "BFCL_ORIG100_REF",
        str(ROOT / "runs" / "step3b_bfcl_minisgl" / "agentkv-5120_c4" / "results.jsonl"),
    )
)
ORIG_IDENTITY_ERR_IDS = [
    "multi_turn_long_context_113",
    "multi_turn_long_context_119",
    "multi_turn_long_context_134",
]


def load_blind100_entries() -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    orig_ids = {json.loads(l)["id"] for l in ORIG100_REF.open("r", encoding="utf-8") if l.strip()}
    assert len(orig_ids) == 100, f"Expected 100 original IDs, got {len(orig_ids)}"
    all200, answers = load_bfcl_multi_turn("multi_turn_long_context", 200, start_idx=0, stratified=True)
    assert len(all200) == 200, f"Expected 200 total BFCL tasks, got {len(all200)}"
    blind100 = [e for e in all200 if e["id"] not in orig_ids]
    assert len(blind100) == 100, f"Expected 100 disjoint blind tasks, got {len(blind100)}"
    orig3 = [e for e in all200 if e["id"] in set(ORIG_IDENTITY_ERR_IDS)]
    return blind100, answers, orig3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--plan", required=True, help="e.g. none | agentkv-5120 | token-5120 | semseg_bimodal_stageq-5120")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "step3b_bfcl_minisgl_blind100")
    ap.add_argument("--concurrency", type=int, default=0, help="0 = legacy auto (1 for none/rkv, 2 else); set 1 for strict determinism")
    ap.add_argument("--task-ids-file", type=Path, default=None, help="Optional JSON list of task IDs to subset Blind-100")
    ap.add_argument("--page-size", type=int, default=1)
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--also-verify-orig3", action="store_true", help="For plan=none: also evaluate the 3 orig identity api_err tasks")
    args = ap.parse_args()

    blind100, answers, orig3 = load_blind100_entries()
    split_tag = "blind100"
    if args.task_ids_file is not None:
        keep_ids = set(json.loads(args.task_ids_file.read_text(encoding="utf-8")))
        blind100 = [e for e in blind100 if e["id"] in keep_ids]
        split_tag = args.task_ids_file.stem
    plan_name = args.plan.strip()
    if args.concurrency > 0:
        eff_conc = args.concurrency
    else:
        eff_conc = 1 if plan_name in {"none", "identity"} or plan_name.startswith("rkv") else 2
    eff_mem_ratio = 0.94
    plan_dir = args.out / f"{plan_name}_{split_tag}_c{eff_conc}" if (args.concurrency > 0 or args.task_ids_file is not None) else args.out / f"{plan_name}_blind100"
    dbg = plan_dir / "compact_debug"
    log = plan_dir / "server.log"
    plan_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[BLIND-100] plan={plan_name} gpu={args.gpu} port={args.port} eff_conc={eff_conc} "
        f"tasks={len(blind100)} (strictly disjoint from orig-100)",
        flush=True,
    )
    proc = None
    try:
        proc = launch_server(
            gpu=args.gpu,
            port=args.port,
            eviction_plan=plan_name,
            zero_kv_copy=True,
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
            debug_dir=dbg,
            log_path=log,
        )
        bfcl_stats = asyncio.run(
            run_plan_suite(
                port=args.port,
                entries=blind100,
                answers=answers,
                category="multi_turn_long_context",
                plan_label=plan_dir.name,
                out_dir=plan_dir,
                concurrency=eff_conc,
                max_steps_per_turn=10,
                max_new_tokens=2048,
                temperature=0.0,
                resume=True,
            )
        )
        compact_stats = parse_compact_debug(dbg)
        summary = {
            "split": "unseen_blind_100",
            "plan": plan_name,
            "page_size": args.page_size,
            "tp_size": args.tp_size,
            "zero_kv_copy": True,
            "eff_conc": eff_conc,
            "git_commits": get_git_commits(),
            "bfcl": bfcl_stats,
            "compact": compact_stats,
        }
        (plan_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[BLIND-100 DONE] {plan_name}: {bfcl_stats}", flush=True)

        if args.also_verify_orig3 and orig3:
            orig3_dir = ROOT / "runs" / "step3b_bfcl_minisgl" / "none_orig3_verify"
            print(f"[ORIG-3 VERIFY] Running 3 identity api_err tasks with true plan={plan_name} -> {orig3_dir}", flush=True)
            o3_stats = asyncio.run(
                run_plan_suite(
                    port=args.port,
                    entries=orig3,
                    answers=answers,
                    category="multi_turn_long_context",
                    plan_label=f"{plan_name}_orig3",
                    out_dir=orig3_dir,
                    concurrency=1,
                    max_steps_per_turn=10,
                    max_new_tokens=2048,
                    temperature=0.0,
                    resume=True,
                )
            )
            (orig3_dir / "summary.json").write_text(json.dumps(o3_stats, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[ORIG-3 DONE] {o3_stats}", flush=True)
    finally:
        _stop_server(proc)


if __name__ == "__main__":
    main()
