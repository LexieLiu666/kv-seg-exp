#!/usr/bin/env python3
"""Resume official Mini-SGLang rkv-5120_c4 to 100/100 with automatic server restart on O(L^2) OOM."""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

from openai import AsyncOpenAI

from run_bfcl_minisgl import load_bfcl_multi_turn, run_one_bfcl_task
from step3b_minisgl_bench import _stop_server, launch_server, parse_compact_debug

OUT_DIR = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step3b_bfcl_minisgl/rkv-5120_c4")
RES_PATH = OUT_DIR / "results.jsonl"
PORT = int(os.environ.get("RKV_PORT", "30255"))
GPU = os.environ.get("RKV_GPU", "5")
PLAN = "rkv-5120"


def _server_oomed(log_path: Path, proc) -> bool:
    if proc is None or proc.poll() is not None:
        return True
    if log_path.exists():
        txt = log_path.read_text(errors="replace")
        if "OutOfMemoryError" in txt or "CUDA out of memory" in txt or "Process minisgl-TP0-scheduler:\nTraceback" in txt:
            return True
    return False


async def main() -> None:
    entries, answers = load_bfcl_multi_turn("multi_turn_long_context", 100, start_idx=0, stratified=True)
    done_ids: set[str] = set()
    existing_rows: list[dict] = []
    if RES_PATH.exists():
        for line in RES_PATH.open("r", encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                if obj.get("error_type") == "minisgl_api_error":
                    continue
                if obj["id"] not in done_ids:
                    done_ids.add(obj["id"])
                    existing_rows.append(obj)
        with RES_PATH.open("w", encoding="utf-8") as f:
            for obj in existing_rows:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    todo = [e for e in entries if e["id"] not in done_ids]
    print(f"[rkv-5120 resume] Keeping {len(existing_rows)} completed rows; running remaining {len(todo)} tasks on GPU {GPU}", flush=True)

    restart_idx = 0

    def _start():
        nonlocal restart_idx
        restart_idx += 1
        dbg = OUT_DIR / f"compact_debug_resume_{restart_idx}"
        logp = OUT_DIR / f"server_resume_{restart_idx}.log"
        # Use memory_ratio=0.76 (~50K+ KV pages, matching other plans fairly while leaving activation headroom)
        proc = launch_server(
            gpu=GPU,
            port=PORT,
            eviction_plan=PLAN,
            zero_kv_copy=True,
            memory_ratio=0.76,
            max_running_requests=4,
            cuda_graph_max_bs=4,
            max_seq_len=52000,
            compact_interval=128,
            compact_after_prefill=True,
            debug_dir=dbg,
            log_path=logp,
            max_extend_length=52000,
            prefill_chunk_size=0,
        )
        return proc, logp

    proc, logp = _start()
    all_rows = list(existing_rows)
    try:
        for i, entry in enumerate(todo, start=1):
            if _server_oomed(logp, proc):
                _stop_server(proc)
                time.sleep(2.0)
                proc, logp = _start()

            client = AsyncOpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="EMPTY", max_retries=0)
            models = await client.models.list()
            model_id = models.data[0].id

            task = asyncio.create_task(
                run_one_bfcl_task(
                    client=client,
                    model_id=model_id,
                    entry=entry,
                    answer=answers[entry["id"]],
                    category="multi_turn_long_context",
                    run_tag=f"msgl_rkv5120_res_{i}",
                    max_steps_per_turn=10,
                    max_new_tokens=2048,
                    temperature=0.0,
                )
            )
            t_task0 = time.perf_counter()
            oom_triggered = False
            while not task.done():
                if _server_oomed(logp, proc):
                    oom_triggered = True
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    break
                await asyncio.sleep(1.0)

            if oom_triggered:
                row = {
                    "id": entry["id"],
                    "domain": "+".join(sorted(entry["involved_classes"])),
                    "valid": False,
                    "error_type": "runtime:rkv_o_l2_oom",
                    "error_message": "Official R-KV O(L^2) pairwise redundancy matrix exceeded 32 GiB GPU VRAM",
                    "force_quit": True,
                    "num_turns": len(entry["question"]),
                    "num_llm_calls": 0,
                    "est_gen_tokens": 0,
                    "mean_ttft_ms": 0.0,
                    "mean_tpot_ms": 0.0,
                    "wall_sec": round(time.perf_counter() - t_task0, 2),
                    "decoded_calls": [],
                }
                await client.close()
                print(f"[rkv-5120] [{len(all_rows)+1}/100] {entry['id']:28s} -> OOM in {row['wall_sec']:.1f}s (restarting server)", flush=True)
                _stop_server(proc)
                time.sleep(2.0)
                proc, logp = _start()
            else:
                row = task.result()
                await client.close()
                if row.get("error_type") == "minisgl_api_error" and _server_oomed(logp, proc):
                    row["error_type"] = "runtime:rkv_o_l2_oom"
                    row["error_message"] = "Official R-KV O(L^2) pairwise redundancy matrix exceeded 32 GiB GPU VRAM"
                    print(f"[rkv-5120] [{len(all_rows)+1}/100] {entry['id']:28s} -> OOM (restarting server)", flush=True)
                    _stop_server(proc)
                    time.sleep(2.0)
                    proc, logp = _start()

            all_rows.append(row)
            with RES_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            passed = sum(1 for r in all_rows if r.get("valid"))
            print(
                f"[rkv-5120] [{len(all_rows):3d}/100] {row['id']:28s} valid={str(row['valid']):5s} "
                f"calls={row['num_llm_calls']:2d} t={row['wall_sec']:5.1f}s err={str(row.get('error_type'))[:28]:28s} "
                f"acc={passed}/{len(all_rows)} ({100*passed/len(all_rows):.1f}%)",
                flush=True,
            )
    finally:
        _stop_server(proc)

    passed = sum(1 for r in all_rows if r.get("valid"))
    ooms = sum(1 for r in all_rows if r.get("error_type") == "runtime:rkv_o_l2_oom")
    summary = {
        "plan": PLAN,
        "num_tasks": len(all_rows),
        "passed": passed,
        "accuracy": round(passed / max(1, len(all_rows)), 4),
        "rkv_oom_tasks": ooms,
        "compact_debug_initial": parse_compact_debug(OUT_DIR / "compact_debug"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] rkv-5120 100/100 complete: {passed}/{len(all_rows)} ({100*passed/len(all_rows):.1f}%), OOMs={ooms}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
