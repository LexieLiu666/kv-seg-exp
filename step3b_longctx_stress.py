#!/usr/bin/env python3
"""Long-Context (16K-20K) Multi-Turn Serving Stress Test on Official AgentKV Mini-SGLang.

Specifically designed to expose real-world long-horizon agent KV pressure:
  - 6-turn agent workload reaching ~18K-20K logical tokens per session (matching BFCL long_context)
  - Tight KV pool (memory_ratio=0.72) across concurrency sweep (default: c=1, 4, 8, 12)
  - Compares identical retained KV budget (default: B=4096):
      1. identity               (Full KV baseline)
      2. agentkv-4096           (Official AgentKV per-head KV-copy)
      3. token-4096             (Shared-index zero-copy Token-Attn)
      4. semseg_bimodal-4096    (Ours: Container-Aware 47D SemSeg, MINISGL_ZERO_KV_COPY=1)
      5. semseg_bimodal-4096_zkc0 (Toggle ablation: exact same policy with MINISGL_ZERO_KV_COPY=0)
  - Reports exact tokenized output throughput (tok/s), end-to-end turn latency (mean/P50/P95/P99),
    and CUDA/CPU compaction stall distribution (select_gpu_ms, compact_gpu_ms, total_cpu_ms P50/P95/P99,
    needed_new_pages, est_kv_copied_mb, retained KV, and OOM/failure rates).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI
from transformers import AutoTokenizer

from step3b_minisgl_bench import (
    MODEL_PATH,
    QWEN3_8B_KV_BYTES_PER_TOK,
    _stop_server,
    launch_server,
)


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def _build_long_agent_turns(
    turn_count: int = 6,
    tool_payload_chars: int = 12000,
    sys_tool_chars: int = 4500,
) -> list[dict[str, str]]:
    """Build deterministic ~18K-20K logical token multi-turn agent payload."""
    tool_defs = "\n".join(
        f"- tool_{k}(account_id: str, symbol: str, page: int, filter_json: str): "
        f"Query structured enterprise ledger records for domain shard {k} and return paginated JSON."
        for k in range(max(1, sys_tool_chars // 125))
    )
    sys_msg = (
        "You are a precise enterprise multi-turn tool-calling agent.\n"
        "<tools>\n"
        f"{tool_defs}\n"
        "</tools>\n"
        "Always inspect tool outputs and answer concisely."
    )
    turns: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
    topics = [
        ("Audit Q1 semiconductor holdings and find ticker NVDA order_id.", "TARGET_Q1: ticker=NVDA order_id=ORD-88219 qty=450 price=138.40"),
        ("Check regional warehouse inventory and extract pallet code for Seattle.", "TARGET_WH: site=SEATTLE pallet=PLT-40912 status=READY units=1200"),
        ("Inspect cloud billing ledger and identify anomaly invoice ID.", "TARGET_BILL: invoice_id=INV-77301 delta=+4820.50 USD service=GPU_CLUSTER"),
        ("Fetch compliance audit trail for EU data region and locate ticket key.", "TARGET_EU: ticket=COMP-55190 reviewer=J.Chen state=APPROVED"),
        ("Retrieve logistics manifest for flight cargo FX-904 and record seal ID.", "TARGET_CARGO: flight=FX-904 seal_id=SEAL-31088 weight_kg=4120"),
        ("Summarize the exact NVDA order_id, Seattle pallet, anomaly invoice_id, EU ticket, and FX-904 seal_id.", ""),
    ]
    for i in range(min(turn_count, len(topics))):
        u_txt, t_core = topics[i]
        turns.append({"role": "user", "content": u_txt})
        if i < turn_count - 1:
            n_entries = max(1, tool_payload_chars // 68)
            mid = n_entries // 2
            lines = []
            for k in range(n_entries):
                if k == mid:
                    lines.append(f'{{"idx":{k},"record":"{t_core}","priority":"CRITICAL"}}')
                else:
                    lines.append(
                        f'{{"idx":{k},"turn":{i},"code":{10000+k},"status":"archived","metric":{(k*17)%997},"flag":false}}'
                    )
            payload = "\n".join(lines)
            turns.append({"role": "tool_payload", "content": f"<tool_response>\n{payload}\n</tool_response>"})
    return turns


def parse_compact_events_detailed(debug_dir: Path) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    target = debug_dir / "compact_events.jsonl"
    files = [target] if target.exists() else sorted(debug_dir.glob("*.jsonl"))
    for p in files:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("event") == "session_cache_compact" and obj.get("status") == "committed":
                    events.append(obj)
            except Exception:
                pass
    if not events:
        return {"num_compactions": 0}

    def _vals(k: str) -> list[float]:
        return [float(e[k]) for e in events if isinstance(e.get(k), (int, float))]

    sel = _vals("select_gpu_ms")
    cmp_gpu = _vals("compact_gpu_ms")
    cmp_cpu = _vals("compact_cpu_ms")
    tot_cpu = _vals("total_cpu_ms")
    old_len = _vals("old_physical_cached_len")
    new_len = _vals("new_physical_cached_len")
    needed = int(sum(_vals("needed_new_pages")))
    backends: dict[str, int] = {}
    for e in events:
        b = str(e.get("compact_backend", "unknown"))
        backends[b] = backends.get(b, 0) + 1

    return {
        "num_compactions": len(events),
        "compact_backends": backends,
        "zero_kv_copy_events": sum(
            v for k, v in backends.items() if k.startswith("zero_kv_copy_page_table")
        ),
        "mean_old_physical_cached_len": sum(old_len) / len(old_len) if old_len else 0.0,
        "peak_old_physical_cached_len": max(old_len) if old_len else 0.0,
        "mean_new_physical_cached_len": sum(new_len) / len(new_len) if new_len else 0.0,
        "total_needed_new_pages": needed,
        "est_kv_copied_mb": (needed * QWEN3_8B_KV_BYTES_PER_TOK) / (1024.0 * 1024.0),
        "mean_page16_bloat": (
            sum(_vals("page16_bloat")) / len(_vals("page16_bloat"))
            if _vals("page16_bloat")
            else 0.0
        ),
        "max_page16_bloat": max(_vals("page16_bloat")) if _vals("page16_bloat") else 0.0,
        "mean_page32_bloat": (
            sum(_vals("page32_bloat")) / len(_vals("page32_bloat"))
            if _vals("page32_bloat")
            else 0.0
        ),
        "select_gpu_ms": {
            "mean": sum(sel) / len(sel) if sel else 0.0,
            "p50": _percentile(sel, 50),
            "p95": _percentile(sel, 95),
            "p99": _percentile(sel, 99),
            "max": max(sel) if sel else 0.0,
        },
        "compact_gpu_ms": {
            "mean": sum(cmp_gpu) / len(cmp_gpu) if cmp_gpu else 0.0,
            "p50": _percentile(cmp_gpu, 50),
            "p95": _percentile(cmp_gpu, 95),
            "p99": _percentile(cmp_gpu, 99),
            "max": max(cmp_gpu) if cmp_gpu else 0.0,
        },
        "compact_cpu_ms": {
            "mean": sum(cmp_cpu) / len(cmp_cpu) if cmp_cpu else 0.0,
            "p50": _percentile(cmp_cpu, 50),
            "p95": _percentile(cmp_cpu, 95),
            "p99": _percentile(cmp_cpu, 99),
            "max": max(cmp_cpu) if cmp_cpu else 0.0,
        },
        "total_cpu_ms": {
            "mean": sum(tot_cpu) / len(tot_cpu) if tot_cpu else 0.0,
            "p50": _percentile(tot_cpu, 50),
            "p95": _percentile(tot_cpu, 95),
            "p99": _percentile(tot_cpu, 99),
            "max": max(tot_cpu) if tot_cpu else 0.0,
        },
    }


async def run_one_session(
    client: AsyncOpenAI,
    tok: Any,
    model_id: str,
    session_id: str,
    script: list[dict[str, str]],
    max_tokens_per_turn: int,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = [script[0]]
    turn_latencies_ms: list[float] = []
    turn_out_toks: list[int] = []
    t_all = time.perf_counter()
    try:
        idx = 1
        while idx < len(script):
            item = script[idx]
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
                    timeout=300.0,
                )
                t1 = time.perf_counter()
                msg_obj = resp.choices[0].message
                extra = getattr(msg_obj, "model_extra", None) or {}
                out_text = extra.get("raw_content") if extra.get("raw_content") is not None else (msg_obj.content or "")
                messages.append({"role": "assistant", "content": out_text})
                usage = getattr(resp, "usage", None)
                comp_toks = getattr(usage, "completion_tokens", None) if usage is not None else None
                if not comp_toks or comp_toks <= 0:
                    comp_toks = max(1, len(tok.encode(out_text, add_special_tokens=False)))
                turn_latencies_ms.append((t1 - t0) * 1000.0)
                turn_out_toks.append(int(comp_toks))
            elif item["role"] == "tool_payload":
                messages.append({"role": "user", "content": item["content"]})
            idx += 1
        return {
            "ok": True,
            "session_id": session_id,
            "elapsed_s": time.perf_counter() - t_all,
            "turn_latencies_ms": turn_latencies_ms,
            "turn_out_toks": turn_out_toks,
            "total_out_toks": sum(turn_out_toks),
        }
    except Exception as exc:
        return {
            "ok": False,
            "session_id": session_id,
            "error": repr(exc),
            "turn_latencies_ms": turn_latencies_ms,
            "turn_out_toks": turn_out_toks,
            "total_out_toks": sum(turn_out_toks),
        }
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


async def run_sweep_point(
    port: int,
    tok: Any,
    concurrency: int,
    script: list[dict[str, str]],
    max_tokens_per_turn: int,
) -> dict[str, Any]:
    client = AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", max_retries=0)
    models = await client.models.list()
    model_id = models.data[0].id
    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[
            run_one_session(
                client, tok, model_id, f"lc_{concurrency}_{i}_{int(t0 * 1000)}", script, max_tokens_per_turn
            )
            for i in range(concurrency)
        ]
    )
    wall_s = time.perf_counter() - t0
    ok_res = [r for r in results if r["ok"]]
    all_turns_ms = [x for r in ok_res for x in r["turn_latencies_ms"]]
    all_tpots_ms = [
        lat / max(1, nt)
        for r in ok_res
        for lat, nt in zip(r["turn_latencies_ms"], r["turn_out_toks"])
    ]
    total_out = sum(r["total_out_toks"] for r in ok_res)
    return {
        "concurrency": concurrency,
        "ok": len(ok_res),
        "failed": len(results) - len(ok_res),
        "wall_s": round(wall_s, 3),
        "total_out_toks": total_out,
        "exact_output_tok_s": round(total_out / max(1e-6, wall_s), 2),
        "turn_latency_ms": {
            "mean": round(sum(all_turns_ms) / len(all_turns_ms), 2) if all_turns_ms else 0.0,
            "p50": round(_percentile(all_turns_ms, 50), 2),
            "p95": round(_percentile(all_turns_ms, 95), 2),
            "p99": round(_percentile(all_turns_ms, 99), 2),
            "max": round(max(all_turns_ms), 2) if all_turns_ms else 0.0,
        },
        "effective_tpot_ms": {
            "mean": round(sum(all_tpots_ms) / len(all_tpots_ms), 2) if all_tpots_ms else 0.0,
            "p50": round(_percentile(all_tpots_ms, 50), 2),
            "p95": round(_percentile(all_tpots_ms, 95), 2),
            "p99": round(_percentile(all_tpots_ms, 99), 2),
        },
        "errors": [r["error"] for r in results if not r["ok"]][:3],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--port", type=int, default=30350)
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--memory-ratio", type=float, default=0.72)
    ap.add_argument("--max-seq-len", type=int, default=28672)
    ap.add_argument("--compact-interval", type=int, default=256)
    ap.add_argument("--turn-count", type=int, default=6)
    ap.add_argument("--tool-payload-chars", type=int, default=7500)
    ap.add_argument("--sys-tool-chars", type=int, default=4500)
    ap.add_argument("--max-tokens-per-turn", type=int, default=128)
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8, 12])
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "runs" / "step3b_longctx_stress",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    script = _build_long_agent_turns(
        turn_count=args.turn_count,
        tool_payload_chars=args.tool_payload_chars,
        sys_tool_chars=args.sys_tool_chars,
    )
    prompt_toks = sum(len(tok.encode(m["content"], add_special_tokens=False)) for m in script)
    print(
        f"[LONGCTX STRESS] Script: {args.turn_count} turns, total_input_tokens~={prompt_toks} | "
        f"budget={args.budget} | memory_ratio={args.memory_ratio} | concurrencies={args.concurrencies}",
        flush=True,
    )

    B = args.budget
    plans: list[tuple[str, str, bool]] = [
        ("identity", "identity", True),
        (f"agentkv-{B}", f"agentkv-{B}", True),
        (f"token-{B}", f"token-{B}", True),
        (f"semseg_bimodal-{B}_zkc1", f"semseg_bimodal-{B}", True),
        (f"semseg_bimodal-{B}_zkc0", f"semseg_bimodal-{B}", False),
    ]

    summary: dict[str, Any] = {
        "config": {
            "gpu": args.gpu,
            "budget": B,
            "memory_ratio": args.memory_ratio,
            "max_seq_len": args.max_seq_len,
            "compact_interval": args.compact_interval,
            "turn_count": args.turn_count,
            "approx_prompt_tokens_per_session": prompt_toks,
            "max_tokens_per_turn": args.max_tokens_per_turn,
            "concurrencies": args.concurrencies,
        },
        "plans": {},
    }

    max_c = max(args.concurrencies)
    for label, plan_name, zkc in plans:
        print(f"\n================ [LONGCTX] Plan={label} (plan={plan_name}, zkc={zkc}) ================", flush=True)
        plan_res: dict[str, Any] = {"plan": plan_name, "zero_kv_copy": zkc, "concurrencies": {}}
        for c in args.concurrencies:
            dbg = args.out / f"debug_{label}_c{c}"
            logp = args.out / f"server_{label}_c{c}.log"
            proc = None
            try:
                proc = launch_server(
                    gpu=args.gpu,
                    port=args.port,
                    eviction_plan=plan_name,
                    zero_kv_copy=zkc,
                    memory_ratio=args.memory_ratio,
                    max_running_requests=max(16, max_c),
                    cuda_graph_max_bs=max(16, max_c),
                    max_seq_len=args.max_seq_len,
                    compact_interval=args.compact_interval,
                    compact_after_prefill=True,
                    debug_dir=dbg,
                    log_path=logp,
                )
                r = asyncio.run(run_sweep_point(args.port, tok, c, script, args.max_tokens_per_turn))
                cd = parse_compact_events_detailed(dbg)
                r["compact_debug"] = cd
                plan_res["concurrencies"][str(c)] = r
                cmp_p95 = cd.get("compact_gpu_ms", {}).get("p95", 0.0) if cd.get("num_compactions") else 0.0
                cpu_p95 = cd.get("total_cpu_ms", {}).get("p95", 0.0) if cd.get("num_compactions") else 0.0
                copied = cd.get("est_kv_copied_mb", 0.0)
                print(
                    f"  [c={c:2d}] ok={r['ok']}/{c} wall={r['wall_s']:5.1f}s "
                    f"tok/s={r['exact_output_tok_s']:6.1f} "
                    f"turn_p50={r['turn_latency_ms']['p50']:6.0f}ms "
                    f"turn_p95={r['turn_latency_ms']['p95']:6.0f}ms "
                    f"turn_p99={r['turn_latency_ms']['p99']:6.0f}ms | "
                    f"cmp_n={cd.get('num_compactions',0):3d} "
                    f"cmp_gpu_p95={cmp_p95:5.2f}ms cpu_p95={cpu_p95:5.2f}ms "
                    f"copied={copied:7.1f}MB",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [c={c:2d}] ERROR: {exc}", flush=True)
                plan_res["concurrencies"][str(c)] = {"concurrency": c, "ok": 0, "failed": c, "error": repr(exc)}
            finally:
                _stop_server(proc)
                time.sleep(2.0)

            summary["plans"][label] = plan_res
            (args.out / f"longctx_stress_summary_b{B}.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            # If full failure (e.g., OOM on identity), skip higher concurrencies for this plan
            if plan_res["concurrencies"][str(c)].get("ok", 0) == 0:
                print(f"  [c={c:2d}] 0/{c} succeeded -> stopping sweep for {label}.", flush=True)
                break

    print(f"\n[DONE] Saved long-context stress report to {args.out / f'longctx_stress_summary_b{B}.json'}", flush=True)


if __name__ == "__main__":
    main()
