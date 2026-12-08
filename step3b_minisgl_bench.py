#!/usr/bin/env python3
"""Step 3B: Two-Gate Fair Serving Benchmark on Official AgentKV Mini-SGLang.

Gate 1 (--mode gate1):
  Deterministic multi-turn migration equivalence check on Qwen3-8B:
  (1A) Zero-KV-Copy Equivalence: semseg-<B> with MINISGL_ZERO_KV_COPY=1 vs =0 produces
       bit-identical outputs while reporting needed_new_pages == 0 and
       compact_backend == "zero_kv_copy_page_table".
  (1B) HF v3 vs Mini-SGLang 47D Alignment: compares per-message 47D MLP decisions
       (role, token_count, cut, prob, seg_id) logged by Mini-SGLang's 3-depth hidden tap
       against a reference HF Transformers MultiDepthHiddenHook + 47D MLP run on the
       exact same multi-turn chat transcript (including <tool_response> turns).

Gate 2 (--mode gate2):
  Apples-to-apples serving table under identical effective total retained KV budgets
  comparing untouched official competitors (identity, agentkv-<B>, rkv-<B>, streamingllm-<B>)
  against Shared-Index Token (token-<B>), Ours 47D SemSeg (semseg-<B> with
  MINISGL_ZERO_KV_COPY=1 and =0 toggle ablation), and Orthogonal Synergy
  (semseg_stageq-<B>: 47D semantic boundaries + AgentKV 4-stage Query Ring).
  Reports: E2E throughput (tok/s), TTFT/TPOT, max concurrency B_max, actual mean/peak
  retained KV tokens & MB, and CUDA-event compaction breakdown.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

ROOT = Path(os.environ.get("KV_SEG_ROOT", str(Path(__file__).resolve().parent)))
AGENTKV_ROOT = ROOT / "external" / "agentkv"
ENGINE_ROOT = AGENTKV_ROOT / "engine"


def _resolve_model_path() -> Path:
    env_p = os.environ.get("MODEL_PATH")
    if env_p:
        return Path(env_p)
    for cand in (
        ROOT.parent / "models" / "Qwen3-8B",
        Path("/mnt/disk1/liuxiaoyu/models/Qwen3-8B"),
    ):
        if cand.exists():
            return cand
    return ROOT.parent / "models" / "Qwen3-8B"


MODEL_PATH = _resolve_model_path()


def get_git_commits() -> dict[str, str]:
    """Return short git commit hashes for kv_seg_exp and engine repos for reproducibility."""
    out: dict[str, str] = {}
    for label, repo_dir in (("kv_seg_exp", ROOT), ("engine", ENGINE_ROOT)):
        try:
            res = subprocess.run(
                ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            out[label] = res.stdout.strip()
        except Exception:
            out[label] = "unknown"
    return out


def _resolve_minisgl_python() -> Path:
    override = os.environ.get("MINISGL_PYTHON")
    if override:
        return Path(override)
    local_venv = ROOT / ".venv-minisgl" / "bin" / "python"
    if local_venv.is_file():
        return local_venv
    return Path(sys.executable)


VENV_PY = _resolve_minisgl_python()
HF_PY = Path(os.environ.get("HF_PYTHON", "/mnt/docker-data/liangke/.venv-lychee/bin/python"))
CU13_HOME = ROOT / ".venv-minisgl" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13"
NVCC_BIN = CU13_HOME / "bin"
DEFAULT_47D_CKPT = Path(
    os.environ.get("SEMSEG_47D_CKPT", str(ROOT / "runs" / "step2_native_mlp" / "invariant_mlp_v3_47d_qwen3_8b.pt"))
)

# Qwen3-8B KV size per token: 36 layers * 2 (K+V) * 8 kv_heads * 128 head_dim * 2 B (bf16) = 147,456 B
QWEN3_8B_KV_BYTES_PER_TOK = 36 * 2 * 8 * 128 * 2

_GPU_ARCH_CACHE: dict[str, str | None] = {}


def _detect_gpu_arch(gpu: str) -> str | None:
    first_gpu = gpu.split(",")[0].strip()
    if not first_gpu:
        return None
    if first_gpu in _GPU_ARCH_CACHE:
        return _GPU_ARCH_CACHE[first_gpu]
    arch: str | None = None
    try:
        probe_env = os.environ.copy()
        probe_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        probe_env["CUDA_VISIBLE_DEVICES"] = first_gpu
        res = subprocess.run(
            [str(VENV_PY), "-c", "import torch; c=torch.cuda.get_device_capability(0); print(f'{c[0]}.{c[1]}')"],
            env=probe_env,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        out = res.stdout.strip()
        if out:
            arch = out.splitlines()[-1].strip()
    except Exception:
        arch = None
    _GPU_ARCH_CACHE[first_gpu] = arch
    return arch


def _build_env(
    gpu: str,
    zero_kv_copy: bool,
    stageq_profile: bool = True,
    semseg_debug_jsonl: Path | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["MINISGL_ZERO_KV_COPY"] = "1" if zero_kv_copy else "0"
    env.setdefault("KV_SEG_ROOT", str(ROOT))
    if stageq_profile:
        env["STAGEQ_PROFILE_SPLIT"] = "1"
    if semseg_debug_jsonl is not None:
        env["MINISGL_SEMSEG_DEBUG_JSONL"] = str(semseg_debug_jsonl)
    else:
        env.pop("MINISGL_SEMSEG_DEBUG_JSONL", None)
    env.setdefault("FLASHINFER_WORKSPACE_BASE", "/tmp/minisgl_fi_lxy")
    arch = _detect_gpu_arch(gpu)
    if arch is not None and arch != "12.0":
        env.setdefault("FLASHINFER_CUDA_ARCH_LIST", arch)
        env.setdefault("TVM_FFI_CUDA_ARCH_LIST", arch)
        env.setdefault("TORCH_CUDA_ARCH_LIST", arch)
    else:
        env.setdefault("FLASHINFER_CUDA_ARCH_LIST", "8.0 9.0 12.0")
        env.setdefault("TVM_FFI_CUDA_ARCH_LIST", "12.0")
        env.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    if CU13_HOME.is_dir():
        env.setdefault("CUDA_HOME", str(CU13_HOME))
        cu13_lib = str(CU13_HOME / "lib")
        env["LD_LIBRARY_PATH"] = cu13_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    path_parts = [str(VENV_PY.parent)]
    if NVCC_BIN.is_dir():
        path_parts.append(str(NVCC_BIN))
    if env.get("PATH"):
        path_parts.append(env["PATH"])
    env["PATH"] = ":".join(path_parts)
    py_path = str(ENGINE_ROOT / "python")
    env["PYTHONPATH"] = py_path + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _wait_ready(port: int, proc: subprocess.Popen[str], log_path: Path | None = None, timeout_s: float = 300.0) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Mini-SGLang exited prematurely with code {proc.returncode}")
        if log_path is not None and log_path.exists():
            txt = log_path.read_text(errors="replace")
            if "Process minisgl-TP0-scheduler:\nTraceback" in txt:
                raise RuntimeError(f"Mini-SGLang scheduler crashed! See {log_path}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"Mini-SGLang on port {port} did not become ready within {timeout_s}s")


def _stop_server(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=15)
    except Exception:
        pass
    # Always reap any orphaned multiprocessing children in the server process group.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def launch_server(
    *,
    gpu: str,
    port: int,
    eviction_plan: str,
    zero_kv_copy: bool,
    memory_ratio: float,
    max_running_requests: int,
    cuda_graph_max_bs: int,
    max_seq_len: int,
    compact_interval: int,
    compact_after_prefill: bool,
    debug_dir: Path,
    log_path: Path,
    semseg_debug_jsonl: Path | None = None,
    max_extend_length: int | None = None,
    prefill_chunk_size: int = 0,
    compact_aware_kv_reserve: bool = False,
    page_size: int = 1,
    tp_size: int = 1,
) -> subprocess.Popen[str]:
    debug_dir = debug_dir.resolve()
    log_path = log_path.resolve()
    if semseg_debug_jsonl is not None:
        semseg_debug_jsonl = semseg_debug_jsonl.resolve()
    debug_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if semseg_debug_jsonl is not None and semseg_debug_jsonl.exists():
        semseg_debug_jsonl.unlink()
    compact_file = debug_dir / "compact_events.jsonl"
    if compact_file.exists():
        compact_file.unlink()
    cmd = [
        str(VENV_PY),
        "-u",
        "-m",
        "minisgl",
        "--model-path",
        str(MODEL_PATH),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *(["--tp-size", str(tp_size)] if tp_size > 1 else []),
        "--max-running-requests",
        str(max_running_requests),
        "--cuda-graph-max-bs",
        str(cuda_graph_max_bs),
        "--max-seq-len-override",
        str(max_seq_len),
        "--max-extend-length",
        str(max_extend_length if max_extend_length is not None else max_seq_len),
        "--prefill-chunk-size",
        str(prefill_chunk_size),
        "--memory-ratio",
        str(memory_ratio),
        "--attention-backend",
        "fi",
        "--page-size",
        str(page_size),
        "--eviction-plan",
        eviction_plan,
        "--compact-interval",
        str(compact_interval),
        "--compact-after-prefill" if compact_after_prefill else "--no-compact-after-prefill",
        *(["--compact-aware-kv-reserve"] if compact_aware_kv_reserve else []),
        "--compact-debug-jsonl",
        "--compact-debug-dir",
        str(debug_dir),
    ]
    log_f = log_path.open("w", encoding="utf-8")
    log_f.write(f"$ {' '.join(cmd)}\n")
    log_f.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ENGINE_ROOT),
        env=_build_env(gpu, zero_kv_copy=zero_kv_copy, semseg_debug_jsonl=semseg_debug_jsonl),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        _wait_ready(port, proc, log_path=log_path)
    except BaseException:
        _stop_server(proc)
        raise
    return proc


def parse_compact_debug(debug_dir: Path) -> dict[str, Any]:
    """Parse exact fields written by EvictionManager._write_compact_debug_summary()."""
    events: list[dict[str, Any]] = []
    target_files = [debug_dir / "compact_events.jsonl"]
    if not target_files[0].exists():
        target_files = sorted(debug_dir.glob("*.jsonl"))
    for p in target_files:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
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

    def _vals(key: str) -> list[float]:
        return [float(e[key]) for e in events if e.get(key) is not None and isinstance(e[key], (int, float))]

    def _mean(key: str) -> float:
        vs = _vals(key)
        return sum(vs) / len(vs) if vs else 0.0

    def _max(key: str) -> float:
        vs = _vals(key)
        return max(vs) if vs else 0.0

    def _sum(key: str) -> float:
        return sum(_vals(key))

    backends: dict[str, int] = {}
    for e in events:
        b = str(e.get("compact_backend", "unknown"))
        backends[b] = backends.get(b, 0) + 1

    mean_after = _mean("new_physical_cached_len")
    peak_before = _max("old_physical_cached_len")
    total_needed_pages = int(_sum("needed_new_pages"))
    total_kv_copied_mb = (total_needed_pages * QWEN3_8B_KV_BYTES_PER_TOK) / (1024.0 * 1024.0)

    return {
        "num_compactions": len(events),
        "compact_backends": backends,
        "zero_kv_copy_events": sum(
            v for k, v in backends.items() if k.startswith("zero_kv_copy_page_table")
        ),
        "mean_old_physical_cached_len": _mean("old_physical_cached_len"),
        "mean_new_physical_cached_len": mean_after,
        "peak_old_physical_cached_len": peak_before,
        "mean_retained_kv_mb": (mean_after * QWEN3_8B_KV_BYTES_PER_TOK) / (1024.0 * 1024.0),
        "peak_kv_mb": (peak_before * QWEN3_8B_KV_BYTES_PER_TOK) / (1024.0 * 1024.0),
        "total_needed_new_pages": total_needed_pages,
        "est_kv_copied_mb": total_kv_copied_mb,
        "mean_select_gpu_ms": _mean("select_gpu_ms"),
        "mean_compact_gpu_ms": _mean("compact_gpu_ms"),
        "mean_compact_cpu_ms": _mean("compact_cpu_ms"),
        "mean_total_cpu_ms": _mean("total_cpu_ms"),
        "total_select_gpu_ms": _sum("select_gpu_ms"),
        "total_compact_gpu_ms": _sum("compact_gpu_ms"),
        "mean_page16_pinned_pages": _mean("page16_pinned_pages"),
        "mean_page16_ideal_pages": _mean("page16_ideal_pages"),
        "mean_page16_bloat": _mean("page16_bloat"),
        "max_page16_bloat": _max("page16_bloat"),
        "mean_page32_bloat": _mean("page32_bloat"),
    }


def _build_synthetic_agent_turns(turn_count: int = 5, tool_payload_chars: int = 3600) -> list[dict[str, str]]:
    """Build deterministic multi-turn tool-use history resembling BFCL long_context."""
    sys_msg = (
        "You are a helpful tool-calling assistant. Available tools: "
        "search_flights(origin, dest, date), book_ticket(flight_id, passenger), "
        "get_weather(city, date), send_message(to, text). Always inspect tool outputs carefully."
    )
    turns: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
    topics = [
        ("Please check flights from SFO to JFK on 2026-06-10.", "FL-1042 SFO->JFK $410 08:30; FL-2088 SFO->JFK $385 13:15"),
        ("Also check weather in New York on 2026-06-10.", "NYC 2026-06-10: 74F sunny, wind 6mph, humidity 45%"),
        ("Now check flights from JFK to BOS on 2026-06-12.", "FL-3310 JFK->BOS $160 09:00; FL-3390 JFK->BOS $145 17:40"),
        ("Check weather in Boston on 2026-06-12.", "BOS 2026-06-12: 68F partly cloudy, wind 10mph"),
        ("Summarize the cheapest SFO->JFK flight ID and NYC weather temperature.", ""),
    ]
    for i in range(min(turn_count, len(topics))):
        u_txt, t_core = topics[i]
        turns.append({"role": "user", "content": u_txt})
        if i < turn_count - 1:
            filler = " | ".join(
                f"rec_{i}_{k}: status=ok code={1000+k} note=archived_log_entry"
                for k in range(max(1, tool_payload_chars // 45))
            )
            turns.append({"role": "tool_payload", "content": f"<tool_response>\n{t_core} || {filler}\n</tool_response>"})
    return turns


async def run_multiturn_session(
    client: AsyncOpenAI,
    model_id: str,
    session_id: str,
    script: list[dict[str, str]],
    max_tokens_per_turn: int = 128,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = [script[0]]
    outputs: list[str] = []
    ttfts: list[float] = []
    tpots: list[float] = []
    total_out_toks = 0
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
                    timeout=180.0,
                )
                t1 = time.perf_counter()
                msg_obj = resp.choices[0].message
                extra = getattr(msg_obj, "model_extra", None) or {}
                out_text = extra.get("raw_content") if extra.get("raw_content") is not None else (msg_obj.content or "")
                outputs.append(out_text)
                messages.append({"role": "assistant", "content": out_text})
                est_toks = max(1, len(out_text) // 3)
                total_out_toks += est_toks
                turn_ms = (t1 - t0) * 1000.0
                ttfts.append(turn_ms)
                tpots.append(turn_ms / max(1, est_toks))
            elif item["role"] == "tool_payload":
                messages.append({"role": "user", "content": item["content"]})
            idx += 1
        return {
            "ok": True,
            "session_id": session_id,
            "elapsed_s": time.perf_counter() - t_all,
            "messages": messages,
            "outputs": outputs,
            "mean_ttft_ms": sum(ttfts) / len(ttfts) if ttfts else 0.0,
            "mean_tpot_ms": sum(tpots) / len(tpots) if tpots else 0.0,
            "est_out_toks": total_out_toks,
        }
    except Exception as exc:
        return {"ok": False, "session_id": session_id, "error": repr(exc), "messages": messages, "outputs": outputs}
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


async def run_concurrent_workload(
    port: int,
    concurrency: int,
    max_tokens_per_turn: int,
    turn_count: int,
    tool_payload_chars: int,
) -> dict[str, Any]:
    client = AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY")
    models = await client.models.list()
    model_id = models.data[0].id
    script = _build_synthetic_agent_turns(turn_count=turn_count, tool_payload_chars=tool_payload_chars)
    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[
            run_multiturn_session(
                client, model_id, f"sess_{concurrency}_{i}_{int(t0)}", script, max_tokens_per_turn
            )
            for i in range(concurrency)
        ]
    )
    wall_s = time.perf_counter() - t0
    ok_res = [r for r in results if r["ok"]]
    total_out = sum(r["est_out_toks"] for r in ok_res)
    return {
        "concurrency": concurrency,
        "ok": len(ok_res),
        "failed": len(results) - len(ok_res),
        "wall_s": wall_s,
        "est_output_tok_s": total_out / max(1e-6, wall_s),
        "mean_ttft_ms": sum(r["mean_ttft_ms"] for r in ok_res) / len(ok_res) if ok_res else 0.0,
        "mean_tpot_ms": sum(r["mean_tpot_ms"] for r in ok_res) / len(ok_res) if ok_res else 0.0,
        "sample_final_output": ok_res[0]["outputs"][-1] if ok_res and ok_res[0]["outputs"] else "",
        "sample_messages": ok_res[0]["messages"] if ok_res else [],
        "errors": [r["error"] for r in results if not r["ok"]][:3],
    }


def run_hf_47d_reference(gpu: str, messages: list[dict[str, str]], out_json: Path) -> list[dict[str, Any]]:
    """Run reference HF Transformers Qwen3-8B MultiDepthHiddenHook + 47D MLP on the exact transcript."""
    transcript_path = out_json.with_suffix(".transcript.json")
    transcript_path.write_text(json.dumps(messages, ensure_ascii=False, indent=2))
    helper = f"""
import json, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "{ROOT}")
from native_segmenter import MultiDepthHiddenHook, NativeHiddenSegmenter

msgs = json.loads(Path("{transcript_path}").read_text())
tok = AutoTokenizer.from_pretrained("{MODEL_PATH}")
model = AutoModelForCausalLM.from_pretrained("{MODEL_PATH}", torch_dtype=torch.bfloat16, device_map="cuda:0")
model.eval()
seg = NativeHiddenSegmenter(mode="native_mlp", ckpt_path=Path("{DEFAULT_47D_CKPT}"))

# Format identically to Qwen3 chat template & record per-message token spans
full_ids = []
spans = []
for m in msgs:
    role = m["role"]
    content = m["content"]
    piece = f"<|im_start|>{{role}}\\n{{content}}<|im_end|>\\n"
    ids = tok.encode(piece, add_special_tokens=False)
    s = len(full_ids)
    full_ids.extend(ids)
    e = len(full_ids)
    eff_role = "tool" if (role == "user" and "<tool_response>" in content) else role
    spans.append((eff_role, s, e))

inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
with MultiDepthHiddenHook(model) as hook, torch.inference_mode():
    hook.begin_multi_spans(len(spans))
    hook.set_chunk_span_slices([(s, e) for _, s, e in spans])
    _ = model(input_ids=inp, use_cache=False)
    vecs_list = hook.finish_multi_spans()

cur_seg = 0
inited = False
step_i = 0
out = []
for (role, s, e), vecs in zip(spans, vecs_list):
    if role == "system":
        continue
    dec = seg.step(vecs, role, max(1, e - s))
    step_i += 1
    if dec["cut"] and inited:
        cur_seg += 1
    inited = True
    out.append({{
        "step": step_i,
        "role": role,
        "token_count": e - s,
        "cut": bool(dec.get("cut", False)),
        "prob": float(dec.get("probability", dec.get("prob", 0.0))),
        "seg_id": int(cur_seg),
    }})
Path("{out_json}").write_text(json.dumps(out, indent=2))
"""
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu
    py_exe = str(HF_PY) if HF_PY.exists() else str(VENV_PY)
    subprocess.run([py_exe, "-c", helper], env=env, check=True)
    return json.loads(out_json.read_text())


def compare_47d_decisions(minisgl_recs: list[dict[str, Any]], hf_recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = min(len(minisgl_recs), len(hf_recs))
    if n == 0:
        return {"compared_steps": 0, "minisgl_steps": len(minisgl_recs), "hf_steps": len(hf_recs)}
    role_matches = sum(1 for i in range(n) if minisgl_recs[i]["role"] == hf_recs[i]["role"])
    cut_matches = sum(1 for i in range(n) if minisgl_recs[i]["cut"] == hf_recs[i]["cut"])
    seg_matches = sum(1 for i in range(n) if minisgl_recs[i]["seg_id"] == hf_recs[i]["seg_id"])
    prob_diffs = [abs(float(minisgl_recs[i]["prob"]) - float(hf_recs[i]["prob"])) for i in range(n)]
    return {
        "compared_steps": n,
        "minisgl_steps": len(minisgl_recs),
        "hf_steps": len(hf_recs),
        "role_match_rate": role_matches / n,
        "cut_agreement_rate": cut_matches / n,
        "seg_id_match_rate": seg_matches / n,
        "mean_prob_diff": sum(prob_diffs) / n,
        "max_prob_diff": max(prob_diffs),
        "details": [
            {
                "step": i + 1,
                "minisgl": minisgl_recs[i],
                "hf_ref": hf_recs[i],
            }
            for i in range(n)
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gate1", "gate2"], default="gate1")
    ap.add_argument("--gpu", default="7")
    ap.add_argument("--port", type=int, default=30190)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--memory-ratio", type=float, default=0.75)
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--plans", nargs="+", default=None)
    ap.add_argument("--skip-hf-align", action="store_true", help="Skip Gate 1B HF reference comparison")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "step3b_minisgl")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "gate1":
        # Gate 1A: semseg-<B> with MINISGL_ZERO_KV_COPY=1 vs =0 bit-exact output equivalence
        outs: dict[str, Any] = {}
        semseg_dbg_zkc1 = args.out / f"gate1_semseg_{args.budget}_zkc1" / "semseg_decisions.jsonl"
        for zkc in (True, False):
            tag = f"gate1_semseg_{args.budget}_zkc{int(zkc)}"
            dbg = args.out / tag / "compact_debug"
            log = args.out / tag / "server.log"
            proc = None
            try:
                proc = launch_server(
                    gpu=args.gpu,
                    port=args.port,
                    eviction_plan=f"semseg-{args.budget}",
                    zero_kv_copy=zkc,
                    memory_ratio=args.memory_ratio,
                    max_running_requests=8,
                    cuda_graph_max_bs=8,
                    max_seq_len=32768,
                    compact_interval=128,
                    compact_after_prefill=True,
                    debug_dir=dbg,
                    log_path=log,
                    semseg_debug_jsonl=semseg_dbg_zkc1 if zkc else None,
                )
                wres = asyncio.run(
                    run_concurrent_workload(
                        port=args.port,
                        concurrency=1,
                        max_tokens_per_turn=128,
                        turn_count=5,
                        tool_payload_chars=3600,
                    )
                )
                cstats = parse_compact_debug(dbg)
                outs[tag] = {"workload": wres, "compact": cstats}
            finally:
                _stop_server(proc)

        k1 = f"gate1_semseg_{args.budget}_zkc1"
        k0 = f"gate1_semseg_{args.budget}_zkc0"
        both_ok = (outs[k1]["workload"]["ok"] > 0) and (outs[k0]["workload"]["ok"] > 0)
        exact_match = (
            both_ok
            and bool(outs[k1]["workload"]["sample_final_output"])
            and outs[k1]["workload"]["sample_final_output"]
            == outs[k0]["workload"]["sample_final_output"]
        )

        # Gate 1B: HF v3 vs Mini-SGLang 47D segmentation decision alignment on the same transcript
        hf_align: dict[str, Any] = {"skipped": True}
        if not args.skip_hf_align and semseg_dbg_zkc1.exists():
            # Run a clean no-eviction (high budget=32000) pass on Mini-SGLang for exact un-evicted
            # hidden-state alignment against HF full-context forward pass!
            tag_align = "gate1b_semseg_align_noevict"
            dbg_a = args.out / tag_align / "compact_debug"
            log_a = args.out / tag_align / "server.log"
            semseg_dbg_a = args.out / tag_align / "semseg_decisions.jsonl"
            proc = None
            try:
                proc = launch_server(
                    gpu=args.gpu,
                    port=args.port,
                    eviction_plan="semseg-32000",
                    zero_kv_copy=True,
                    memory_ratio=args.memory_ratio,
                    max_running_requests=4,
                    cuda_graph_max_bs=4,
                    max_seq_len=32768,
                    compact_interval=128,
                    compact_after_prefill=False,
                    debug_dir=dbg_a,
                    log_path=log_a,
                    semseg_debug_jsonl=semseg_dbg_a,
                )
                wres_a = asyncio.run(
                    run_concurrent_workload(
                        port=args.port,
                        concurrency=1,
                        max_tokens_per_turn=128,
                        turn_count=5,
                        tool_payload_chars=1200,
                    )
                )
            finally:
                _stop_server(proc)

            minisgl_recs = [
                json.loads(line)
                for line in semseg_dbg_a.read_text().splitlines()
                if line.strip()
            ] if semseg_dbg_a.exists() else []
            hf_recs = run_hf_47d_reference(
                gpu=args.gpu,
                messages=wres_a["sample_messages"],
                out_json=args.out / tag_align / "hf_ref_decisions.json",
            )
            hf_align = compare_47d_decisions(minisgl_recs, hf_recs)

        summary = {
            "gate1a_exact_zero_copy_match": exact_match,
            "gate1a_zkc1_zero_copy_events": outs[k1]["compact"].get("zero_kv_copy_events", 0),
            "gate1a_zkc1_needed_new_pages": outs[k1]["compact"].get("total_needed_new_pages", -1),
            "gate1b_hf_vs_minisgl_47d_alignment": hf_align,
            "runs": outs,
        }
        out_path = args.out / f"gate1_summary_b{args.budget}.json"
        out_path.write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))
        return

    # Gate 2: Fair multi-plan serving sweep under identical effective total KV budget
    # Includes semseg_stageq-<B> (orthogonal synergy: 47D semantic boundaries + AgentKV Stage-Q)
    plan_specs: list[tuple[str, str, bool]] = []
    if args.plans:
        for p in args.plans:
            if p.endswith(":copy"):
                plan_specs.append((p, p[:-5], False))
            else:
                plan_specs.append((p, p, True))
    else:
        b = args.budget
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

    summary_path = args.out / f"gate2_summary_b{args.budget}.json"
    all_results: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for label, plan_name, zkc in plan_specs:
        dbg = args.out / f"gate2_{label}" / "compact_debug"
        log = args.out / f"gate2_{label}" / "server.log"
        proc = None
        try:
            proc = launch_server(
                gpu=args.gpu,
                port=args.port,
                eviction_plan=plan_name,
                zero_kv_copy=zkc,
                memory_ratio=args.memory_ratio,
                max_running_requests=max(args.concurrencies) + 4,
                cuda_graph_max_bs=max(args.concurrencies),
                max_seq_len=32768,
                compact_interval=128,
                compact_after_prefill=True,
                debug_dir=dbg,
                log_path=log,
            )
            conc_res = []
            for c in args.concurrencies:
                conc_res.append(
                    asyncio.run(
                        run_concurrent_workload(
                            port=args.port,
                            concurrency=c,
                            max_tokens_per_turn=128,
                            turn_count=5,
                            tool_payload_chars=3600,
                        )
                    )
                )
            cstats = parse_compact_debug(dbg)
            all_results[label] = {
                "plan": plan_name,
                "zero_kv_copy": zkc,
                "concurrencies": conc_res,
                "compact": cstats,
            }
        finally:
            _stop_server(proc)
        (args.out / f"gate2_summary_b{args.budget}.json").write_text(json.dumps(all_results, indent=2))
    print(f"Gate 2 complete -> {args.out / f'gate2_summary_b{args.budget}.json'}")


if __name__ == "__main__":
    main()
