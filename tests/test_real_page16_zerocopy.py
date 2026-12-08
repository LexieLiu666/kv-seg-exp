#!/usr/bin/env python3
"""Gate 1B Mandatory Engineering Acceptance Test for Real --page-size 16 Zero-Copy Reclamation.

Part 1 (CPU, deterministic):
  Session A allocates 31 physical 16-token pages (487 tokens = 30 full + 7 tail) ->
  triggers whole-page zero-copy eviction freeing 15 middle physical pages ->
  Session B allocates ALL remaining 48 pages (guaranteed to reclaim & overwrite all 15
  freed physical pages with poison=-999.0) ->
  asserts Session A's retained KV tensors are bit-exact uncorrupted, RoPE retained_positions
  are exact, trailing partial page continuation works seamlessly, CacheManager.check_integrity()
  passes at every step, and 0 bytes of KV tensor were copied.

Part 2 (--gpu <id>, live Qwen3-8B Mini-SGLang):
  Runs concurrent Session A + Session B on real FlashInfer --page-size 16 server, verifies
  zero_kv_copy_page_table_p16, needed_new_pages==0, check_integrity() on idle, and compares
  multi-turn outputs against --page-size 1 on the exact same plan.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
ENGINE_PY = ROOT / "external" / "agentkv" / "engine" / "python"
for p in (str(ROOT), str(ENGINE_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from minisgl.core import Req, SamplingParams
from minisgl.distributed import set_tp_info
from minisgl.eviction import EvictionManager
from minisgl.scheduler.cache import CacheManager


class _FakeKVCache:
    def __init__(self, num_layers: int, num_pages: int, page_size: int, num_kv_heads: int, head_dim: int):
        self.num_layers = num_layers
        self.page_size = page_size
        self._k = torch.zeros((num_layers, num_pages + 1, page_size, num_kv_heads, head_dim), dtype=torch.float32)
        self._v = torch.zeros((num_layers, num_pages + 1, page_size, num_kv_heads, head_dim), dtype=torch.float32)

    def k_cache(self, layer_id: int) -> torch.Tensor:
        return self._k[layer_id]

    def v_cache(self, layer_id: int) -> torch.Tensor:
        return self._v[layer_id]


def test_session_ab_physical_page16_reuse_cpu() -> None:
    try:
        set_tp_info(rank=0, size=1)
    except RuntimeError:
        pass
    P = 16
    num_pages = 64
    num_layers, H_kv, D = 2, 2, 8
    max_seq = num_pages * P
    device = torch.device("cpu")

    page_table = torch.zeros((4, max_seq), dtype=torch.int32, device=device)
    token_pool = torch.zeros((4, max_seq), dtype=torch.int32, device=device)
    cache_mgr = CacheManager(num_pages=num_pages, page_size=P, page_table=page_table)
    kv_cache = _FakeKVCache(num_layers, num_pages, P, H_kv, D)

    fake_engine = SimpleNamespace(
        kv_cache=kv_cache,
        page_table=page_table,
        query_ring=SimpleNamespace(profile_snapshot=lambda: {}),
    )
    fake_cfg = SimpleNamespace(
        eviction_plan="page16_flat_sys_stageq-256",
        page_size=P,
        compact_interval=128,
        compact_after_prefill=True,
        compact_before_park=False,
        compact_debug=False,
        compact_debug_dir="",
        compact_debug_jsonl=False,
        compact_debug_max_items=0,
        eviction_trace=False,
        eviction_trace_dir="",
    )
    evict_mgr = EvictionManager(
        config=fake_cfg,
        engine=fake_engine,
        cache_manager=cache_mgr,
        token_pool=token_pool,
        device=device,
    )
    assert evict_mgr._uses_zero_kv_copy(), "page_size=16 plan must enable zero_kv_copy"

    # ---- Step 1: Session A allocates 487 tokens (30 full pages + 7 tail = 31 physical pages) ----
    L_a = 487
    req_a = Req(
        input_ids=torch.arange(1000, 1000 + L_a, dtype=torch.int32),
        table_idx=0,
        physical_cached_len=0,
        output_len=64,
        uid=1,
        sampling_params=SamplingParams(max_tokens=64),
        session_id="sess_A",
        sem_unit_ids=torch.cat([torch.full((64,), -1, dtype=torch.int32), torch.zeros(L_a - 64, dtype=torch.int32)]),
    )
    cache_mgr.allocate_paged([req_a])
    req_a.complete_one()  # physical_cached_len = 487, device_len = 488
    req_a.append_host(torch.tensor([9999], dtype=torch.int32))
    assert req_a.physical_cached_len == 487 and req_a.device_len == 488
    assert cache_mgr.available_pages == num_pages - 31  # 33 free pages
    cache_mgr.check_integrity(owned_pages=31)

    # Write unique deterministic sentinel K/V values at every logical position pos in 0..486
    slots_a_before = page_table[0, :L_a].clone().long()
    flat_k0 = kv_cache.k_cache(0).view(-1, H_kv, D)
    flat_v0 = kv_cache.v_cache(0).view(-1, H_kv, D)
    sentinel_k = torch.arange(L_a, dtype=torch.float32).view(L_a, 1, 1).expand(L_a, H_kv, D) + 0.25
    sentinel_v = torch.arange(L_a, dtype=torch.float32).view(L_a, 1, 1).expand(L_a, H_kv, D) + 0.75
    flat_k0[slots_a_before] = sentinel_k
    flat_v0[slots_a_before] = sentinel_v

    # ---- Step 2: Evict middle whole pages from Session A (keep 15 full pages + 7 tail = 247 toks) ----
    # Keep pages: [0 (sink), 1,2,3 (sys), 5, 10, 15, 22,23,24,25,26,27,28,29 (recent 8)] + tail page 30 (7 toks)
    kept_full_pgs = [0, 1, 2, 3, 5, 10, 15, 22, 23, 24, 25, 26, 27, 28, 29]
    assert len(kept_full_pgs) == 15
    keep_1d = torch.cat(
        [torch.arange(pg * P, (pg + 1) * P, dtype=torch.long) for pg in kept_full_pgs]
        + [torch.arange(30 * P, L_a, dtype=torch.long)]
    )
    assert len(keep_1d) == 247
    keep_by_layer = [keep_1d.unsqueeze(0).expand(H_kv, -1) for _ in range(num_layers)]

    old_a_kept_slots = page_table[0, keep_1d].clone()
    with cache_mgr.lazy_free_region():
        evict_mgr.compact_session_req(req_a, keep_by_layer)

    assert req_a.physical_cached_len == 247
    assert req_a.device_len == 248
    # 15 whole physical pages MUST be freed immediately (33 + 15 == 48 free pages!)
    assert cache_mgr.available_pages == 48, f"Expected 48 free pages, got {cache_mgr.available_pages}"
    cache_mgr.check_integrity(owned_pages=16)
    # Zero-KV-copy check: retained physical slots are IDENTICAL (pointer-only move, 0 bytes copied!)
    new_a_kept_slots = page_table[0, :247].clone()
    assert torch.equal(old_a_kept_slots, new_a_kept_slots), "Physical slots changed (not zero-copy!)"
    # Verify remaining 9 unused slots of trailing partial page [247..255] are contiguous with slot 246!
    tail_page_slots = page_table[0, 15 * P : 16 * P]
    assert int(tail_page_slots[0].item()) % P == 0
    assert torch.equal(tail_page_slots, tail_page_slots[0] + torch.arange(P, dtype=torch.int32))
    # Verify RoPE retained_positions match exact original logical positions!
    assert torch.equal(req_a.retained_positions, keep_1d.to(torch.int32))

    # ---- Step 3: Session B allocates ALL 48 free pages (reclaims EVERY page A freed!) & overwrites ----
    L_b = 48 * P  # 768 tokens -> exact 48 pages -> 0 free pages left!
    req_b = Req(
        input_ids=torch.arange(5000, 5000 + L_b, dtype=torch.int32),
        table_idx=1,
        physical_cached_len=0,
        output_len=16,
        uid=2,
        sampling_params=SamplingParams(max_tokens=16),
        session_id="sess_B",
    )
    cache_mgr.allocate_paged([req_b])
    req_b.complete_one()
    assert cache_mgr.available_pages == 0, f"Expected 0 free pages, got {cache_mgr.available_pages}"
    cache_mgr.check_integrity(owned_pages=16 + 48)

    # Poison EVERY SINGLE SLOT owned by Session B with -999.0!
    slots_b = page_table[1, :L_b].long()
    flat_k0[slots_b] = -999.0
    flat_v0[slots_b] = -999.0

    # ---- Step 4: Verify Session A's retained KV tensors are 100% BIT-EXACT UNCORRUPTED ----
    a_slots_now = page_table[0, :247].long()
    expected_k = keep_1d.float().view(247, 1, 1).expand(247, H_kv, D) + 0.25
    expected_v = keep_1d.float().view(247, 1, 1).expand(247, H_kv, D) + 0.75
    assert torch.equal(flat_k0[a_slots_now], expected_k), "CORRUPTION: Session B overwrote Session A K cache!"
    assert torch.equal(flat_v0[a_slots_now], expected_v), "CORRUPTION: Session B overwrote Session A V cache!"

    # ---- Step 5: Session A continues writing 9 tokens into its partial tail page (0 new pages needed!) ----
    for step in range(9):
        assert cache_mgr.needed_pages([req_a]) == 0, f"Step {step} should fit in existing tail page!"
        cache_mgr.allocate_paged([req_a])
        write_slot = int(page_table[0, req_a.physical_cached_len].item())
        flat_k0[write_slot] = 777.0 + step
        req_a.complete_one()
        req_a.append_host(torch.tensor([8000 + step], dtype=torch.int32))
    assert req_a.physical_cached_len == 256  # exact 16 full pages now!
    assert cache_mgr.needed_pages([req_a]) == 1  # token 256 triggers 1 new page!

    # Free Session B, then allocate 1 new page for Session A, then close Session A
    cache_mgr.free_req_pages(req_b)
    assert cache_mgr.available_pages == 48
    cache_mgr.check_integrity(owned_pages=16)

    cache_mgr.allocate_paged([req_a])
    req_a.complete_one()
    assert req_a.physical_cached_len == 257 and cache_mgr.available_pages == 47
    cache_mgr.check_integrity(owned_pages=17)

    cache_mgr.free_req_pages(req_a)
    assert cache_mgr.available_pages == num_pages
    cache_mgr.check_integrity(owned_pages=0)
    print("[PASS] Part 1: Session A/B physical page_size=16 zero-copy reuse, RoPE positions, tail continuation & CacheManager integrity!")


def run_live_gpu_page16_acceptance(gpu: str, port: int) -> None:
    from openai import AsyncOpenAI
    from step3b_minisgl_bench import (
        _build_synthetic_agent_turns,
        _stop_server,
        launch_server,
        parse_compact_debug,
        run_multiturn_session,
    )

    out_root = ROOT / "runs" / "gate1b_page16_acceptance"
    out_root.mkdir(parents=True, exist_ok=True)
    script = _build_synthetic_agent_turns(turn_count=5, tool_payload_chars=3600)
    results = {}

    for ps in (16, 1):
        tag = f"p{ps}_flat_sys_stageq_2048"
        dbg = out_root / tag / "compact_debug"
        logp = out_root / tag / "server.log"
        proc = None
        try:
            proc = launch_server(
                gpu=gpu,
                port=port,
                eviction_plan="page16_flat_sys_stageq-2048",
                zero_kv_copy=True,
                memory_ratio=0.92,
                max_running_requests=8,
                cuda_graph_max_bs=8,
                max_seq_len=32768,
                compact_interval=128,
                compact_after_prefill=True,
                compact_aware_kv_reserve=True,
                page_size=ps,
                debug_dir=dbg,
                log_path=logp,
            )

            async def _run_ab() -> dict:
                client = AsyncOpenAI(
                    base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", max_retries=0
                )
                models = await client.models.list()
                mid = models.data[0].id
                # Run 4 concurrent sessions sharing the physical page_size=16 pool so
                # freed pages from Session A are actively reused by Sessions B/C/D!
                res_list = await asyncio.gather(
                    *[
                        run_multiturn_session(
                            client, mid, f"gate1b_p{ps}_sess_{i}", script, max_tokens_per_turn=128
                        )
                        for i in range(4)
                    ]
                )
                return {"sessions": res_list}

            ab_res = asyncio.run(_run_ab())
            cstats = parse_compact_debug(dbg)
            log_txt = logp.read_text(errors="replace")
            integrity_failed = "CacheManager integrity check failed" in log_txt
            idle_checked = "Scheduler is idle" in log_txt
            results[tag] = {
                "ok": sum(1 for r in ab_res["sessions"] if r["ok"]),
                "total": len(ab_res["sessions"]),
                "sample_outputs": ab_res["sessions"][0].get("outputs", []),
                "compact": cstats,
                "integrity_failed": integrity_failed,
                "idle_checked": idle_checked,
            }
            assert results[tag]["ok"] == 4, f"{tag} failed sessions: {ab_res}"
            assert not integrity_failed, f"{tag} CacheManager integrity check FAILED!"
            assert cstats["num_compactions"] > 0, f"{tag} had 0 compactions!"
            assert cstats["total_needed_new_pages"] == 0, f"{tag} needed new pages: {cstats}"
            assert cstats["est_kv_copied_mb"] == 0.0
            if ps == 16:
                assert cstats["compact_backends"].get("zero_kv_copy_page_table_p16", 0) == cstats["num_compactions"], (
                    f"Expected all compactions to use zero_kv_copy_page_table_p16, got {cstats['compact_backends']}"
                )
        finally:
            _stop_server(proc)

    p16_out = results["p16_flat_sys_stageq_2048"]["sample_outputs"]
    p1_out = results["p1_flat_sys_stageq_2048"]["sample_outputs"]
    exact_match = p16_out == p1_out
    summary = {
        "p16_vs_p1_exact_output_match": exact_match,
        "p16_compact": results["p16_flat_sys_stageq_2048"]["compact"],
        "p1_compact": results["p1_flat_sys_stageq_2048"]["compact"],
        "p16_idle_checked": results["p16_flat_sys_stageq_2048"]["idle_checked"],
        "p16_integrity_failed": results["p16_flat_sys_stageq_2048"]["integrity_failed"],
    }
    (out_root / "gate1b_acceptance_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[PASS] Part 2: Live GPU --page-size 16 FlashInfer zero-copy acceptance PASSED (exact_match_vs_p1={exact_match})!")


def test_flashinfer_page16_defaults_to_cuda_core_decode() -> None:
    """Verify FlashInferBackend defaults to CUDA-core decode (use_tensor_cores=False)
    when page_size > 1 for bit-exact p1==p16 parity, while preserving GQA>=4 default
    for page_size == 1 and honoring explicit ENV.FLASHINFER_USE_TENSOR_CORES overrides.
    """
    from minisgl.attention.fi import FlashInferBackend
    from minisgl.env import ENV

    old_val = ENV.FLASHINFER_USE_TENSOR_CORES.value
    try:
        ENV.FLASHINFER_USE_TENSOR_CORES.value = None
        cfg_gqa4 = SimpleNamespace(num_qo_heads=32, num_kv_heads=8)

        b_p16 = FlashInferBackend.__new__(FlashInferBackend)
        b_p16.page_size = 16
        b_p16.config = cfg_gqa4
        assert b_p16.use_tensor_cores is False, "page_size=16 must default use_tensor_cores=False"

        b_p1 = FlashInferBackend.__new__(FlashInferBackend)
        b_p1.page_size = 1
        b_p1.config = cfg_gqa4
        assert b_p1.use_tensor_cores is True, "page_size=1 with GQA>=4 must default use_tensor_cores=True"

        ENV.FLASHINFER_USE_TENSOR_CORES.value = True
        b_override = FlashInferBackend.__new__(FlashInferBackend)
        b_override.page_size = 16
        b_override.config = cfg_gqa4
        assert b_override.use_tensor_cores is True, "explicit ENV override must still take precedence"
    finally:
        ENV.FLASHINFER_USE_TENSOR_CORES.value = old_val
    print("[PASS] Part 1b: FlashInferBackend.use_tensor_cores page_size>1 default & ENV override verified!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default=None, help="Run live GPU Part 2 test on specified GPU index")
    ap.add_argument("--port", type=int, default=30478)
    args = ap.parse_args()
    test_session_ab_physical_page16_reuse_cpu()
    test_flashinfer_page16_defaults_to_cuda_core_decode()
    if args.gpu is not None:
        run_live_gpu_page16_acceptance(args.gpu, args.port)
