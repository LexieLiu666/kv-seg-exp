#!/usr/bin/env python3
"""CPU unit tests for Gate 1A whole-page (page_size=16) Span-to-Page plans,
hidden_tap / CPU span decoupling, and A3 per-head StageQ-max plan."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ENGINE_PY = ROOT / "external" / "agentkv" / "engine" / "python"
for p in (str(ROOT), str(ENGINE_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from minisgl.eviction import create_eviction_plan
from minisgl.eviction.base import LayerEvictionView
from minisgl.eviction.semseg import (
    QWEN3_IM_END_ID,
    QWEN3_IM_START_ID,
    QWEN3_ROLE_ASSISTANT_ID,
    QWEN3_ROLE_SYSTEM_ID,
    QWEN3_ROLE_USER_ID,
    QWEN3_TOOL_RESP_ID,
    SessionSemSegTracker,
)


def _assert_whole_page16(keep: torch.Tensor, L: int, budget: int) -> None:
    P = 16
    tail_len = L % P
    num_full = L // P
    budget_pages = budget // P
    keep_list = keep.tolist()
    assert keep_list == sorted(keep_list), "keep indices must be sorted"
    assert len(set(keep_list)) == len(keep_list), "keep indices must be unique"
    assert len(keep_list) <= budget, f"kept {len(keep_list)} > budget {budget}"

    # Verify trailing partial page is intact at the end when tail_len > 0
    if tail_len > 0:
        expected_tail = list(range(num_full * P, L))
        assert keep_list[-tail_len:] == expected_tail, (
            f"tail page mismatch: got {keep_list[-tail_len:]}, expected {expected_tail}"
        )
        full_part = keep_list[:-tail_len]
    else:
        full_part = keep_list

    assert len(full_part) % P == 0, f"non-tail kept length {len(full_part)} not divisible by {P}"
    n_full_kept = len(full_part) // P
    total_pages_kept = n_full_kept + (1 if tail_len > 0 else 0)
    assert total_pages_kept <= budget_pages, (
        f"kept {total_pages_kept} pages > budget_pages {budget_pages}"
    )
    for idx in range(n_full_kept):
        blk = full_part[idx * P : (idx + 1) * P]
        assert blk[0] % P == 0, f"block start {blk[0]} not page-aligned"
        assert blk == list(range(blk[0], blk[0] + P)), f"block {blk} is not contiguous"


def test_plan_registration_and_hidden_tap_flags() -> None:
    p_span = create_eviction_plan("page16_span_stageq-5120")
    p_flat_sq = create_eviction_plan("page16_flat_stageq-5120")
    p_flat_obs = create_eviction_plan("page16_flat_obs-5120")
    p_turn = create_eviction_plan("turn_bimodal_stageq-5120")
    p_sem = create_eviction_plan("semseg_bimodal_stageq-5120")
    p_a3 = create_eviction_plan("agentkv_stageqmax-5120")
    p_a3_p7 = create_eviction_plan("agentkv_stageqmax_pool7-5120")

    assert p_span.requires_semantic_segments is True
    assert p_span.requires_hidden_states is False
    assert p_span.requires_per_stage_queries is True
    assert p_span.page_block_size == 16 and p_span.page_mode == "span"
    assert p_span.bimodal_container_tau == 0 and p_span.pool_kernel == 1

    assert p_flat_sq.requires_semantic_segments is False
    assert p_flat_sq.requires_hidden_states is False
    assert p_flat_sq.requires_per_stage_queries is True
    assert p_flat_sq.page_block_size == 16 and p_flat_sq.page_mode == "flat"

    assert p_flat_obs.requires_semantic_segments is False
    assert p_flat_obs.requires_per_stage_queries is False
    assert p_flat_obs.page_block_size == 16 and p_flat_obs.page_mode == "flat"

    assert p_turn.requires_semantic_segments is True
    assert p_turn.requires_hidden_states is False
    assert p_sem.requires_semantic_segments is True
    assert p_sem.requires_hidden_states is True

    assert p_a3.requires_per_stage_queries is True
    assert p_a3.recent_tokens == 128 and p_a3.pooling_kernel_size == 1
    assert p_a3_p7.pooling_kernel_size == 7
    print("[PASS] test_plan_registration_and_hidden_tap_flags")


def test_cpu_only_span_tracker_parity() -> None:
    """Verify CPU-only span tracking (span_sums_cpu=None) produces BIT-IDENTICAL
    sem_unit_ids to GPU-tapped tracking for turn / random / token modes."""
    # Construct synthetic Qwen3 token sequence: system + user + assistant + tool + user
    toks = (
        [QWEN3_IM_START_ID, QWEN3_ROLE_SYSTEM_ID] + [100] * 30 + [QWEN3_IM_END_ID, 198]
        + [QWEN3_IM_START_ID, QWEN3_ROLE_USER_ID] + [200] * 20 + [QWEN3_IM_END_ID, 198]
        + [QWEN3_IM_START_ID, QWEN3_ROLE_ASSISTANT_ID] + [300] * 15 + [QWEN3_IM_END_ID, 198]
        + [QWEN3_IM_START_ID, QWEN3_ROLE_USER_ID, 198, QWEN3_TOOL_RESP_ID] + [400] * 50 + [QWEN3_IM_END_ID, 198]
        + [QWEN3_IM_START_ID, QWEN3_ROLE_ASSISTANT_ID] + [500] * 10  # incomplete chunk!
    )
    chunk1 = toks[:90]
    chunk2 = toks[90:]

    for grouping in ("turn", "random", "token"):
        t_gpu = SessionSemSegTracker(bimodal_container_tau=40, history_grouping=grouping, session_seed=123)
        t_cpu = SessionSemSegTracker(bimodal_container_tau=40, history_grouping=grouping, session_seed=123)
        u_gpu = torch.full((len(toks) + 12,), -2, dtype=torch.int32)
        u_cpu = torch.full((len(toks) + 12,), -2, dtype=torch.int32)

        for phys_base, chunk in ((0, chunk1), (len(chunk1), chunk2)):
            raw = SessionSemSegTracker.split_qwen3_messages(chunk)
            meta = [(r, phys_base + s, phys_base + e, c, e - s) for r, s, e, c in raw if e > s]
            dummy_sums = torch.ones((len(meta), 3, 16), dtype=torch.float32)
            t_gpu.ingest_prefill_spans(u_gpu, meta, dummy_sums)
            t_cpu.ingest_prefill_spans(u_cpu, meta, None)

        # Simulate decode finalize
        t_gpu.finalize_decode_message(u_gpu, np.ones((3, 16), dtype=np.float32), 12)
        t_cpu.finalize_decode_message(u_cpu, None, 12)
        assert torch.equal(u_gpu, u_cpu), f"Mismatch for grouping={grouping}: {u_gpu} vs {u_cpu}"
        assert (u_cpu[:34] == -1).all(), "system message must be stamped -1"
        if grouping == "turn":
            assert int(u_cpu[35].item()) >= 0, "user message must have valid turn uid"
    print("[PASS] test_cpu_only_span_tracker_parity")


def test_page16_alignment_and_multicompact_zero_bloat() -> None:
    """Verify exact 16-token page alignment and 1.00x bloat across sequential compactions
    with both aligned (L%16==0) and unaligned (L%16==7) lengths."""
    torch.manual_seed(0)
    budget = 512  # 32 pages of 16 tokens
    D, H_kv, H_q = 32, 2, 8

    for plan_name in ("page16_span_stageq-512", "page16_flat_stageq-512", "page16_flat_obs-512"):
        plan = create_eviction_plan(plan_name)
        L = 1031  # 64 full pages + 7 tail tokens
        retained_positions = torch.arange(L, dtype=torch.int32)
        # Construct realistic span IDs: system (64 toks) + 4 turns + giant tool span (512 toks) + recent
        sem_uids = torch.zeros(L, dtype=torch.int32)
        sem_uids[:64] = -1
        sem_uids[64:144] = 0
        sem_uids[144:240] = 1
        sem_uids[240:752] = 2  # giant 32-page span (should be capped at keep_cand_pages//4 in Pass 1!)
        sem_uids[752:880] = 3
        sem_uids[880:] = 4

        for step in range(4):
            k = torch.randn(L, H_kv, D)
            q_stages = [torch.randn(4, H_q, D) for _ in range(4)]
            # Give giant span uid=2 a strong spike on 2 pages and moderate scores on others
            k[256:288] += 3.0
            view = LayerEvictionView(
                layer_id=0,
                physical_cached_len=L,
                num_kv_heads=H_kv,
                device=torch.device("cpu"),
                k=k,
                q_observation=torch.cat(q_stages, dim=0),
                q_observation_by_stage=q_stages,
            )
            keep = plan.select_shared_streaming(
                physical_cached_len=L,
                device=torch.device("cpu"),
                views_iter=[view],
                sem_unit_ids=sem_uids,
            )
            _assert_whole_page16(keep, L, budget)
            retained_positions = retained_positions[keep]
            sem_uids = sem_uids[keep]
            # Check exact 1.00x physical page bloat (every original 16-token page either fully kept or fully dropped!)
            pinned_pages = int(torch.unique(retained_positions // 16).numel())
            ideal_pages = math.ceil(len(retained_positions) / 16)
            assert pinned_pages == ideal_pages, (
                f"{plan_name} step={step}: pinned_pages={pinned_pages} != ideal_pages={ideal_pages}"
            )
            # Simulate 128 newly decoded tokens (filling tail page seamlessly, then allocating new pages)
            next_start = int(retained_positions[-1].item()) + 1
            new_pos = torch.arange(next_start, next_start + 128, dtype=torch.int32)
            retained_positions = torch.cat([retained_positions, new_pos])
            sem_uids = torch.cat([sem_uids, torch.full((128,), 5 + step, dtype=torch.int32)])
            L = len(retained_positions)
    print("[PASS] test_page16_alignment_and_multicompact_zero_bloat")


def test_span_cap_prevents_mega_span_monopoly() -> None:
    """Verify Pass-1 span_cap_pages prevents a giant 200-page tool span from crowding out
    other high-value turns when budget=512 (32 pages)."""
    budget = 512  # 32 pages total; sink=1, recent=8 => keep_cand=23, span_cap = max(4, 23//4) = 5 pages
    P = 16
    L = 3200  # 200 full pages
    sem_uids = torch.zeros(L, dtype=torch.int32)
    sem_uids[:16] = -1  # sink
    sem_uids[16:1600] = 0  # giant 99-page span
    sem_uids[1600:1920] = 1  # normal 20-page span
    sem_uids[1920:2240] = 2  # normal 20-page span
    sem_uids[2240:] = 3

    # Build deterministic scores where span 0 has slightly higher top scores than spans 1 and 2
    from minisgl.eviction.semseg import select_page_aligned_keep_1d

    num_cand_pages = (L // P) - 1 - 8  # 191 candidate pages
    cand_pg_scores = torch.full((num_cand_pages,), 0.01)
    cand_pg_scores[:99] = 1.0  # giant span 0 pages all score 1.0
    cand_pg_scores[99:119] = 0.8  # span 1 pages score 0.8
    cand_pg_scores[119:139] = 0.7  # span 2 pages score 0.7
    cand_tok_scores = cand_pg_scores.repeat_interleave(P)

    keep_span = select_page_aligned_keep_1d(
        physical_cached_len=L,
        budget=budget,
        page_size=P,
        sink_pages=1,
        recent_full_pages=8,
        cand_page_scores=cand_pg_scores,
        cand_tok_scores=cand_tok_scores,
        sem_unit_ids=sem_uids,
        page_mode="span",
        span_cap_ratio=4,
    )
    _assert_whole_page16(keep_span, L, budget)
    kept_uids = sem_uids[keep_span]
    # Span 0 should be capped in Pass 1 (5 pages = 80 toks), leaving room for spans 1 and 2!
    span1_toks = int((kept_uids == 1).sum().item())
    span2_toks = int((kept_uids == 2).sum().item())
    assert span1_toks == 5 * 16, f"Expected span 1 to get 5 pages (80 toks), got {span1_toks}"
    assert span2_toks == 5 * 16, f"Expected span 2 to get 5 pages (80 toks), got {span2_toks}"
    print("[PASS] test_span_cap_prevents_mega_span_monopoly")


def test_a3_per_head_stageqmax() -> None:
    torch.manual_seed(7)
    L, H_kv, H_q, D = 600, 8, 32, 64
    for name in ("agentkv_stageqmax-256", "agentkv_stageqmax_pool7-256"):
        plan = create_eviction_plan(name)
        k = torch.randn(L, H_kv, D)
        # Test both equal and unequal stage lengths
        for stage_lens in ([8, 8, 8, 8], [8, 3, 5]):
            qs = [torch.randn(n, H_q, D) for n in stage_lens]
            view = LayerEvictionView(
                layer_id=0,
                physical_cached_len=L,
                num_kv_heads=H_kv,
                device=torch.device("cpu"),
                k=k,
                q_observation=torch.cat(qs, dim=0),
                q_observation_by_stage=qs,
            )
            keep = plan.select_layer(view)
            assert keep.shape == (H_kv, 256), f"Bad shape {keep.shape}"
            assert keep.dtype == torch.long
            for h in range(H_kv):
                row = keep[h].tolist()
                assert row == sorted(row) and len(set(row)) == 256
                assert row[:16] == list(range(16))
                assert row[-128:] == list(range(L - 128, L))
    print("[PASS] test_a3_per_head_stageqmax")


def test_a3_sys_cpu_span_stamping_and_protection() -> None:
    """Regression test: agentkv_sys & agentkv_sys_stageqmax MUST stamp sem_unit_ids==-1
    without GPU hidden taps AND actually retain system prefix tokens in select_layer()."""
    from minisgl.eviction.semseg import SessionSemSegTracker

    torch.manual_seed(11)
    L, sys_len, H_kv, H_q, D = 1500, 200, 4, 16, 32
    for name in ("agentkv_sys-1024", "agentkv_sys_stageqmax-1024"):
        plan = create_eviction_plan(name)
        assert plan.protect_system is True
        assert plan.requires_semantic_segments is True
        assert plan.requires_hidden_states is False
        assert getattr(plan, "history_grouping", None) == "turn"

        tracker = SessionSemSegTracker(ckpt_path="", history_grouping=plan.history_grouping)
        sem_uids = torch.full((L,), -2, dtype=torch.int32)
        spans = [
            ("system", 0, sys_len, True, sys_len),
            ("user", sys_len, 400, True, 400 - sys_len),
            ("tool", 400, L, True, L - 400),
        ]
        tracker.ingest_prefill_spans(sem_uids, spans, span_sums_cpu=None)
        assert int((sem_uids[:sys_len] == -1).sum().item()) == sys_len, (
            f"{name}: system tokens were not stamped -1!"
        )

        # Make system tokens have strongly negative key alignment so plain agentkv evicts them
        q_val = torch.ones(1, H_q, D)
        k = torch.zeros(L, H_kv, D)
        k[:sys_len] = -5.0
        k[sys_len:] = 5.0
        qs = [q_val.repeat(8, 1, 1) for _ in range(4)]
        view = LayerEvictionView(
            layer_id=0,
            physical_cached_len=L,
            num_kv_heads=H_kv,
            device=torch.device("cpu"),
            k=k,
            q_observation=torch.cat(qs, dim=0),
            q_observation_by_stage=qs,
            sem_unit_ids=sem_uids,
        )
        keep_sys = plan.select_layer(view)
        base_plan = create_eviction_plan("agentkv-1024")
        keep_base = base_plan.select_layer(view)
        for h in range(H_kv):
            kept_sys_set = set(keep_sys[h].tolist())
            kept_base_set = set(keep_base[h].tolist())
            assert all(i in kept_sys_set for i in range(sys_len)), (
                f"{name}: head {h} dropped protected system prefix!"
            )
            assert sum(1 for i in range(16, sys_len) if i in kept_base_set) < (sys_len - 16), (
                f"Sanity check failed: baseline should evict negative-score system tokens"
            )
    print("[PASS] test_a3_sys_cpu_span_stamping_and_protection")


def test_close_session_resets_query_ring_and_decode_hidden() -> None:
    """Regression test: CloseSessionBackendMsg MUST call _free_req_resources() so query_ring
    and decode_hidden buffers are reset before table_idx is reused by the next session."""
    from types import SimpleNamespace
    from minisgl.core import Req, SamplingParams
    from minisgl.distributed import set_tp_info
    from minisgl.eviction.query_ring import QueryRingBufferPool
    from minisgl.message import CloseSessionBackendMsg
    from minisgl.scheduler.scheduler import Scheduler
    from minisgl.scheduler.session import SessionManager

    try:
        set_tp_info(rank=0, size=1)
    except RuntimeError:
        pass

    ring = QueryRingBufferPool(
        max_table_slots=4,
        num_layers=1,
        capacity=4,
        num_q_heads=4,
        head_dim=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
        num_stages=4,
    )
    # Populate all 4 stages for table_idx=3 (simulating a finished multi-turn session)
    meta = ring.prepare_write_metadata(
        table_indices_by_token=torch.tensor([3, 3, 3, 3], dtype=torch.long),
        positions_by_token=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        stage_ids_by_token=torch.tensor([0, 1, 2, 3], dtype=torch.long),
    )
    ring.write_layer(layer_id=0, q=torch.ones((4, 4, 8), dtype=torch.float32), metadata=meta)
    assert int(ring.size[3].sum().item()) == 4

    reset_hidden_calls: list[int] = []
    freed_tables: list[int] = []
    freed_pages: list[int] = []
    freed_rev: list[str | None] = []
    sent_msgs: list = []

    req = Req(
        input_ids=torch.arange(16, dtype=torch.int32),
        table_idx=3,
        physical_cached_len=0,
        output_len=1,
        uid=1,
        sampling_params=SamplingParams(max_tokens=1),
        session_id="sess_prev",
    )
    req.complete_one()
    sm = SessionManager(page_size=16)
    sm.finish_request(req, drop_last_token=False)

    fake_sched = SimpleNamespace(
        session_manager=sm,
        engine=SimpleNamespace(
            query_ring=ring,
            semseg_spans_enabled=True,
            hidden_tap_enabled=False,
            reset_decode_hidden=lambda tidx: reset_hidden_calls.append(tidx),
        ),
        table_manager=SimpleNamespace(free=lambda tidx: freed_tables.append(tidx)),
        cache_manager=SimpleNamespace(free_req_pages=lambda r: freed_pages.append(r.table_idx)),
        eviction_manager=SimpleNamespace(
            free_session_reversible_state=lambda sid: freed_rev.append(sid)
        ),
        eos_token_id=0,
        send_result=lambda msgs: sent_msgs.extend(msgs),
    )
    fake_sched._free_req_resources = lambda r: Scheduler._free_req_resources(fake_sched, r)

    Scheduler._process_one_msg(fake_sched, CloseSessionBackendMsg(uid=99, session_id="sess_prev"))

    assert int(ring.size[3].sum().item()) == 0, f"query_ring leaked after CloseSession: {ring.size[3]}"
    assert reset_hidden_calls == [3], f"decode_hidden not reset: {reset_hidden_calls}"
    assert freed_tables == [3] and freed_pages == [3]
    assert freed_rev == ["sess_prev"]
    assert len(sent_msgs) == 1
    print("[PASS] test_close_session_resets_query_ring_and_decode_hidden")


if __name__ == "__main__":
    test_plan_registration_and_hidden_tap_flags()
    test_cpu_only_span_tracker_parity()
    test_page16_alignment_and_multicompact_zero_bloat()
    test_span_cap_prevents_mega_span_monopoly()
    test_a3_per_head_stageqmax()
    test_a3_sys_cpu_span_stamping_and_protection()
    test_close_session_resets_query_ring_and_decode_hidden()
    print("ALL PAGE16 & SPAN TESTS PASSED")
