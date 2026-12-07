"""Unit tests for Improvement C (3-tier reversible mixed-precision KV cache)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_PY = Path(__file__).resolve().parents[1] / "external" / "agentkv" / "engine" / "python"
if str(ENGINE_PY) not in sys.path:
    sys.path.insert(0, str(ENGINE_PY))

from minisgl.eviction import create_eviction_plan  # noqa: E402
from minisgl.eviction.reversible_quant import (  # noqa: E402
    COST_BF16,
    COST_INT4,
    COST_INT8,
    SessionReversibleKVStore,
    TIER_BF16,
    TIER_EVICT,
    TIER_INT4,
    TIER_INT8,
    allocate_3tier_plan,
    build_unit_ids_for_positions,
    fake_quant_k_per_channel,
    fake_quant_v_per_token,
)


def test_kivi_quantization_math() -> None:
    torch.manual_seed(0)
    L, H_kv, D = 200, 8, 128
    # Construct K with strong channel outliers (KIVI motivation)
    k = torch.randn((L, H_kv, D), dtype=torch.bfloat16)
    k[:, :, 0] += 35.0
    k[:, :, 17] -= 28.0
    v = torch.randn((L, H_kv, D), dtype=torch.bfloat16)

    # 1. Per-channel K should strongly beat naive per-token K on outlier channels
    k_ch4 = fake_quant_k_per_channel(k, bits=4, group_size=32)
    k_tok4 = fake_quant_v_per_token(k, bits=4, group_size=32)
    mse_ch4 = float(((k_ch4.float() - k.float()) ** 2).mean())
    mse_tok4 = float(((k_tok4.float() - k.float()) ** 2).mean())
    assert mse_ch4 < 0.05 * mse_tok4, f"Expected per-channel K MSE << per-token K MSE ({mse_ch4} vs {mse_tok4})"

    # 2. INT8 error << INT4 error for both K and V
    k_ch8 = fake_quant_k_per_channel(k, bits=8, group_size=32)
    mse_ch8 = float(((k_ch8.float() - k.float()) ** 2).mean())
    assert mse_ch8 < 0.005 * mse_ch4, f"Expected INT8 K MSE << INT4 K MSE ({mse_ch8} vs {mse_ch4})"

    v4 = fake_quant_v_per_token(v, bits=4, group_size=32)
    v8 = fake_quant_v_per_token(v, bits=8, group_size=32)
    mse_v4 = float(((v4.float() - v.float()) ** 2).mean())
    mse_v8 = float(((v8.float() - v.float()) ** 2).mean())
    assert mse_v8 < 0.005 * mse_v4, f"Expected INT8 V MSE << INT4 V MSE ({mse_v8} vs {mse_v4})"

    # 3. Tail chunk < 8 (L=36 = 32 + 4) MUST merge into preceding chunk so error is non-zero!
    k_tail = torch.randn((36, H_kv, D), dtype=torch.bfloat16)
    k_tail_q4 = fake_quant_k_per_channel(k_tail, bits=4, group_size=32)
    tail_err = float((k_tail_q4[32:].float() - k_tail[32:].float()).abs().max())
    assert tail_err > 1e-3, f"Short tail <8 was not merged into previous chunk (err={tail_err})"
    print(f"[PASS] Test 1: KIVI math | mse_ch4={mse_ch4:.5f} vs mse_tok4={mse_tok4:.5f} | mse_ch8={mse_ch8:.7f}")


def test_byte_budget_and_invariants() -> None:
    rng = np.random.default_rng(123)
    for case_name, L, B, allow_promote, kivi4_only, grouping in [
        ("CaseA_semseg_rev", 6000, 3072, True, False, "semseg_47d"),
        ("CaseA_semseg_demoteonly", 6000, 3072, False, False, "semseg_47d"),
        ("CaseA_fixed256_rev", 6000, 3072, True, False, "fixed_256"),
        ("CaseA_kivi4", 6000, 3072, False, True, "fixed_256"),
        ("CaseB_semseg_rev", 12000, 1536, True, False, "semseg_47d"),
        ("CaseB_fixed256_rev", 12000, 1536, True, False, "fixed_256"),
        ("CaseB_random_rev", 12000, 1536, True, False, "random"),
        ("CaseB_kivi4", 12000, 1536, False, True, "fixed_256"),
    ]:
        mandatory = np.concatenate([np.arange(16), np.arange(L - 128, L)])
        cand = np.arange(16, L - 128)
        scores = rng.random(len(cand)).astype(np.float64)
        # Simulated sem_unit_ids: [0..2500) tools (-1), [2500..L) segments & one container (-3)
        sem_uids = np.zeros(L, dtype=np.int32)
        sem_uids[:2500] = -1
        for i, pos in enumerate(range(2500, L, 180)):
            sem_uids[pos : min(L, pos + 180)] = i
        sem_uids[4000:5200] = -3  # oversized container
        ret_pos = np.arange(L, dtype=np.int32)
        unit_ids = build_unit_ids_for_positions(
            L, sem_uids, ret_pos, history_grouping=grouping, bimodal=(grouping != "fixed_256")
        )
        # Existing slots mostly INT4 (tier 0) and some INT8 (tier 1) + newest BF16 (tier 2)
        cur_tiers = np.full(L, TIER_INT4, dtype=np.int8)
        cur_tiers[mandatory] = TIER_BF16
        cur_tiers[L - 700 : L - 128] = TIER_BF16
        cur_tiers[1000:1600] = TIER_INT8
        scores[:300] = 0.99  # Make old INT4 tools score highest to force promotion if allowed!

        target_tiers, stats = allocate_3tier_plan(
            physical_cached_len=L,
            cand_indices=cand,
            cand_scores=scores,
            mandatory=mandatory,
            unit_ids_full=unit_ids,
            cur_tiers=cur_tiers,
            generated_len=640,
            budget_bf16_eq=float(B),
            retained_positions=ret_pos,
            system_end_pos=2500,
            allow_promote=allow_promote,
            kivi4_only=kivi4_only,
            hot_frac=0.30,
            active_decode_protect=1024,
        )
        used = (
            stats["bf16_tokens"] * COST_BF16
            + stats["int8_tokens"] * COST_INT8
            + stats["int4_tokens"] * COST_INT4
        )
        assert used <= B + 1e-4, f"{case_name}: used={used} > B={B}"
        assert stats["evicted_tokens"] + stats["bf16_tokens"] + stats["int8_tokens"] + stats["int4_tokens"] == L

        if kivi4_only:
            assert stats["int8_tokens"] == 0, f"{case_name}: kivi4_only allocated INT8!"

        if not allow_promote and not kivi4_only:
            # No existing TIER_INT4 token may become TIER_INT8
            promoted_illegal = np.logical_and(cur_tiers == TIER_INT4, target_tiers == TIER_INT8).sum()
            assert promoted_illegal == 0, f"{case_name}: demoteonly promoted {promoted_illegal} tokens!"

        if L == 6000 and B == 3072:
            assert stats["evicted_tokens"] == 0, f"{case_name}: expected zero eviction at B=3072, got {stats['evicted_tokens']}"

        # Fix 1 regression: <tools> (retained_positions < 2500) must NEVER be evicted in Case B (B=2048/1536)
        # Note: at L=12000, B=1536, prot_cost = 2500*0.28125 = 703 <= rem_budget=1392 -> 0 sys tokens evicted!
        sys_evicted = int((target_tiers[:2500] == TIER_EVICT).sum())
        assert sys_evicted == 0, f"{case_name}: evicted {sys_evicted} <tools> tokens!"

        # Active decode protect [L-640 .. L-128) must NEVER be evicted
        prot_evicted = int((target_tiers[L - 640 : L - 128] == TIER_EVICT).sum())
        assert prot_evicted == 0, f"{case_name}: evicted {prot_evicted} active-decode protected tokens!"
        print(
            f"[PASS] Test 2 ({case_name:24s}): used={stats['gpu_bf16_eq_used']:6.1f}/{B} | "
            f"BF16={stats['bf16_tokens']:3d} INT8={stats['int8_tokens']:4d} INT4={stats['int4_tokens']:4d} Evict={stats['evicted_tokens']:4d}"
        )


def test_continuity_and_no_int8_starvation() -> None:
    """Regression test (Fix 2): C^0 continuity across L=4500..6500 at B=2048 and min INT8 floor."""
    rng = np.random.default_rng(999)
    B = 2048
    hot_frac = 0.30
    rem_budget = B - 144.0
    expected_min_i8 = int((hot_frac * rem_budget) // COST_INT8) - 2  # ~1073
    prev_i8 = None
    for L in range(4500, 6501, 128):
        mandatory = np.concatenate([np.arange(16), np.arange(L - 128, L)])
        cand = np.arange(16, L - 128)
        scores = rng.random(len(cand)).astype(np.float64)
        ret_pos = np.arange(L, dtype=np.int32)
        sem_uids = np.zeros(L, dtype=np.int32)
        sem_uids[:2800] = -1
        for i, pos in enumerate(range(2800, L, 180)):
            sem_uids[pos : min(L, pos + 180)] = i
        unit_ids = build_unit_ids_for_positions(L, sem_uids, ret_pos, history_grouping="semseg_47d", bimodal=True)
        cur_tiers = np.full(L, TIER_BF16, dtype=np.int8)
        t_tiers, st = allocate_3tier_plan(
            physical_cached_len=L,
            cand_indices=cand,
            cand_scores=scores,
            mandatory=mandatory,
            unit_ids_full=unit_ids,
            cur_tiers=cur_tiers,
            generated_len=256,
            budget_bf16_eq=float(B),
            retained_positions=ret_pos,
            system_end_pos=2800,
            allow_promote=True,
            kivi4_only=False,
            hot_frac=hot_frac,
        )
        i8 = st["int8_tokens"]
        assert i8 >= expected_min_i8, f"INT8 starvation at L={L}: i8={i8} < floor={expected_min_i8}"
        assert (t_tiers[:2800] == TIER_EVICT).sum() == 0, f"<tools> evicted at L={L}"
        if prev_i8 is not None:
            # Verify smooth monotonic behavior (no 10x cliff jumps across 128-token step)
            assert abs(i8 - prev_i8) <= 300, f"Cliff discontinuity at L={L}: prev_i8={prev_i8} -> i8={i8}"
        prev_i8 = i8
    print(f"[PASS] Test 4: Continuity & INT8 floor verified across L=4500..6500 at B={B} (min_i8 >= {expected_min_i8})")


def test_bit_exact_reversible_roundtrip() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    num_layers, num_pages, n_kv, hd = 2, 512, 8, 128

    class DummyKVCache:
        def __init__(self) -> None:
            self.k = torch.randn((num_layers, num_pages, 1, n_kv, hd), dtype=torch.bfloat16, device=device)
            self.v = torch.randn((num_layers, num_pages, 1, n_kv, hd), dtype=torch.bfloat16, device=device)

        def k_cache(self, li: int) -> torch.Tensor:
            return self.k[li]

        def v_cache(self, li: int) -> torch.Tensor:
            return self.v[li]

    kv = DummyKVCache()
    store = SessionReversibleKVStore(num_layers=num_layers, num_kv_heads=n_kv, head_dim=hd)
    L = 256
    old_slots = torch.randperm(num_pages, device=device)[:L].to(dtype=torch.long)
    unit_ids = np.repeat(np.arange(4, dtype=np.int64), 64)

    # Step 1: BF16 -> INT8 on slots [0..128), BF16 -> INT4 on slots [128..192), keep [192..256) BF16
    t1 = np.full(L, TIER_BF16, dtype=np.int8)
    t1[:128] = TIER_INT8
    t1[128:192] = TIER_INT4
    s1 = store.apply_transitions(kv, old_slots, t1, unit_ids)
    assert s1["newly_int8_tokens"] == 128 and s1["demoted_to_int4_tokens"] == 64

    ref_k8 = [kv.k_cache(li).reshape(num_pages, n_kv, hd)[old_slots[:128]].clone() for li in range(num_layers)]
    ref_v8 = [kv.v_cache(li).reshape(num_pages, n_kv, hd)[old_slots[:128]].clone() for li in range(num_layers)]

    # Step 2: Demote [0..128) INT8 -> INT4 (must NOT overwrite CPU Fake-INT8 backup!)
    t2 = t1.copy()
    t2[:128] = TIER_INT4
    s2 = store.apply_transitions(kv, old_slots, t2, unit_ids)
    assert s2["demoted_to_int4_tokens"] == 128

    # Verify GPU now changed (not equal to INT8)
    cur_k4 = kv.k_cache(0).reshape(num_pages, n_kv, hd)[old_slots[:128]]
    assert float((cur_k4.float() - ref_k8[0].float()).abs().max()) > 1e-3

    # Step 3: Promote [0..128) INT4 -> INT8 (must restore BIT-EXACT INT8!)
    t3 = t2.copy()
    t3[:128] = TIER_INT8
    s3 = store.apply_transitions(kv, old_slots, t3, unit_ids)
    assert s3["promoted_int4_to_int8_tokens"] == 128
    for li in range(num_layers):
        rk = kv.k_cache(li).reshape(num_pages, n_kv, hd)[old_slots[:128]]
        rv = kv.v_cache(li).reshape(num_pages, n_kv, hd)[old_slots[:128]]
        diff_k = float((rk.float() - ref_k8[li].float()).abs().max())
        diff_v = float((rv.float() - ref_v8[li].float()).abs().max())
        assert diff_k == 0.0 and diff_v == 0.0, f"Layer {li} restoration not bit-exact: {diff_k}, {diff_v}"

    # Step 4: Evict [128..192) -> verify free_rows recycles cleanly
    t4 = t3.copy()
    t4[128:192] = TIER_EVICT
    s4 = store.apply_transitions(kv, old_slots, t4, unit_ids)
    assert len(store.free_rows) == 64
    assert s4["active_cpu_backup_slots"] == 128

    # Also test plan factory registration
    for pname in [
        "semseg_rev3tier-1536",
        "semseg_demoteonly-3072",
        "random_demoteonly-2048",
        "fixed256_demoteonly-2048",
        "semseg_2pool-2048",
        "random_2pool-2048",
        "fixed256_2pool-2048",
        "fixed256_rev3tier-1536",
        "random_rev3tier-3072",
        "kivi4_only-1536",
    ]:
        p = create_eviction_plan(pname)
        assert getattr(p, "is_reversible_mixed_precision", False)
    print(f"[PASS] Test 3: Bit-exact BF16->INT8->INT4->INT8 roundtrip (max_abs_diff=0.0) & row recycling on {device}")


def test_two_pool_bf16_int4_zero_cpu() -> None:
    rng = np.random.default_rng(77)
    B = 2048
    min_bf16_seen = 10**9
    for L in range(4200, 6800, 200):
        mandatory = np.concatenate([np.arange(16), np.arange(L - 128, L)])
        cand = np.arange(16, L - 128)
        scores = rng.random(len(cand)).astype(np.float64)
        # First pass: fresh BF16 tokens (should hold >= 144 + 570 BF16 across Case A -> Case B)
        cur_tiers = np.full(L, TIER_BF16, dtype=np.int8)
        uids = np.arange(L, dtype=np.int64) // 180
        t1, s1 = allocate_3tier_plan(
            physical_cached_len=L,
            cand_indices=cand,
            cand_scores=scores,
            mandatory=mandatory,
            unit_ids_full=uids,
            cur_tiers=cur_tiers,
            generated_len=64,
            budget_bf16_eq=float(B),
            retained_positions=np.arange(L, dtype=np.int32),
            system_end_pos=2500,
            allow_promote=False,
            kivi4_only=False,
            two_pool_bf16_int4=True,
            hot_frac=0.30,
        )
        assert s1["int8_tokens"] == 0, f"2-pool emitted INT8 tokens: {s1}"
        assert s1["gpu_bf16_eq_used"] <= B + 1e-3, f"2-pool exceeded budget: {s1}"
        min_bf16_seen = min(min_bf16_seen, s1["bf16_tokens"])

        # Second pass: previously demoted INT4 tokens must NEVER promote back to BF16
        scores_flip = np.where(t1[cand] == TIER_INT4, 99.0, 0.01)
        t2, s2 = allocate_3tier_plan(
            physical_cached_len=L,
            cand_indices=cand,
            cand_scores=scores_flip,
            mandatory=mandatory,
            unit_ids_full=uids,
            cur_tiers=t1,
            generated_len=64,
            budget_bf16_eq=float(B),
            retained_positions=np.arange(L, dtype=np.int32),
            system_end_pos=2500,
            allow_promote=False,
            kivi4_only=False,
            two_pool_bf16_int4=True,
            hot_frac=0.30,
        )
        assert s2["int8_tokens"] == 0
        was_int4 = t1[cand] == TIER_INT4
        assert not np.any(t2[cand][was_int4] == TIER_BF16), "2-pool promoted INT4 back to BF16!"

    assert min_bf16_seen >= 710, f"2-pool BF16 hot pool starved across transition: min_bf16={min_bf16_seen}"

    # Verify zero CPU backup allocation & untouched BF16 slots in SessionReversibleKVStore
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(9)
    num_layers, num_pages, n_kv, hd = 2, 512, 8, 128

    class DummyKVCache2:
        def __init__(self) -> None:
            self.k = torch.randn((num_layers, num_pages, 1, n_kv, hd), dtype=torch.bfloat16, device=device)
            self.v = torch.randn((num_layers, num_pages, 1, n_kv, hd), dtype=torch.bfloat16, device=device)

        def k_cache(self, li: int) -> torch.Tensor:
            return self.k[li]

        def v_cache(self, li: int) -> torch.Tensor:
            return self.v[li]

    kv = DummyKVCache2()
    store = SessionReversibleKVStore(
        num_layers=num_layers, num_kv_heads=n_kv, head_dim=hd, enable_cpu_backup=False
    )
    assert store.cpu_k is None and store.cpu_v is None
    old_slots = torch.randperm(num_pages, device=device)[:256].to(dtype=torch.long)
    orig_k_hot = kv.k_cache(0).reshape(num_pages, n_kv, hd)[old_slots[:128]].clone()
    orig_k_warm = kv.k_cache(0).reshape(num_pages, n_kv, hd)[old_slots[128:192]].clone()
    t = np.full(256, TIER_BF16, dtype=np.int8)
    t[128:192] = TIER_INT4
    t[192:] = TIER_EVICT
    st = store.apply_transitions(kv, old_slots, t, np.repeat(np.arange(4, dtype=np.int64), 64))
    assert st["newly_int8_tokens"] == 0 and st["promoted_int4_to_int8_tokens"] == 0
    assert st["demoted_to_int4_tokens"] == 64 and st["evicted_tokens_step"] == 64
    assert st["active_cpu_backup_slots"] == 0 and st["est_cpu_4bit_residual_mb"] == 0.0
    hot_after = kv.k_cache(0).reshape(num_pages, n_kv, hd)[old_slots[:128]]
    warm_after = kv.k_cache(0).reshape(num_pages, n_kv, hd)[old_slots[128:192]]
    assert float((hot_after.float() - orig_k_hot.float()).abs().max()) == 0.0
    assert float((warm_after.float() - orig_k_warm.float()).abs().max()) > 1e-3
    print(f"[PASS] Test 5: 2-Pool BF16+INT4 verified (min_bf16={min_bf16_seen}, int8=0, cpu_mb=0.0, lossless BF16 hot pool)")


if __name__ == "__main__":
    test_kivi_quantization_math()
    test_byte_budget_and_invariants()
    test_continuity_and_no_int8_starvation()
    test_bit_exact_reversible_roundtrip()
    test_two_pool_bf16_int4_zero_cpu()
    print("\nALL REVERSIBLE QUANT TESTS PASSED!")
