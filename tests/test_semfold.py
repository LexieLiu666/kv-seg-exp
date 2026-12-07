"""Unit tests for Boundary-Triggered Closure-Time Episode State Folding (SemFold)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ENGINE_PY = Path(__file__).resolve().parents[1] / "external" / "agentkv" / "engine" / "python"
if str(ENGINE_PY) not in sys.path:
    sys.path.insert(0, str(ENGINE_PY))

from minisgl.eviction import create_eviction_plan  # noqa: E402
from minisgl.eviction.semfold import (  # noqa: E402
    SessionEpisodeFoldState,
    build_fold_unit_ids,
    select_episode_fold_1d,
)
from minisgl.eviction.semseg import SessionSemSegTracker  # noqa: E402


def test_plan_registration_and_zero_hacks() -> None:
    for pname, exp_g in [
        ("semfold-3072", "semseg_47d"),
        ("semfold_cent-3072", "semseg_centered"),
        ("random_fold-3072", "random"),
        ("fixed512_fold-3072", "fixed_512"),
    ]:
        p = create_eviction_plan(pname)
        assert getattr(p, "uses_episode_folding", False)
        assert getattr(p, "shared_index_across_layers_heads", False)
        assert getattr(p, "bimodal_container_tau", -1) == 0, f"{pname} must NOT use bimodal hacks!"
        assert p.history_grouping == exp_g
        assert p.budget == 3072
    print("[PASS] Test 1: All 4 SemFold plans registered cleanly with zero bimodal/quant confounds")


def test_locomo_25_sessions_anti_starvation_and_closure_salience() -> None:
    rng = np.random.default_rng(7)
    # Simulate 25 sessions x 500 tokens = 12,500 tokens + 40 system tokens under B=3072
    sys_len = 40
    n_sess = 25
    sess_len = 500
    L = sys_len + n_sess * sess_len
    B = 3072
    sem_uids = np.full(L, -1, dtype=np.int32)
    for s in range(n_sess):
        sem_uids[sys_len + s * sess_len : sys_len + (s + 1) * sess_len] = s
    ret_pos = np.arange(L, dtype=np.int64)
    mandatory = np.concatenate([np.arange(16), np.arange(L - 128, L)])
    cand = np.arange(16, L - 128)

    # Plant a sharp needle at offset +200 inside Session 0 at closure time!
    scores_t1 = rng.uniform(0.01, 0.05, size=len(cand))
    needle_phys = sys_len + 200  # inside cand!
    needle_cand_i = needle_phys - 16
    scores_t1[needle_cand_i] = 0.99

    st = SessionEpisodeFoldState()
    unit_ids = build_fold_unit_ids(L, sem_uids, ret_pos, history_grouping="semseg_47d")
    keep1, stats1 = select_episode_fold_1d(
        physical_cached_len=L,
        cand_indices=cand,
        cand_scores=scores_t1,
        mandatory=mandatory,
        budget=B,
        unit_ids_full=unit_ids,
        retained_positions=ret_pos,
        fold_state=st,
    )
    assert keep1.size == B, f"Expected exact budget {B}, got {keep1.size}"
    assert stats1["newly_folded"] == 24, f"Expected 24 newly closed episodes, got {stats1['newly_folded']}"
    assert needle_phys in set(keep1.tolist()), "Closure-salient needle in Session 0 was dropped!"

    # Verify EVERY SINGLE ONE of the 25 sessions preserved its Frame Header (first 24 tokens)!
    kept_set = set(keep1.tolist())
    frames_intact = 0
    for s in range(n_sess - 1):  # all 24 closed sessions
        f_start = sys_len + s * sess_len
        if all((f_start + k) in kept_set for k in range(24)):
            frames_intact += 1
    assert frames_intact == 24, f"Expected all 24 closed session frames intact, got {frames_intact}/24"

    # Step 2: Simulate Session 26 arriving with UNRELATED query (gives Session 0 needle score ~0.0!)
    # Verify Session 0's frozen closure salience STILL keeps needle_phys alive!
    L2 = keep1.size + 500
    sem_uids2 = np.concatenate([sem_uids[keep1], np.full(500, n_sess, dtype=np.int32)])
    ret_pos2 = np.concatenate([ret_pos[keep1], np.arange(L, L + 500, dtype=np.int64)])
    mand2 = np.concatenate([np.arange(16), np.arange(L2 - 128, L2)])
    cand2 = np.arange(16, L2 - 128)
    scores_t2 = rng.uniform(0.01, 0.05, size=len(cand2))
    # Give needle_phys ZERO live score at Session 26!
    needle_pos2 = int(np.flatnonzero(ret_pos2 == needle_phys)[0])
    scores_t2[needle_pos2 - 16] = 0.001

    unit_ids2 = build_fold_unit_ids(L2, sem_uids2, ret_pos2, history_grouping="semseg_47d")
    keep2, _ = select_episode_fold_1d(
        physical_cached_len=L2,
        cand_indices=cand2,
        cand_scores=scores_t2,
        mandatory=mand2,
        budget=B,
        unit_ids_full=unit_ids2,
        retained_positions=ret_pos2,
        fold_state=st,
    )
    assert keep2.size == B
    kept_lps2 = set(ret_pos2[keep2].tolist())
    assert needle_phys in kept_lps2, "Frozen closure salience failed to protect Session 0 needle against unrelated future query!"
    print(f"[PASS] Test 2: 25-session LoCoMo anti-starvation (24/24 frames intact) + closure salience protection verified!")


def test_bfcl_tight_b2048_giant_tools_no_starvation() -> None:
    rng = np.random.default_rng(11)
    # BFCL worst-case: <tools> = 2500 tokens > total budget B=2048!
    sys_len = 2500
    hist_len = 4000
    L = sys_len + hist_len
    B = 2048
    sem_uids = np.full(L, -1, dtype=np.int32)
    for i, s in enumerate(range(sys_len, L, 600)):
        sem_uids[s : min(L, s + 600)] = i
    ret_pos = np.arange(L, dtype=np.int64)
    mandatory = np.concatenate([np.arange(16), np.arange(L - 128, L)])
    cand = np.arange(16, L - 128)
    scores = rng.random(len(cand))

    for grouping in ["semseg_47d", "fixed_512"]:
        st = SessionEpisodeFoldState()
        u = build_fold_unit_ids(L, sem_uids, ret_pos, history_grouping=grouping)
        keep, stats = select_episode_fold_1d(
            physical_cached_len=L,
            cand_indices=cand,
            cand_scores=scores,
            mandatory=mandatory,
            budget=B,
            unit_ids_full=u,
            retained_positions=ret_pos,
            fold_state=st,
        )
        assert keep.size == B, f"{grouping}: expected {B}, got {keep.size}"
        assert stats["sys_kept"] > 1000, f"{grouping}: <tools> starved ({stats['sys_kept']})"
        assert (stats["open_kept"] + stats["closed_kept"]) >= 600, f"{grouping}: history starved ({stats})"
    print(f"[PASS] Test 3: BFCL tight B=2048 (<tools>=2500) preserves both tools and history without starvation")


def test_centered_tracker_online_stability() -> None:
    rng = np.random.default_rng(99)
    tr = SessionSemSegTracker(history_grouping="semseg_centered")
    # Simulate 30 messages across 3 distinct topics inside an anisotropic cone
    cone = rng.normal(size=(3, 128)).astype(np.float32) * 5.0
    topics = [rng.normal(size=(3, 128)).astype(np.float32) for _ in range(3)]
    seg_ids = []
    for t in range(30):
        top = topics[t // 10]
        vecs = []
        for d in range(3):
            v = cone[d] + top[d] + 0.1 * rng.normal(size=128).astype(np.float32)
            v /= np.linalg.norm(v)
            vecs.append(v)
        seg_ids.append(tr.ingest_hidden_span(50, vecs, "user" if t % 2 == 0 else "assistant"))
    assert seg_ids[10] > seg_ids[9] and seg_ids[20] > seg_ids[19], f"Missed synthetic topic shifts: {seg_ids}"
    print(f"[PASS] Test 4: semseg_centered detected synthetic anisotropic topic shifts cleanly (final_seg={seg_ids[-1]})")


if __name__ == "__main__":
    test_plan_registration_and_zero_hacks()
    test_locomo_25_sessions_anti_starvation_and_closure_salience()
    test_bfcl_tight_b2048_giant_tools_no_starvation()
    test_centered_tracker_online_stability()
    print("\nALL SEMFOLD UNIT TESTS PASSED!")

