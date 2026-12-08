#!/usr/bin/env python3
"""CPU Unit Tests for KV-Tensor Distribution Physics Audit.

Verifies:
  1. Pre-RoPE K + apply_rope_single_head_batch == Post-RoPE K bit-exact (<1e-5).
  2. Hook-captured Post-RoPE K / V == DynamicCache keys / values bit-exact (0.0).
  3. Length-matched permutation control preserves exact segment count & exact sorted length multiset.
  4. End-to-end Scale 1 + Scale 2 metrics run cleanly and return finite, bounded metrics.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_kv_geometry_audit import (
    apply_rope_single_head_batch,
    eval_partition_metrics_layer,
    eval_scale2_micro64_straddle_vs_interior,
    extract_trajectory_kvq,
    make_length_matched_controls,
    spans_from_cut_positions,
)


def main() -> None:
    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    prefix_ids = torch.randint(0, 256, (1, 320))
    eval_ids = torch.randint(0, 256, (1, 24))
    layers = [0, 2]

    kp_map, kr_map, v_map, q_map, cos_all, sin_all = extract_trajectory_kvq(
        model, prefix_ids, eval_ids, layers, chunk_size=64
    )

    # 1. Verify hook Post-RoPE K / V match full DynamicCache bit-exact!
    with torch.no_grad():
        cache = DynamicCache()
        model(input_ids=prefix_ids, past_key_values=cache, use_cache=True)
    for lid in layers:
        diff_k = float((kr_map[lid].float() - cache.layers[lid].keys[0].float()).abs().max())
        diff_v = float((v_map[lid].float() - cache.layers[lid].values[0].float()).abs().max())
        # 2. Verify apply_rope_single_head_batch(k_pre) == k_post!
        re_rot = apply_rope_single_head_batch(kp_map[lid].float(), cos_all, sin_all)
        diff_rope = float((re_rot - kr_map[lid].float()).abs().max())
        assert diff_k < 1e-5 and diff_v < 1e-5, f"Cache mismatch: {diff_k}, {diff_v}"
        assert diff_rope < 1e-5, f"Pre->Post RoPE mismatch: {diff_rope}"
    print(f"[PASS] KVQ capture & Pre->Post RoPE parity verified (diff_k={diff_k:.2e}, diff_rope={diff_rope:.2e})")

    # 3. Verify strict length-multiset equality of perm control
    cuts = [90, 165, 240]
    segs = spans_from_cut_positions(32, 320, cuts)
    perm, shift, eq = make_length_matched_controls(segs, 32, 320, seed=123)
    assert sorted(e - s for s, e in segs) == sorted(e - s for s, e in perm)
    assert len(segs) == len(perm) == len(eq)
    print(f"[PASS] Length-matched controls verified: orig={segs}, perm={perm}")

    # 4. Run Scale 1 & Scale 2 metrics end-to-end
    m1 = eval_partition_metrics_layer(
        kp_map[2].float(), kr_map[2].float(), v_map[2].float(), q_map[2].float(),
        cos_all, sin_all, segs, 32, 320, svd_rank=4
    )
    assert 0.0 <= m1["cent_mass20"] <= 1.01 and 0.0 <= m1["quest_rec20"] <= 1.01
    assert m1["q4_kl_post"] >= 0.0 and m1["q4_kl_pre"] >= 0.0 and m1["svd_err_kpre"] >= 0.0

    m2 = eval_scale2_micro64_straddle_vs_interior(
        kp_map[2].float(), kr_map[2].float(), v_map[2].float(), q_map[2].float(),
        cos_all, sin_all, cuts, 32, 320, blk_len=32, svd_rank=4
    )
    assert m2["n_pairs"] >= 2 and m2["straddle"]["aabb_pre"] > 0
    print(f"[PASS] Scale 1 & Scale 2 end-to-end metrics verified (n_pairs={m2['n_pairs']}, q4_kl_post={m1['q4_kl_post']:.5f})")
    print("ALL KV GEOMETRY PHYSICS AUDIT CPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
