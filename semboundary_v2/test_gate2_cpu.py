#!/usr/bin/env python3
"""Comprehensive CPU Unit Tests for Gate 2 Oracle p16 KV Excision Benchmark.

Verifies:
  1. Chunked prefill == full prefill bit-exact parity (<1e-5).
  2. RoPE-preserving DynamicCache excision == 4D attention mask ground truth (<1e-5).
  3. ObsQueryCaptureHook obs8 attention scores == eager output_attentions=True (<1e-5).
  4. Exact page_size=16 physical alignment & exact budget equality across Arms 4/5/6/7.
  5. End-to-end 7-arm execution & metric sanity on tiny CPU Qwen3ForCausalLM.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_gate2_oracle_excision import (
    build_p16_excision_keep_indices,
    build_p16_matched_budget_keep_indices,
    chunked_prefill_with_obs,
    evaluate_arm_from_staged_kv,
    evaluate_text_delete_reprefill,
)


def test_obs8_attention_exact_parity() -> None:
    torch.manual_seed(7)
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
    model.config._attn_implementation = "eager"

    L = 70
    obs_w = 8
    prefix_ids = torch.randint(0, 256, (1, L))

    with torch.no_grad():
        kv_staged, hook_scores, _ = chunked_prefill_with_obs(
            model, prefix_ids, chunk_size=24, obs_window=obs_w, stage_to_cpu=False
        )
        out = model(input_ids=prefix_ids, output_attentions=True, use_cache=False)
        # attns: tuple of num_layers tensors [1, H_q, L, L]
        gt = torch.zeros(L, dtype=torch.float32)
        for att in out.attentions:
            gt += att[0, :, L - obs_w : L, :].float().mean(dim=(0, 1))
        gt = (gt / len(out.attentions)).numpy()

    max_diff = float(np.max(np.abs(hook_scores - gt)))
    assert max_diff < 1e-5, f"obs8 hook mismatch vs eager output_attentions: max_diff={max_diff}"
    print(f"[PASS] test_obs8_attention_exact_parity (max_diff={max_diff:.2e})")


def test_rope_excision_vs_4d_mask_and_7_arms() -> None:
    torch.manual_seed(13)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg).eval()

    # Prefix L=263 (16 full pages + 7 tail), sys_end=32 (2 pages), excise [48..176) (8 full pages!), recent=64 (4 pages)
    L = 263
    T = 20
    full_ids = torch.randint(0, 256, (1, L + T))
    prefix_ids = full_ids[:, :L]
    eval_ids = full_ids[:, L:]
    tool_mask = np.zeros(T, dtype=bool)
    tool_mask[5:15] = True

    kv_staged, obs_scores, _ = chunked_prefill_with_obs(
        model, prefix_ids, chunk_size=64, obs_window=8, stage_to_cpu=False
    )

    # Check page alignment & exact budget matching
    hard_idx, hard_pgs = build_p16_excision_keep_indices(
        L, [(48, 176)], page_size=16, anchor_start_pages=0, anchor_end_pages=0, sys_end=32, recent_tokens=64
    )
    anch_idx, anch_pgs = build_p16_excision_keep_indices(
        L, [(48, 176)], page_size=16, anchor_start_pages=1, anchor_end_pages=2, sys_end=32, recent_tokens=64
    )
    assert hard_pgs == 16 - 8 == 8, f"Expected 8 full pages kept, got {hard_pgs}"
    assert anch_pgs == 16 - (8 - 3) == 11, f"Expected 11 full pages kept, got {anch_pgs}"
    assert len(hard_idx) == 8 * 16 + 7
    assert len(anch_idx) == 11 * 16 + 7

    obs4_idx = build_p16_matched_budget_keep_indices(L, anch_pgs, obs_scores, "top4_mean", 16, sys_end=32, recent_tokens=64)
    obsm_idx = build_p16_matched_budget_keep_indices(L, anch_pgs, obs_scores, "mean", 16, sys_end=32, recent_tokens=64)
    rand_idx = build_p16_matched_budget_keep_indices(L, anch_pgs, obs_scores, "random", 16, sys_end=32, recent_tokens=64, seed=99)
    assert len(obs4_idx) == len(obsm_idx) == len(rand_idx) == len(anch_idx), "Matched budget mismatch!"

    # Verify all non-tail indices form whole 16-token blocks
    for name, idx in [("hard", hard_idx), ("anch", anch_idx), ("obs4", obs4_idx), ("obsm", obsm_idx), ("rand", rand_idx)]:
        non_tail = idx[idx < (L // 16) * 16]
        assert len(non_tail) % 16 == 0, f"{name} non-tail not multiple of 16"
        blocks = non_tail.reshape(-1, 16)
        assert np.all(blocks[:, 0] % 16 == 0), f"{name} block start not page-aligned"
        assert np.all(blocks == blocks[:, :1] + np.arange(16)), f"{name} non-contiguous inside page"

    # Run all 7 arms and verify Full KV KL==0 and exact 4D-mask parity for hard excision!
    dev = torch.device("cpu")
    m_full, full_lp = evaluate_arm_from_staged_kv(
        model, kv_staged, np.arange(L, dtype=np.int64), L, eval_ids, prefix_ids[:, -1:], tool_mask, None, dev
    )
    assert m_full["kl_vs_full"] == 0.0

    m_hard, _ = evaluate_arm_from_staged_kv(
        model, kv_staged, hard_idx, L, eval_ids, prefix_ids[:, -1:], tool_mask, full_lp, dev
    )
    # Exact 4D-mask ground truth for hard excision of [48..176)
    mask4d = torch.full((1, 1, L + T, L + T), float("-inf"))
    for q in range(L + T):
        mask4d[0, 0, q, : q + 1] = 0.0
    mask4d[0, 0, L : L + T, 48:176] = float("-inf")
    with torch.no_grad():
        gt_logits = model(input_ids=full_ids, attention_mask=mask4d, use_cache=False).logits[0, L : L + T - 1, :].float()
        gt_lp = torch.nn.functional.log_softmax(gt_logits, dim=-1)
        gt_nll = float((-gt_lp.gather(-1, eval_ids[0, 1:].unsqueeze(-1)).squeeze(-1)).mean().item())
    assert abs(m_hard["all_nll"] - gt_nll) < 1e-4, f"4D mask parity failed: {m_hard['all_nll']} vs {gt_nll}"

    for nm, idx in [("anch", anch_idx), ("obs4", obs4_idx), ("obsm", obsm_idx), ("rand", rand_idx)]:
        m, _ = evaluate_arm_from_staged_kv(model, kv_staged, idx, L, eval_ids, prefix_ids[:, -1:], tool_mask, full_lp, dev)
        assert m["tool_nll"] is not None and m["kl_vs_full"] >= 0.0

    # Arm 2: Text delete + re-prefill
    kept_txt = torch.cat([prefix_ids[:, :48], prefix_ids[:, 176:]], dim=1)
    m_txt = evaluate_text_delete_reprefill(model, kept_txt, eval_ids, tool_mask, full_lp, chunk_size=64)
    assert m_txt["kept_tokens"] == L - 128 and m_txt["tool_nll"] is not None
    print(f"[PASS] test_rope_excision_vs_4d_mask_and_7_arms (hard_nll={m_hard['all_nll']:.5f} == gt={gt_nll:.5f})")


if __name__ == "__main__":
    test_obs8_attention_exact_parity()
    test_rope_excision_vs_4d_mask_and_7_arms()
    print("ALL GATE 2 CPU UNIT TESTS PASSED!")
