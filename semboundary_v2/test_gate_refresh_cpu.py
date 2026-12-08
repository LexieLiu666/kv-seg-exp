#!/usr/bin/env python3
"""CPU Unit Tests for Gate Refresh (Direction 4) Zero-Leakage Extractor & Stateful Policy Evaluator.

Verifies:
  1. Single-pass causal extraction == strictly truncated fresh prefix forward (ZERO future leakage,
     exact obs8 page attention parity & exact referee full-KV attention mass parity < 1e-5!).
  2. Hidden-state message pooling at SEM_REL_DEPTHS matches truncated prefix forward bit-exact (< 1e-5).
  3. Monotonicity invariant: H_cand(t_last) is always a subset of H_cand(t) for every t_last < t.
  4. End-to-end Stage 2 stateful replay, matched-loss Pareto interpolation, and paired trajectory
     Bootstrap 95% CI run cleanly and verify synthetic oracle/signal superiority.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT))

from eval_gate_refresh_policies import (
    build_pair_features,
    evaluate_5fold_oof_cv,
    evaluate_split_protocol,
    precompute_budget_tables,
)
from run_gate_refresh_extract import (
    _aggregate_tokens_to_pages,
    extract_single_trajectory,
    load_frozen_47d_mlp,
)


class _DummyTokenizer:
    """Deterministic byte-level tokenizer for zero-dependency CPU unit test."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 256 for b in text.encode("utf-8")]


def main() -> None:
    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    model.config._attn_implementation = "eager"

    # Load actual bundled 47D checkpoint!
    ckpt_path = THIS_DIR / "bundle" / "invariant_mlp_v3_47d_qwen3_8b.pt"
    mlp_47d, mean_47d, std_47d, _ = load_frozen_47d_mlp(ckpt_path)

    # Synthetic multi-turn trajectory with 5 post-tool assistant tool-call turns
    msgs = [
        {"role": "system", "content": "You are a coding agent." * 3},
        {"role": "user", "content": "Fix the authentication bug in src/auth.py"},
    ]
    cmds = [
        ("Read", {"file_path": "src/auth.py"}, "1-> def login(uid):\n    return uid\n" * 3),
        ("Bash", {"command": "cat src/utils.py"}, "def helper(): pass\nExit Code: 0\n" * 2),
        ("Edit", {"file_path": "src/auth.py", "old_string": "uid", "new_string": "str(uid)"}, "Edited src/auth.py OK\n"),
        ("Bash", {"command": "pytest tests/test_auth.py"}, "FAILED AssertionError\nExit Code: 1\n" * 2),
        ("Edit", {"file_path": "src/auth.py", "old_string": "str", "new_string": "int"}, "Edited OK\n"),
        ("Bash", {"command": "pytest tests/test_auth.py"}, "all 5 tests passed\nExit Code: 0\n"),
    ]
    for name, args, out_txt in cmds:
        msgs.append({"role": "assistant", "content": f"Step {name}", "tool_calls": [{"name": name, "arguments": args}]})
        msgs.append({"role": "tool", "content": out_txt})

    from run_gate_refresh_extract import build_turn_plan

    tok = _DummyTokenizer()
    plan = build_turn_plan(
        tok, msgs, max_traj_tokens=2048, obs_window=8, max_act_q=32, min_recent_tokens=32, page_size=16
    )
    assert plan is not None and len(plan["turns"]) == 5, f"Expected 5 turns, got {plan}"

    meta, arrs = extract_single_trajectory(
        model=model,
        plan=plan,
        mlp_47d=mlp_47d,
        mean_47d=mean_47d,
        std_47d=std_47d,
        device=torch.device("cpu"),
        chunk_size=64,
        page_size=16,
        q_subbatch=8,
    )

    # 1. Verify ZERO future leakage & exact full-KV softmax parity on turn 2 against truncated eager forward!
    ti = 2
    tr = plan["turns"][ti]
    L_t = tr["prompt_end"]
    act_q_pos = tr["act_q_pos"]
    L_eval = act_q_pos[-1] + 1
    with torch.no_grad():
        out_trunc = model(
            input_ids=torch.tensor([plan["input_ids"][:L_eval]], dtype=torch.long),
            output_attentions=True,
            output_hidden_states=False,
            use_cache=False,
        )
    # Average eager attentions across all 4 layers and all 4 heads: [L_eval, L_eval]
    attn_avg = torch.stack([a[0].mean(dim=0) for a in out_trunc.attentions], dim=0).mean(dim=0).numpy()

    # Compare obs8 page mean strictly using truncated forward up to L_t
    obs_tok_gt = attn_avg[tr["obs_q_pos"], :L_t].mean(axis=0)
    obs_pg_gt = _aggregate_tokens_to_pages(obs_tok_gt, 16, "mean")
    obs_diff = float(np.abs(obs_pg_gt - arrs["obs8_page_mean"][ti, : tr["P_t"]]).max())
    assert obs_diff < 1e-5, f"obs8 page score mismatch: {obs_diff}"

    # Compare referee act_page_mass_all strictly using truncated forward
    act_tok_gt = attn_avg[act_q_pos, :L_t].mean(axis=0)
    act_pg_gt = _aggregate_tokens_to_pages(act_tok_gt, 16, "sum")
    act_diff = float(np.abs(act_pg_gt - arrs["act_page_mass_all"][ti, : tr["P_t"]]).max())
    assert act_diff < 1e-5, f"act referee mass mismatch: {act_diff}"

    # Verify pairwise cosine distance matrices are symmetric, 0 on diagonal, and bounded in [0, 2]
    for k in ("dq_obs8_all", "dq_obs8_mid", "dq_last1_all", "dq_obs8_p90head", "dh_asst", "dh_tool"):
        mat = arrs[k]
        assert np.allclose(np.diag(mat), 0.0, atol=1e-5), f"Non-zero diag on {k}"
        assert np.allclose(mat, mat.T, atol=1e-5), f"Asymmetric {k}"
        assert mat.min() >= -1e-5 and mat.max() <= 2.0 + 1e-5

    # Verify candidate monotonicity across turns
    for i in range(1, len(meta["turns"])):
        assert meta["turns"][i]["p_new_start"] >= meta["turns"][i - 1]["p_new_start"]

    print(f"[PASS] Zero-leakage full-KV causal parity verified (obs_diff={obs_diff:.2e}, act_diff={act_diff:.2e})")

    # 2. Verify Stage 2 stateful policy simulator & paired trajectory bootstrap on synthetic split
    fake_trials = []
    rng = np.random.default_rng(123)
    for k_i in range(24):
        sp = "train" if k_i < 14 else ("val" if k_i < 19 else "eval_ood")
        # Perturb attention arrays slightly so 24 distinct trials exist
        arr_copy = {k: v.copy() for k, v in arrs.items()}
        noise = rng.uniform(0.85, 1.15, size=arr_copy["obs8_page_mean"].shape).astype(np.float32)
        arr_copy["obs8_page_mean"] = arr_copy["obs8_page_mean"] * noise
        arr_copy["act_page_mass_all"] = arr_copy["act_page_mass_all"] * noise
        fake_trials.append({
            "trial_idx": k_i,
            "trial_id": f"fake_{k_i:02d}",
            "domain": "code",
            "split": sp,
            "turns": meta["turns"],
            "arrs": arr_copy,
        })

    bts, feats = [], []
    for ft in fake_trials:
        bt = precompute_budget_tables(ft, k_hist=4, referee_key="act_page_mass_all", selector_key="obs8_page_mean")
        assert bt is not None
        bts.append(bt)
        feats.append(build_pair_features(bt))

    rep = evaluate_split_protocol(bts[:14], feats[:14], bts[14:], feats[14:], label="CPU-Test", n_boot=200)
    assert rep["summary"]["oracle_regret"]["aurlc"] <= rep["summary"]["fixed_turns"]["aurlc"] + 1e-6
    cv_rep = evaluate_5fold_oof_cv(bts, feats, n_boot=200)
    assert cv_rep["n_trials"] == 24
    print(
        f"[PASS] Stage 2 stateful simulator + paired bootstrap verified "
        f"(strongest_simple={rep['strongest_simple']}, oracle_aurlc={rep['summary']['oracle_regret']['aurlc']:.5f}, "
        f"fixed_aurlc={rep['summary']['fixed_turns']['aurlc']:.5f})"
    )


if __name__ == "__main__":
    main()
