#!/usr/bin/env python3
"""Collect strictly isolated multi-turn dialogue trajectories from tau-bench retail TRAIN split (indices 0..49).

Zero leakage: uses ONLY tau-bench retail `train` split (500 tasks total; never touches airline or retail dev/test).
Captures exact live 3-depth Qwen3-8B hidden states directly from PersistentKVEngine (identical to live inference)
and labels every message with the exact frozen lychee_orig teacher (Qwen3-Embedding-0.6B).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

TAUBENCH_ROOT = Path("/mnt/benchmark-data/wangmingxuan/benchmark/tau-bench/source")
if str(TAUBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(TAUBENCH_ROOT))
if "litellm" not in sys.modules:
    _stub = types.ModuleType("litellm")
    _stub.completion = None
    sys.modules["litellm"] = _stub

from tau_bench.types import Action, RESPOND_ACTION_NAME

from kv_eviction import LocalLycheeChunkerWrapper
from native_segmenter import SEM_REL_DEPTHS
from run_bfcl_kv_v3 import (
    DEFAULT_EMB,
    DEFAULT_MODEL,
    LYCHEE_REPO,
    ROLE_ASST,
    ROLE_SYSTEM,
    ROLE_TOOL,
    ROLE_USER,
    PersistentKVEngine,
    PersistentKVSession,
    build_gen_prompt,
    extract_tool_calls,
    message_to_lychee_turns,
)
from run_taubench_kv_v3 import build_taubench_system_prompt, make_taubench_env

DEFAULT_OUT = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step2_native_mlp")


def rollout_one_retail_train(
    engine: PersistentKVEngine,
    env,
    task_idx: int,
    max_steps: int = 24,
    max_new_tokens: int = 512,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    tok = engine.tokenizer
    sess = PersistentKVSession(
        policy="full",
        hist_budget=0,
        agg="topk",
        chunk_size=128,
        obs_window=32,
        compact_interval=128,
        decode_recent_protect=128,
        device=engine.device,
    )
    close_asst_ids = tok.encode("<|im_end|>\n", add_special_tokens=False)
    gen_prompt_ids = tok.encode(build_gen_prompt(enable_thinking), add_special_tokens=False)

    reset_res = env.reset(task_index=task_idx)
    first_user_obs = str(reset_res.observation)

    sys_ids = tok.encode(build_taubench_system_prompt(env.wiki, env.tools_info), add_special_tokens=False)
    engine.append_blocks(sess, [(sys_ids, -1, -1, ROLE_SYSTEM)], protect_from_block_idx=0, allow_compact=False)
    sess.prefix_end = sess.kv_len()

    messages: list[dict[str, Any]] = []
    roles: list[str] = []
    tok_lens: list[int] = []
    vecs_list: list[list[np.ndarray]] = []

    u0 = {"role": "user", "content": first_user_obs}
    u0_ids = tok.encode(f"<|im_start|>user\n{first_user_obs}<|im_end|>\n", add_special_tokens=False)
    logits, pf_stats = engine.append_blocks(
        sess,
        [(u0_ids, 0, 0, ROLE_USER), (gen_prompt_ids, 1, 1, ROLE_ASST)],
        protect_from_block_idx=0,
        allow_compact=False,
        capture_block_indices=[0],
    )
    u0_vecs = pf_stats.pop("block_hidden_vecs", {}).get(0)
    messages.append(u0)
    roles.append("user")
    tok_lens.append(max(1, len(u0_ids)))
    vecs_list.append(u0_vecs)

    done = False
    try:
        for step_idx in range(max_steps):
            asst_mid = len(messages)
            raw_text, gen_ids, dec_stats = engine.decode_step(
                sess=sess,
                first_logits=logits,
                asst_msg_id=asst_mid,
                max_new_tokens=max_new_tokens,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                capture_hidden=True,
            )
            asst_vecs = dec_stats.pop("hidden_vecs", None)

            reasoning = ""
            cleaned = raw_text
            if "</think>" in raw_text:
                parts = raw_text.split("</think>", 1)
                reasoning = parts[0].split("<think>")[-1].strip()
                cleaned = parts[1].strip()

            tool_calls = extract_tool_calls(cleaned)
            if tool_calls:
                asst_msg = {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": reasoning,
                    "tool_calls": tool_calls,
                }
                if asst_vecs is not None:
                    messages.append(asst_msg)
                    roles.append("assistant")
                    tok_lens.append(max(1, len(gen_ids)))
                    vecs_list.append(asst_vecs)

                tool_msgs: list[dict[str, Any]] = []
                for tc in tool_calls:
                    act = Action(name=tc["name"], kwargs=tc["arguments"])
                    env_res = env.step(act)
                    tool_msgs.append({"role": "tool", "name": tc["name"], "content": str(env_res.observation)})
                    if env_res.done:
                        done = True
                        break

                if done or step_idx + 1 >= max_steps:
                    break

                tool_id_chunks: list[list[int]] = []
                for j, tm in enumerate(tool_msgs):
                    prefix = "<|im_start|>user" if j == 0 else ""
                    suffix = "<|im_end|>\n" if j == len(tool_msgs) - 1 else ""
                    piece = f"{prefix}\n<tool_response>\n{tm['content']}\n</tool_response>{suffix}"
                    tool_id_chunks.append(tok.encode(piece, add_special_tokens=False))

                t_blocks = [(close_asst_ids, 0, asst_mid, ROLE_ASST)]
                cap_bidxs = []
                for j, t_ids in enumerate(tool_id_chunks):
                    cap_bidxs.append(len(t_blocks))
                    t_blocks.append((t_ids, 0, asst_mid + 1 + j, ROLE_TOOL))
                t_blocks.append((gen_prompt_ids, 0, asst_mid + 1 + len(tool_msgs), ROLE_ASST))

                logits, pf_stats = engine.append_blocks(
                    sess, t_blocks, protect_from_block_idx=1, allow_compact=False, capture_block_indices=cap_bidxs
                )
                t_blk_vecs = pf_stats.pop("block_hidden_vecs", {})
                for bi, tm, t_ids in zip(cap_bidxs, tool_msgs, tool_id_chunks):
                    v3 = t_blk_vecs.get(bi)
                    if v3 is not None:
                        messages.append(tm)
                        roles.append("tool")
                        tok_lens.append(max(1, len(t_ids)))
                        vecs_list.append(v3)
            else:
                asst_msg = {"role": "assistant", "content": cleaned, "reasoning_content": reasoning}
                if asst_vecs is not None:
                    messages.append(asst_msg)
                    roles.append("assistant")
                    tok_lens.append(max(1, len(gen_ids)))
                    vecs_list.append(asst_vecs)

                env_res = env.step(Action(name=RESPOND_ACTION_NAME, kwargs={"content": cleaned}))
                user_obs = str(env_res.observation)
                if env_res.done or step_idx + 1 >= max_steps:
                    break

                u_mid = len(messages)
                u_msg = {"role": "user", "content": user_obs}
                u_ids = tok.encode(f"<|im_start|>user\n{user_obs}<|im_end|>\n", add_special_tokens=False)
                u_blocks = [
                    (close_asst_ids, 0, asst_mid, ROLE_ASST),
                    (u_ids, 0, u_mid, ROLE_USER),
                    (gen_prompt_ids, 0, u_mid + 1, ROLE_ASST),
                ]
                logits, pf_stats = engine.append_blocks(
                    sess, u_blocks, protect_from_block_idx=1, allow_compact=False, capture_block_indices=[1]
                )
                u_vecs = pf_stats.pop("block_hidden_vecs", {}).get(1)
                if u_vecs is not None:
                    messages.append(u_msg)
                    roles.append("user")
                    tok_lens.append(max(1, len(u_ids)))
                    vecs_list.append(u_vecs)
    finally:
        del sess.pkv
        sess.pkv = None
        torch.cuda.empty_cache()

    return {
        "trial_id": f"retail_train_{task_idx}",
        "domain": "tau_retail_train",
        "messages": messages,
        "roles": roles,
        "tok_lens": tok_lens,
        "vecs": np.stack([np.stack(v3, axis=0) for v3 in vecs_list], axis=0).astype(np.float16),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-tasks", type=int, default=50)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--user-sim-url", default="http://127.0.0.1:18960")
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    # Wait briefly for user_sim_server health
    for _ in range(30):
        try:
            with urllib.request.urlopen(f"{args.user_sim_url.rstrip('/')}/health", timeout=5) as r:
                health = json.loads(r.read().decode("utf-8"))
                print(f"[RETAIL_COLLECT] User Simulator ready: {health}", flush=True)
                break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError("User Simulator server did not become healthy in time")

    args.out.mkdir(parents=True, exist_ok=True)
    env = make_taubench_env("retail", "train", args.user_sim_url, user_temp=0.0)
    engine = PersistentKVEngine(DEFAULT_MODEL, device="cuda:0")
    engine._ensure_decode_with_h()

    chunker = LocalLycheeChunkerWrapper(
        lychee_repo=LYCHEE_REPO,
        embedding_model_path=DEFAULT_EMB,
        mode="lychee_orig",
        cut_probability=0.50,
        device="cpu",
    )

    records_meta: list[dict[str, Any]] = []
    all_vecs: list[np.ndarray] = []
    t0 = time.perf_counter()
    tot_scored = 0
    tot_cuts = 0
    role_counts: dict[str, list[int]] = {}

    for i in range(args.num_tasks):
        t_idx = args.start_idx + i
        torch.manual_seed(1000 + t_idx)
        torch.cuda.manual_seed_all(1000 + t_idx)
        t_one = time.perf_counter()
        tr = rollout_one_retail_train(
            engine=engine,
            env=env,
            task_idx=t_idx,
            max_steps=24,
            max_new_tokens=args.max_new_tokens,
            enable_thinking=args.enable_thinking,
        )
        if len(tr["messages"]) < 4:
            continue

        # Label with exact frozen lychee_orig teacher
        tid = tr["trial_id"]
        chunker.reset(tid)
        teacher_labels = []
        for m_i, m in enumerate(tr["messages"]):
            dec = chunker.step(tid, message_to_lychee_turns(m))
            is_first = m_i == 0
            cut = False if is_first else bool(dec.get("cut", False))
            prob = 0.0 if is_first else float(dec.get("probability") or 0.0)
            surp = 0.0 if is_first else float(dec.get("semantic_surprise") or 0.0)
            teacher_labels.append({"cut": cut, "prob": prob, "surprise": surp, "scored": not is_first})
            if not is_first:
                tot_scored += 1
                if cut:
                    tot_cuts += 1
                rl = tr["roles"][m_i]
                role_counts.setdefault(rl, [0, 0])
                role_counts[rl][1] += 1
                if cut:
                    role_counts[rl][0] += 1

        split = "val" if (i % 5 == 4) else "train"  # 40 train / 10 val
        all_vecs.append(tr["vecs"])
        records_meta.append({
            "trial_id": tid,
            "domain": "tau_retail_train",
            "split": split,
            "num_msgs": len(tr["messages"]),
            "roles": tr["roles"],
            "tok_lens": tr["tok_lens"],
            "teacher_labels": teacher_labels,
        })
        if (i + 1) % 10 == 0 or (i + 1) == args.num_tasks:
            print(
                f"  [{i+1:2d}/{args.num_tasks}] {tid:16s} msgs={len(tr['messages']):2d} "
                f"t={time.perf_counter()-t_one:4.1f}s | cum scored={tot_scored} cuts={tot_cuts} ({100*tot_cuts/max(1,tot_scored):.1f}%) "
                f"roles={ {k: f'{c}/{n}' for k, (c, n) in role_counts.items()} }",
                flush=True,
            )

    offsets = np.zeros(len(all_vecs) + 1, dtype=np.int64)
    for idx, a in enumerate(all_vecs):
        offsets[idx + 1] = offsets[idx] + a.shape[0]
    cat_vecs = np.concatenate(all_vecs, axis=0)  # [TotalMsgs, 3, 4096] float16
    out_path = args.out / "hidden_qwen3_8b_retail_train50.npz"
    np.savez(
        out_path,
        vecs=cat_vecs,
        offsets=offsets,
        meta_json=np.array(json.dumps(records_meta, ensure_ascii=False)),
        model_tag=np.array("qwen3_8b_retail_train50"),
        rel_depths=np.array(SEM_REL_DEPTHS, dtype=np.float32),
    )
    print(
        f"[RETAIL_COLLECT] Done in {time.perf_counter()-t0:.1f}s -> {out_path} "
        f"(shape={cat_vecs.shape}, scored={tot_scored}, cuts={tot_cuts} [{100*tot_cuts/max(1,tot_scored):.1f}%])",
        flush=True,
    )


if __name__ == "__main__":
    main()

