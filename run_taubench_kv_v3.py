#!/usr/bin/env python3
"""Zero-tuning cross-benchmark tau-bench (airline / retail) runner on frozen v3 Persistent KV Engine.

Directly reuses PersistentKVEngine, PersistentKVSession, select_keep_indices_v3, and
LocalLycheeChunkerWrapper from run_bfcl_kv_v3.py & kv_eviction.py with ZERO retuned hyperparameters.
Uses a local HTTP User Simulator server (user_sim_server.py on GPU 6) so evaluation is 100% offline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
import urllib.request
from pathlib import Path
from typing import Any

import torch

TAUBENCH_ROOT = Path(
    os.environ.get("TAUBENCH_ROOT", "/mnt/benchmark-data/wangmingxuan/benchmark/tau-bench/source")
)
if str(TAUBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(TAUBENCH_ROOT))
# Stub litellm cleanly since we inject LocalHTTPUserSimulationEnv (zero external API)
if "litellm" not in sys.modules:
    _stub = types.ModuleType("litellm")
    _stub.completion = None
    sys.modules["litellm"] = _stub

from tau_bench.envs.airline.env import MockAirlineDomainEnv
from tau_bench.envs.retail.env import MockRetailDomainEnv
from tau_bench.envs.user import BaseUserSimulationEnv, LLMUserSimulationEnv, UserStrategy
from tau_bench.types import Action, RESPOND_ACTION_NAME

from kv_eviction import LocalLycheeChunkerWrapper
from native_segmenter import NativeHiddenSegmenter
from run_bfcl_kv_v3 import (
    DEFAULT_EMB,
    DEFAULT_MODEL,
    DEFAULT_NATIVE_MLP_CKPT,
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
    message_to_normalized_lychee_turns,
)


class LocalHTTPUserSimulationEnv(BaseUserSimulationEnv):
    """Official tau-bench LLMUserSimulationEnv prompt backed by local user_sim_server.py."""

    def __init__(self, server_url: str, max_new_tokens: int = 256, temperature: float = 0.0):
        self.server_url = server_url.rstrip("/")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.messages: list[dict[str, str]] = []
        self._prompt_builder = LLMUserSimulationEnv.build_system_prompt

    def _call_server(self) -> str:
        payload = json.dumps({
            "messages": self.messages,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.server_url}/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = (data.get("content") or "").strip()
        self.messages.append({"role": "assistant", "content": content})
        return content

    def reset(self, instruction: str | None = None) -> str:
        sys_prompt = self._prompt_builder(self, instruction=instruction)
        self.messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Hi! How can I help you today?"},
        ]
        return self._call_server()

    def step(self, content: str) -> str:
        self.messages.append({"role": "user", "content": content})
        return self._call_server()

    def get_total_cost(self) -> float:
        return 0.0


def build_taubench_system_prompt(wiki: str, tools_info: list[dict[str, Any]]) -> str:
    sys_block = f"<|im_start|>system\n{wiki}\n\n"
    if tools_info:
        sys_block += (
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        )
        for tool in tools_info:
            sys_block += f"\n{json.dumps(tool)}"
        sys_block += (
            "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
            'within <tool_call></tool_call> XML tags:\n<tool_call>\n'
            '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
        )
    else:
        sys_block += "<|im_end|>\n"
    return sys_block


def make_taubench_env(domain: str, task_split: str, user_sim_url: str, user_temp: float):
    if domain == "airline":
        env = MockAirlineDomainEnv(user_strategy=UserStrategy.HUMAN, task_split=task_split)
    elif domain == "retail":
        env = MockRetailDomainEnv(user_strategy=UserStrategy.HUMAN, task_split=task_split)
    else:
        raise ValueError(f"Unsupported tau-bench domain: {domain}")
    env.user = LocalHTTPUserSimulationEnv(server_url=user_sim_url, temperature=user_temp)
    return env


def run_single_taubench_task(
    engine: PersistentKVEngine,
    chunker: LocalLycheeChunkerWrapper | None,
    env,
    domain: str,
    task_idx: int,
    policy: str,
    hist_budget: int,
    agg: str,
    args,
    native_seg: NativeHiddenSegmenter | None = None,
) -> dict[str, Any]:
    task_id = f"{domain}_{task_idx}"
    tok = engine.tokenizer
    sess = PersistentKVSession(
        policy=policy,
        hist_budget=hist_budget,
        agg=agg,
        chunk_size=args.chunk_size,
        obs_window=args.obs_window,
        compact_interval=args.compact_interval,
        decode_recent_protect=args.decode_recent_protect,
        page_size=getattr(args, "page_size", 0),
        device=engine.device,
    )
    if chunker is not None:
        chunker.reset(task_id)
    use_native = native_seg is not None and policy in ("native_mlp", "native_tf")
    if use_native:
        native_seg.reset()

    messages: list[dict[str, Any]] = []
    msg_seg_ids: list[int] = []
    cur_seg_id = 0
    next_turn_uid = 0
    cut_log: list[dict[str, Any]] = []
    step_metrics: list[dict[str, Any]] = []
    tool_iso_events = 0
    num_user_turns = 0
    t_task_start = time.perf_counter()

    def _assign_user_unit(user_msg: dict[str, Any]) -> int:
        nonlocal cur_seg_id, next_turn_uid
        if policy in ("turn", "turn_iso"):
            uid = next_turn_uid
            next_turn_uid += 1
            return uid
        if chunker is not None and policy in ("lychee_orig", "sem_a", "sem_ab"):
            dec = chunker.step(task_id, message_to_lychee_turns(user_msg))
            if dec["cut"] and len(messages) > 0:
                cur_seg_id += 1
            cut_log.append({"msg_idx": len(messages), "role": "user", "seg_id": cur_seg_id, **dec})
            return cur_seg_id
        if chunker is not None and policy in ("lychee_fixed", "episode", "episode_iso"):
            conv = message_to_normalized_lychee_turns if policy in ("episode", "episode_iso") else message_to_lychee_turns
            dec = chunker.step(task_id, conv(user_msg))
            if dec["cut"] and len(messages) > 0:
                cur_seg_id += 1
            cut_log.append({"msg_idx": len(messages), "group_len": 1, "roles": ["user"], "seg_id": cur_seg_id, **dec})
            return cur_seg_id
        return 0

    def _assign_step_units(
        asst_msg: dict[str, Any],
        tool_msgs: list[dict[str, Any]],
        tool_tok_lens: list[int],
        asst_msg_idx: int,
    ) -> tuple[int, list[int]]:
        nonlocal cur_seg_id, next_turn_uid, tool_iso_events
        if policy == "turn":
            uid = next_turn_uid
            next_turn_uid += 1
            return uid, [uid] * len(tool_msgs)
        if policy == "turn_iso":
            uid = next_turn_uid
            next_turn_uid += 1
            t_uids = []
            for j, tlen in enumerate(tool_tok_lens):
                if args.tool_iso_tokens > 0 and tlen > args.tool_iso_tokens:
                    t_uids.append(100000 + asst_msg_idx + 1 + j)
                    tool_iso_events += 1
                else:
                    t_uids.append(uid)
            return uid, t_uids
        if chunker is not None and policy in ("sem_a", "sem_ab"):
            oversized_thresh = max(1, hist_budget // 2)
            compact_tools = [tm for tm, tlen in zip(tool_msgs, tool_tok_lens) if tlen <= oversized_thresh]
            turns = message_to_lychee_turns(asst_msg)
            for tm in compact_tools:
                turns.extend(message_to_lychee_turns(tm))
            dec = chunker.step(task_id, turns)
            if dec["cut"] and len(messages) > 0:
                cur_seg_id += 1
            seg_uid = cur_seg_id
            cut_log.append({
                "msg_idx": asst_msg_idx,
                "group_len": 1 + len(compact_tools),
                "roles": ["assistant"] + ["tool"] * len(compact_tools),
                "decoupled_tools": len(tool_msgs) - len(compact_tools),
                "seg_id": seg_uid,
                **dec,
            })
            t_uids = []
            for j, tlen in enumerate(tool_tok_lens):
                if tlen > oversized_thresh:
                    t_uids.append(100000 + asst_msg_idx + 1 + j)
                    tool_iso_events += 1
                else:
                    t_uids.append(seg_uid)
            return seg_uid, t_uids
        if chunker is not None and policy == "lychee_orig":
            dec_a = chunker.step(task_id, message_to_lychee_turns(asst_msg))
            if dec_a["cut"] and len(messages) > 0:
                cur_seg_id += 1
            a_uid = cur_seg_id
            cut_log.append({"msg_idx": asst_msg_idx, "role": "assistant", "seg_id": a_uid, **dec_a})
            t_uids = []
            for j, tm in enumerate(tool_msgs):
                dec_t = chunker.step(task_id, message_to_lychee_turns(tm))
                if dec_t["cut"]:
                    cur_seg_id += 1
                t_uids.append(cur_seg_id)
                cut_log.append({"msg_idx": asst_msg_idx + 1 + j, "role": "tool", "seg_id": cur_seg_id, **dec_t})
            return a_uid, t_uids
        if chunker is not None and policy in ("lychee_fixed", "episode", "episode_iso"):
            conv = message_to_normalized_lychee_turns if policy in ("episode", "episode_iso") else message_to_lychee_turns
            group = [asst_msg] + tool_msgs
            turns = []
            for m in group:
                turns.extend(conv(m))
            dec = chunker.step(task_id, turns)
            if dec["cut"] and len(messages) > 0:
                cur_seg_id += 1
            seg_uid = cur_seg_id
            cut_log.append({
                "msg_idx": asst_msg_idx,
                "group_len": len(group),
                "roles": [m["role"] for m in group],
                "seg_id": seg_uid,
                **dec,
            })
            if policy == "episode_iso" and args.tool_iso_tokens > 0:
                t_uids = []
                for j, tlen in enumerate(tool_tok_lens):
                    if tlen > args.tool_iso_tokens:
                        t_uids.append(100000 + asst_msg_idx + 1 + j)
                        tool_iso_events += 1
                    else:
                        t_uids.append(seg_uid)
                return seg_uid, t_uids
            return seg_uid, [seg_uid] * len(tool_msgs)
        return 0, [0] * len(tool_msgs)

    close_asst_ids = tok.encode("<|im_end|>\n", add_special_tokens=False)
    gen_prompt_ids = tok.encode(build_gen_prompt(args.enable_thinking), add_special_tokens=False)

    # 1. Reset tau-bench env and get customer opening message
    reset_res = env.reset(task_index=task_idx)
    first_user_obs = reset_res.observation

    # 2. Prefill system (wiki + tools) ONCE
    sys_ids = tok.encode(build_taubench_system_prompt(env.wiki, env.tools_info), add_special_tokens=False)
    engine.append_blocks(sess, [(sys_ids, -1, -1, ROLE_SYSTEM)], protect_from_block_idx=0, allow_compact=False)
    sess.prefix_end = sess.kv_len()

    # 3. Append opening user message + assistant prompt
    u0 = {"role": "user", "content": first_user_obs}
    u0_ids = tok.encode(f"<|im_start|>user\n{first_user_obs}<|im_end|>\n", add_special_tokens=False)
    u0_uid = cur_seg_id if use_native else _assign_user_unit(u0)
    messages.append(u0)
    msg_seg_ids.append(cur_seg_id)
    num_user_turns = 1
    sess.pinned_msg_id = 0
    logits, pf_stats = engine.append_blocks(
        sess,
        [(u0_ids, u0_uid, 0, ROLE_USER), (gen_prompt_ids, sess.next_gen_uid, 1, ROLE_ASST)],
        protect_from_block_idx=0,
        allow_compact=False,
        capture_block_indices=[0] if use_native else None,
    )
    u0_vecs = pf_stats.pop("block_hidden_vecs", {}).get(0)
    if use_native and u0_vecs is not None:
        dec0 = native_seg.step(u0_vecs, "user", len(u0_ids))
        cut_log.append({"msg_idx": 0, "role": "user", "seg_id": cur_seg_id, **dec0})

    reward = 0.0
    done = False
    end_reason = "max_steps"
    is_sem_ab_family = policy in ("sem_a", "sem_ab")
    isolate_think = (args.think_lifecycle == "isolate") or is_sem_ab_family
    purge_think_on_turn = (args.think_lifecycle == "turn_end") or is_sem_ab_family

    try:
        for step_idx in range(args.max_steps):
            asst_mid = len(messages)
            raw_text, gen_ids, dec_stats = engine.decode_step(
                sess=sess,
                first_logits=logits,
                asst_msg_id=asst_mid,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                capture_hidden=use_native,
            )
            asst_vecs = dec_stats.pop("hidden_vecs", None)
            step_metrics.append({"step_idx": step_idx, **pf_stats, **dec_stats})

            reasoning = ""
            cleaned = raw_text
            if "</think>" in raw_text:
                parts = raw_text.split("</think>", 1)
                reasoning = parts[0].split("<think>")[-1].strip()
                cleaned = parts[1].strip()

            tool_calls = extract_tool_calls(cleaned)
            if tool_calls:
                # Official tau-bench ToolCallingAgent executes 1 tool call per step (or all emitted calls in order)
                exec_calls = tool_calls[:1] if args.single_tool_per_step else tool_calls
                asst_msg = {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": reasoning,
                    "tool_calls": exec_calls,
                }
                tool_msgs: list[dict[str, Any]] = []
                for tc in exec_calls:
                    act = Action(name=tc["name"], kwargs=tc["arguments"])
                    env_res = env.step(act)
                    tool_msgs.append({"role": "tool", "name": tc["name"], "content": str(env_res.observation)})
                    if env_res.done:
                        done = True
                        reward = float(env_res.reward)
                        end_reason = f"terminate_tool:{tc['name']}"
                        break

                tool_id_chunks: list[list[int]] = []
                for j, tm in enumerate(tool_msgs):
                    prefix = "<|im_start|>user" if j == 0 else ""
                    suffix = "<|im_end|>\n" if j == len(tool_msgs) - 1 else ""
                    piece = f"{prefix}\n<tool_response>\n{tm['content']}\n</tool_response>{suffix}"
                    tool_id_chunks.append(tok.encode(piece, add_special_tokens=False))
                tool_tok_lens = [len(c) for c in tool_id_chunks]

                if use_native:
                    if asst_vecs is not None:
                        dec_a = native_seg.step(asst_vecs, "assistant", max(1, len(gen_ids)))
                        if dec_a["cut"] and len(messages) > 0:
                            cur_seg_id += 1
                        cut_log.append({"msg_idx": asst_mid, "role": "assistant", "seg_id": cur_seg_id, **dec_a})
                    a_uid = cur_seg_id
                    t_uids = [cur_seg_id] * len(tool_msgs)
                else:
                    a_uid, t_uids = _assign_step_units(asst_msg, tool_msgs, tool_tok_lens, asst_mid)
                messages.append(asst_msg)
                msg_seg_ids.append(cur_seg_id)
                sess.remap_msg_unit(asst_mid, a_uid, isolate_think=isolate_think)
                for tm in tool_msgs:
                    messages.append(tm)
                    msg_seg_ids.append(cur_seg_id)

                if done or step_idx + 1 >= args.max_steps:
                    break

                next_asst_mid = len(messages)
                t_blocks: list[tuple[list[int], int, int, int]] = [(close_asst_ids, a_uid, asst_mid, ROLE_ASST)]
                t_protect_idx = len(t_blocks)
                native_tool_caps: list[tuple[int, int, int]] = []
                for j, (t_ids, t_uid) in enumerate(zip(tool_id_chunks, t_uids)):
                    t_mid = asst_mid + 1 + j
                    if use_native:
                        native_tool_caps.append((len(t_blocks), t_mid, len(t_ids)))
                    t_blocks.append((t_ids, t_uid, t_mid, ROLE_TOOL))
                t_blocks.append((gen_prompt_ids, sess.next_gen_uid, next_asst_mid, ROLE_ASST))
                logits, pf_stats = engine.append_blocks(
                    sess,
                    t_blocks,
                    protect_from_block_idx=t_protect_idx,
                    allow_compact=True,
                    capture_block_indices=[bi for bi, _, _ in native_tool_caps] if use_native else None,
                )
                t_blk_vecs = pf_stats.pop("block_hidden_vecs", {})
                if use_native and native_tool_caps:
                    for bi, t_mid, tlen in native_tool_caps:
                        vecs3 = t_blk_vecs.get(bi)
                        if vecs3 is not None:
                            dec_t = native_seg.step(vecs3, "tool", tlen)
                            if dec_t["cut"]:
                                cur_seg_id += 1
                            msg_seg_ids[t_mid] = cur_seg_id
                            sess.remap_msg_unit(t_mid, cur_seg_id, isolate_think=False)
                            cut_log.append({"msg_idx": t_mid, "role": "tool", "seg_id": cur_seg_id, **dec_t})
            else:
                # Agent responds to customer
                asst_msg = {
                    "role": "assistant",
                    "content": cleaned,
                    "reasoning_content": reasoning,
                }
                if use_native:
                    if asst_vecs is not None:
                        dec_a = native_seg.step(asst_vecs, "assistant", max(1, len(gen_ids)))
                        if dec_a["cut"] and len(messages) > 0:
                            cur_seg_id += 1
                        cut_log.append({"msg_idx": asst_mid, "role": "assistant", "seg_id": cur_seg_id, **dec_a})
                    a_uid = cur_seg_id
                else:
                    a_uid, _ = _assign_step_units(asst_msg, [], [], asst_mid)
                messages.append(asst_msg)
                msg_seg_ids.append(cur_seg_id)
                sess.remap_msg_unit(asst_mid, a_uid, isolate_think=isolate_think)

                env_res = env.step(Action(name=RESPOND_ACTION_NAME, kwargs={"content": cleaned}))
                user_obs = str(env_res.observation)
                if env_res.done:
                    done = True
                    reward = float(env_res.reward)
                    end_reason = "user_stop"
                    break
                if step_idx + 1 >= args.max_steps:
                    break

                if purge_think_on_turn:
                    sess.evict_completed_think()

                u_mid = len(messages)
                u_msg = {"role": "user", "content": user_obs}
                u_ids = tok.encode(f"<|im_start|>user\n{user_obs}<|im_end|>\n", add_special_tokens=False)
                u_uid = cur_seg_id if use_native else _assign_user_unit(u_msg)
                messages.append(u_msg)
                msg_seg_ids.append(cur_seg_id)
                num_user_turns += 1
                sess.pinned_msg_id = u_mid

                next_asst_mid = len(messages)
                u_blocks = [
                    (close_asst_ids, a_uid, asst_mid, ROLE_ASST),
                    (u_ids, u_uid, u_mid, ROLE_USER),
                    (gen_prompt_ids, sess.next_gen_uid, next_asst_mid, ROLE_ASST),
                ]
                logits, pf_stats = engine.append_blocks(
                    sess,
                    u_blocks,
                    protect_from_block_idx=1,
                    allow_compact=True,
                    capture_block_indices=[1] if use_native else None,
                )
                u_vecs = pf_stats.pop("block_hidden_vecs", {}).get(1)
                if use_native and u_vecs is not None:
                    dec_u = native_seg.step(u_vecs, "user", len(u_ids))
                    if dec_u["cut"] and u_mid > 0:
                        cur_seg_id += 1
                    msg_seg_ids[u_mid] = cur_seg_id
                    sess.remap_msg_unit(u_mid, cur_seg_id, isolate_think=False)
                    cut_log.append({"msg_idx": u_mid, "role": "user", "seg_id": cur_seg_id, **dec_u})
    finally:
        del sess.pkv
        sess.pkv = None
        if sess.peak_kv_len >= 8000:
            torch.cuda.empty_cache()

    wall_sec = time.perf_counter() - t_task_start
    mean_kv = round(sum(m["final_kv_len"] for m in step_metrics) / max(1, len(step_metrics)), 1)
    mean_ttft = round(sum(m["ttft_ms"] for m in step_metrics) / max(1, len(step_metrics)), 2)
    return {
        "id": task_id,
        "domain": domain,
        "task_idx": task_idx,
        "valid": bool(reward >= 1.0 - 1e-6),
        "reward": reward,
        "done": done,
        "end_reason": end_reason,
        "num_user_turns": num_user_turns,
        "num_llm_calls": len(step_metrics),
        "prefix_tokens": sess.prefix_end,
        "logical_total_tokens": sess.cur_pos,
        "total_prefill_tokens": sess.total_prefill_tokens,
        "peak_kv_tokens": sess.peak_kv_len,
        "mean_kv_tokens": mean_kv,
        "total_compactions": sess.total_compactions,
        "total_dropped_tokens": sess.total_dropped_tokens,
        "think_purged_tokens": sess.think_purged_tokens,
        "num_segments": len(set(msg_seg_ids)) if msg_seg_ids else 0,
        "tool_iso_events": tool_iso_events,
        "total_gen_tokens": sess.total_gen_tokens,
        "mean_ttft_ms": mean_ttft,
        "wall_sec": round(wall_sec, 2),
        "cut_log": cut_log,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="airline", choices=["airline", "retail"])
    ap.add_argument("--task-split", default="test", choices=["test", "dev", "train"])
    ap.add_argument("--num-tasks", type=int, default=50)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--user-sim-url", default="http://127.0.0.1:18960")
    ap.add_argument("--user-temp", type=float, default=0.0)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--embedding-model", type=Path, default=DEFAULT_EMB)
    ap.add_argument("--specs", nargs="+", required=True)
    ap.add_argument("--default-agg", default="topk", choices=["mean", "max", "topk"])
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--cut-prob", type=float, default=0.50)
    ap.add_argument("--min-tokens-fixed", type=int, default=120)
    ap.add_argument("--tool-iso-tokens", type=int, default=512)
    ap.add_argument("--think-lifecycle", default="none", choices=["none", "turn_end", "isolate"])
    ap.add_argument("--surprise-center", type=float, default=0.33)
    ap.add_argument("--surprise-scale", type=float, default=0.14)
    ap.add_argument("--obs-window", type=int, default=32)
    ap.add_argument("--compact-interval", type=int, default=128)
    ap.add_argument("--decode-recent-protect", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--page-size", type=int, default=0, help="Contiguous page size for boundary segment eviction (e.g. 16 for PagedAttention; 0=legacy)")
    ap.add_argument("--single-tool-per-step", action="store_true", default=False)
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--emb-device", default="cpu")
    ap.add_argument("--native-mlp-ckpt", type=Path, default=DEFAULT_NATIVE_MLP_CKPT)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # Check user simulator health upfront
    with urllib.request.urlopen(f"{args.user_sim_url.rstrip('/')}/health", timeout=15) as r:
        health = json.loads(r.read().decode("utf-8"))
    print(f"[INFO] Connected to local User Simulator: {health}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    env = make_taubench_env(args.domain, args.task_split, args.user_sim_url, args.user_temp)
    total_avail = len(env.tasks)
    end_idx = min(total_avail, args.start_idx + args.num_tasks)
    all_indices = list(range(args.start_idx, end_idx))
    task_indices = [idx for pos, idx in enumerate(all_indices) if pos % args.num_shards == args.shard_idx]
    print(
        f"[INFO] [tau-bench v3] domain={args.domain} split={args.task_split} "
        f"shard={args.shard_idx}/{args.num_shards} tasks={len(task_indices)}/{total_avail}",
        flush=True,
    )

    engine = PersistentKVEngine(args.model, device="cuda:0")
    chunkers: dict[str, LocalLycheeChunkerWrapper] = {}
    native_segs: dict[str, NativeHiddenSegmenter] = {}
    valid_policies = {
        "full", "token", "r_kv", "agent_kv", "fixed_chunk", "turn", "turn_iso",
        "lychee_orig", "lychee_fixed", "episode", "episode_iso", "sem_a", "sem_ab",
        "native_tf", "native_mlp",
    }
    parsed_specs = []
    for raw in args.specs:
        parts = raw.split(":")
        policy = parts[0]
        if policy not in valid_policies:
            raise ValueError(f"Unsupported policy '{policy}'")
        hist_budget = int(parts[1]) if len(parts) > 1 else (0 if policy == "full" else 1024)
        agg = parts[2] if len(parts) > 2 else args.default_agg
        tag = raw.replace(":", "_").replace(".", "p")
        if args.think_lifecycle != "none":
            tag = f"{tag}_tl_{args.think_lifecycle}"
        if args.page_size > 0 and policy not in ("full", "token", "r_kv", "agent_kv"):
            tag = f"{tag}_pg{args.page_size}"
        parsed_specs.append((tag, policy, hist_budget, agg))
        if policy in ("native_tf", "native_mlp") and policy not in native_segs:
            print(f"[INFO] Initializing ZERO-EMBEDDING NativeHiddenSegmenter mode={policy} ckpt={args.native_mlp_ckpt if policy=='native_mlp' else None}", flush=True)
            engine._ensure_decode_with_h()
            native_segs[policy] = NativeHiddenSegmenter(
                mode=policy,
                ckpt_path=args.native_mlp_ckpt if policy == "native_mlp" else None,
            )
            continue
        if policy in ("episode", "episode_iso"):
            chunker_mode = "episode_iso"
        elif policy in ("sem_a", "sem_ab"):
            chunker_mode = "lychee_orig"
        else:
            chunker_mode = policy
        if chunker_mode in ("lychee_orig", "lychee_fixed", "episode_iso") and chunker_mode not in chunkers:
            print(f"[INFO] Loading chunker {chunker_mode} on {args.emb_device}", flush=True)
            chunkers[chunker_mode] = LocalLycheeChunkerWrapper(
                lychee_repo=LYCHEE_REPO,
                embedding_model_path=args.embedding_model,
                mode=chunker_mode,
                cut_probability=args.cut_prob,
                min_tokens_fixed=args.min_tokens_fixed,
                surprise_center=args.surprise_center,
                surprise_scale=args.surprise_scale,
                device=args.emb_device,
            )

    all_summaries = []
    shard_suffix = f"_shard{args.shard_idx}_of_{args.num_shards}" if args.num_shards > 1 else ""
    for tag, policy, hist_budget, agg in parsed_specs:
        print(
            f"\n==================== [tau-bench:{args.domain}] SPEC: {tag} "
            f"(policy={policy}, hist_budget={hist_budget}, agg={agg}, think={args.think_lifecycle}) ====================",
            flush=True,
        )
        run_dir = args.out / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        results_path = run_dir / f"results{shard_suffix}.jsonl"
        summary_path = run_dir / f"summary{shard_suffix}.json"
        if policy in ("episode", "episode_iso"):
            chunker_key = "episode_iso"
        elif policy in ("sem_a", "sem_ab"):
            chunker_key = "lychee_orig"
        else:
            chunker_key = policy
        chunker = chunkers.get(chunker_key)
        native_seg = native_segs.get(policy)

        existing: dict[str, dict[str, Any]] = {}
        if args.resume and results_path.is_file():
            for line in results_path.open(encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["id"]] = rec
            if existing:
                print(f"[{tag}] Resuming with {len(existing)}/{len(task_indices)} completed tasks.", flush=True)

        results = []
        passed = 0
        t_all = time.perf_counter()
        open_mode = "a" if (args.resume and existing) else "w"
        with results_path.open(open_mode, encoding="utf-8") as fout:
            for local_i, t_idx in enumerate(task_indices):
                tid = f"{args.domain}_{t_idx}"
                if tid in existing:
                    res = existing[tid]
                    results.append(res)
                    if res["valid"]:
                        passed += 1
                    print(
                        f"[{tag}] [{local_i+1:2d}/{len(task_indices)}] {tid:14s} (RESUMED) "
                        f"valid={str(res['valid']):5s} mean_kv={res['mean_kv_tokens']:5.0f} t={res['wall_sec']:5.1f}s",
                        flush=True,
                    )
                    continue
                torch.manual_seed(args.seed + t_idx)
                torch.cuda.manual_seed_all(args.seed + t_idx)
                try:
                    res = run_single_taubench_task(
                        engine=engine,
                        chunker=chunker,
                        env=env,
                        domain=args.domain,
                        task_idx=t_idx,
                        policy=policy,
                        hist_budget=hist_budget,
                        agg=agg,
                        args=args,
                        native_seg=native_seg,
                    )
                except Exception as err:
                    torch.cuda.empty_cache()
                    print(f"[{tag}] [WARN] Error on {tid}: {err}", flush=True)
                    res = {
                        "id": tid,
                        "domain": args.domain,
                        "task_idx": t_idx,
                        "valid": False,
                        "reward": 0.0,
                        "done": False,
                        "end_reason": f"error:{type(err).__name__}",
                        "error_message": str(err)[:300],
                        "num_user_turns": 0,
                        "num_llm_calls": 0,
                        "prefix_tokens": 0,
                        "logical_total_tokens": 0,
                        "total_prefill_tokens": 0,
                        "peak_kv_tokens": 0,
                        "mean_kv_tokens": 0.0,
                        "total_compactions": 0,
                        "total_dropped_tokens": 0,
                        "think_purged_tokens": 0,
                        "num_segments": 0,
                        "tool_iso_events": 0,
                        "total_gen_tokens": 0,
                        "mean_ttft_ms": 0.0,
                        "wall_sec": 0.0,
                        "cut_log": [],
                    }
                results.append(res)
                if res["valid"]:
                    passed += 1
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                fout.flush()
                print(
                    f"[{tag}] [{local_i+1:2d}/{len(task_indices)}] {tid:14s} "
                    f"valid={str(res['valid']):5s} turns={res['num_user_turns']:2d} calls={res['num_llm_calls']:2d} "
                    f"log={res['logical_total_tokens']:5d} peak_kv={res['peak_kv_tokens']:5d} "
                    f"mean_kv={res['mean_kv_tokens']:5.0f} comp={res['total_compactions']:2d} "
                    f"segs={res['num_segments']:2d} end={res['end_reason']:12s} t={res['wall_sec']:5.1f}s",
                    flush=True,
                )

        total_sec = time.perf_counter() - t_all
        n = max(1, len(results))
        summary = {
            "benchmark": f"tau_bench_{args.domain}",
            "spec": tag,
            "policy": policy,
            "hist_budget": hist_budget,
            "think_lifecycle": args.think_lifecycle,
            "num_tasks": len(results),
            "passed": passed,
            "accuracy": round(passed / n, 4),
            "mean_logical_tokens": round(sum(r["logical_total_tokens"] for r in results) / n, 1),
            "mean_peak_kv_tokens": round(sum(r["peak_kv_tokens"] for r in results) / n, 1),
            "mean_kv_tokens": round(sum(r["mean_kv_tokens"] for r in results) / n, 1),
            "mean_compactions": round(sum(r["total_compactions"] for r in results) / n, 2),
            "mean_num_segments": round(sum(r["num_segments"] for r in results) / n, 2),
            "mean_ttft_ms": round(sum(r["mean_ttft_ms"] for r in results) / n, 2),
            "total_wall_sec": round(total_sec, 1),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        all_summaries.append(summary)
        print(
            f"--- [tau-bench:{args.domain}] SUMMARY [{tag}]: acc={summary['accuracy']*100:.1f}% ({passed}/{len(results)}) "
            f"log={summary['mean_logical_tokens']:.0f} peak_kv={summary['mean_peak_kv_tokens']:.0f} "
            f"mean_kv={summary['mean_kv_tokens']:.0f} wall={total_sec:.1f}s ---",
            flush=True,
        )

    (args.out / f"comparison_summary{shard_suffix}.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
