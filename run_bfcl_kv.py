#!/usr/bin/env python3
"""Upgraded v2 BFCL v3 Multi-Turn KV Cache Eviction Harness for Qwen3-8B.

Key v2 upgrades:
  1. Stratified sampling across all 20 BFCL domain combos (--stratified).
  2. Exact fixed non-prefix KV budget (--hist-budget, e.g., 512 / 1024) + periodic decoding-time
     compaction every --compact-interval (128) generated tokens (manages both history & <think> KV!).
  3. Exact-budget segment eviction & segment-weighted non-uniform quota + anchor retention (zero wipeout).
  4. Calibrated Qwen3-Embedding-0.6B Agent Episode chunker (fixes all 5 over-segmentation causes).
  5. Paired comparison summary table (win/tie/loss vs Full KV) + peak KV & segment diagnostics.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BFCL_ROOT = Path(
    "/mnt/benchmark-data/wangmingxuan/路由跑benchmark/benchmark/bfcl_v3/source/berkeley-function-call-leaderboard"
)
LYCHEE_REPO = Path("/mnt/docker-data/liangke/lychee_step_data/src/LycheeMem")
DEFAULT_MODEL = Path("/mnt/docker-data/liuxiaoyu/models/Qwen3-8B")
DEFAULT_EMB = Path("/mnt/docker-data/liangke/models/Qwen3-Embedding-0.6B")

if str(BFCL_ROOT) not in sys.path:
    sys.path.insert(0, str(BFCL_ROOT))
os.environ.setdefault("BFCL_PROJECT_ROOT", "/mnt/docker-data/liuxiaoyu/kv_seg_exp/bfcl_work")

from bfcl_eval.constants.category_mapping import MULTI_TURN_FUNC_DOC_FILE_MAPPING, TEST_FILE_MAPPING
from bfcl_eval.constants.eval_config import MULTI_TURN_FUNC_DOC_PATH, POSSIBLE_ANSWER_PATH, PROMPT_PATH
from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
    execute_multi_turn_func_call,
    is_empty_execute_response,
)
from bfcl_eval.utils import load_file, sort_key

from kv_eviction import (
    AttentionScoreCollector,
    LocalLycheeChunkerWrapper,
    evict_kv_cache_inplace,
    select_keep_indices_exact,
)


def convert_to_function_call(function_call_list):
    if isinstance(function_call_list, dict):
        function_call_list = [function_call_list]
    execution_list = []
    for function_call in function_call_list:
        for key, value in function_call.items():
            if isinstance(value, str):
                value = json.loads(value)
            execution_list.append(
                f"{key}({','.join([f'{k}={repr(v)}' for k, v in value.items()])})"
            )
    return execution_list


def _cast_schema_types(props: dict) -> dict:
    mapping = {
        "dict": "object",
        "string": "string",
        "integer": "integer",
        "float": "number",
        "boolean": "boolean",
        "array": "array",
        "tuple": "array",
        "any": "string",
    }
    out = copy.deepcopy(props)
    for k, v in out.items():
        if not isinstance(v, dict):
            continue
        t = v.get("type", "string")
        v["type"] = mapping.get(t, "string")
        if v["type"] == "object" and "properties" in v:
            v["properties"] = _cast_schema_types(v["properties"])
        elif v["type"] == "array" and isinstance(v.get("items"), dict):
            it = v["items"].get("type", "string")
            v["items"]["type"] = mapping.get(it, "string")
            if v["items"]["type"] == "object" and "properties" in v["items"]:
                v["items"]["properties"] = _cast_schema_types(v["items"]["properties"])
    return out


def format_bfcl_tools_openai(funcs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools = []
    for f in funcs:
        item = copy.deepcopy(f)
        item.pop("response", None)
        if "parameters" in item and isinstance(item["parameters"], dict):
            item["parameters"]["type"] = "object"
            if "properties" in item["parameters"]:
                item["parameters"]["properties"] = _cast_schema_types(item["parameters"]["properties"])
        tools.append({"type": "function", "function": item})
    return tools


def load_bfcl_multi_turn(category: str, num_tasks: int, start_idx: int = 0, stratified: bool = True):
    prompt_file = PROMPT_PATH / TEST_FILE_MAPPING[category]
    answer_file = POSSIBLE_ANSWER_PATH / TEST_FILE_MAPPING[category]
    entries = sorted(load_file(prompt_file), key=sort_key)
    answers = {row["id"]: row["ground_truth"] for row in load_file(answer_file)}

    if stratified and num_tasks < len(entries):
        buckets: dict[str, list[dict[str, Any]]] = {}
        for e in entries:
            key = "+".join(sorted(e["involved_classes"]))
            buckets.setdefault(key, []).append(e)
        # Round-robin across domain combos (largest combos first, deterministic)
        ordered_keys = sorted(buckets.keys(), key=lambda k: (-len(buckets[k]), k))
        selected = []
        round_idx = 0
        while len(selected) < num_tasks:
            added = False
            for k in ordered_keys:
                if round_idx < len(buckets[k]):
                    selected.append(buckets[k][round_idx])
                    added = True
                    if len(selected) >= num_tasks:
                        break
            if not added:
                break
            round_idx += 1
        selected.sort(key=sort_key)
    else:
        selected = entries[start_idx : start_idx + num_tasks]

    for entry in selected:
        funcs = []
        for cls_name in entry["involved_classes"]:
            funcs.extend(load_file(MULTI_TURN_FUNC_DOC_PATH / MULTI_TURN_FUNC_DOC_FILE_MAPPING[cls_name]))
        entry["function"] = format_bfcl_tools_openai(funcs)
    return selected, answers


def extract_tool_calls(text: str) -> list[dict[str, Any]]:
    pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
    matches = re.findall(pattern, text, re.DOTALL)
    calls = []
    for raw in matches:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
                if isinstance(obj["arguments"], str):
                    try:
                        obj["arguments"] = json.loads(obj["arguments"])
                    except Exception:
                        pass
                if isinstance(obj["arguments"], dict):
                    calls.append(obj)
        except Exception:
            continue
    return calls


def decode_execute_calls(calls: list[dict[str, Any]]) -> list[str]:
    if not calls:
        return []
    return convert_to_function_call([{c["name"]: c["arguments"]} for c in calls])


def build_prompt_blocks_and_tokens(
    tokenizer,
    functions: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    enable_thinking: bool,
) -> tuple[list[int], int, list[tuple[int, int]]]:
    sys_block = "<|im_start|>system\n"
    if functions:
        sys_block += (
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        )
        for tool in functions:
            sys_block += f"\n{json.dumps(tool)}"
        sys_block += (
            "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
            'within <tool_call></tool_call> XML tags:\n<tool_call>\n'
            '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
        )
    else:
        sys_block += "You are a helpful assistant.<|im_end|>\n"

    last_query_idx = len(messages) - 1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            last_query_idx = i
            break

    all_ids: list[int] = tokenizer.encode(sys_block, add_special_tokens=False)
    system_end = len(all_ids)
    msg_spans: list[tuple[int, int]] = []

    idx = 0
    while idx < len(messages):
        msg = messages[idx]
        role = msg["role"]
        start_tok = len(all_ids)

        if role == "user":
            block = f"<|im_start|>user\n{msg['content']}<|im_end|>\n"
            ids = tokenizer.encode(block, add_special_tokens=False)
            all_ids.extend(ids)
            msg_spans.append((start_tok, len(all_ids)))
            idx += 1
        elif role == "assistant":
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            tool_calls = msg.get("tool_calls") or []
            if idx > last_query_idx and reasoning:
                body = f"<think>\n{reasoning.strip()}\n</think>\n\n{content.lstrip()}"
            else:
                body = content
            if tool_calls:
                tc_parts = []
                for tc in tool_calls:
                    tc_parts.append(
                        f'<tool_call>\n{{"name": "{tc["name"]}", "arguments": {json.dumps(tc["arguments"])}}}\n</tool_call>'
                    )
                tc_str = "\n".join(tc_parts)
                body = f"{body}\n{tc_str}" if body else tc_str
            block = f"<|im_start|>assistant\n{body}<|im_end|>\n"
            ids = tokenizer.encode(block, add_special_tokens=False)
            all_ids.extend(ids)
            msg_spans.append((start_tok, len(all_ids)))
            idx += 1
        elif role == "tool":
            group_start = idx
            while idx < len(messages) and messages[idx]["role"] == "tool":
                idx += 1
            for j in range(group_start, idx):
                t_start = len(all_ids)
                prefix = "<|im_start|>user" if j == group_start else ""
                suffix = "<|im_end|>\n" if j == idx - 1 else ""
                piece = f"{prefix}\n<tool_response>\n{messages[j]['content']}\n</tool_response>{suffix}"
                ids = tokenizer.encode(piece, add_special_tokens=False)
                all_ids.extend(ids)
                msg_spans.append((t_start, len(all_ids)))
        else:
            block = f"<|im_start|>{role}\n{msg.get('content', '')}<|im_end|>\n"
            ids = tokenizer.encode(block, add_special_tokens=False)
            all_ids.extend(ids)
            msg_spans.append((start_tok, len(all_ids)))
            idx += 1

    if enable_thinking:
        gen_prompt = "<|im_start|>assistant\n"
    else:
        gen_prompt = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    all_ids.extend(tokenizer.encode(gen_prompt, add_special_tokens=False))
    return all_ids, system_end, msg_spans


def build_slot_unit_ids(
    seq_len: int,
    messages: list[dict[str, Any]],
    msg_spans: list[tuple[int, int]],
    msg_seg_ids: list[int],
    policy: str,
    device: str,
    tool_iso_tokens: int = 512,
) -> torch.Tensor:
    """Assign an integer unit_id to every prompt token [0..seq_len-1]."""
    slot_uids = torch.full((seq_len,), -1, dtype=torch.long)
    if policy == "turn":
        uid = 0
        i = 0
        while i < len(messages):
            s_tok = msg_spans[i][0]
            if messages[i]["role"] == "assistant":
                j = i + 1
                while j < len(messages) and messages[j]["role"] == "tool":
                    j += 1
                e_tok = msg_spans[j - 1][1]
                slot_uids[s_tok:e_tok] = uid
                uid += 1
                i = j
            else:
                e_tok = msg_spans[i][1]
                slot_uids[s_tok:e_tok] = uid
                uid += 1
                i += 1
    elif policy in ("lychee_orig", "lychee_fixed"):
        for seg_id, (s, e) in zip(msg_seg_ids, msg_spans):
            slot_uids[s:e] = seg_id
    elif policy == "episode_iso":
        for msg_idx, (msg, seg_id, (s, e)) in enumerate(zip(messages, msg_seg_ids, msg_spans)):
            # Two-tier granularity: isolate oversized tool outputs so a 32K raw payload
            # can be evicted independently without dragging down sibling assistant reasoning.
            if tool_iso_tokens > 0 and msg.get("role") == "tool" and (e - s) > tool_iso_tokens:
                slot_uids[s:e] = 100000 + msg_idx
            else:
                slot_uids[s:e] = seg_id
    return slot_uids.to(device)


def _compact_head_tail(text: str, head_chars: int = 220, tail_chars: int = 180) -> str:
    s = " ".join(str(text).split())
    if len(s) <= head_chars + tail_chars + 24:
        return s
    return f"{s[:head_chars]} ... [len={len(s)}] ... {s[-tail_chars:]}"


def message_to_lychee_turns(msg: dict[str, Any]) -> list[dict[str, str]]:
    turns = []
    if msg.get("content"):
        turns.append({"role": msg["role"], "content": str(msg["content"])})
    for tc in msg.get("tool_calls") or []:
        turns.append({
            "role": "assistant",
            "content": f"tool_call {tc['name']}({json.dumps(tc['arguments'], ensure_ascii=False, sort_keys=True)})",
        })
    return turns


def message_to_normalized_lychee_turns(msg: dict[str, Any]) -> list[dict[str, str]]:
    """Format-normalized, length-bounded text for Qwen3-Embedding-0.6B (Fix #2 complete).

    Eliminates the prose-vs-JSON role cliff and prevents 32K raw tool dumps from drowning semantics:
      - user: compact natural-language request (head+tail capped)
      - assistant (tool_call): tail intent snippet from <think> + compact Action: name(args)
      - assistant (final): compact natural-language answer
      - tool: compact Result (len=...): head ... tail summary
    """
    role = msg.get("role", "user")
    if role == "user":
        txt = _compact_head_tail(msg.get("content") or "", head_chars=500, tail_chars=300)
        return [{"role": "user", "content": txt}] if txt else []

    if role == "assistant":
        parts: list[str] = []
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        tool_calls = msg.get("tool_calls") or []
        if content:
            parts.append(_compact_head_tail(content, head_chars=400, tail_chars=250))
        elif reasoning:
            # Take the concluding intent sentence(s) right before tool call
            tail_r = " ".join(reasoning.split())
            if len(tail_r) > 260:
                tail_r = tail_r[-260:]
            parts.append(f"Intent: {tail_r}")
        if tool_calls:
            act_strs = []
            for tc in tool_calls[:4]:
                args_s = json.dumps(tc.get("arguments", {}), ensure_ascii=False, sort_keys=True)
                if len(args_s) > 160:
                    args_s = args_s[:160] + "..."
                act_strs.append(f"{tc.get('name', 'tool')}({args_s})")
            parts.append("Actions: " + "; ".join(act_strs))
        merged = " | ".join(p for p in parts if p)
        return [{"role": "assistant", "content": merged}] if merged else []

    if role == "tool":
        raw = str(msg.get("content") or "")
        txt = _compact_head_tail(raw, head_chars=200, tail_chars=160)
        return [{"role": "tool", "content": f"Result: {txt}"}] if txt else []

    txt = _compact_head_tail(msg.get("content") or "", head_chars=300, tail_chars=200)
    return [{"role": role, "content": txt}] if txt else []


def cleanup_bfcl_globals(prefix: str) -> None:
    to_del = [k for k in list(multi_turn_utils.__dict__.keys()) if k.startswith(prefix)]
    for k in to_del:
        del multi_turn_utils.__dict__[k]


def sample_next_token(logits_1d: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
    if temperature <= 0.0:
        return logits_1d.argmax(dim=-1, keepdim=True)
    logits = logits_1d.float() / temperature
    if top_k > 0 and top_k < logits.shape[-1]:
        vals, _ = torch.topk(logits, top_k)
        logits = logits.masked_fill(logits < vals[..., -1:], float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        remove = cumprobs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class FastKVEngine:
    """Compiled DynamicCache Qwen3-8B engine with exact-budget prefill + periodic decoding compaction."""

    def __init__(self, model_dir: Path, device: str = "cuda:0"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map=device,
            local_files_only=True,
        ).eval()
        self.eos_ids = {self.tokenizer.eos_token_id}
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            self.eos_ids.add(im_end)

        @torch.compile(mode="default", dynamic=True, fullgraph=False)
        def _decode_one(inp, pos, pkv):
            return self.model(
                input_ids=inp,
                position_ids=pos,
                past_key_values=pkv,
                use_cache=True,
                logits_to_keep=1,
            ).logits

        self._decode_one = _decode_one
        self._warmup()

    @torch.inference_mode()
    def _warmup(self):
        print("[INFO] Warming up compiled DynamicCache decode (mode=default, dynamic=True)...", flush=True)
        t0 = time.perf_counter()
        dummy = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long, device=self.device)
        out = self.model(input_ids=dummy, use_cache=True, logits_to_keep=1)
        pkv = out.past_key_values
        nxt = torch.tensor([[9]], dtype=torch.long, device=self.device)
        for cur in range(8, 12):
            _ = self._decode_one(nxt, torch.tensor([[cur]], dtype=torch.long, device=self.device), pkv)
        del pkv, out
        torch.cuda.synchronize()
        print(f"[INFO] Warmup done in {time.perf_counter() - t0:.1f}s", flush=True)

    @torch.inference_mode()
    def generate(
        self,
        input_ids_list: list[int],
        prefix_end: int,
        recent_start: int,
        slot_unit_ids: torch.Tensor,
        policy: str,
        hist_budget: int,
        agg: str,
        chunk_size: int,
        anchor_ratio: float,
        obs_window: int,
        compact_interval: int,
        decode_recent_protect: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> tuple[str, dict[str, Any]]:
        seq_len = len(input_ids_list)
        input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=self.device)

        t0 = time.perf_counter()
        compaction_events = 0
        total_dropped = 0
        peak_kv_len = seq_len
        prefill_evict_ratio = 0.0

        dyn_len = seq_len - prefix_end
        recent_len = seq_len - recent_start
        need_prefill_evict = (policy != "full") and (hist_budget > 0) and (dyn_len > hist_budget)

        # Chunked prefill (1024 for >20K ctx, 2048 otherwise) prevents activation OOM on 35k-70k prompts
        prefill_chunk = 1024 if seq_len > 20000 else 2048
        pkv = None
        out = None
        attn_scores = None
        start = 0
        while start < seq_len:
            end = min(start + prefill_chunk, seq_len)
            if seq_len - end < max(obs_window, 64):
                end = seq_len
            is_last = end == seq_len
            chunk_ids = input_ids[:, start:end]
            pos_chunk = torch.arange(start, end, dtype=torch.long, device=self.device).unsqueeze(0)
            if is_last and need_prefill_evict:
                with AttentionScoreCollector(self.model, obs_window=obs_window) as collector:
                    out = self.model(
                        input_ids=chunk_ids,
                        position_ids=pos_chunk,
                        past_key_values=pkv,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    attn_scores = collector.get_scores()
            else:
                out = self.model(
                    input_ids=chunk_ids,
                    position_ids=pos_chunk,
                    past_key_values=pkv,
                    use_cache=True,
                    logits_to_keep=1,
                )
            pkv = out.past_key_values
            start = end

        if not need_prefill_evict:
            cur_slot_uids = slot_unit_ids
        else:
            keep_evictable = max(0, hist_budget - recent_len)
            keep_idx, ev_stats = select_keep_indices_exact(
                seq_len=seq_len,
                attn_scores=attn_scores,
                prefix_end=prefix_end,
                recent_start=recent_start,
                policy=policy,
                keep_evictable_budget=keep_evictable,
                slot_unit_ids=slot_unit_ids,
                agg=agg,
                chunk_size=chunk_size,
                anchor_ratio=anchor_ratio,
            )
            if ev_stats["dropped_tokens"] > 0:
                evict_kv_cache_inplace(pkv, keep_idx)
                cur_slot_uids = slot_unit_ids[keep_idx]
                compaction_events += 1
                total_dropped += ev_stats["dropped_tokens"]
                prefill_evict_ratio = ev_stats["actual_evict_ratio"]
            else:
                cur_slot_uids = slot_unit_ids

        t_prefill = time.perf_counter()
        ttft_ms = (t_prefill - t0) * 1000.0

        next_tok = sample_next_token(out.logits[:, -1, :], temperature, top_p, top_k)
        generated: list[int] = []
        cur_pos = seq_len
        next_gen_uid = int(cur_slot_uids.max().item()) + 1 if cur_slot_uids.numel() > 0 else 1000
        gen_block_counter = 0

        for step_i in range(max_new_tokens):
            tok_id = int(next_tok.item())
            if tok_id in self.eos_ids:
                break
            generated.append(tok_id)

            # Periodic decoding-time compaction (manages long <think> KV!)
            do_decode_compact = (
                policy != "full"
                and hist_budget > 0
                and compact_interval > 0
                and step_i > 0
                and (step_i % compact_interval == 0)
                and (pkv.get_seq_length() - prefix_end > hist_budget)
            )

            pos_t = torch.tensor([[cur_pos]], dtype=torch.long, device=self.device)
            if do_decode_compact:
                # Run eager 1-token forward with hook to get exact attention from current decode query
                with AttentionScoreCollector(self.model, obs_window=1) as collector:
                    step_out = self.model(
                        input_ids=next_tok,
                        position_ids=pos_t,
                        past_key_values=pkv,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    attn_scores = collector.get_scores()
                logits = step_out.logits
                cur_slot_uids = torch.cat(
                    [cur_slot_uids, torch.tensor([next_gen_uid], dtype=torch.long, device=self.device)]
                )
                cur_len = pkv.get_seq_length()
                peak_kv_len = max(peak_kv_len, cur_len)
                dec_recent_start = max(prefix_end, cur_len - decode_recent_protect)
                dec_recent_len = cur_len - dec_recent_start
                keep_evictable = max(0, hist_budget - dec_recent_len)
                keep_idx, ev_stats = select_keep_indices_exact(
                    seq_len=cur_len,
                    attn_scores=attn_scores,
                    prefix_end=prefix_end,
                    recent_start=dec_recent_start,
                    policy=policy,
                    keep_evictable_budget=keep_evictable,
                    slot_unit_ids=cur_slot_uids,
                    agg=agg,
                    chunk_size=chunk_size,
                    anchor_ratio=anchor_ratio,
                )
                if ev_stats["dropped_tokens"] > 0:
                    evict_kv_cache_inplace(pkv, keep_idx)
                    cur_slot_uids = cur_slot_uids[keep_idx]
                    compaction_events += 1
                    total_dropped += ev_stats["dropped_tokens"]
                # Start a fresh unit id for the next 128-token generation block
                gen_block_counter += 1
                next_gen_uid += 1
            else:
                logits = self._decode_one(next_tok, pos_t, pkv)
                cur_slot_uids = torch.cat(
                    [cur_slot_uids, torch.tensor([next_gen_uid], dtype=torch.long, device=self.device)]
                )
                if (step_i + 1) % max(1, compact_interval) == 0:
                    next_gen_uid += 1
                peak_kv_len = max(peak_kv_len, pkv.get_seq_length())

            next_tok = sample_next_token(logits[:, -1, :], temperature, top_p, top_k)
            cur_pos += 1

        final_kv_len = pkv.get_seq_length()
        t_end = time.perf_counter()
        del pkv, out
        if seq_len >= 8000:
            torch.cuda.empty_cache()
        text = self.tokenizer.decode(generated, skip_special_tokens=False)
        return text, {
            "seq_len": seq_len,
            "prefix_end": prefix_end,
            "evictable_len": max(0, recent_start - prefix_end),
            "peak_kv_len": peak_kv_len,
            "final_kv_len": final_kv_len,
            "compaction_events": compaction_events,
            "total_dropped_tokens": total_dropped,
            "prefill_evict_ratio": round(prefill_evict_ratio, 4),
            "ttft_ms": round(ttft_ms, 2),
            "gen_tokens": len(generated),
            "decode_ms": round((t_end - t_prefill) * 1000.0, 2),
        }


def run_single_task(
    engine: FastKVEngine,
    chunker: LocalLycheeChunkerWrapper | None,
    entry: dict[str, Any],
    ground_truth: list[list[str]],
    category: str,
    policy: str,
    hist_budget: int,
    anchor_ratio: float,
    agg: str,
    args,
) -> dict[str, Any]:
    test_id = entry["id"]
    run_tag = f"run_{policy}_{uuid.uuid4().hex[:8]}"
    long_context = "long_context" in category or "composite" in category
    functions = entry["function"]
    initial_config = entry["initial_config"]
    involved_classes = entry["involved_classes"]

    messages: list[dict[str, Any]] = []
    msg_seg_ids: list[int] = []
    cur_seg_id = 0
    cut_log: list[dict[str, Any]] = []

    if chunker is not None:
        chunker.reset(test_id)

    all_turn_decoded: list[list[list[str]]] = []
    step_metrics: list[dict[str, Any]] = []
    t_task_start = time.perf_counter()

    def _score_and_append_orig(msg: dict[str, Any]):
        nonlocal cur_seg_id
        if chunker is not None and policy == "lychee_orig":
            dec = chunker.step(test_id, message_to_lychee_turns(msg))
            if dec["cut"] and len(messages) > 0:
                cur_seg_id += 1
            cut_log.append({"msg_idx": len(messages), "role": msg["role"], "seg_id": cur_seg_id, **dec})
        messages.append(msg)
        msg_seg_ids.append(cur_seg_id)

    def _score_and_append_fixed_group(group_msgs: list[dict[str, Any]]):
        nonlocal cur_seg_id
        if chunker is not None and policy in ("lychee_fixed", "episode_iso"):
            turns = []
            conv_fn = message_to_normalized_lychee_turns if policy == "episode_iso" else message_to_lychee_turns
            for m in group_msgs:
                turns.extend(conv_fn(m))
            dec = chunker.step(test_id, turns)
            if dec["cut"] and len(messages) > 0:
                cur_seg_id += 1
            cut_log.append({
                "msg_idx": len(messages),
                "group_len": len(group_msgs),
                "roles": [m["role"] for m in group_msgs],
                "seg_id": cur_seg_id,
                **dec,
            })
        for m in group_msgs:
            messages.append(m)
            msg_seg_ids.append(cur_seg_id)

    force_quit = False
    try:
        for turn_idx, turn_msgs in enumerate(entry["question"]):
            if policy in ("lychee_fixed", "episode_iso"):
                _score_and_append_fixed_group(list(turn_msgs))
            else:
                for m in turn_msgs:
                    _score_and_append_orig(dict(m))

            turn_decoded_steps: list[list[str]] = []
            step_cnt = 0

            while True:
                input_ids, system_end, msg_spans = build_prompt_blocks_and_tokens(
                    engine.tokenizer, functions, messages, enable_thinking=args.enable_thinking
                )
                seq_len = len(input_ids)
                prefix_end = system_end

                last_user_idx = 0
                for k in range(len(messages) - 1, -1, -1):
                    if messages[k]["role"] == "user":
                        last_user_idx = k
                        break
                if last_user_idx > 0:
                    recent_start = msg_spans[last_user_idx][0]
                else:
                    prefix_end = msg_spans[0][1]
                    recent_start = msg_spans[-1][0] if len(messages) > 1 else seq_len
                recent_start = min(recent_start, max(prefix_end, seq_len - args.obs_window))

                slot_uids = build_slot_unit_ids(
                    seq_len,
                    messages,
                    msg_spans,
                    msg_seg_ids,
                    policy=policy,
                    device=engine.device,
                    tool_iso_tokens=args.tool_iso_tokens,
                )

                raw_text, stats = engine.generate(
                    input_ids_list=input_ids,
                    prefix_end=prefix_end,
                    recent_start=recent_start,
                    slot_unit_ids=slot_uids,
                    policy=policy,
                    hist_budget=hist_budget,
                    agg=agg,
                    chunk_size=args.chunk_size,
                    anchor_ratio=anchor_ratio,
                    obs_window=args.obs_window,
                    compact_interval=args.compact_interval,
                    decode_recent_protect=args.decode_recent_protect,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                )
                stats["turn_idx"] = turn_idx
                stats["step_idx"] = step_cnt
                step_metrics.append(stats)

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
                    decoded = decode_execute_calls(tool_calls)
                else:
                    asst_msg = {
                        "role": "assistant",
                        "content": cleaned,
                        "reasoning_content": reasoning,
                    }
                    decoded = []

                if is_empty_execute_response(decoded):
                    if policy in ("lychee_fixed", "episode_iso"):
                        _score_and_append_fixed_group([asst_msg])
                    else:
                        _score_and_append_orig(asst_msg)
                    break

                turn_decoded_steps.append(decoded)
                exec_results, _ = execute_multi_turn_func_call(
                    func_call_list=decoded,
                    initial_config=initial_config,
                    involved_classes=involved_classes,
                    model_name=run_tag,
                    test_entry_id=test_id,
                    long_context=long_context,
                    is_evaL_run=False,
                )
                tool_msgs = [{"role": "tool", "content": res} for res in exec_results]
                if policy in ("lychee_fixed", "episode_iso"):
                    _score_and_append_fixed_group([asst_msg] + tool_msgs)
                else:
                    _score_and_append_orig(asst_msg)
                    for tm in tool_msgs:
                        _score_and_append_orig(tm)

                step_cnt += 1
                if step_cnt >= args.max_steps_per_turn:
                    force_quit = True
                    break

            all_turn_decoded.append(turn_decoded_steps)
            if force_quit:
                while len(all_turn_decoded) < len(entry["question"]):
                    all_turn_decoded.append([])
                break

        eval_tag = f"eval_{policy}_{uuid.uuid4().hex[:8]}"
        check_res = multi_turn_checker(
            multi_turn_model_result_list_decoded=all_turn_decoded,
            multi_turn_ground_truth_list=ground_truth,
            test_entry=entry,
            test_category=category,
            model_name=eval_tag,
        )
        cleanup_bfcl_globals(eval_tag.replace("-", "_").replace(".", "_").replace("/", "_"))
    finally:
        cleanup_bfcl_globals(run_tag.replace("-", "_").replace(".", "_").replace("/", "_"))

    wall_sec = time.perf_counter() - t_task_start
    total_compactions = sum(m["compaction_events"] for m in step_metrics)
    total_dropped = sum(m["total_dropped_tokens"] for m in step_metrics)
    return {
        "id": test_id,
        "domain": "+".join(sorted(involved_classes)),
        "valid": bool(check_res.get("valid")),
        "error_type": check_res.get("error_type"),
        "error_message": check_res.get("error_message"),
        "force_quit": force_quit,
        "num_turns": len(entry["question"]),
        "num_llm_calls": len(step_metrics),
        "max_prompt_tokens": max((m["seq_len"] for m in step_metrics), default=0),
        "peak_kv_tokens": max((m["peak_kv_len"] for m in step_metrics), default=0),
        "max_dyn_tokens": max((m["seq_len"] - m["prefix_end"] for m in step_metrics), default=0),
        "total_compactions": total_compactions,
        "total_dropped_tokens": total_dropped,
        "num_segments": len(set(msg_seg_ids)) if msg_seg_ids else 0,
        "total_gen_tokens": sum(m["gen_tokens"] for m in step_metrics),
        "mean_ttft_ms": round(sum(m["ttft_ms"] for m in step_metrics) / max(1, len(step_metrics)), 2),
        "wall_sec": round(wall_sec, 2),
        "step_metrics": step_metrics,
        "cut_log": cut_log,
        "decoded_calls": all_turn_decoded,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="multi_turn_long_context", choices=["multi_turn_base", "multi_turn_long_context"])
    ap.add_argument("--num-tasks", type=int, default=20)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--stratified", action="store_true", default=False)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--embedding-model", type=Path, default=DEFAULT_EMB)
    ap.add_argument(
        "--specs",
        nargs="+",
        required=True,
        help="Spec format: policy[:hist_budget[:anchor_ratio[:agg]]], e.g. full token:512 turn:512 lychee_orig:512 lychee_fixed:512:0.0:topk lychee_fixed:512:0.15:topk",
    )
    ap.add_argument("--default-agg", default="topk", choices=["mean", "max", "topk"])
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--cut-prob", type=float, default=0.50)
    ap.add_argument("--min-tokens-fixed", type=int, default=120)
    ap.add_argument("--tool-iso-tokens", type=int, default=512, help="For episode_iso: isolate tool messages > N tokens as independent evictable units (<=0 disables)")
    ap.add_argument("--surprise-center", type=float, default=0.33)
    ap.add_argument("--surprise-scale", type=float, default=0.14)
    ap.add_argument("--obs-window", type=int, default=32)
    ap.add_argument("--compact-interval", type=int, default=128)
    ap.add_argument("--decode-recent-protect", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--max-steps-per-turn", type=int, default=10)
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--emb-device", default="cpu", help="Device for Qwen3-Embedding-0.6B (default: cpu to save 2.4GB GPU VRAM)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    print(f"[INFO] Loading {args.category} num_tasks={args.num_tasks} stratified={args.stratified}", flush=True)
    entries, answers = load_bfcl_multi_turn(args.category, args.num_tasks, args.start_idx, stratified=args.stratified)
    print(f"[INFO] Selected task IDs: {[e['id'] for e in entries]}", flush=True)

    engine = FastKVEngine(args.model, device=device)

    chunkers: dict[str, LocalLycheeChunkerWrapper] = {}
    parsed_specs = []
    for raw in args.specs:
        parts = raw.split(":")
        policy = parts[0]
        hist_budget = int(parts[1]) if len(parts) > 1 else (0 if policy == "full" else 512)
        anchor_ratio = float(parts[2]) if len(parts) > 2 else 0.0
        agg = parts[3] if len(parts) > 3 else args.default_agg
        tag = raw.replace(":", "_").replace(".", "p")
        parsed_specs.append((tag, policy, hist_budget, anchor_ratio, agg))
        if policy in ("lychee_orig", "lychee_fixed", "episode_iso") and policy not in chunkers:
            print(f"[INFO] Loading chunker {policy} with {args.embedding_model} on {args.emb_device}", flush=True)
            chunkers[policy] = LocalLycheeChunkerWrapper(
                lychee_repo=LYCHEE_REPO,
                embedding_model_path=args.embedding_model,
                mode=policy,
                cut_probability=args.cut_prob,
                min_tokens_fixed=args.min_tokens_fixed,
                surprise_center=args.surprise_center,
                surprise_scale=args.surprise_scale,
                device=args.emb_device,
            )

    all_summaries = []
    per_spec_valid: dict[str, dict[str, bool]] = {}

    for tag, policy, hist_budget, anchor_ratio, agg in parsed_specs:
        print(f"\n==================== SPEC: {tag} (policy={policy}, hist_budget={hist_budget}, anchor={anchor_ratio}, agg={agg}) ====================", flush=True)
        run_dir = args.out / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        results_path = run_dir / "results.jsonl"
        summary_path = run_dir / "summary.json"
        chunker = chunkers.get(policy)

        existing: dict[str, dict[str, Any]] = {}
        if args.resume and results_path.is_file():
            for line in results_path.open(encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["id"]] = rec
            if existing:
                print(f"[{tag}] Resuming with {len(existing)}/{len(entries)} already completed tasks.", flush=True)

        results = []
        passed = 0
        t_all = time.perf_counter()

        open_mode = "a" if (args.resume and existing) else "w"
        with results_path.open(open_mode, encoding="utf-8") as fout:
            for i, entry in enumerate(entries):
                if entry["id"] in existing:
                    res = existing[entry["id"]]
                    results.append(res)
                    if res["valid"]:
                        passed += 1
                    print(
                        f"[{tag}] [{i+1:2d}/{len(entries)}] {res['id']:30s} (RESUMED) "
                        f"valid={str(res['valid']):5s} peak_kv={res['peak_kv_tokens']:5d} segs={res['num_segments']:2d}",
                        flush=True,
                    )
                    continue
                torch.manual_seed(args.seed + i)
                torch.cuda.manual_seed_all(args.seed + i)
                try:
                    res = run_single_task(
                        engine=engine,
                        chunker=chunker,
                        entry=entry,
                        ground_truth=answers[entry["id"]],
                        category=args.category,
                        policy=policy,
                        hist_budget=hist_budget,
                        anchor_ratio=anchor_ratio,
                        agg=agg,
                        args=args,
                    )
                except torch.OutOfMemoryError as oom_err:
                    torch.cuda.empty_cache()
                    print(f"[{tag}] [WARN] OOM on {entry['id']}: {oom_err}", flush=True)
                    res = {
                        "id": entry["id"],
                        "domain": "+".join(sorted(entry["involved_classes"])),
                        "valid": False,
                        "error_type": "runtime:cuda_oom",
                        "error_message": str(oom_err)[:300],
                        "force_quit": True,
                        "num_turns": len(entry["question"]),
                        "num_llm_calls": 0,
                        "max_prompt_tokens": 0,
                        "peak_kv_tokens": 0,
                        "max_dyn_tokens": 0,
                        "total_compactions": 0,
                        "total_dropped_tokens": 0,
                        "num_segments": 0,
                        "total_gen_tokens": 0,
                        "mean_ttft_ms": 0.0,
                        "wall_sec": 0.0,
                        "step_metrics": [],
                        "cut_log": [],
                        "decoded_calls": [],
                    }
                results.append(res)
                if res["valid"]:
                    passed += 1
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                fout.flush()
                print(
                    f"[{tag}] [{i+1:2d}/{len(entries)}] {res['id']:30s} ({res['domain'][:18]:18s}) "
                    f"valid={str(res['valid']):5s} calls={res['num_llm_calls']:2d} "
                    f"peak_kv={res['peak_kv_tokens']:5d} comp={res['total_compactions']:2d} "
                    f"drop={res['total_dropped_tokens']:5d} segs={res['num_segments']:2d} "
                    f"t={res['wall_sec']:5.1f}s err={res['error_type']}",
                    flush=True,
                )

        total_sec = time.perf_counter() - t_all
        per_spec_valid[tag] = {r["id"]: r["valid"] for r in results}
        triggered = sum(1 for r in results if r["total_compactions"] > 0)
        summary = {
            "spec": tag,
            "category": args.category,
            "num_tasks": len(results),
            "stratified": args.stratified,
            "policy": policy,
            "hist_budget": hist_budget,
            "anchor_ratio": anchor_ratio,
            "agg": agg,
            "enable_thinking": args.enable_thinking,
            "accuracy": round(passed / max(1, len(results)), 4),
            "passed": passed,
            "triggered_tasks": triggered,
            "mean_peak_kv_tokens": round(sum(r["peak_kv_tokens"] for r in results) / max(1, len(results)), 1),
            "mean_compactions": round(sum(r["total_compactions"] for r in results) / max(1, len(results)), 2),
            "mean_dropped_tokens": round(sum(r["total_dropped_tokens"] for r in results) / max(1, len(results)), 1),
            "mean_num_segments": round(sum(r["num_segments"] for r in results) / max(1, len(results)), 2),
            "mean_ttft_ms": round(sum(r["mean_ttft_ms"] for r in results) / max(1, len(results)), 2),
            "total_wall_sec": round(total_sec, 1),
        }
        if "full" in per_spec_valid and tag != "full":
            fv = per_spec_valid["full"]
            mv = per_spec_valid[tag]
            summary["vs_full_both_pass"] = sum(1 for k in fv if fv[k] and mv[k])
            summary["vs_full_only_method"] = sum(1 for k in fv if (not fv[k]) and mv[k])
            summary["vs_full_only_full"] = sum(1 for k in fv if fv[k] and (not mv[k]))
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        all_summaries.append(summary)
        print(
            f"--- SUMMARY [{tag}]: acc={summary['accuracy']*100:.1f}% ({passed}/{len(results)}) "
            f"trig={triggered}/{len(results)} peak_kv={summary['mean_peak_kv_tokens']:.0f} "
            f"drop={summary['mean_dropped_tokens']:.0f} segs={summary['mean_num_segments']:.1f} wall={total_sec:.1f}s ---",
            flush=True,
        )

    (args.out / "comparison_summary.json").write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n==================== FINAL COMPARISON TABLE ====================", flush=True)
    for s in all_summaries:
        vs = ""
        if "vs_full_only_method" in s:
            vs = f" | vs_full(+{s['vs_full_only_method']}/-{s['vs_full_only_full']})"
        print(
            f"{s['spec']:28s} | acc={s['accuracy']*100:5.1f}% ({s['passed']:2d}/{s['num_tasks']:2d}) | "
            f"trig={s['triggered_tasks']:2d} | peak_kv={s['mean_peak_kv_tokens']:6.0f} | "
            f"drop={s['mean_dropped_tokens']:6.0f} | segs={s['mean_num_segments']:4.1f} | wall={s['total_wall_sec']:6.1f}s{vs}",
            flush=True,
        )


if __name__ == "__main__":
    main()
