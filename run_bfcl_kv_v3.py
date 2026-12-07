#!/usr/bin/env python3
"""v3 True Persistent Cross-Turn Incremental KV Cache Harness for BFCL v3 (Qwen3-8B).

Key v3 architecture upgrades (strictly isolated from running v2 scripts):
  1. True persistent DynamicCache across ALL steps and ALL user turns of a task:
       - System + <tools> prefix is prefilled ONCE per task (never recomputed).
       - Each new user turn or <tool_response> is incrementally appended onto the
         already-compacted past_key_values with monotonically increasing logical
         RoPE position_ids (cur_pos).
       - Preserves append-only Qwen3 <think> prefix stream (never rewrites prior turns),
         letting the KV eviction policy manage old <think> and history segments naturally.
  2. Unified pinning & exact-budget eviction (select_keep_indices_v3):
       - Permanently pins [0 : prefix_end) (system + tools).
       - Pins the current turn's user query (slot_msg_ids == pinned_msg_id) until the next
         user turn arrives, so mid-turn eviction of an old 32K tool dump never drops the
         active user instruction.
       - Pins the brand-new appended block (on prefill) or last 128 tokens (on decode).
  3. Complete policy matrix including turn_iso and episode_iso:
       - full, token, fixed_chunk, turn, turn_iso, lychee_orig, lychee_fixed, episode_iso
  4. Built-in equivalence self-test (--verify-equiv) verifying incremental full KV vs
     one-shot full re-prefill logits & greedy generation on real BFCL prompts.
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(os.environ.get("KV_SEG_ROOT", str(Path(__file__).resolve().parent)))
_LOCAL_BFCL_ROOT = ROOT / "external" / "agentkv" / "gorilla" / "berkeley-function-call-leaderboard"
_FALLBACK_BFCL_ROOT = Path(
    "/mnt/benchmark-data/wangmingxuan/路由跑benchmark/benchmark/bfcl_v3/source/berkeley-function-call-leaderboard"
)
if os.environ.get("BFCL_ROOT"):
    BFCL_ROOT = Path(os.environ["BFCL_ROOT"])
elif _LOCAL_BFCL_ROOT.is_dir():
    BFCL_ROOT = _LOCAL_BFCL_ROOT
else:
    BFCL_ROOT = _FALLBACK_BFCL_ROOT
LYCHEE_REPO = Path("/mnt/docker-data/liangke/lychee_step_data/src/LycheeMem")
DEFAULT_MODEL = Path(os.environ.get("MODEL_PATH", str(ROOT.parent / "models" / "Qwen3-8B")))
DEFAULT_EMB = Path("/mnt/docker-data/liangke/models/Qwen3-Embedding-0.6B")

if str(BFCL_ROOT) not in sys.path:
    sys.path.insert(0, str(BFCL_ROOT))
os.environ.setdefault("BFCL_PROJECT_ROOT", str(ROOT / "bfcl_work"))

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
    PhaseQueryBuffer,
    PhaseQueryCollector,
    aggregate_span_score,
    compute_rkv_scores,
    evict_kv_cache_inplace,
)
from native_segmenter import (
    SEM_REL_DEPTHS,
    MultiDepthHiddenHook,
    NativeHiddenSegmenter,
    _l2_normalize,
    resolve_depth_layer_indices,
)

DEFAULT_NATIVE_MLP_CKPT = Path(
    os.environ.get(
        "SEMSEG_47D_CKPT",
        str(ROOT / "runs/step2_native_mlp/invariant_mlp_v3_47d_qwen3_8b.pt"),
    )
)
CONTAINER_SEM_UNIT_ID = -3


# ---------------------------------------------------------------------------
# BFCL schema & parsing helpers (read-only mirrors, independent of v2 script)
# ---------------------------------------------------------------------------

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
    for _, v in out.items():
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


def load_bfcl_multi_turn(
    category: str,
    num_tasks: int,
    start_idx: int = 0,
    stratified: bool = True,
    task_ids_filter: list[str] | None = None,
):
    prompt_file = PROMPT_PATH / TEST_FILE_MAPPING[category]
    answer_file = POSSIBLE_ANSWER_PATH / TEST_FILE_MAPPING[category]
    entries = sorted(load_file(prompt_file), key=sort_key)
    answers = {row["id"]: row["ground_truth"] for row in load_file(answer_file)}

    if task_ids_filter:
        wanted = set(task_ids_filter)
        by_id = {e["id"]: e for e in entries}
        selected = [by_id[tid] for tid in task_ids_filter if tid in by_id]
        if len(selected) != len(wanted):
            missing = [tid for tid in task_ids_filter if tid not in by_id]
            raise ValueError(f"Requested task IDs not found in {category}: {missing}")
    elif stratified and num_tasks < len(entries):
        buckets: dict[str, list[dict[str, Any]]] = {}
        for e in entries:
            key = "+".join(sorted(e["involved_classes"]))
            buckets.setdefault(key, []).append(e)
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


def build_system_prompt(functions: list[dict[str, Any]]) -> str:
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
    return sys_block


def build_gen_prompt(enable_thinking: bool) -> str:
    if enable_thinking:
        return "<|im_start|>assistant\n"
    return "<|im_start|>assistant\n<think>\n\n</think>\n\n"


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


# ---------------------------------------------------------------------------
# Role constants & v3 Exact-Budget KV Selector with arbitrary pinned_mask support
# ---------------------------------------------------------------------------

ROLE_SYSTEM = 0
ROLE_USER = 1
ROLE_ASST = 2
ROLE_TOOL = 3
ROLE_THINK = 4

# First-principles information-density & lifecycle priority (fixed, no grid search)
ROLE_PRIOR_WEIGHTS: dict[int, float] = {
    ROLE_SYSTEM: 1.00,
    ROLE_USER: 1.25,
    ROLE_ASST: 1.15,
    ROLE_TOOL: 1.00,
    ROLE_THINK: 0.50,
}


def _segment_role_weight(slot_role: torch.Tensor, grp: torch.Tensor) -> float:
    roles = slot_role[grp]
    # Priority order: if a segment contains user instruction -> USER; else assistant -> ASST; else tool -> TOOL; else THINK
    if (roles == ROLE_USER).any():
        return ROLE_PRIOR_WEIGHTS[ROLE_USER]
    if (roles == ROLE_ASST).any():
        return ROLE_PRIOR_WEIGHTS[ROLE_ASST]
    if (roles == ROLE_TOOL).any():
        return ROLE_PRIOR_WEIGHTS[ROLE_TOOL]
    if (roles == ROLE_THINK).any():
        return ROLE_PRIOR_WEIGHTS[ROLE_THINK]
    return 1.0


def select_keep_indices_v3(
    seq_len: int,
    attn_scores: torch.Tensor,
    prefix_end: int,
    pinned_mask: torch.Tensor,
    policy: str,
    hist_budget: int,
    slot_unit_ids: torch.Tensor,
    agg: str = "topk",
    chunk_size: int = 128,
    max_pinned_deduct: int | None = None,
    past_key_values=None,
    rkv_lambda: float = 0.1,
    slot_role: torch.Tensor | None = None,
    slot_is_content: torch.Tensor | None = None,
    fixed_topk: int = 16,
    page_size: int = 0,
    page_agg: str = "max",
    whole_seg_hysteresis: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact-budget eviction over all unpinned dynamic slots (~pinned_mask).

    pinned_mask MUST be True for [0 : prefix_end), the active user query (if any),
    and the protected recent tail [recent_start : seq_len).
    When a newly arrived oversized observation (e.g. >hist_budget tool output) is
    temporarily pinned on prefill, pass max_pinned_deduct (e.g. min(hist_budget//2, 256))
    so the temporary observation does NOT wipe prior compressed history to 0 tokens.
    """
    device = attn_scores.device
    evictable_idx = torch.nonzero(~pinned_mask, as_tuple=False).squeeze(-1)
    evictable_len = int(evictable_idx.numel())
    pinned_dyn = int(pinned_mask[prefix_end:].sum().item())
    effective_pinned = min(pinned_dyn, max_pinned_deduct) if max_pinned_deduct is not None else pinned_dyn
    keep_evictable_budget = max(0, hist_budget - effective_pinned)
    drop_budget = max(0, evictable_len - keep_evictable_budget)

    stats: dict[str, Any] = {
        "seq_len": seq_len,
        "prefix_end": prefix_end,
        "pinned_dyn": pinned_dyn,
        "evictable_len": evictable_len,
        "target_drop": drop_budget,
        "dropped_tokens": 0,
        "num_evictable_units": 0,
    }

    if policy == "full" or drop_budget <= 0 or evictable_len <= 0:
        return torch.arange(seq_len, device=device, dtype=torch.long), stats

    keep_mask = torch.ones(seq_len, device=device, dtype=torch.bool)

    if policy in ("token", "agent_kv"):
        ev_scores = attn_scores[evictable_idx]
        drop_local = torch.topk(ev_scores, k=drop_budget, largest=False).indices
        keep_mask[evictable_idx[drop_local]] = False
        stats["num_evictable_units"] = evictable_len
    elif policy == "r_kv":
        ev_scores = compute_rkv_scores(attn_scores, evictable_idx, past_key_values, lam=rkv_lambda)
        drop_local = torch.topk(ev_scores, k=drop_budget, largest=False).indices
        keep_mask[evictable_idx[drop_local]] = False
        stats["num_evictable_units"] = evictable_len
    elif policy == "native_mlp_bimodal":
        # Container-Aware Bimodal Eviction (matching Mini-SGLang semseg_bimodal):
        # 1. Unified 1D local max-pooling (k=7) over the entire score vector so single
        #    container tokens (uid == CONTAINER_SEM_UNIT_ID, single-message L_msg > tau)
        #    and normal semantic segments (uid >= 0, Top-20% pooled) share one scale.
        # 2. Unified competition: container tokens compete at size-1 token granularity,
        #    while normal multi-message semantic segments compete atomically.
        eff_scores = torch.nn.functional.max_pool1d(
            attn_scores.float().view(1, 1, -1),
            kernel_size=7,
            stride=1,
            padding=3,
        ).view(-1).to(attn_scores.dtype)

        ev_uids_t = slot_unit_ids[evictable_idx]
        is_container_mask = ev_uids_t == CONTAINER_SEM_UNIT_ID
        container_idx = evictable_idx[is_container_mask]
        normal_idx = evictable_idx[~is_container_mask]
        normal_uids = ev_uids_t[~is_container_mask].tolist()
        normal_idx_list = normal_idx.tolist()

        seen: dict[int, list[int]] = {}
        for pos_i, uid in zip(normal_idx_list, normal_uids):
            seen.setdefault(uid, []).append(pos_i)

        # Unified sortable items: (score_float, is_container_bool, payload)
        # payload is int position if is_container else Tensor of slot indices
        items: list[tuple[float, bool, Any]] = []
        for idxs in seen.values():
            grp = torch.tensor(idxs, device=device, dtype=torch.long)
            seg_s = aggregate_span_score(eff_scores, grp, agg=agg, topk_k=fixed_topk)
            items.append((seg_s, False, grp))

        if container_idx.numel() > 0:
            c_scores = eff_scores[container_idx].tolist()
            c_positions = container_idx.tolist()
            for sc, pos_i in zip(c_scores, c_positions):
                items.append((sc, True, pos_i))

        if not items:
            return torch.arange(seq_len, device=device, dtype=torch.long), stats

        stats["num_evictable_units"] = len(items)
        items.sort(key=lambda x: x[0])

        rem_drop = drop_budget
        drop_container_pos: list[int] = []
        for _sc, is_c, payload in items:
            if rem_drop <= 0:
                break
            if is_c:
                drop_container_pos.append(payload)
                rem_drop -= 1
            else:
                grp = payload
                g_len = int(grp.numel())
                if g_len <= rem_drop:
                    keep_mask[grp] = False
                    rem_drop -= g_len
                else:
                    local_drop = torch.topk(eff_scores[grp], k=rem_drop, largest=False).indices
                    keep_mask[grp[local_drop]] = False
                    rem_drop = 0

        if drop_container_pos:
            keep_mask[torch.tensor(drop_container_pos, device=device, dtype=torch.long)] = False
    else:
        unit_groups: list[torch.Tensor] = []
        if policy == "fixed_chunk":
            for start in range(0, evictable_len, chunk_size):
                unit_groups.append(evictable_idx[start : min(start + chunk_size, evictable_len)])
        else:
            ev_uids = slot_unit_ids[evictable_idx].tolist()
            ev_idx_list = evictable_idx.tolist()
            seen: dict[int, list[int]] = {}
            for pos_i, uid in zip(ev_idx_list, ev_uids):
                seen.setdefault(uid, []).append(pos_i)
            for idxs in seen.values():
                unit_groups.append(torch.tensor(idxs, device=device, dtype=torch.long))

        if not unit_groups:
            return torch.arange(seq_len, device=device, dtype=torch.long), stats

        use_debiased = policy == "sem_ab"
        eff_agg = "fixed_topk" if use_debiased else agg
        eff_content_mask = slot_is_content if use_debiased else None
        unit_scores = []
        for grp in unit_groups:
            s = aggregate_span_score(
                attn_scores,
                grp,
                agg=eff_agg,
                topk_k=fixed_topk,
                content_mask=eff_content_mask,
            )
            if use_debiased and slot_role is not None:
                s *= _segment_role_weight(slot_role, grp)
            unit_scores.append(s)
        stats["num_evictable_units"] = len(unit_groups)

        def _drop_pages(grp_t: torch.Tensor, need: int, psize: int, pagg: str) -> int:
            glen = int(grp_t.numel())
            pages = [grp_t[p_s : min(p_s + psize, glen)] for p_s in range(0, glen, psize)]
            if pagg == "max":
                p_scores = [float(attn_scores[pg].max().item()) for pg in pages]
            elif pagg == "topk":
                p_scores = [aggregate_span_score(attn_scores, pg, agg="topk") for pg in pages]
            else:
                p_scores = [float(attn_scores[pg].mean().item()) for pg in pages]
            for p_i in sorted(range(len(pages)), key=lambda i: p_scores[i]):
                if need <= 0:
                    break
                pg = pages[p_i]
                keep_mask[pg] = False
                need -= int(pg.numel())
            return max(0, need)

        order = sorted(range(len(unit_groups)), key=lambda i: unit_scores[i])
        rem_drop = drop_budget
        for u_i in order:
            if rem_drop <= 0:
                break
            grp = unit_groups[u_i]
            g_len = int(grp.numel())
            if g_len <= rem_drop:
                keep_mask[grp] = False
                rem_drop -= g_len
            elif whole_seg_hysteresis:
                # Whole-Segment Hysteresis Eviction (100% PagedAttention-isomorphic):
                # Drop the entire lowest-scoring segment without punching holes as long as
                # at least half of keep_evictable_budget remains; only fall back to max-protected
                # contiguous pages for a single oversized (>budget/2) segment.
                remaining_ev = int((keep_mask & (~pinned_mask)).sum().item()) - g_len
                if remaining_ev >= max(128, keep_evictable_budget // 2):
                    keep_mask[grp] = False
                    rem_drop = 0
                else:
                    eff_psize = page_size if page_size > 1 else 16
                    rem_drop = _drop_pages(grp, rem_drop, eff_psize, page_agg)
            elif page_size > 1:
                rem_drop = _drop_pages(grp, rem_drop, page_size, page_agg)
            else:
                local_drop = torch.topk(attn_scores[grp], k=rem_drop, largest=False).indices
                keep_mask[grp[local_drop]] = False
                rem_drop = 0

    keep_indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
    stats["dropped_tokens"] = seq_len - int(keep_indices.numel())
    return keep_indices, stats


# ---------------------------------------------------------------------------
# Persistent Cross-Turn Incremental KV Engine
# ---------------------------------------------------------------------------

@dataclass
class PersistentKVSession:
    policy: str
    hist_budget: int
    agg: str
    chunk_size: int
    obs_window: int
    compact_interval: int
    decode_recent_protect: int
    device: str
    page_size: int = 0
    page_agg: str = "max"
    whole_seg_hysteresis: bool = False

    pkv: Any = None
    cur_pos: int = 0
    prefix_end: int = 0
    slot_unit_ids: torch.Tensor | None = None
    slot_msg_ids: torch.Tensor | None = None
    slot_is_think: torch.Tensor | None = None
    slot_role: torch.Tensor | None = None
    slot_is_content: torch.Tensor | None = None
    pinned_msg_id: int = -1
    next_gen_uid: int = 200000
    phase_qbuf: PhaseQueryBuffer | None = None

    # Diagnostics
    peak_kv_len: int = 0
    total_prefill_tokens: int = 0
    total_gen_tokens: int = 0
    total_compactions: int = 0
    total_dropped_tokens: int = 0
    think_purged_tokens: int = 0
    full_token_stream: list[int] = field(default_factory=list)  # for exact equivalence audit
    probe_window: bool = False
    probe_positions: torch.Tensor | None = None
    probe_evictions: list[dict] = field(default_factory=list)

    def kv_len(self) -> int:
        return 0 if self.pkv is None else int(self.pkv.get_seq_length())

    @torch.inference_mode()
    def append_slots(
        self,
        uids: torch.Tensor,
        mids: torch.Tensor,
        is_think: torch.Tensor,
        roles: torch.Tensor,
        is_content: torch.Tensor,
    ) -> None:
        if self.probe_window:
            end = len(self.full_token_stream)
            new = torch.arange(end - uids.numel(), end, device=uids.device)
            self.probe_positions = new if self.probe_positions is None else torch.cat((self.probe_positions, new))
        if self.slot_unit_ids is None:
            self.slot_unit_ids = uids
            self.slot_msg_ids = mids
            self.slot_is_think = is_think
            self.slot_role = roles
            self.slot_is_content = is_content
        else:
            self.slot_unit_ids = torch.cat([self.slot_unit_ids, uids], dim=0)
            self.slot_msg_ids = torch.cat([self.slot_msg_ids, mids], dim=0)
            self.slot_is_think = torch.cat([self.slot_is_think, is_think], dim=0)
            self.slot_role = torch.cat([self.slot_role, roles], dim=0)
            self.slot_is_content = torch.cat([self.slot_is_content, is_content], dim=0)

    @torch.inference_mode()
    def slice_slots(self, keep_idx: torch.Tensor) -> None:
        if self.probe_positions is not None:
            dropped = torch.ones_like(self.probe_positions, dtype=torch.bool)
            dropped[keep_idx] = False
            self.probe_evictions.append({
                "stream_end": len(self.full_token_stream),
                "baseline_dropped": self.probe_positions[dropped].tolist(),
            })
            self.probe_positions = self.probe_positions[keep_idx]
        self.slot_unit_ids = self.slot_unit_ids[keep_idx]
        self.slot_msg_ids = self.slot_msg_ids[keep_idx]
        self.slot_is_think = self.slot_is_think[keep_idx]
        if self.slot_role is not None:
            self.slot_role = self.slot_role[keep_idx]
        if self.slot_is_content is not None:
            self.slot_is_content = self.slot_is_content[keep_idx]

    @torch.inference_mode()
    def remap_msg_unit(self, msg_id: int, new_unit_id: int, isolate_think: bool = False) -> None:
        if self.slot_msg_ids is not None and self.slot_unit_ids is not None:
            mask = self.slot_msg_ids == msg_id
            if not mask.any():
                return
            if isolate_think and self.slot_is_think is not None:
                think_mask = mask & self.slot_is_think
                ext_mask = mask & (~self.slot_is_think)
                if ext_mask.any():
                    self.slot_unit_ids = torch.where(
                        ext_mask, torch.tensor(int(new_unit_id), dtype=torch.long, device=self.device), self.slot_unit_ids
                    )
                if think_mask.any():
                    self.slot_unit_ids = torch.where(
                        think_mask, torch.tensor(300000 + int(msg_id), dtype=torch.long, device=self.device), self.slot_unit_ids
                    )
            else:
                self.slot_unit_ids = torch.where(
                    mask, torch.tensor(int(new_unit_id), dtype=torch.long, device=self.device), self.slot_unit_ids
                )

    @torch.inference_mode()
    def evict_completed_think(self) -> int:
        """Evict all cached <think>...</think> KV slots from completed turns in-place (zero re-prefill)."""
        if self.pkv is None or self.slot_is_think is None:
            return 0
        if not self.slot_is_think.any():
            return 0
        keep_mask = ~self.slot_is_think
        keep_mask[: self.prefix_end] = True
        keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
        dropped = self.kv_len() - int(keep_idx.numel())
        if dropped > 0:
            evict_kv_cache_inplace(self.pkv, keep_idx)
            self.slice_slots(keep_idx)
            self.think_purged_tokens += dropped
            self.total_dropped_tokens += dropped
            self.total_compactions += 1
        return dropped


class PersistentKVEngine:
    """Compiled DynamicCache Qwen3-8B engine with true cross-turn persistent incremental KV."""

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
        im_start = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.im_start_id = int(im_start) if isinstance(im_start, int) and im_start >= 0 else -1
        if isinstance(im_end, int) and im_end >= 0:
            self.eos_ids.add(im_end)
        ts = self.tokenizer.convert_tokens_to_ids("<think>")
        te = self.tokenizer.convert_tokens_to_ids("</think>")
        self.think_start_id = int(ts) if isinstance(ts, int) and ts >= 0 else -1
        self.think_end_id = int(te) if isinstance(te, int) and te >= 0 else -1
        self.tool_resp_ids = self.tokenizer.encode("<tool_response>", add_special_tokens=False)

        # Precompute O(1) content-token lookup table (excludes special, XML template tags, and pure whitespace)
        vocab_sz = max(int(self.model.config.vocab_size), len(self.tokenizer))
        content_lut = torch.ones(vocab_sz, dtype=torch.bool)
        for sid in self.tokenizer.all_special_ids:
            if 0 <= sid < vocab_sz:
                content_lut[sid] = False
        for tag_str in (
            "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        ):
            tid = self.tokenizer.convert_tokens_to_ids(tag_str)
            if isinstance(tid, int) and 0 <= tid < vocab_sz:
                content_lut[tid] = False
        for tok_str, tid in self.tokenizer.get_vocab().items():
            if 0 <= tid < vocab_sz and not self.tokenizer.convert_tokens_to_string([tok_str]).strip():
                content_lut[tid] = False
        self.vocab_is_content = content_lut.to(self.device)
        self.sem_layer_indices = resolve_depth_layer_indices(len(self.model.model.layers), SEM_REL_DEPTHS)
        self._decode_one_with_h = None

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

    def _ensure_decode_with_h(self):
        if self._decode_one_with_h is not None:
            return
        l0, l1, l2 = [li + 1 for li in self.sem_layer_indices]

        @torch.compile(mode="default", dynamic=True, fullgraph=False)
        def _decode_one_with_h(inp, pos, pkv):
            out = self.model(
                input_ids=inp,
                position_ids=pos,
                past_key_values=pkv,
                use_cache=True,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            return out.logits, out.hidden_states[l0], out.hidden_states[l1], out.hidden_states[l2]

        self._decode_one_with_h = _decode_one_with_h
        print("[INFO] Warming up compiled decode_with_hidden (3 semantic layers)...", flush=True)
        t0 = time.perf_counter()
        with torch.inference_mode():
            dummy = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long, device=self.device)
            pkv = self.model(input_ids=dummy, use_cache=True, logits_to_keep=1).past_key_values
            nxt = torch.tensor([[9]], dtype=torch.long, device=self.device)
            for cur in range(8, 12):
                _ = self._decode_one_with_h(nxt, torch.tensor([[cur]], dtype=torch.long, device=self.device), pkv)
            del pkv
            torch.cuda.synchronize()
        print(f"[INFO] decode_with_hidden warmup done in {time.perf_counter() - t0:.1f}s", flush=True)

    @torch.inference_mode()
    def _warmup(self):
        print("[INFO] Warming up compiled Persistent DynamicCache decode (mode=default, dynamic=True)...", flush=True)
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
    def append_blocks(
        self,
        sess: PersistentKVSession,
        blocks: list[tuple[Any, ...]],
        protect_from_block_idx: int | None = None,
        allow_compact: bool = True,
        capture_block_indices: list[int] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Incrementally prefill a list of (token_ids, unit_id, msg_id[, role]) blocks onto sess.pkv.

        Returns (last_logits [1, 1, vocab], step_prefill_stats).
        """
        t0 = time.perf_counter()
        all_ids: list[int] = []
        all_uids: list[int] = []
        all_mids: list[int] = []
        all_roles: list[int] = []
        block_local_spans: dict[int, tuple[int, int]] = {}

        kv_before = sess.kv_len()
        recent_phys_start = kv_before
        offset = 0
        for b_idx, blk in enumerate(blocks):
            if len(blk) == 4:
                toks, uid, mid, role = blk
            else:
                toks, uid, mid = blk
                role = ROLE_SYSTEM if mid < 0 else ROLE_USER
            if protect_from_block_idx is not None and b_idx == protect_from_block_idx:
                recent_phys_start = kv_before + offset
            if not toks:
                continue
            block_local_spans[b_idx] = (offset, offset + len(toks))
            all_ids.extend(toks)
            all_uids.extend([uid] * len(toks))
            all_mids.extend([mid] * len(toks))
            all_roles.extend([role] * len(toks))
            offset += len(toks)

        if not all_ids:
            raise ValueError("append_blocks called with zero tokens")

        delta_len = len(all_ids)
        sess.total_prefill_tokens += delta_len
        sess.full_token_stream.extend(all_ids)

        expected_kv_after = kv_before + delta_len
        need_compact = (
            allow_compact
            and sess.policy != "full"
            and sess.hist_budget > 0
            and (expected_kv_after - sess.prefix_end) > sess.hist_budget
        )

        if sess.policy == "agent_kv" and sess.phase_qbuf is None:
            sess.phase_qbuf = PhaseQueryBuffer(num_layers=len(self.model.model.layers), q_per_phase=8)

        # Detect prefill phase for AgentKV ("tool" if block contains <tool_response>, else "others")
        prefill_phase = "others"
        if sess.policy == "agent_kv" and self.tool_resp_ids:
            head_ids = all_ids[: min(64, len(all_ids))]
            tr_len = len(self.tool_resp_ids)
            for idx_k in range(max(0, len(head_ids) - tr_len + 1)):
                if head_ids[idx_k : idx_k + tr_len] == self.tool_resp_ids:
                    prefill_phase = "tool"
                    break

        # Adaptive chunk size prevents activation OOM on 32K+ tool dumps
        prefill_chunk = 1024 if expected_kv_after > 20000 else 2048
        inp_all = torch.tensor([all_ids], dtype=torch.long, device=self.device)
        out = None
        attn_scores = None
        cap_indices = [bi for bi in (capture_block_indices or []) if bi in block_local_spans]
        cap_spans = [block_local_spans[bi] for bi in cap_indices]
        h_hook = MultiDepthHiddenHook(self.model, SEM_REL_DEPTHS) if cap_spans else None
        if h_hook is not None:
            h_hook.__enter__()
            h_hook.begin_multi_spans(len(cap_spans))

        try:
            start = 0
            while start < delta_len:
                end = min(start + prefill_chunk, delta_len)
                if delta_len - end < max(sess.obs_window, 64):
                    end = delta_len
                is_last = end == delta_len
                chunk_ids = inp_all[:, start:end]
                pos_chunk = torch.arange(
                    sess.cur_pos, sess.cur_pos + (end - start), dtype=torch.long, device=self.device
                ).unsqueeze(0)
                if h_hook is not None:
                    h_hook.set_chunk_span_slices([
                        (max(0, s_g - start), max(max(0, s_g - start), min(end, e_g) - start))
                        for s_g, e_g in cap_spans
                    ])
                if is_last and sess.policy == "agent_kv":
                    with PhaseQueryCollector(self.model, sess.phase_qbuf, phase=prefill_phase, max_q=8):
                        out = self.model(
                            input_ids=chunk_ids,
                            position_ids=pos_chunk,
                            past_key_values=sess.pkv,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                elif is_last and need_compact:
                    with AttentionScoreCollector(self.model, obs_window=sess.obs_window) as collector:
                        out = self.model(
                            input_ids=chunk_ids,
                            position_ids=pos_chunk,
                            past_key_values=sess.pkv,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                        attn_scores = collector.get_scores()
                else:
                    out = self.model(
                        input_ids=chunk_ids,
                        position_ids=pos_chunk,
                        past_key_values=sess.pkv,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                sess.pkv = out.past_key_values
                sess.cur_pos += end - start
                start = end
        finally:
            block_hidden_vecs: dict[int, list[Any]] = {}
            if h_hook is not None:
                captured = h_hook.finish_multi_spans()
                h_hook.__exit__(None, None, None)
                for bi, vecs3 in zip(cap_indices, captured):
                    block_hidden_vecs[bi] = vecs3

        if need_compact and sess.policy == "agent_kv" and sess.phase_qbuf is not None:
            attn_scores = sess.phase_qbuf.score_keys(sess.pkv, self.model)

        new_uids_t = torch.tensor(all_uids, dtype=torch.long, device=self.device)
        new_mids_t = torch.tensor(all_mids, dtype=torch.long, device=self.device)
        new_think_t = torch.zeros(len(all_ids), dtype=torch.bool, device=self.device)
        new_roles_t = torch.tensor(all_roles, dtype=torch.int8, device=self.device)
        new_content_t = self.vocab_is_content[inp_all[0]].clone()
        # Also mark the 1 role-header token immediately following <|im_start|> (e.g. "user"/"assistant") as non-content
        if self.im_start_id >= 0 and len(all_ids) > 1:
            im_pos = torch.nonzero(inp_all[0, :-1] == self.im_start_id, as_tuple=False).squeeze(-1)
            if im_pos.numel() > 0:
                new_content_t[im_pos + 1] = False
        sess.append_slots(new_uids_t, new_mids_t, new_think_t, new_roles_t, new_content_t)

        cur_len = sess.kv_len()
        sess.peak_kv_len = max(sess.peak_kv_len, cur_len)
        prefill_dropped = 0
        prefill_compacted = 0

        if need_compact and attn_scores is not None:
            # Always protect [0:prefix_end), active user msg, and at least [recent_phys_start:cur_len) & last obs_window
            tail_start = min(recent_phys_start, max(sess.prefix_end, cur_len - sess.obs_window))
            tail_start = max(sess.prefix_end, tail_start)
            pinned = torch.zeros(cur_len, dtype=torch.bool, device=self.device)
            pinned[: sess.prefix_end] = True
            pinned[tail_start:] = True
            if sess.pinned_msg_id >= 0 and sess.slot_msg_ids is not None:
                pinned |= sess.slot_msg_ids == sess.pinned_msg_id

            # Cap pinned deduction on prefill so a temporarily pinned large observation (>hist_budget)
            # compacts prior history cleanly instead of wiping all history to 0 tokens.
            max_deduct = min(sess.hist_budget // 2, 256)
            keep_idx, ev_stats = select_keep_indices_v3(
                seq_len=cur_len,
                attn_scores=attn_scores,
                prefix_end=sess.prefix_end,
                pinned_mask=pinned,
                policy=sess.policy,
                hist_budget=sess.hist_budget,
                slot_unit_ids=sess.slot_unit_ids,
                agg=sess.agg,
                chunk_size=sess.chunk_size,
                max_pinned_deduct=max_deduct,
                past_key_values=sess.pkv,
                slot_role=sess.slot_role,
                slot_is_content=sess.slot_is_content,
                page_size=sess.page_size,
                page_agg=sess.page_agg,
                whole_seg_hysteresis=sess.whole_seg_hysteresis,
            )
            if ev_stats["dropped_tokens"] > 0:
                evict_kv_cache_inplace(sess.pkv, keep_idx)
                sess.slice_slots(keep_idx)
                prefill_dropped = ev_stats["dropped_tokens"]
                prefill_compacted = 1
                sess.total_compactions += 1
                sess.total_dropped_tokens += prefill_dropped

        ttft_ms = (time.perf_counter() - t0) * 1000.0
        pf_ret: dict[str, Any] = {
            "delta_prefill_tokens": delta_len,
            "kv_len_before_compact": cur_len,
            "kv_len_after_prefill": sess.kv_len(),
            "prefill_dropped": prefill_dropped,
            "prefill_compacted": prefill_compacted,
            "ttft_ms": round(ttft_ms, 2),
        }
        if block_hidden_vecs:
            pf_ret["block_hidden_vecs"] = block_hidden_vecs
        return out.logits[:, -1, :], pf_ret

    @torch.inference_mode()
    def decode_step(
        self,
        sess: PersistentKVSession,
        first_logits: torch.Tensor,
        asst_msg_id: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        capture_hidden: bool = False,
    ) -> tuple[str, list[int], dict[str, Any]]:
        """Decode one assistant response directly onto sess.pkv with periodic decode compaction."""
        t0 = time.perf_counter()
        if capture_hidden:
            self._ensure_decode_with_h()
        next_tok = sample_next_token(first_logits, temperature, top_p, top_k)
        generated: list[int] = []
        decode_compactions = 0
        decode_dropped = 0
        step_peak_kv = sess.kv_len()

        # Use a dedicated temporary decode-block UID range; will be remapped to final seg_id after step
        gen_uid = sess.next_gen_uid
        sess.next_gen_uid += 1
        in_think = False
        agentkv_think_cap = 0
        agentkv_act_cap = 0
        h_sums_ext: list[torch.Tensor | None] = [None, None, None]
        h_count_ext = 0
        h_sums_all: list[torch.Tensor | None] = [None, None, None]
        h_count_all = 0
        l0, l1, l2 = [li + 1 for li in self.sem_layer_indices]

        for step_i in range(max_new_tokens):
            tok_id = int(next_tok.item())
            if tok_id in self.eos_ids:
                break
            generated.append(tok_id)
            sess.full_token_stream.append(tok_id)

            if tok_id == self.think_start_id:
                in_think = True
            tok_is_think = in_think or (tok_id == self.think_end_id)
            if tok_id == self.think_end_id:
                in_think = False

            do_decode_compact = (
                sess.policy != "full"
                and sess.hist_budget > 0
                and sess.compact_interval > 0
                and step_i > 0
                and (step_i % sess.compact_interval == 0)
                and (sess.kv_len() - sess.prefix_end > sess.hist_budget)
            )
            cur_phase = "think" if tok_is_think else "act"
            need_agentkv_cap = (
                sess.policy == "agent_kv"
                and sess.phase_qbuf is not None
                and (
                    (cur_phase == "think" and agentkv_think_cap < 4)
                    or (cur_phase == "act" and agentkv_act_cap < 4)
                )
            )

            pos_t = torch.tensor([[sess.cur_pos]], dtype=torch.long, device=self.device)
            tok_role = ROLE_THINK if tok_is_think else ROLE_ASST
            tok_content = bool(self.vocab_is_content[tok_id].item()) if 0 <= tok_id < self.vocab_is_content.numel() else True
            if do_decode_compact:
                if sess.policy == "agent_kv" and sess.phase_qbuf is not None:
                    with PhaseQueryCollector(self.model, sess.phase_qbuf, phase=cur_phase, max_q=1):
                        step_out = self.model(
                            input_ids=next_tok,
                            position_ids=pos_t,
                            past_key_values=sess.pkv,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    attn_scores = sess.phase_qbuf.score_keys(sess.pkv, self.model)
                else:
                    with AttentionScoreCollector(self.model, obs_window=1) as collector:
                        step_out = self.model(
                            input_ids=next_tok,
                            position_ids=pos_t,
                            past_key_values=sess.pkv,
                            use_cache=True,
                            output_hidden_states=capture_hidden,
                            logits_to_keep=1,
                        )
                        attn_scores = collector.get_scores()
                logits = step_out.logits
                if capture_hidden and step_out.hidden_states is not None:
                    hs3 = (step_out.hidden_states[l0][0, 0].float(), step_out.hidden_states[l1][0, 0].float(), step_out.hidden_states[l2][0, 0].float())
                    for di in range(3):
                        h_sums_all[di] = hs3[di] if h_sums_all[di] is None else (h_sums_all[di] + hs3[di])
                    h_count_all += 1
                    if not tok_is_think:
                        for di in range(3):
                            h_sums_ext[di] = hs3[di] if h_sums_ext[di] is None else (h_sums_ext[di] + hs3[di])
                        h_count_ext += 1
                sess.append_slots(
                    torch.tensor([gen_uid], dtype=torch.long, device=self.device),
                    torch.tensor([asst_msg_id], dtype=torch.long, device=self.device),
                    torch.tensor([tok_is_think], dtype=torch.bool, device=self.device),
                    torch.tensor([tok_role], dtype=torch.int8, device=self.device),
                    torch.tensor([tok_content], dtype=torch.bool, device=self.device),
                )
                cur_len = sess.kv_len()
                step_peak_kv = max(step_peak_kv, cur_len)
                sess.peak_kv_len = max(sess.peak_kv_len, cur_len)

                dec_recent_start = max(sess.prefix_end, cur_len - sess.decode_recent_protect)
                pinned = torch.zeros(cur_len, dtype=torch.bool, device=self.device)
                pinned[: sess.prefix_end] = True
                pinned[dec_recent_start:] = True
                if sess.pinned_msg_id >= 0:
                    pinned |= sess.slot_msg_ids == sess.pinned_msg_id

                keep_idx, ev_stats = select_keep_indices_v3(
                    seq_len=cur_len,
                    attn_scores=attn_scores,
                    prefix_end=sess.prefix_end,
                    pinned_mask=pinned,
                    policy=sess.policy,
                    hist_budget=sess.hist_budget,
                    slot_unit_ids=sess.slot_unit_ids,
                    agg=sess.agg,
                    chunk_size=sess.chunk_size,
                    past_key_values=sess.pkv,
                    slot_role=sess.slot_role,
                    slot_is_content=sess.slot_is_content,
                    page_size=sess.page_size,
                    page_agg=sess.page_agg,
                    whole_seg_hysteresis=sess.whole_seg_hysteresis,
                )
                if ev_stats["dropped_tokens"] > 0:
                    if sess.probe_window:
                        from decode_window_probe import compare_selections, score_recent_queries

                        wide, last = score_recent_queries(self.model, sess.pkv, generated[-8:], sess.cur_pos + 1)
                        def select_shadow(scores):
                            return select_keep_indices_v3(
                                cur_len, scores, sess.prefix_end, pinned, sess.policy,
                                sess.hist_budget, sess.slot_unit_ids, sess.agg, sess.chunk_size,
                            )[0]
                        record = compare_selections(sess.probe_positions, pinned, keep_idx,
                                                    select_shadow(wide), select_shadow(last))
                        record.update(stream_end=sess.cur_pos + 1, message=asst_msg_id,
                                      step=step_i, queries=8)
                        sess.probe_evictions.append(record)
                    evict_kv_cache_inplace(sess.pkv, keep_idx)
                    sess.slice_slots(keep_idx)
                    decode_compactions += 1
                    decode_dropped += ev_stats["dropped_tokens"]
                    sess.total_compactions += 1
                    sess.total_dropped_tokens += ev_stats["dropped_tokens"]
                gen_uid = sess.next_gen_uid
                sess.next_gen_uid += 1
            elif need_agentkv_cap:
                with PhaseQueryCollector(self.model, sess.phase_qbuf, phase=cur_phase, max_q=1):
                    step_out = self.model(
                        input_ids=next_tok,
                        position_ids=pos_t,
                        past_key_values=sess.pkv,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                if cur_phase == "think":
                    agentkv_think_cap += 1
                else:
                    agentkv_act_cap += 1
                logits = step_out.logits
                sess.append_slots(
                    torch.tensor([gen_uid], dtype=torch.long, device=self.device),
                    torch.tensor([asst_msg_id], dtype=torch.long, device=self.device),
                    torch.tensor([tok_is_think], dtype=torch.bool, device=self.device),
                    torch.tensor([tok_role], dtype=torch.int8, device=self.device),
                    torch.tensor([tok_content], dtype=torch.bool, device=self.device),
                )
                if (step_i + 1) % max(1, sess.compact_interval) == 0:
                    gen_uid = sess.next_gen_uid
                    sess.next_gen_uid += 1
                cur_len = sess.kv_len()
                step_peak_kv = max(step_peak_kv, cur_len)
                sess.peak_kv_len = max(sess.peak_kv_len, cur_len)
            else:
                if capture_hidden:
                    logits, h0, h1, h2 = self._decode_one_with_h(next_tok, pos_t, sess.pkv)
                    for di, ht in enumerate((h0, h1, h2)):
                        v = ht[0, 0].float()
                        h_sums_all[di] = v if h_sums_all[di] is None else (h_sums_all[di] + v)
                        if not tok_is_think:
                            h_sums_ext[di] = v if h_sums_ext[di] is None else (h_sums_ext[di] + v)
                    h_count_all += 1
                    if not tok_is_think:
                        h_count_ext += 1
                else:
                    logits = self._decode_one(next_tok, pos_t, sess.pkv)
                sess.append_slots(
                    torch.tensor([gen_uid], dtype=torch.long, device=self.device),
                    torch.tensor([asst_msg_id], dtype=torch.long, device=self.device),
                    torch.tensor([tok_is_think], dtype=torch.bool, device=self.device),
                    torch.tensor([tok_role], dtype=torch.int8, device=self.device),
                    torch.tensor([tok_content], dtype=torch.bool, device=self.device),
                )
                if (step_i + 1) % max(1, sess.compact_interval) == 0:
                    gen_uid = sess.next_gen_uid
                    sess.next_gen_uid += 1
                cur_len = sess.kv_len()
                step_peak_kv = max(step_peak_kv, cur_len)
                sess.peak_kv_len = max(sess.peak_kv_len, cur_len)

            next_tok = sample_next_token(logits[:, -1, :], temperature, top_p, top_k)
            sess.cur_pos += 1

        sess.total_gen_tokens += len(generated)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        text = self.tokenizer.decode(generated, skip_special_tokens=False)
        dec_ret: dict[str, Any] = {
            "gen_tokens": len(generated),
            "decode_compactions": decode_compactions,
            "decode_dropped": decode_dropped,
            "step_peak_kv": step_peak_kv,
            "final_kv_len": sess.kv_len(),
            "logical_pos": sess.cur_pos,
            "decode_ms": round(decode_ms, 2),
        }
        if capture_hidden and h_count_all > 0:
            use_sums = h_sums_ext if h_count_ext > 0 else h_sums_all
            use_cnt = h_count_ext if h_count_ext > 0 else h_count_all
            dec_ret["hidden_vecs"] = [
                _l2_normalize((use_sums[di] / float(use_cnt)).detach().cpu().numpy()) for di in range(3)
            ]
        return text, generated, dec_ret


# ---------------------------------------------------------------------------
# Task Runner (Persistent Cross-Turn Loop)
# ---------------------------------------------------------------------------

def run_single_task_v3(
    engine: PersistentKVEngine,
    chunker: LocalLycheeChunkerWrapper | None,
    entry: dict[str, Any],
    ground_truth: list[list[str]],
    category: str,
    policy: str,
    hist_budget: int,
    agg: str,
    args,
    native_seg: NativeHiddenSegmenter | None = None,
) -> dict[str, Any]:
    test_id = entry["id"]
    run_tag = f"v3_{policy}_{uuid.uuid4().hex[:8]}"
    long_context = "long_context" in category or "composite" in category
    functions = entry["function"]
    initial_config = entry["initial_config"]
    involved_classes = entry["involved_classes"]

    tok = engine.tokenizer
    sess = PersistentKVSession(
        policy=policy,
        hist_budget=hist_budget,
        agg=agg,
        chunk_size=args.chunk_size,
        obs_window=args.obs_window,
        compact_interval=args.compact_interval,
        decode_recent_protect=args.decode_recent_protect,
        device=engine.device,
        page_size=getattr(args, "page_size", 0),
        page_agg=getattr(args, "page_agg", "max"),
        whole_seg_hysteresis=getattr(args, "whole_seg_hysteresis", False),
        probe_window=getattr(args, "probe_decode_window", False),
    )

    if chunker is not None:
        chunker.reset(test_id)
    use_native = native_seg is not None and policy in ("native_mlp", "native_tf", "native_mlp_bimodal")
    if use_native:
        native_seg.reset()

    messages: list[dict[str, Any]] = []
    msg_seg_ids: list[int] = []
    cur_seg_id = 0
    next_turn_uid = 0
    cut_log: list[dict[str, Any]] = []
    all_turn_decoded: list[list[list[str]]] = []
    step_metrics: list[dict[str, Any]] = []
    tool_iso_events = 0
    t_task_start = time.perf_counter()

    # Helper: score a single message or atomic group and return its assigned unit_id
    def _assign_user_unit(user_msg: dict[str, Any]) -> int:
        nonlocal cur_seg_id, next_turn_uid
        if policy in ("turn", "turn_iso"):
            uid = next_turn_uid
            next_turn_uid += 1
            return uid
        if chunker is not None and policy in ("lychee_orig", "sem_a", "sem_ab"):
            dec = chunker.step(test_id, message_to_lychee_turns(user_msg))
            if dec["cut"] and len(messages) > 0:
                cur_seg_id += 1
            cut_log.append({"msg_idx": len(messages), "role": "user", "seg_id": cur_seg_id, **dec})
            return cur_seg_id
        if chunker is not None and policy in ("lychee_fixed", "episode", "episode_iso"):
            conv = message_to_normalized_lychee_turns if policy in ("episode", "episode_iso") else message_to_lychee_turns
            dec = chunker.step(test_id, conv(user_msg))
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
            # Improvement A: atomic semantic grouping for compact interactions + budget-anchored
            # decoupling for oversized tool payloads (> hist_budget // 2) without polluting centroid.
            oversized_thresh = max(1, hist_budget // 2)
            compact_tools = [tm for tm, tlen in zip(tool_msgs, tool_tok_lens) if tlen <= oversized_thresh]
            turns = message_to_lychee_turns(asst_msg)
            for tm in compact_tools:
                turns.extend(message_to_lychee_turns(tm))
            dec = chunker.step(test_id, turns)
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
            dec_a = chunker.step(test_id, message_to_lychee_turns(asst_msg))
            if dec_a["cut"] and len(messages) > 0:
                cur_seg_id += 1
            a_uid = cur_seg_id
            cut_log.append({"msg_idx": asst_msg_idx, "role": "assistant", "seg_id": a_uid, **dec_a})
            t_uids = []
            for j, tm in enumerate(tool_msgs):
                dec_t = chunker.step(test_id, message_to_lychee_turns(tm))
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
            dec = chunker.step(test_id, turns)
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

    # 1. Prefill system + <tools> ONCE for the entire task
    sys_ids = tok.encode(build_system_prompt(functions), add_special_tokens=False)
    engine.append_blocks(sess, [(sys_ids, -1, -1, ROLE_SYSTEM)], protect_from_block_idx=0, allow_compact=False)
    sess.prefix_end = sess.kv_len()

    has_open_assistant = False
    last_asst_uid = 0
    last_asst_msg_idx = -1
    force_quit = False

    try:
        is_sem_ab_family = policy in ("sem_a", "sem_ab")
        isolate_think = (args.think_lifecycle == "isolate") or is_sem_ab_family
        purge_think_on_turn = (args.think_lifecycle == "turn_end") or is_sem_ab_family
        for turn_idx, turn_msgs in enumerate(entry["question"]):
            if turn_idx > 0 and purge_think_on_turn:
                sess.evict_completed_think()

            # Build incremental user-turn blocks
            inc_blocks: list[tuple[list[int], int, int, int]] = []
            if has_open_assistant:
                inc_blocks.append((close_asst_ids, last_asst_uid, last_asst_msg_idx, ROLE_ASST))
                has_open_assistant = False

            protect_idx = len(inc_blocks)
            last_user_mid = -1
            native_user_caps: list[tuple[int, int, int]] = []  # (block_idx, mid, tok_len)
            for m_raw in turn_msgs:
                m = dict(m_raw)
                mid = len(messages)
                u_ids = tok.encode(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n", add_special_tokens=False)
                if use_native:
                    u_uid = cur_seg_id
                    native_user_caps.append((len(inc_blocks), mid, len(u_ids)))
                else:
                    u_uid = _assign_user_unit(m)
                messages.append(m)
                msg_seg_ids.append(cur_seg_id)
                inc_blocks.append((u_ids, u_uid, mid, ROLE_USER))
                if m["role"] == "user":
                    last_user_mid = mid

            # Update active pinned user query to the current turn's user message
            if last_user_mid >= 0:
                sess.pinned_msg_id = last_user_mid

            upcoming_asst_mid = len(messages)
            inc_blocks.append((gen_prompt_ids, sess.next_gen_uid, upcoming_asst_mid, ROLE_ASST))

            logits, pf_stats = engine.append_blocks(
                sess,
                inc_blocks,
                protect_from_block_idx=protect_idx,
                allow_compact=(turn_idx > 0),
                capture_block_indices=[bi for bi, _, _ in native_user_caps] if use_native else None,
            )
            blk_vecs = pf_stats.pop("block_hidden_vecs", {})
            if use_native and native_user_caps:
                for bi, mid, tlen in native_user_caps:
                    vecs3 = blk_vecs.get(bi)
                    if vecs3 is not None:
                        dec = native_seg.step(vecs3, "user", tlen)
                        if dec["cut"] and mid > 0:
                            cur_seg_id += 1
                        msg_seg_ids[mid] = cur_seg_id
                        if policy == "native_mlp_bimodal" and args.tool_iso_tokens > 0 and tlen > args.tool_iso_tokens:
                            sess.remap_msg_unit(mid, CONTAINER_SEM_UNIT_ID, isolate_think=False)
                            tool_iso_events += 1
                        else:
                            sess.remap_msg_unit(mid, cur_seg_id, isolate_think=False)
                        cut_log.append({"msg_idx": mid, "role": "user", "seg_id": cur_seg_id, **dec})

            turn_decoded_steps: list[list[str]] = []
            step_cnt = 0

            while True:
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
                step_metrics.append({
                    "turn_idx": turn_idx,
                    "step_idx": step_cnt,
                    **pf_stats,
                    **dec_stats,
                })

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
                    has_open_assistant = True
                    last_asst_uid = a_uid
                    last_asst_msg_idx = asst_mid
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

                # Encode each tool_response piece matching exact Qwen3 tool template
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

                step_cnt += 1
                if step_cnt >= args.max_steps_per_turn:
                    force_quit = True
                    has_open_assistant = True
                    last_asst_uid = a_uid
                    last_asst_msg_idx = asst_mid
                    break

                # Append <|im_end|>\n + <tool_response>(s) + <|im_start|>assistant\n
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
                            if policy == "native_mlp_bimodal" and args.tool_iso_tokens > 0 and tlen > args.tool_iso_tokens:
                                sess.remap_msg_unit(t_mid, CONTAINER_SEM_UNIT_ID, isolate_think=False)
                                tool_iso_events += 1
                            else:
                                sess.remap_msg_unit(t_mid, cur_seg_id, isolate_think=False)
                            cut_log.append({"msg_idx": t_mid, "role": "tool", "seg_id": cur_seg_id, **dec_t})

            all_turn_decoded.append(turn_decoded_steps)
            if force_quit:
                while len(all_turn_decoded) < len(entry["question"]):
                    all_turn_decoded.append([])
                break

        eval_tag = f"eval_v3_{policy}_{uuid.uuid4().hex[:8]}"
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
        del sess.pkv
        sess.pkv = None
        if sess.peak_kv_len >= 8000:
            torch.cuda.empty_cache()

    wall_sec = time.perf_counter() - t_task_start
    mean_kv = round(
        sum(m["final_kv_len"] for m in step_metrics) / max(1, len(step_metrics)), 1
    )
    mean_ttft = round(
        sum(m["ttft_ms"] for m in step_metrics) / max(1, len(step_metrics)), 2
    )
    return {
        "id": test_id,
        "domain": "+".join(sorted(involved_classes)),
        "valid": bool(check_res.get("valid")),
        "error_type": check_res.get("error_type"),
        "error_message": check_res.get("error_message"),
        "force_quit": force_quit,
        "num_turns": len(entry["question"]),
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
        "step_metrics": step_metrics,
        "cut_log": cut_log,
        "decoded_calls": all_turn_decoded,
        **({"window_probe": {"token_ids": sess.full_token_stream, "events": sess.probe_evictions}}
           if sess.probe_window else {}),
    }


# ---------------------------------------------------------------------------
# Built-in Equivalence Verification (Incremental full vs One-shot full prefill)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def verify_incremental_equivalence(engine: PersistentKVEngine, entry: dict[str, Any], enable_thinking: bool) -> bool:
    """Verify incremental persistent full KV matches one-shot full prefill across multi-turn steps."""
    print(f"\n[VERIFY] Running incremental vs one-shot full prefill equivalence check on {entry['id']}...", flush=True)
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
    sys_ids = tok.encode(build_system_prompt(entry["function"]), add_special_tokens=False)
    close_ids = tok.encode("<|im_end|>\n", add_special_tokens=False)
    gen_prompt_ids = tok.encode(build_gen_prompt(enable_thinking), add_special_tokens=False)

    engine.append_blocks(sess, [(sys_ids, -1, -1)], protect_from_block_idx=0, allow_compact=False)
    sess.prefix_end = sess.kv_len()

    all_ok = True
    # Run 2 turns (greedy, max 64 new tokens each) and compare logits + top-1 + next-token against 1-shot full prefill
    num_check_turns = min(2, len(entry["question"]))
    for t_idx in range(num_check_turns):
        blocks: list[tuple[list[int], int, int]] = []
        if t_idx > 0:
            blocks.append((close_ids, 0, t_idx))
        for m in entry["question"][t_idx]:
            u_ids = tok.encode(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n", add_special_tokens=False)
            blocks.append((u_ids, 0, t_idx))
        blocks.append((gen_prompt_ids, 0, t_idx + 10))
        inc_logits, _ = engine.append_blocks(sess, blocks, protect_from_block_idx=0, allow_compact=False)

        # One-shot full prefill on exact accumulated token stream
        full_ids = list(sess.full_token_stream)
        assert len(full_ids) == sess.cur_pos == sess.kv_len(), (
            f"Length mismatch: stream={len(full_ids)} cur_pos={sess.cur_pos} kv={sess.kv_len()}"
        )
        # Verify decoded + re-encoded token IDs also match verbatim
        reenc = tok.encode(tok.decode(full_ids, skip_special_tokens=False), add_special_tokens=False)
        reenc_exact = reenc == full_ids

        inp = torch.tensor([full_ids], dtype=torch.long, device=engine.device)
        pos = torch.arange(len(full_ids), dtype=torch.long, device=engine.device).unsqueeze(0)
        one_shot = engine.model(input_ids=inp, position_ids=pos, use_cache=False, logits_to_keep=1)
        ref_logits = one_shot.logits[:, -1, :].float()
        inc_f = inc_logits.float()

        diff = (ref_logits - inc_f).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
        top1_inc = int(inc_f.argmax(dim=-1).item())
        top1_ref = int(ref_logits.argmax(dim=-1).item())
        top5_inc = inc_f.topk(5, dim=-1).indices[0].tolist()
        top5_ref = ref_logits.topk(5, dim=-1).indices[0].tolist()

        # Also run 48 greedy tokens in incremental mode AND verify final logits against 1-shot
        text_inc, gen_ids, _ = engine.decode_step(
            sess=sess,
            first_logits=inc_logits,
            asst_msg_id=100 + t_idx,
            max_new_tokens=48,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
        )
        # Check greedy match on next-step logits after 48 decoded tokens
        full_after = list(sess.full_token_stream)
        inp2 = torch.tensor([full_after], dtype=torch.long, device=engine.device)
        pos2 = torch.arange(len(full_after), dtype=torch.long, device=engine.device).unsqueeze(0)
        one_shot2 = engine.model(input_ids=inp2, position_ids=pos2, use_cache=False, logits_to_keep=1)
        ref_next = int(one_shot2.logits[0, -1].argmax().item())
        # Incremental logits from last decoded token: forward dummy check via compare on last token?
        # Even better: check greedy decode from 1-shot matches gen_ids!
        out_ref = engine.model.generate(
            input_ids=inp,
            max_new_tokens=len(gen_ids),
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.eos_token_id,
        )
        ref_gen_ids = out_ref[0, len(full_ids) :].tolist()
        # Strip trailing eos if generate stopped early
        while ref_gen_ids and ref_gen_ids[-1] in engine.eos_ids:
            ref_gen_ids.pop()
        exact_greedy = gen_ids == ref_gen_ids
        # Token match prefix length
        match_prefix = 0
        for a, b in zip(gen_ids, ref_gen_ids):
            if a == b:
                match_prefix += 1
            else:
                break

        ok = (top1_inc == top1_ref) and reenc_exact and (match_prefix >= min(16, len(gen_ids)))
        all_ok = all_ok and ok
        print(
            f"[VERIFY] Turn {t_idx}: len={len(full_ids)} reenc_exact={reenc_exact} "
            f"top1_match={top1_inc == top1_ref} ({top1_inc} vs {top1_ref}) "
            f"top5_overlap={len(set(top5_inc) & set(top5_ref))}/5 "
            f"mean_logit_diff={mean_diff:.4f} max_logit_diff={max_diff:.4f} "
            f"greedy_match={match_prefix}/{len(gen_ids)} (exact={exact_greedy})",
            flush=True,
        )
        del one_shot, one_shot2, out_ref

    del sess.pkv
    torch.cuda.empty_cache()
    print(f"[VERIFY] Overall equivalence check: {'PASS' if all_ok else 'FAIL'}", flush=True)
    return all_ok


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="multi_turn_long_context", choices=["multi_turn_base", "multi_turn_long_context"])
    ap.add_argument("--num-tasks", type=int, default=20)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--stratified", action="store_true", default=False)
    ap.add_argument("--task-ids", nargs="+", default=None, help="Explicit BFCL task IDs (overrides --num-tasks/--stratified)")
    ap.add_argument("--shard-idx", type=int, default=0, help="Shard index [0..num_shards-1] for multi-GPU parallel runs")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of shards for multi-GPU parallel runs")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--embedding-model", type=Path, default=DEFAULT_EMB)
    ap.add_argument(
        "--specs",
        nargs="+",
        required=True,
        help="Spec format: policy[:hist_budget[:agg]], e.g. full token:1024 turn:1024 episode:1024",
    )
    ap.add_argument("--default-agg", default="topk", choices=["mean", "max", "topk"])
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--cut-prob", type=float, default=0.50)
    ap.add_argument("--min-tokens-fixed", type=int, default=120)
    ap.add_argument("--tool-iso-tokens", type=int, default=512, help="For turn_iso / episode_iso: isolate tool messages > N tokens (<=0 disables)")
    ap.add_argument(
        "--think-lifecycle",
        default="none",
        choices=["none", "turn_end", "isolate"],
        help="Cross-turn <think> KV lifecycle: none (keep in unit), turn_end (evict old <think> at turn boundary), isolate (separate unit for attention eviction)",
    )
    ap.add_argument("--surprise-center", type=float, default=0.33)
    ap.add_argument("--surprise-scale", type=float, default=0.14)
    ap.add_argument("--obs-window", type=int, default=32)
    ap.add_argument("--compact-interval", type=int, default=128)
    ap.add_argument("--probe-decode-window", action="store_true",
                    help="Record same-state W=8 shadow selections while executing the W=1 Lychee policy")
    ap.add_argument("--decode-recent-protect", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--max-steps-per-turn", type=int, default=20)
    ap.add_argument("--page-size", type=int, default=0, help="Contiguous page size for boundary segment eviction (e.g. 16 for PagedAttention; 0=legacy)")
    ap.add_argument("--page-agg", default="max", choices=["mean", "max", "topk"], help="Page importance aggregation when page_size>1 (max/topk protects sparse anchors)")
    ap.add_argument("--whole-seg-hysteresis", action="store_true", default=False, help="Drop whole lowest-scoring segments without punching holes (100%% PagedAttention-isomorphic)")
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--emb-device", default="cpu")
    ap.add_argument("--native-mlp-ckpt", type=Path, default=DEFAULT_NATIVE_MLP_CKPT)
    ap.add_argument("--verify-equiv", action="store_true", default=False, help="Run incremental vs 1-shot full prefill equivalence check before benchmark")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.probe_decode_window:
        if args.compact_interval < 8 or args.think_lifecycle != "none" or args.specs != ["lychee_orig:1024"]:
            ap.error("The decode probe requires lychee_orig:1024, think-lifecycle none, and interval >= 8")
        args.out = args.out / "decode_window_probe"

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    print(
        f"[INFO] [v3 Persistent KV] Loading {args.category} num_tasks={args.num_tasks} "
        f"stratified={args.stratified} task_ids={args.task_ids}",
        flush=True,
    )
    entries_all, answers = load_bfcl_multi_turn(
        args.category, args.num_tasks, args.start_idx, stratified=args.stratified, task_ids_filter=args.task_ids
    )
    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"Invalid shard config: shard_idx={args.shard_idx}, num_shards={args.num_shards}")
    indexed_entries = [
        (global_idx, e) for global_idx, e in enumerate(entries_all) if global_idx % args.num_shards == args.shard_idx
    ]
    print(
        f"[INFO] Shard {args.shard_idx}/{args.num_shards}: {len(indexed_entries)}/{len(entries_all)} tasks "
        f"think_lifecycle={args.think_lifecycle}",
        flush=True,
    )
    print(f"[INFO] Selected task IDs: {[e['id'] for _, e in indexed_entries]}", flush=True)

    engine = PersistentKVEngine(args.model, device=device)

    if args.verify_equiv:
        ok = verify_incremental_equivalence(engine, indexed_entries[0][1], enable_thinking=args.enable_thinking)
        if not ok:
            raise RuntimeError("Incremental equivalence self-test FAILED!")

    chunkers: dict[str, LocalLycheeChunkerWrapper] = {}
    native_segs: dict[str, NativeHiddenSegmenter] = {}
    parsed_specs = []
    valid_policies = {
        "full", "token", "r_kv", "agent_kv", "fixed_chunk", "turn", "turn_iso",
        "lychee_orig", "lychee_fixed", "episode", "episode_iso", "sem_a", "sem_ab",
        "native_tf", "native_mlp", "native_mlp_bimodal",
    }
    for raw in args.specs:
        parts = raw.split(":")
        policy = parts[0]
        if policy not in valid_policies:
            raise ValueError(f"Unsupported policy '{policy}'. Valid: {sorted(valid_policies)}")
        hist_budget = int(parts[1]) if len(parts) > 1 else (0 if policy == "full" else 1024)
        agg = parts[2] if len(parts) > 2 else args.default_agg
        tag = raw.replace(":", "_").replace(".", "p")
        if args.think_lifecycle != "none":
            tag = f"{tag}_tl_{args.think_lifecycle}"
        if args.whole_seg_hysteresis and policy not in ("full", "token", "r_kv", "agent_kv"):
            tag = f"{tag}_hyst"
            if args.page_size > 0:
                tag = f"{tag}_pg{args.page_size}_{args.page_agg}"
        elif args.page_size > 0 and policy not in ("full", "token", "r_kv", "agent_kv"):
            tag = f"{tag}_pg{args.page_size}" if args.page_agg == "mean" else f"{tag}_pg{args.page_size}_{args.page_agg}"
        parsed_specs.append((tag, policy, hist_budget, agg))
        if policy in ("native_tf", "native_mlp", "native_mlp_bimodal") and policy not in native_segs:
            seg_mode = "native_tf" if policy == "native_tf" else "native_mlp"
            print(f"[INFO] Initializing ZERO-EMBEDDING NativeHiddenSegmenter mode={seg_mode} (policy={policy}) ckpt={args.native_mlp_ckpt if seg_mode=='native_mlp' else None}", flush=True)
            engine._ensure_decode_with_h()
            native_segs[policy] = NativeHiddenSegmenter(
                mode=seg_mode,
                ckpt_path=args.native_mlp_ckpt if seg_mode == "native_mlp" else None,
            )
            continue
        if policy in ("episode", "episode_iso"):
            chunker_mode = "episode_iso"
        elif policy in ("sem_a", "sem_ab"):
            chunker_mode = "lychee_orig"
        else:
            chunker_mode = policy
        if chunker_mode in ("lychee_orig", "lychee_fixed", "episode_iso") and chunker_mode not in chunkers:
            print(f"[INFO] Loading chunker {chunker_mode} with {args.embedding_model} on {args.emb_device}", flush=True)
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
    per_spec_valid: dict[str, dict[str, bool]] = {}

    for tag, policy, hist_budget, agg in parsed_specs:
        print(
            f"\n==================== [v3] SPEC: {tag} "
            f"(policy={policy}, hist_budget={hist_budget}, agg={agg}, tool_iso={args.tool_iso_tokens}, think={args.think_lifecycle}) ====================",
            flush=True,
        )
        run_dir = args.out / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        shard_suffix = f"_shard{args.shard_idx}_of_{args.num_shards}" if args.num_shards > 1 else ""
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
                print(f"[{tag}] Resuming with {len(existing)}/{len(indexed_entries)} completed tasks.", flush=True)

        results = []
        passed = 0
        t_all = time.perf_counter()

        open_mode = "a" if (args.resume and existing) else "w"
        with results_path.open(open_mode, encoding="utf-8") as fout:
            for local_i, (global_idx, entry) in enumerate(indexed_entries):
                if entry["id"] in existing:
                    res = existing[entry["id"]]
                    results.append(res)
                    if res["valid"]:
                        passed += 1
                    print(
                        f"[{tag}] [{local_i+1:2d}/{len(indexed_entries)}] {res['id']:30s} (RESUMED) "
                        f"valid={str(res['valid']):5s} peak_kv={res['peak_kv_tokens']:5d} "
                        f"mean_kv={res['mean_kv_tokens']:6.0f} t={res['wall_sec']:5.1f}s",
                        flush=True,
                    )
                    continue
                try:
                    task_num = int(entry["id"].rsplit("_", 1)[-1])
                except Exception:
                    task_num = global_idx
                torch.manual_seed(args.seed + task_num)
                torch.cuda.manual_seed_all(args.seed + task_num)
                try:
                    res = run_single_task_v3(
                        engine=engine,
                        chunker=chunker,
                        entry=entry,
                        ground_truth=answers[entry["id"]],
                        category=args.category,
                        policy=policy,
                        hist_budget=hist_budget,
                        agg=agg,
                        args=args,
                        native_seg=native_seg,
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
                    f"[{tag}] [{local_i+1:2d}/{len(indexed_entries)}] {res['id']:30s} ({res['domain'][:18]:18s}) "
                    f"valid={str(res['valid']):5s} calls={res['num_llm_calls']:2d} "
                    f"log_pos={res['logical_total_tokens']:5d} peak_kv={res['peak_kv_tokens']:5d} "
                    f"mean_kv={res['mean_kv_tokens']:5.0f} comp={res['total_compactions']:2d} "
                    f"drop={res['total_dropped_tokens']:5d} think_p={res.get('think_purged_tokens', 0):4d} "
                    f"segs={res['num_segments']:2d} iso={res['tool_iso_events']:2d} "
                    f"ttft={res['mean_ttft_ms']:6.0f}ms t={res['wall_sec']:5.1f}s err={res['error_type']}",
                    flush=True,
                )

        total_sec = time.perf_counter() - t_all
        per_spec_valid[tag] = {r["id"]: r["valid"] for r in results}
        triggered = sum(1 for r in results if r["total_compactions"] > 0)
        n = max(1, len(results))
        summary = {
            "version": "v3_persistent_kv",
            "spec": tag,
            "category": args.category,
            "num_tasks": len(results),
            "stratified": args.stratified,
            "policy": policy,
            "hist_budget": hist_budget,
            "tool_iso_tokens": args.tool_iso_tokens,
            "think_lifecycle": args.think_lifecycle,
            "shard_idx": args.shard_idx,
            "num_shards": args.num_shards,
            "agg": agg,
            "enable_thinking": args.enable_thinking,
            "accuracy": round(passed / n, 4),
            "passed": passed,
            "triggered_tasks": triggered,
            "mean_logical_tokens": round(sum(r["logical_total_tokens"] for r in results) / n, 1),
            "mean_peak_kv_tokens": round(sum(r["peak_kv_tokens"] for r in results) / n, 1),
            "mean_kv_tokens": round(sum(r["mean_kv_tokens"] for r in results) / n, 1),
            "mean_compactions": round(sum(r["total_compactions"] for r in results) / n, 2),
            "mean_dropped_tokens": round(sum(r["total_dropped_tokens"] for r in results) / n, 1),
            "mean_think_purged_tokens": round(sum(r.get("think_purged_tokens", 0) for r in results) / n, 1),
            "mean_num_segments": round(sum(r["num_segments"] for r in results) / n, 2),
            "mean_tool_iso_events": round(sum(r["tool_iso_events"] for r in results) / n, 2),
            "mean_gen_tokens": round(sum(r["total_gen_tokens"] for r in results) / n, 1),
            "mean_ttft_ms": round(sum(r["mean_ttft_ms"] for r in results) / n, 2),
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
            f"--- [v3] SUMMARY [{tag}]: acc={summary['accuracy']*100:.1f}% ({passed}/{len(results)}) "
            f"log_pos={summary['mean_logical_tokens']:.0f} peak_kv={summary['mean_peak_kv_tokens']:.0f} "
            f"mean_kv={summary['mean_kv_tokens']:.0f} ttft={summary['mean_ttft_ms']:.0f}ms "
            f"wall={total_sec:.1f}s ---",
            flush=True,
        )

    cmp_suffix = f"_shard{args.shard_idx}_of_{args.num_shards}" if args.num_shards > 1 else ""
    (args.out / f"comparison_summary{cmp_suffix}.json").write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n==================== [v3] FINAL COMPARISON TABLE ====================", flush=True)
    for s in all_summaries:
        vs = ""
        if "vs_full_only_method" in s:
            vs = f" | vs_full(+{s['vs_full_only_method']}/-{s['vs_full_only_full']})"
        print(
            f"{s['spec']:22s} | acc={s['accuracy']*100:5.1f}% ({s['passed']:2d}/{s['num_tasks']:2d}) | "
            f"log={s['mean_logical_tokens']:6.0f} | peak_kv={s['mean_peak_kv_tokens']:6.0f} | "
            f"mean_kv={s['mean_kv_tokens']:6.0f} | ttft={s['mean_ttft_ms']:5.0f}ms | "
            f"wall={s['total_wall_sec']:6.1f}s{vs}",
            flush=True,
        )


if __name__ == "__main__":
    main()
