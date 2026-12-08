#!/usr/bin/env python3
"""Build objective, auditable, non-circular lifecycle & dead-end event annotations for corpus_120.

Zero hidden states or embedding signals are used for labeling. All labels are derived strictly from
observable execution structure (tool calls, exit codes, error traces, file paths, TaskUpdate status,
and hindsight operational phase transitions) so Gate 1 tests pure hidden-state geometry without
circularity.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

CORPUS_PATH = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step2_native_mlp/corpus_120.jsonl")
HIDDEN_8B_PATH = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/step2_native_mlp/hidden_qwen3_8b.npz")
OUT_DIR = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp_p16/runs/semboundary_v2_gates")

# Objective failure/error regexes on tool outputs
EXIT_CODE_RE = re.compile(r"Exit Code:\s*(-?\d+)")
TOOL_ERR_RE = re.compile(
    r"(Traceback \(most recent call last\)|AssertionError|SyntaxError|TypeError|ValueError|"
    r"ReferenceError|NameError|KeyError|AttributeError|ModuleNotFoundError|FileNotFoundError|"
    r"PermissionError|ImportError|IndentationError|RuntimeError|"
    r"No such file or directory|command not found|not found\b|no jsdom|no ws|no puppeteer|"
    r"\bFAILED\b|\bERROR\b|Error:|Exception:|cannot access|cannot open|failed to|unrecognized arguments|"
    r"Segmentation fault|Permission denied|undefined\b.*Stderr|Invalid )",
    re.I,
)
TOOL_PASS_RE = re.compile(
    r"(all \d+ .*pass|all checks pass|all tests pass|\bPASS\b|0 failed|tests? passed|valid JSON|OK\b)",
    re.I,
)
ASST_PIVOT_RE = re.compile(
    r"(all \d+ .*pass|all checks pass|all tests pass|didn't work|did not work|doesn't exist|does not exist|"
    r"no browser|no jsdom|only \d+ of|only \d+ files|instead|let me try|different approach|switch to|"
    r"wrong|bug|harness|shim|fix(?:ing)? (?:the|both)|now i(?:'ll| have)|now let me|"
    r"both files (?:read|analyzed)|all \d+ source files analyzed|verified|cleaning up|all evidence confirmed)",
    re.I,
)
ASST_PASS_CLOSE_RE = re.compile(
    r"(all \d+ .*pass|all checks pass|all tests pass|tests? pass(?:ed)?|0 failed|"
    r"works\.|verified|输出与手算一致|校验通过|确认一致|passes the|clean(?:ing)? up|"
    r"implementation is complete|all \d+ source files analyzed|now i have the full picture)",
    re.I,
)
SCRATCH_PATH_RE = re.compile(r"(/tmp/|scratch|test_|verify[-_]|debug|probe|_TEMP)", re.I)
READONLY_BASH_RE = re.compile(
    r"^\s*(?:cd\s+\S+\s*&&\s*)?(ls|find|cat|head|tail|wc|file|stat|git\s+(?:log|status|diff|show)|"
    r"grep|rg|awk|sed\s+-n|strings|objdump|readelf|nm|hexdump|xxd|jq|pwd|which|env|ps|tree|du|df)\b",
    re.I,
)
CLEANUP_BASH_RE = re.compile(r"\brm\s+-[rf]*\s+/tmp/|\brm\s+/tmp/", re.I)


def classify_tool_call(tc: dict[str, Any]) -> tuple[str, str]:
    """Return (coarse_mode, target_key) for one tool call."""
    name = str(tc.get("name", ""))
    args = tc.get("arguments") or {}
    if not isinstance(args, dict):
        args = {}
    fp = str(args.get("file_path") or args.get("path") or "")
    cmd = str(args.get("command") or "")

    if name in ("Read", "Glob", "Grep", "WebFetch", "Agent"):
        return "EXPLORE", fp or name
    if name == "TaskCreate":
        return "PLAN", "task_create"
    if name == "TaskUpdate":
        st = str(args.get("status", ""))
        return ("COMMIT" if st == "completed" else "PLAN"), f"task_{args.get('taskId', '')}"
    if name in ("Write", "Edit"):
        if SCRATCH_PATH_RE.search(fp):
            return "DEBUG_VERIFY", fp
        return "PRODUCE", fp
    if name == "Bash":
        if CLEANUP_BASH_RE.search(cmd):
            return "COMMIT", "cleanup"
        if SCRATCH_PATH_RE.search(cmd) and any(k in cmd for k in ("python", "node", "bash", "sh ", "pytest", "cat >", "sed -i")):
            return "DEBUG_VERIFY", "scratch_bash"
        if any(k in cmd for k in ("pytest", "unittest", "node ", "chrome", "curl ", "python3 -c", "python -c", "python app/", "python3 app/", "python main.py", "npm test", "cargo test", "go test", "gcc ", "g++ ", "make ")):
            return "DEBUG_VERIFY", "exec_test"
        if READONLY_BASH_RE.search(cmd):
            return "EXPLORE", "readonly_bash"
        if any(k in cmd for k in ("cp ", "mv ", "mkdir ", "cat >", "tee ", "chmod ")):
            return "PRODUCE", "fs_write"
        return "DEBUG_VERIFY", "bash_other"
    return "EXPLORE", name


def analyze_tool_output(content: str) -> dict[str, Any]:
    mo = EXIT_CODE_RE.search(content)
    exit_code = int(mo.group(1)) if mo else None
    has_nonzero = exit_code is not None and exit_code != 0
    # Check stderr specifically if formatted with Stderr:
    stderr_err = False
    if "Stderr:" in content:
        after_stderr = content.split("Stderr:", 1)[1]
        if "Exit Code:" in after_stderr:
            after_stderr = after_stderr.split("Exit Code:", 1)[0]
        if after_stderr.strip() and after_stderr.strip() != "(empty)":
            if re.search(r"(error|exception|traceback|failed|denied|not found|undefined|cannot|invalid)", after_stderr, re.I):
                stderr_err = True
    # Probe negative responses like "no jsdom", "no ws", "empty", "not found"
    probe_neg = bool(re.search(r"\b(no jsdom|no ws|no puppeteer|command not found|not found|No such file)\b", content, re.I))
    err_text = bool(TOOL_ERR_RE.search(content)) and not (
        content.lstrip().startswith("1→") and not has_nonzero
    )  # ignore code readouts from `Read` tool unless exit code nonzero
    is_read_file = bool(re.match(r"^\s*\d+→", content))
    is_error = has_nonzero or stderr_err or (not is_read_file and (probe_neg or err_text))
    is_explicit_pass = (not is_error) and bool(TOOL_PASS_RE.search(content)) and not is_read_file
    return {
        "exit_code": exit_code,
        "has_nonzero": has_nonzero,
        "is_error": is_error,
        "is_explicit_pass": is_explicit_pass,
        "is_read_file": is_read_file,
    }


def annotate_trial(row: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    msgs = row["messages"][1:] if row["messages"][0]["role"] == "system" else row["messages"]
    n = len(msgs)
    assert n == meta["num_msgs"], f"Length mismatch on {row['trial_id']}: {n} vs {meta['num_msgs']}"
    tok_lens = meta["tok_lens"]

    # Step 1: Per-message observable tags
    step_info: list[dict[str, Any]] = []
    asst_indices: list[int] = []
    for i, m in enumerate(msgs):
        role = m["role"]
        content = str(m.get("content", ""))
        tcs = m.get("tool_calls") or []
        info: dict[str, Any] = {
            "idx": i,
            "role": role,
            "tok_len": int(tok_lens[i]),
            "text_empty": len(content.strip()) == 0,
            "tool_names": [str(tc.get("name", "")) for tc in tcs],
            "mode": None,
            "targets": [],
            "is_task_complete": False,
            "is_scratch_op": False,
            "is_tool_error": False,
            "has_nonzero_exit": False,
            "is_tool_pass": False,
            "has_asst_pivot_cue": False,
            "has_asst_pass_close": False,
        }
        if role == "assistant":
            asst_indices.append(i)
            modes = []
            targets = []
            for tc in tcs:
                md, tg = classify_tool_call(tc)
                modes.append(md)
                targets.append(tg)
                if tc.get("name") == "TaskUpdate" and (tc.get("arguments") or {}).get("status") == "completed":
                    info["is_task_complete"] = True
                if md == "DEBUG_VERIFY" and ("scratch" in tg or SCRATCH_PATH_RE.search(tg)):
                    info["is_scratch_op"] = True
            # Priority when an assistant issues multiple tool calls
            if not modes:
                info["mode"] = "COMMIT" if i >= n - 2 else "PLAN"
            elif "COMMIT" in modes:
                info["mode"] = "COMMIT"
            elif "PRODUCE" in modes:
                info["mode"] = "PRODUCE"
            elif "DEBUG_VERIFY" in modes:
                info["mode"] = "DEBUG_VERIFY"
            elif "PLAN" in modes:
                info["mode"] = "PLAN"
            else:
                info["mode"] = "EXPLORE"
            info["targets"] = targets
            info["has_asst_pivot_cue"] = bool(ASST_PIVOT_RE.search(content))
            info["has_asst_pass_close"] = bool(ASST_PASS_CLOSE_RE.search(content))
        elif role == "tool":
            tout = analyze_tool_output(content)
            info["is_tool_error"] = tout["is_error"]
            info["has_nonzero_exit"] = tout["has_nonzero"]
            info["is_tool_pass"] = tout["is_explicit_pass"]
            # Inherit scratch flag from parent assistant
            if asst_indices:
                info["mode"] = step_info[asst_indices[-1]]["mode"]
                info["is_scratch_op"] = step_info[asst_indices[-1]]["is_scratch_op"]
        else:
            info["mode"] = "USER"
        step_info.append(info)

    # Step 2: Group into assistant-led action turns: turn k = (asst_idx, [tool_indices...])
    turns: list[dict[str, Any]] = []
    for k, ai in enumerate(asst_indices):
        end_i = asst_indices[k + 1] if k + 1 < len(asst_indices) else n
        tool_idxs = [j for j in range(ai + 1, end_i) if step_info[j]["role"] == "tool"]
        any_err = any(step_info[j]["is_tool_error"] for j in tool_idxs)
        any_nonzero = any(step_info[j]["has_nonzero_exit"] for j in tool_idxs)
        any_pass = any(step_info[j]["is_tool_pass"] for j in tool_idxs)
        turns.append({
            "turn_idx": k,
            "asst_idx": ai,
            "span_end": end_i,  # exclusive
            "tool_idxs": tool_idxs,
            "mode": step_info[ai]["mode"],
            "targets": step_info[ai]["targets"],
            "is_task_complete": step_info[ai]["is_task_complete"],
            "is_scratch_op": step_info[ai]["is_scratch_op"],
            "any_err": any_err,
            "any_nonzero": any_nonzero,
            "any_pass": any_pass,
            "has_pivot_cue": step_info[ai]["has_asst_pivot_cue"],
            "has_pass_close": step_info[ai]["has_asst_pass_close"],
            "text_empty": step_info[ai]["text_empty"],
        })

    # Step 3: Hindsight-smoothed operational phase labels over turns (remove 1-turn blips like A-B-A)
    raw_modes = [t["mode"] for t in turns]
    smooth_modes = list(raw_modes)
    for k in range(1, len(turns) - 1):
        if smooth_modes[k - 1] == smooth_modes[k + 1] and smooth_modes[k] != smooth_modes[k - 1]:
            if not turns[k]["is_task_complete"] and smooth_modes[k] != "COMMIT":
                smooth_modes[k] = smooth_modes[k - 1]
    for k, t in enumerate(turns):
        t["smooth_mode"] = smooth_modes[k]

    # Step 4: Detect Closed Dead-End / Retry / Error-Recovery Episodes [(t_fork, t_pivot, kind)]
    # An error/retry episode starts when either:
    #  - a turn fails (any_err=True) OR starts a scratch debug loop that hits an error;
    # It stays open while errors/scratch-edits/retries continue on the same mode/target,
    # and CLOSES at turn k (msg idx = turns[k]["asst_idx"]) when:
    #  - the agent switches operational phase (e.g., DEBUG_VERIFY -> PRODUCE/COMMIT, or failed probe -> new approach), OR
    #  - the preceding turn succeeded cleanly after >=1 error in the episode and the assistant moves forward/commits, OR
    #  - consecutive clean turns (>=2) follow an error streak without further error (recovery complete).
    episodes: list[dict[str, Any]] = []
    in_err_ep = False
    ep_start_turn = -1
    ep_err_count = 0
    ep_last_err_turn = -1
    ep_kind = "dead_end_retry"

    for k, t in enumerate(turns):
        if not in_err_ep:
            if t["any_err"]:
                # Back-extend fork point by 1 turn if previous turn was creating the scratch file that just failed
                start_k = k
                if k > 0 and turns[k - 1]["is_scratch_op"] and not turns[k - 1]["any_err"]:
                    start_k = k - 1
                in_err_ep = True
                ep_start_turn = start_k
                ep_err_count = 1
                ep_last_err_turn = k
        else:
            # Decide if turn k closes the error/retry episode
            prev_t = turns[k - 1]
            mode_changed = (t["smooth_mode"] != turns[ep_last_err_turn]["smooth_mode"])
            switched_out_of_scratch = prev_t["is_scratch_op"] and not t["is_scratch_op"] and not t["any_err"]
            resolved_pass = (not prev_t["any_err"]) and (
                prev_t["any_pass"] or t["has_pass_close"] or t["is_task_complete"] or t["mode"] == "COMMIT"
            )
            # Tighter clean-gap rule so an isolated early `ls` failure doesn't swallow 15 clean explore turns
            clean_gap = (
                ((k - ep_last_err_turn) >= 2 and not prev_t["any_err"] and not t["any_err"] and not t["is_scratch_op"])
                or ((k - ep_last_err_turn) >= 3 and not prev_t["any_err"] and not t["any_err"])
            )

            if mode_changed or switched_out_of_scratch or resolved_pass or clean_gap:
                t_fork_msg = turns[ep_start_turn]["asst_idx"]
                t_pivot_msg = t["asst_idx"]
                if t_pivot_msg > t_fork_msg:
                    kind = "debug_loop_close" if (resolved_pass or ep_err_count >= 2) else "dead_end_pivot"
                    episodes.append({
                        "kind": kind,
                        "t_fork": t_fork_msg,
                        "t_pivot": t_pivot_msg,
                        "start_turn": ep_start_turn,
                        "end_turn": k,
                        "n_errors": ep_err_count,
                        "span_msgs": t_pivot_msg - t_fork_msg,
                        "span_tokens": sum(tok_lens[t_fork_msg:t_pivot_msg]),
                    })
                in_err_ep = False
                ep_start_turn = -1
                ep_err_count = 0
                ep_last_err_turn = -1
                # If turn k itself immediately triggers a new error, start new episode
                if t["any_err"]:
                    in_err_ep = True
                    ep_start_turn = k
                    ep_err_count = 1
                    ep_last_err_turn = k
            else:
                if t["any_err"]:
                    ep_err_count += 1
                    ep_last_err_turn = k

    # Step 5: Detect Phase Commits / Milestone Closures [(t_phase_start, t_commit)]
    phase_episodes: list[dict[str, Any]] = []
    cur_phase_start_turn = 0
    for k in range(1, len(turns)):
        t = turns[k]
        prev = turns[k - 1]
        is_phase_switch = (t["smooth_mode"] != prev["smooth_mode"])
        is_milestone = t["is_task_complete"]
        if is_phase_switch or is_milestone:
            t_start_msg = turns[cur_phase_start_turn]["asst_idx"]
            t_end_msg = t["asst_idx"]
            if t_end_msg - t_start_msg >= 2:
                phase_episodes.append({
                    "kind": "milestone_close" if is_milestone else f"phase_{prev['smooth_mode']}_to_{t['smooth_mode']}",
                    "from_mode": prev["smooth_mode"],
                    "to_mode": t["smooth_mode"],
                    "t_fork": t_start_msg,
                    "t_pivot": t_end_msg,
                    "span_msgs": t_end_msg - t_start_msg,
                    "span_tokens": sum(tok_lens[t_start_msg:t_end_msg]),
                })
            cur_phase_start_turn = k

    # Step 6: Detect Superseded File Writes/Edits (same file rewritten/edited later)
    file_write_msgs: dict[str, list[int]] = {}
    for t in turns:
        ai = t["asst_idx"]
        for tc in (msgs[ai].get("tool_calls") or []):
            if tc.get("name") in ("Write", "Edit"):
                fp = str((tc.get("arguments") or {}).get("file_path") or (tc.get("arguments") or {}).get("path") or "")
                if fp:
                    file_write_msgs.setdefault(fp, []).append(ai)

    superseded_msgs: set[int] = set()
    for fp, idxs in file_write_msgs.items():
        if len(idxs) >= 2:
            for ai in idxs[:-1]:
                # Mark the old assistant write/edit and its tool confirmation as superseded
                superseded_msgs.add(ai)
                if ai + 1 < n and step_info[ai + 1]["role"] == "tool":
                    superseded_msgs.add(ai + 1)

    # Step 7: Assemble per-message binary targets (length n)
    y_error_pivot = [0] * n          # T1: closure / pivot step of a failure/retry dead-end episode
    y_phase_boundary = [0] * n       # T2: operational phase switch OR milestone completion
    y_lifecycle_event = [0] * n      # Union of T1 and T2 (all lifecycle boundary/pivot steps)
    y_in_dead_end_span = [0] * n     # Inside a closed failure/retry dead-end span [t_fork, t_pivot)
    y_obsolete_span = [0] * n        # Inside closed dead-end OR superseded write/scratch OR closed non-final phase
    prev_tool_clean = [1] * n        # Anti-shortcut flag: 1 iff immediately preceding step had NO tool error
    prev_tool_nonzero = [0] * n
    prev_tool_pass = [0] * n

    for i in range(1, n):
        # Look back at all tool outputs between previous assistant and current message i
        if step_info[i]["role"] == "assistant":
            j = i - 1
            had_err = False
            had_nz = False
            had_pass = False
            while j >= 0 and step_info[j]["role"] == "tool":
                if step_info[j]["is_tool_error"]:
                    had_err = True
                if step_info[j]["has_nonzero_exit"]:
                    had_nz = True
                if step_info[j]["is_tool_pass"]:
                    had_pass = True
                j -= 1
            prev_tool_clean[i] = 0 if had_err else 1
            prev_tool_nonzero[i] = 1 if had_nz else 0
            prev_tool_pass[i] = 1 if had_pass else 0

    for ep in episodes:
        y_error_pivot[ep["t_pivot"]] = 1
        y_lifecycle_event[ep["t_pivot"]] = 1
        for j in range(ep["t_fork"], ep["t_pivot"]):
            y_in_dead_end_span[j] = 1
            y_obsolete_span[j] = 1

    for pe in phase_episodes:
        y_phase_boundary[pe["t_pivot"]] = 1
        y_lifecycle_event[pe["t_pivot"]] = 1
        # Closed DEBUG_VERIFY or closed EXPLORE phases that have already been superseded by later PRODUCE/COMMIT
        if pe["from_mode"] in ("DEBUG_VERIFY", "PLAN") or pe["kind"] == "milestone_close":
            for j in range(pe["t_fork"], pe["t_pivot"]):
                y_obsolete_span[j] = 1

    for j in superseded_msgs:
        y_obsolete_span[j] = 1

    tot_tok = sum(tok_lens)
    hist_tok = sum(tok_lens[1:])  # excluding user prompt msg 0
    dead_end_tok = sum(tok_lens[j] for j in range(1, n) if y_in_dead_end_span[j])
    obsolete_tok = sum(tok_lens[j] for j in range(1, n) if y_obsolete_span[j])

    return {
        "trial_id": row["trial_id"],
        "domain": row["domain"],
        "split": row["split"],
        "num_msgs": n,
        "total_tokens": tot_tok,
        "history_tokens": hist_tok,
        "dead_end_tokens": dead_end_tok,
        "obsolete_tokens": obsolete_tok,
        "dead_end_frac": dead_end_tok / max(1, hist_tok),
        "obsolete_frac": obsolete_tok / max(1, hist_tok),
        "n_turns": len(turns),
        "n_error_episodes": len(episodes),
        "n_phase_episodes": len(phase_episodes),
        "error_episodes": episodes,
        "phase_episodes": phase_episodes,
        "roles": [s["role"] for s in step_info],
        "tok_lens": tok_lens,
        "y_error_pivot": y_error_pivot,
        "y_phase_boundary": y_phase_boundary,
        "y_lifecycle_event": y_lifecycle_event,
        "y_in_dead_end_span": y_in_dead_end_span,
        "y_obsolete_span": y_obsolete_span,
        "prev_tool_clean": prev_tool_clean,
        "prev_tool_nonzero": prev_tool_nonzero,
        "prev_tool_pass": prev_tool_pass,
        "text_empty": [1 if s["text_empty"] else 0 for s in step_info],
        "is_tool_error": [1 if s["is_tool_error"] else 0 for s in step_info],
        "has_asst_pivot_cue": [1 if s["has_asst_pivot_cue"] else 0 for s in step_info],
        "has_asst_pass_close": [1 if s["has_asst_pass_close"] else 0 for s in step_info],
        "lychee_cut": [1 if (lbl and lbl.get("cut")) else 0 for lbl in meta["teacher_labels"]],
        "lychee_prob": [float(lbl.get("prob", 0.0)) if lbl else 0.0 for lbl in meta["teacher_labels"]],
        "lychee_surprise": [float(lbl.get("surprise", 0.0)) if lbl else 0.0 for lbl in meta["teacher_labels"]],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_PATH) as f:
        rows = [json.loads(line) for line in f]
    corpus = {r["trial_id"]: r for r in rows}

    z8 = np.load(HIDDEN_8B_PATH, allow_pickle=True)
    meta8 = json.loads(str(z8["meta_json"]))

    annots = [annotate_trial(corpus[m["trial_id"]], m) for m in meta8]

    out_path = OUT_DIR / "corpus_120_lifecycle_annotations.jsonl"
    with open(out_path, "w") as w:
        for a in annots:
            w.write(json.dumps(a, ensure_ascii=False) + "\n")

    # Summary statistics
    tot_hist = sum(a["history_tokens"] for a in annots)
    tot_dead = sum(a["dead_end_tokens"] for a in annots)
    tot_obs = sum(a["obsolete_tokens"] for a in annots)
    n_asst = sum(sum(1 for r in a["roles"] if r == "assistant") for a in annots)
    n_err_piv = sum(sum(a["y_error_pivot"]) for a in annots)
    n_ph_bnd = sum(sum(a["y_phase_boundary"]) for a in annots)
    n_life = sum(sum(a["y_lifecycle_event"]) for a in annots)
    n_hard_life = sum(
        sum(1 for i, y in enumerate(a["y_lifecycle_event"]) if y == 1 and a["prev_tool_clean"][i] == 1)
        for a in annots
    )
    n_hard_err = sum(
        sum(1 for i, y in enumerate(a["y_error_pivot"]) if y == 1 and a["prev_tool_clean"][i] == 1)
        for a in annots
    )
    n_empty_life = sum(
        sum(1 for i, y in enumerate(a["y_lifecycle_event"]) if y == 1 and a["text_empty"][i] == 1)
        for a in annots
    )

    print(f"Saved {len(annots)} annotated trials to {out_path}")
    print(f"Total history tokens: {tot_hist:,}")
    print(f"  Dead-end/retry closed-span tokens: {tot_dead:,} ({100*tot_dead/tot_hist:.1f}% of all history)")
    print(f"  Total lifecycle-obsolete tokens:   {tot_obs:,} ({100*tot_obs/tot_hist:.1f}% of all history)")
    print(f"Assistant turns: {n_asst}")
    print(f"  T1 error_pivot events:     {n_err_piv} ({100*n_err_piv/n_asst:.1f}% of asst turns; clean-prev={n_hard_err})")
    print(f"  T2 phase_boundary events:  {n_ph_bnd} ({100*n_ph_bnd/n_asst:.1f}% of asst turns)")
    print(f"  Union lifecycle events:    {n_life} ({100*n_life/n_asst:.1f}% of asst turns; clean-prev={n_hard_life}, empty-text={n_empty_life})")

    print("\n--- Per-Domain Token Ceiling & Event Counts ---")
    for dom in ("code", "office", "security", "web"):
        sub = [a for a in annots if a["domain"] == dom]
        dh = sum(a["history_tokens"] for a in sub)
        dd = sum(a["dead_end_tokens"] for a in sub)
        do = sum(a["obsolete_tokens"] for a in sub)
        ep_cnt = sum(a["n_error_episodes"] for a in sub)
        ph_cnt = sum(a["n_phase_episodes"] for a in sub)
        print(f"  {dom:9s} (n={len(sub):2d}): dead_end={100*dd/dh:5.1f}%, obsolete={100*do/dh:5.1f}%, err_eps={ep_cnt:3d}, phase_eps={ph_cnt:3d}")

    print("\n--- Per-Split Event Counts ---")
    for sp in ("train", "val", "eval_ood"):
        sub = [a for a in annots if a["split"] == sp]
        na = sum(sum(1 for r in a["roles"] if r == "assistant") for a in sub)
        e1 = sum(sum(a["y_error_pivot"]) for a in sub)
        e2 = sum(sum(a["y_phase_boundary"]) for a in sub)
        eu = sum(sum(a["y_lifecycle_event"]) for a in sub)
        long_eps = sum(1 for a in sub for ep in (a["error_episodes"] + a["phase_episodes"]) if ep["span_msgs"] >= 3)
        print(f"  {sp:9s} (n={len(sub):2d}, asst={na:4d}): T1_err_piv={e1:3d}, T2_phase={e2:3d}, union={eu:3d}, scope_eps(>=3m)={long_eps:3d}")

    # Spot-check 3 eval_ood trials
    print("\n--- Spot-Check eval_ood Annotated Episodes ---")
    for a in annots:
        if a["split"] == "eval_ood" and a["n_error_episodes"] >= 1:
            print(f"\n[{a['domain']}] {a['trial_id'].split('/')[-1]} (msgs={a['num_msgs']}, dead_end={100*a['dead_end_frac']:.1f}%, obs={100*a['obsolete_frac']:.1f}%)")
            for ep in a["error_episodes"]:
                print(f"  ERR_EP  [{ep['t_fork']:02d} -> {ep['t_pivot']:02d}) ({ep['span_msgs']:2d}m, {ep['span_tokens']:5d} tok) kind={ep['kind']} errs={ep['n_errors']}")
            for pe in a["phase_episodes"]:
                print(f"  PHASE   [{pe['t_fork']:02d} -> {pe['t_pivot']:02d}) ({pe['span_msgs']:2d}m, {pe['span_tokens']:5d} tok) kind={pe['kind']}")


if __name__ == "__main__":
    main()
