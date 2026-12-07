"""Locate benchmark evidence by its source and trace it up to the emitted argument."""
import argparse
import bisect
import json
import re
from itertools import accumulate
from pathlib import Path

from transformers import AutoTokenizer


def locate(parts, start, end, pattern):
    pieces = parts[start:end]
    match = re.search(pattern, "".join(pieces), re.DOTALL)
    if match is None:
        return None
    left, right = match.span(1)
    offsets = [0, *accumulate(map(len, pieces))]
    return list(range(start + bisect.bisect_right(offsets, left) - 1,
                      start + bisect.bisect_left(offsets, right)))


def trace(events, positions, deadline):
    alive = set(positions)
    losses = []
    shadows = {e["stream_end"]: e for e in events if "queries" in e}
    for event in events:
        end = event["stream_end"]
        if end > deadline:
            break
        lost = alive.intersection(event.get("baseline_dropped", []))
        if not lost:
            continue
        shadow = shadows.get(end)
        alt = None
        if shadow:
            alt = (alive - lost | alive.intersection(shadow["w8_only"])) - set(shadow["w1_only"])
        losses.append({"stream_end": end, "phase": "decode" if shadow else "prefill",
                       "w1_lost": sorted(lost), "w8_kept_from_pre_event": sorted(alt) if alt is not None else None,
                       "replay_w1_swaps": shadow["replay_w1_swaps"] if shadow else None})
        alive -= lost
    return {"source_positions": positions, "argument_position": deadline,
            "w1_still_present": sorted(alive), "losses": losses}


def analyze(row, tokenizer):
    ids = row["window_probe"]["token_ids"]
    # Use per-token decoding for a direct lookup in the actual generated token stream.
    # All evidence patterns below are ASCII.
    lookup = {i: tokenizer.decode([i], skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False) for i in set(ids)}
    parts = [lookup[i] for i in ids]
    steps = {(s["turn_idx"], s["step_idx"]): s for s in row["step_metrics"]}
    if row["id"].endswith("_151"):
        source_ranges = {
            "price": ((0, 1), r'travel_cost_list"\s*:\s*\[\s*(400\.0)'),
            "access_id": ((0, 0), r'access token\s+(abc123xyz)'),
        }
        calls = {"price": ("compute_exchange_rate", "value"), "access_id": ("cancel_booking", "access_token")}
    else:
        source_ranges = {"distance": ((0, 2), r'"distance"\s*:\s*(980\.0)')}
        calls = {"distance": ("logarithm", "value")}
    out = {}
    for name, (source_step, pattern) in source_ranges.items():
        first = steps[source_step]
        start = first["logical_pos"] - first["gen_tokens"]
        positions = locate(parts, start - first["delta_prefill_tokens"], start, pattern)
        if not positions:
            out[name] = {"unmatched": "source"}
            continue
        fn, arg = calls[name]
        for s in row["step_metrics"]:
            begin, end = s["logical_pos"] - s["gen_tokens"], s["logical_pos"]
            if end <= positions[-1]:
                continue
            pattern = rf'<tool_call>\s*\{{\s*"name"\s*:\s*"{fn}"[^<>]*?"{arg}"\s*:\s*"?([\w.\-]+)'
            target = locate(parts, begin, end, pattern)
            if target:
                events = row["window_probe"]["events"]
                result = trace(events, positions, target[0])
                # Other literal copies in the stream can survive even if this source is damaged.
                literal = "".join(parts[i] for i in positions).strip()
                prior = parts[:target[0]]
                offsets = [0, *accumulate(map(len, prior))]
                copies = []
                for match in re.finditer(r"(?<![\w.])" + re.escape(literal) + r"(?![\w.])", "".join(prior)):
                    copy_pos = list(range(bisect.bisect_right(offsets, match.start()) - 1,
                                          bisect.bisect_left(offsets, match.end())))
                    copy_trace = trace(events, copy_pos, target[0])
                    copies.append({"start": copy_pos[0], "intact": copy_trace["w1_still_present"] == copy_pos})
                result["earlier_exact_literal_copies"] = copies
                out[name] = result
                break
        else:
            out[name] = {"unmatched": "generated tool-call argument"}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--task", choices=["151", "59"], default="151")
    parser.add_argument("--model", default="/mnt/docker-data/liuxiaoyu/models/Qwen3-8B")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    with args.results.open() as stream:
        row = next(r for r in map(json.loads, stream) if r["id"] == "multi_turn_long_context_" + args.task)
    print(json.dumps(analyze(row, tokenizer), indent=2))
