#!/usr/bin/env python3
"""Automatic 3-Split Analyzer for BFCL multi_turn_long_context Full 200 Tasks.

Splits results cleanly using n100_stratified_ids.json into:
  1. Original N=100 (stratified selection split)
  2. Unseen Blind N=100 (held-out unseen split, zero overlap with N=100)
  3. Full N=200 Aggregate

Computes Accuracy, OOM count, MeanKV, Mean TTFT, Wall Time, per-domain breakdown,
and exact two-sided McNemar p-values vs our frozen 47D native_mlp:1024 champion.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scipy.stats import binomtest

DEFAULT_ROOT = Path("/mnt/docker-data/liuxiaoyu/kv_seg_exp/runs/v3_bfcl_lc_n100_200")


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                rows[obj["id"]] = obj
    return rows


def mcnemar_exact(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]], ids: list[str]) -> tuple[int, int, float]:
    w = sum(1 for i in ids if a[i].get("valid") and not b[i].get("valid"))
    l = sum(1 for i in ids if not a[i].get("valid") and b[i].get("valid"))
    p = float(binomtest(min(w, l), w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
    return w, l, p


def summarize_split(
    split_name: str,
    ids: list[str],
    specs: dict[str, dict[str, dict[str, Any]]],
    anchor_key: str = "native_mlp_1024",
) -> str:
    lines = [f"### {split_name} (N={len(ids)})", ""]
    lines.append(
        "| Policy | Acc | Solved | OOM | MeanKV | PeakKV | Wall (s) | vs 47D (`W-L`, McNemar `p`) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    anchor = specs.get(anchor_key, {})
    for label, data in specs.items():
        common = [i for i in ids if i in data]
        if not common:
            continue
        solved = sum(1 for i in common if data[i].get("valid"))
        oom = sum(
            1
            for i in common
            if "oom" in str(data[i].get("error_type") or "").lower()
            or "out of memory" in str(data[i].get("error_message") or "").lower()
        )
        mkv = sum(float(data[i].get("mean_kv_tokens", 0.0)) for i in common) / len(common)
        pkv = sum(float(data[i].get("peak_kv_tokens", 0.0)) for i in common) / len(common)
        wall = sum(float(data[i].get("wall_sec", 0.0)) for i in common)
        if label == anchor_key or not anchor:
            cmp_str = "Anchor"
        else:
            pair = [i for i in common if i in anchor]
            w, l, p = mcnemar_exact(anchor, data, pair)
            diff_pp = 100.0 * (sum(1 for i in pair if anchor[i].get("valid")) - sum(1 for i in pair if data[i].get("valid"))) / max(1, len(pair))
            sig = "*" if p < 0.05 else ""
            cmp_str = f"{diff_pp:+.1f} pp ({w}W-{l}L, p={p:.4f}{sig})"
        lines.append(
            f"| `{label}` | **{100.0 * solved / len(common):.1f}%** | {solved}/{len(common)} | "
            f"{oom} | {mkv:,.0f} | {pkv:,.0f} | {wall:,.0f} | {cmp_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--specs", nargs="+", default=["native_mlp_1024", "token_1024", "full"])
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    n100_ids = set(json.loads((args.root / "n100_stratified_ids.json").read_text()))
    loaded = {s: load_jsonl(args.root / s / "results.jsonl") for s in args.specs}
    all_ids = sorted(set().union(*(set(d.keys()) for d in loaded.values())))
    orig_ids = sorted(i for i in all_ids if i in n100_ids)
    blind_ids = sorted(i for i in all_ids if i not in n100_ids)

    report_parts = [
        "# BFCL `multi_turn_long_context` Full-200 Three-Split Report",
        "",
        f"- Total unique task IDs observed: **{len(all_ids)}** (Original N=100: {len(orig_ids)}, Unseen Blind N=100: {len(blind_ids)})",
        "",
        summarize_split("1. Original Stratified Split", orig_ids, loaded),
        summarize_split("2. Unseen Blind Split (Held-Out)", blind_ids, loaded),
        summarize_split("3. Full Aggregate Split", all_ids, loaded),
    ]

    # Per-domain breakdown on full aggregate
    dom_ids: dict[str, list[str]] = defaultdict(list)
    ref_data = loaded.get("native_mlp_1024") or next(iter(loaded.values()))
    for tid in all_ids:
        if tid in ref_data:
            dom_ids[ref_data[tid].get("domain", "unknown")].append(tid)

    report_parts.append("### 4. Per-Domain Breakdown (Full Aggregate)")
    report_parts.append("")
    hdr = "| Domain | N | " + " | ".join(f"`{s}`" for s in args.specs) + " |"
    sep = "| :--- | :---: | " + " | ".join(":---:" for _ in args.specs) + " |"
    report_parts.extend([hdr, sep])
    for dom in sorted(dom_ids.keys(), key=lambda k: (-len(dom_ids[k]), k)):
        tids = dom_ids[dom]
        cells = []
        for s in args.specs:
            d = loaded[s]
            c = [i for i in tids if i in d]
            v = sum(1 for i in c if d[i].get("valid"))
            cells.append(f"{v}/{len(c)} ({100*v/max(1,len(c)):.0f}%)")
        report_parts.append(f"| `{dom}` | {len(tids)} | " + " | ".join(cells) + " |")

    text = "\n".join(report_parts) + "\n"
    print(text)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(text, encoding="utf-8")
        print(f"Saved report -> {args.out_md}")


if __name__ == "__main__":
    main()
