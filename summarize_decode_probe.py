"""Summarize same-cache shadow selections and their paired historical controls."""
import argparse
import json
from pathlib import Path
from statistics import median


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def summarize(rows):
    events = [event for row in rows for event in row["events"]]
    same = [event for event in events if not event["replay_w1_swaps"]]
    unions = sum(e["eligible_keep_union"] for e in events)
    intersections = sum(e["eligible_keep_intersection"] for e in events)
    return {
        "tasks": len(rows),
        "historical_verdict_reproduced": sum(r["same_valid"] for r in rows),
        "historical_calls_reproduced": sum(r["same_calls"] for r in rows),
        "decode_evictions": len(events),
        "events_with_different_keep": sum(bool(e["w8_only"]) for e in events),
        "events_with_exact_replay_w1": len(same),
        "different_keep_with_exact_replay_w1": sum(bool(e["w8_only"]) for e in same),
        "median_positions_swapped": median(len(e["w8_only"]) for e in events) if events else None,
        "median_control_swaps": median(e["replay_w1_swaps"] for e in events) if events else None,
        "pooled_eligible_keep_jaccard": intersections / unions if unions else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("probe_dir", type=Path)
    parser.add_argument("--reference-dir", type=Path,
                        default=Path(__file__).parent / "runs/v3_bfcl_lc_n100_200")
    args = parser.parse_args()
    refs = {name: {r["id"]: r for r in read_rows(args.reference_dir / name / "results.jsonl")}
            for name in ("full", "lychee_orig_1024")}
    rows = []
    for path in sorted(args.probe_dir.glob("results*.jsonl")):
        for row in read_rows(path):
            reference = refs["lychee_orig_1024"][row["id"]]
            full = refs["full"][row["id"]]
            if "window_probe" not in row:
                raise ValueError(f"No probe data for {row['id']}: {row.get('error_type')}")
            rows.append(dict(id=row["id"], historical_full=full["valid"],
                             same_valid=reference["valid"] == row["valid"],
                             same_calls=reference["decoded_calls"] == row["decoded_calls"],
                             events=[e for e in row["window_probe"]["events"] if "queries" in e]))
    if not rows or len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Empty input or duplicated tasks")
    print(json.dumps({
        "all": summarize(rows),
        "full_only": summarize([r for r in rows if r["historical_full"]]),
        "lychee_only": summarize([r for r in rows if not r["historical_full"]]),
        "by_task": {r["id"]: summarize([r]) for r in rows},
    }, indent=2))
