#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU launcher for Gate 2 Oracle p16 KV Excision Benchmark on RTX 4090 (24GB) or RTX 5090 (32GB).
# Usage:
#   GPUS="0 2 3 6" MODEL_PATH=/path/to/Qwen3-8B bash semboundary_v2/launch_gate2_4090.sh
# Default: single GPU 0 if GPUS not specified.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv-minisgl/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python3)"
fi

MODEL_PATH="${MODEL_PATH:-/mnt/docker-data/liuxiaoyu/models/Qwen3-8B}"
if [[ ! -d "$MODEL_PATH" ]]; then
  # Fallback common 4090 model path discovery
  for cand in "$HOME/models/Qwen3-8B" "/data/models/Qwen3-8B" "/mnt/models/Qwen3-8B"; do
    if [[ -d "$cand" ]]; then
      MODEL_PATH="$cand"
      break
    fi
  done
fi

CORPUS_PATH="${CORPUS_PATH:-$ROOT/semboundary_v2/bundle/corpus_120.jsonl.gz}"
ANNOT_PATH="${ANNOT_PATH:-$ROOT/semboundary_v2/bundle/corpus_120_lifecycle_annotations.jsonl.gz}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/semboundary_v2_gates/gate2_qwen3_8b_24k}"
MAX_PREFIX_TOKENS="${MAX_PREFIX_TOKENS:-24000}"
CHUNK_SIZE="${CHUNK_SIZE:-1024}"
GPUS="${GPUS:-0}"

read -r -a GPU_ARR <<< "$GPUS"
NUM_SHARDS="${#GPU_ARR[@]}"
mkdir -p "$OUT_DIR"

echo "=== Gate 2 Launch ==="
echo "  PYTHON:            $PYTHON"
echo "  MODEL_PATH:        $MODEL_PATH"
echo "  CORPUS_PATH:       $CORPUS_PATH"
echo "  ANNOT_PATH:        $ANNOT_PATH"
echo "  OUT_DIR:           $OUT_DIR"
echo "  GPUS ($NUM_SHARDS shards): ${GPU_ARR[*]}"
echo "  MAX_PREFIX_TOKENS: $MAX_PREFIX_TOKENS | CHUNK_SIZE: $CHUNK_SIZE"

PIDS=()
for idx in "${!GPU_ARR[@]}"; do
  gpu="${GPU_ARR[$idx]}"
  log="$OUT_DIR/shard${idx}_gpu${gpu}.log"
  echo "  -> Launching shard $idx/$NUM_SHARDS on GPU $gpu (log: $log)"
  CUDA_DEVICE_ORDER="PCI_BUS_ID" CUDA_VISIBLE_DEVICES="$gpu" PYTORCH_ALLOC_CONF="expandable_segments:True" \
    "$PYTHON" -u "$ROOT/semboundary_v2/run_gate2_oracle_excision.py" \
    --model-path "$MODEL_PATH" \
    --corpus-path "$CORPUS_PATH" \
    --annot-path "$ANNOT_PATH" \
    --out-dir "$OUT_DIR" \
    --max-prefix-tokens "$MAX_PREFIX_TOKENS" \
    --chunk-size "$CHUNK_SIZE" \
    --shard-id "$idx" \
    --num-shards "$NUM_SHARDS" \
    --resume \
    > "$log" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done

if [[ "$FAIL" -ne 0 ]]; then
  echo "ERROR: One or more shards failed! Inspect logs in $OUT_DIR"
  exit 1
fi

echo "=== All $NUM_SHARDS shards finished! Aggregating Gate 2 Summary ==="
"$PYTHON" "$ROOT/semboundary_v2/summarize_gate2.py" --out-dir "$OUT_DIR" | tee "$OUT_DIR/gate2_summary.txt"
