#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU launcher for KV-Tensor Distribution Physics Audit on mixed RTX 4090 / 48GB host.
# Strictly enforces CUDA_DEVICE_ORDER=PCI_BUS_ID so GPU indices match nvidia-smi 1-to-1!
# Default GPUS="2 3 6 7" (all 4 idle 24GB RTX 4090s).

export CUDA_DEVICE_ORDER="PCI_BUS_ID"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv-minisgl/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python3)"
fi

MODEL_PATH="${MODEL_PATH:-/mnt/disk1/liuxiaoyu/models/Qwen3-8B}"
if [[ ! -d "$MODEL_PATH" ]]; then
  for cand in "/mnt/docker-data/liuxiaoyu/models/Qwen3-8B" "$HOME/models/Qwen3-8B" "/data/models/Qwen3-8B"; do
    if [[ -d "$cand" ]]; then
      MODEL_PATH="$cand"
      break
    fi
  done
fi

CORPUS_PATH="${CORPUS_PATH:-$ROOT/semboundary_v2/bundle/corpus_120.jsonl.gz}"
ANNOT_PATH="${ANNOT_PATH:-$ROOT/semboundary_v2/bundle/corpus_120_lifecycle_annotations.jsonl.gz}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/semboundary_v2_gates/kv_geom_qwen3_8b_22k}"
MAX_PREFIX_TOKENS="${MAX_PREFIX_TOKENS:-22000}"
CHUNK_SIZE="${CHUNK_SIZE:-1024}"
GPUS="${GPUS:-2 3 6 7}"

read -r -a GPU_ARR <<< "$GPUS"
NUM_SHARDS="${#GPU_ARR[@]}"
mkdir -p "$OUT_DIR"

echo "=== KV-Tensor Distribution Physics Audit Launch (CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER) ==="
echo "  PYTHON:            $PYTHON"
echo "  MODEL_PATH:        $MODEL_PATH"
echo "  OUT_DIR:           $OUT_DIR"
echo "  GPUS ($NUM_SHARDS shards): ${GPU_ARR[*]}"
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "  nvidia-smi snapshot (PCI_BUS_ID order):"
  nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv | sed 's/^/    /'
fi

PIDS=()
for idx in "${!GPU_ARR[@]}"; do
  gpu="${GPU_ARR[$idx]}"
  log="$OUT_DIR/shard${idx}_gpu${gpu}.log"
  echo "  -> Launching shard $idx/$NUM_SHARDS on PCI GPU $gpu (log: $log)"
  CUDA_DEVICE_ORDER="PCI_BUS_ID" CUDA_VISIBLE_DEVICES="$gpu" \
    PYTORCH_ALLOC_CONF="expandable_segments:True" PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    "$PYTHON" -u "$ROOT/semboundary_v2/run_kv_geometry_audit.py" \
    --model-path "$MODEL_PATH" \
    --corpus-path "$CORPUS_PATH" \
    --annot-path "$ANNOT_PATH" \
    --out-dir "$OUT_DIR" \
    --max-prefix-tokens "$MAX_PREFIX_TOKENS" \
    --chunk-size "$CHUNK_SIZE" \
    --shard-id "$idx" \
    --num-shards "$NUM_SHARDS" \
    --min-free-gb 18.0 \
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

echo "=== All $NUM_SHARDS shards finished! Aggregating KV Geometry Audit Summary ==="
"$PYTHON" "$ROOT/semboundary_v2/summarize_kv_geometry.py" --out-dir "$OUT_DIR" | tee "$OUT_DIR/kv_geom_summary.txt"
