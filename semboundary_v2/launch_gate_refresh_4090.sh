#!/usr/bin/env bash
# Launch Gate Refresh (Direction 4: Working-Set Refresh Trigger Gate) across idle RTX 4090 GPUs.
# Enforces CUDA_DEVICE_ORDER=PCI_BUS_ID to avoid mixed 4090/L20 index mismatch and checks free VRAM!
#
# Usage (from ~/kv_seg_exp on 4090 server):
#   GPUS="0 1 2 6 7" bash semboundary_v2/launch_gate_refresh_4090.sh
#   # Or only ultra-clean empty cards:
#   GPUS="2 6 7" bash semboundary_v2/launch_gate_refresh_4090.sh

set -euo pipefail

export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export TOKENIZERS_PARALLELISM="false"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON="${PYTHON:-${REPO_ROOT}/.venv-minisgl/bin/python}"
MODEL_PATH="${MODEL_PATH:-/mnt/disk1/liuxiaoyu/models/Qwen3-8B}"
CORPUS_PATH="${CORPUS_PATH:-${SCRIPT_DIR}/bundle/corpus_120.jsonl.gz}"
ANNOT_PATH="${ANNOT_PATH:-${SCRIPT_DIR}/bundle/corpus_120_lifecycle_annotations.jsonl.gz}"
CKPT_47D="${CKPT_47D:-${SCRIPT_DIR}/bundle/invariant_mlp_v3_47d_qwen3_8b.pt}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/runs/semboundary_v2_gates/gate_refresh_qwen3_8b_20k}"
GPUS="${GPUS:-0 1 2 6 7}"
MAX_TRAJ_TOKENS="${MAX_TRAJ_TOKENS:-20480}"
CHUNK_SIZE="${CHUNK_SIZE:-1024}"
MIN_FREE_GB="${MIN_FREE_GB:-18.0}"

mkdir -p "${OUT_DIR}"

read -r -a GPU_ARR <<< "${GPUS}"
NUM_SHARDS="${#GPU_ARR[@]}"

echo "=== Gate Refresh (Direction 4) Launch (CUDA_DEVICE_ORDER=PCI_BUS_ID) ==="
echo "  PYTHON:          ${PYTHON}"
echo "  MODEL_PATH:      ${MODEL_PATH}"
echo "  CKPT_47D:        ${CKPT_47D}"
echo "  OUT_DIR:         ${OUT_DIR}"
echo "  GPUS (${NUM_SHARDS} shards): ${GPUS}"
echo "  nvidia-smi snapshot (PCI_BUS_ID order):"
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv | sed 's/^/    /'

PIDS=()
for idx in "${!GPU_ARR[@]}"; do
    gpu_id="${GPU_ARR[$idx]}"
    log_file="${OUT_DIR}/shard${idx}_gpu${gpu_id}.log"
    echo "  -> Launching shard ${idx}/${NUM_SHARDS} on PCI GPU ${gpu_id} (log: ${log_file})"
    CUDA_DEVICE_ORDER="PCI_BUS_ID" CUDA_VISIBLE_DEVICES="${gpu_id}" \
        "${PYTHON}" -u "${SCRIPT_DIR}/run_gate_refresh_extract.py" \
            --model-path "${MODEL_PATH}" \
            --corpus-path "${CORPUS_PATH}" \
            --annot-path "${ANNOT_PATH}" \
            --ckpt-47d "${CKPT_47D}" \
            --out-dir "${OUT_DIR}" \
            --max-traj-tokens "${MAX_TRAJ_TOKENS}" \
            --chunk-size "${CHUNK_SIZE}" \
            --min-free-gb "${MIN_FREE_GB}" \
            --shard-id "${idx}" \
            --num-shards "${NUM_SHARDS}" \
            --resume \
        > "${log_file}" 2>&1 &
    PIDS+=("$!")
done

FAIL=0
for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$i]}"; then
        echo "[ERROR] Shard ${i} (GPU ${GPU_ARR[$i]}) failed! Tail of log:"
        tail -n 40 "${OUT_DIR}/shard${i}_gpu${GPU_ARR[$i]}.log" || true
        FAIL=1
    fi
done

if [ "${FAIL}" -ne 0 ]; then
    echo "One or more shards failed. Fix & re-run with --resume (already enabled)."
    exit 1
fi

echo "=== All ${NUM_SHARDS} shards finished! Running Stage 2 Stateful Policy & Paired Bootstrap Evaluator ==="
"${PYTHON}" "${SCRIPT_DIR}/eval_gate_refresh_policies.py" \
    --out-dir "${OUT_DIR}" \
    --budgets "64,128,256" \
    --referee "act_page_mass_all" \
    --n-boot 10000 | tee "${OUT_DIR}/gate_refresh_report_all.txt"

echo ""
echo "=== Robustness Check: Tool-Name + Lead-Args Referee (head32) ==="
"${PYTHON}" "${SCRIPT_DIR}/eval_gate_refresh_policies.py" \
    --out-dir "${OUT_DIR}" \
    --budgets "128" \
    --referee "act_page_mass_h32" \
    --n-boot 10000 | tee "${OUT_DIR}/gate_refresh_report_head32.txt"
