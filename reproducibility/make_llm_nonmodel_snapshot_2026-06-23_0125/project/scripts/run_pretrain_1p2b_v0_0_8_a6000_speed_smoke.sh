#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"
cd "${PROJECT}"

TARGET_CUDA_VISIBLE_DEVICES="${TARGET_CUDA_VISIBLE_DEVICES:-0}"
MAX_GPU_USED_MB="${MAX_GPU_USED_MB:-1024}"
TRAIN_CONFIG="${TRAIN_CONFIG:-configs/03_train/pretrain_1p2b_v0_0_8_a6000_flash_b3_smoke.yaml}"
DATASET_DIR="${DATASET_DIR:-data/05_datasets/pretrain/v0_0_7_all_sources_full_unique_2026-06-01_080232}"
MAX_STEPS="${MAX_STEPS:-48}"
MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-96}"
STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
LOG_PATH="${LOG_PATH:-${PROJECT}/results/08_speed_tests/logs/v0_0_8_a6000_speed_smoke_${STAMP}.log}"

mkdir -p "$(dirname "${LOG_PATH}")"

if [ "${TARGET_CUDA_VISIBLE_DEVICES}" != "0" ] && [ "${ALLOW_NON_A6000:-0}" != "1" ]; then
  echo "refusing non-A6000 smoke target without ALLOW_NON_A6000=1: ${TARGET_CUDA_VISIBLE_DEVICES}" >&2
  exit 2
fi

gpu_used_mb="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${TARGET_CUDA_VISIBLE_DEVICES}" | tr -d ' ')"
if [ "${gpu_used_mb}" -gt "${MAX_GPU_USED_MB}" ] && [ "${ALLOW_BUSY_A6000:-0}" != "1" ]; then
  echo "refusing to overlap GPU ${TARGET_CUDA_VISIBLE_DEVICES}: memory.used=${gpu_used_mb}MiB > ${MAX_GPU_USED_MB}MiB" >&2
  echo "set ALLOW_BUSY_A6000=1 only for an intentional, already-reviewed overlap" >&2
  exit 3
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${TARGET_CUDA_VISIBLE_DEVICES}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CACHE_ROOT="${CACHE_ROOT:-/DATA/castle/common/cache/make_llm/v0_0_8_speed_smoke}"
TMP_ROOT="${TMP_ROOT:-${PROJECT}/results/tmp/v0_0_8_speed_smoke}"
mkdir -p "${CACHE_ROOT}/xdg" "${CACHE_ROOT}/huggingface" "${CACHE_ROOT}/torch" "${CACHE_ROOT}/torchinductor" "${CACHE_ROOT}/triton" "${TMP_ROOT}"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export HF_HOME="${CACHE_ROOT}/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TORCH_HOME="${CACHE_ROOT}/torch"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export TMPDIR="${TMP_ROOT}"

env \
  MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
  LOG_PATH="${LOG_PATH}" \
  SCOPE_ROOT="${PROJECT}" \
  "${MEMORY_GUARD}" wrap -- \
  "${PYTHON}" -u scripts/train_tiny_pretrain.py \
    --train-config "${TRAIN_CONFIG}" \
    --dataset "${DATASET_DIR}" \
    --tokenizer data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model \
    --model-config configs/02_model/make_llm_1.2b.yaml \
    --device cuda:0 \
    --prefer-shards \
    --max-steps "${MAX_STEPS}" \
    --skip-save
