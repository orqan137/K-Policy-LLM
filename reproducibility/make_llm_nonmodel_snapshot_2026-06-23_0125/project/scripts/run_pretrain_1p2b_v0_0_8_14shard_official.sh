#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
cd "${PROJECT}"

CASTLE_ROOT="/DATA/castle"
require_under_castle() {
  local label="$1"
  local raw_path="$2"
  local resolved
  resolved="$(realpath -sm "${raw_path}")"
  case "${resolved}" in
    "${CASTLE_ROOT}"|"${CASTLE_ROOT}"/*) ;;
    *)
      echo "${label} must stay under ${CASTLE_ROOT}: ${raw_path} -> ${resolved}" >&2
      exit 6
      ;;
  esac
}

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${TARGET_CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CACHE_ROOT="${CACHE_ROOT:-/DATA/castle/common/cache/make_llm/v0_0_8_official}"
TMP_ROOT="${TMP_ROOT:-${PROJECT}/results/tmp/v0_0_8_official}"
TRAIN_CONFIG="${TRAIN_CONFIG:-configs/03_train/pretrain_1p2b_v0_0_8_14shard_official_flash_compile_max_autotune_nocg_b4_accum3.yaml}"
DATASET_DIR="${DATASET_DIR:-data/05_datasets/pretrain/v0_0_8_single_ratio_fineweb2_14shards_2026-06-06_1605}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/02_model/make_llm_1.2b.yaml}"
TOKENIZER="${TOKENIZER:-data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
RESUME_FROM="${RESUME_FROM:-}"

require_under_castle "PROJECT" "${PROJECT}"
require_under_castle "PYTHON" "${PYTHON}"
require_under_castle "CACHE_ROOT" "${CACHE_ROOT}"
require_under_castle "TMP_ROOT" "${TMP_ROOT}"
require_under_castle "TRAIN_CONFIG" "${TRAIN_CONFIG}"
require_under_castle "DATASET_DIR" "${DATASET_DIR}"
require_under_castle "MODEL_CONFIG" "${MODEL_CONFIG}"
require_under_castle "TOKENIZER" "${TOKENIZER}"
if [ -n "${RESUME_FROM}" ]; then
  require_under_castle "RESUME_FROM" "${RESUME_FROM}"
  if [ ! -f "${RESUME_FROM}/training_state.pt" ]; then
    echo "RESUME_FROM must be a full trainer checkpoint containing training_state.pt: ${RESUME_FROM}" >&2
    exit 7
  fi
fi

mkdir -p "${CACHE_ROOT}/xdg" "${CACHE_ROOT}/huggingface" "${CACHE_ROOT}/torch" "${CACHE_ROOT}/torchinductor" "${CACHE_ROOT}/triton" "${TMP_ROOT}"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export HF_HOME="${CACHE_ROOT}/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TORCH_HOME="${CACHE_ROOT}/torch"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
export TMPDIR="${TMP_ROOT}"
MAX_STEPS="${MAX_STEPS:-2073729}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-6144}"
SAVE_TOKEN_MILESTONES="${SAVE_TOKEN_MILESTONES:-0.5b,1b,1.5b,2b,2.5b,3b,3.5b,4b,4.5b,5b,5.5b,6b,6.5b,7b,7.5b,8b,8.5b,9b,9.5b,10b,10.5b,11b,11.5b,12b,12.5b,13b,13.5b,14b,14.5b,15b,15.5b,16b,16.5b,17b,17.5b,18b,18.5b,19b,19.5b,20b,20.5b,21b,21.5b,22b,22.5b,23b,23.5b,24b,24.5b,25b,25.5b,26b,26.5b,27b,27.5b,28b,28.5b,29b,29.5b,30b,30.5b,31b,31.5b,32b,32.5b,33b,33.5b}"
MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP:-12}"
STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS:-}"
ENABLE_PUBLIC_EVAL="${ENABLE_PUBLIC_EVAL:-1}"
EVAL_MAX_EXAMPLES_PER_BENCHMARK="${EVAL_MAX_EXAMPLES_PER_BENCHMARK:-50}"
EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-1}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda:0}"
EVAL_PAIR_BATCH_SIZE="${EVAL_PAIR_BATCH_SIZE:-1}"
PUBLIC_EVAL_MONITOR_METRIC="${PUBLIC_EVAL_MONITOR_METRIC:-overall_avg}"
BEST_CHECKPOINT_NAME="${BEST_CHECKPOINT_NAME:-checkpoint_best_public_macro}"

RESUME_ARGS=()
if [ -n "${RESUME_FROM}" ]; then
  RESUME_ARGS=(--resume-from "${RESUME_FROM}" --resume-strict-data-state)
fi

EVAL_ARGS=()
if [ "${ENABLE_PUBLIC_EVAL}" = "1" ]; then
  EVAL_ARGS=(
    --eval-public-on-save
    --eval-public-async-on-save
    --eval-public-on-token-milestones-only
    --eval-benchmark arc_challenge
    --eval-benchmark arc_easy
    --eval-benchmark boolq
    --eval-benchmark click
    --eval-benchmark commonsenseqa
    --eval-benchmark hellaswag
    --eval-benchmark kmmlu_pro
    --eval-benchmark kobalt_700
    --eval-benchmark mmlu
    --eval-benchmark mmlu_pro
    --eval-benchmark openbookqa
    --eval-benchmark truthfulqa_mc1
    --eval-benchmark winogrande
    --eval-max-examples-per-benchmark "${EVAL_MAX_EXAMPLES_PER_BENCHMARK}"
    --eval-cuda-visible-devices "${EVAL_CUDA_VISIBLE_DEVICES}"
    --eval-device "${EVAL_DEVICE}"
    --eval-pair-batch-size "${EVAL_PAIR_BATCH_SIZE}"
    --public-eval-monitor-metric "${PUBLIC_EVAL_MONITOR_METRIC}"
    --best-checkpoint-name "${BEST_CHECKPOINT_NAME}"
  )
fi

STOP_ARGS=()
if [ -n "${STOP_AFTER_SECONDS}" ]; then
  STOP_ARGS=(--stop-after-seconds "${STOP_AFTER_SECONDS}")
fi

"${PYTHON}" -u scripts/train_tiny_pretrain.py \
  --train-config "${TRAIN_CONFIG}" \
  --dataset "${DATASET_DIR}" \
  --tokenizer "${TOKENIZER}" \
  --model-config "${MODEL_CONFIG}" \
  --device cuda:0 \
  --prefer-shards \
  --max-steps "${MAX_STEPS}" \
  --save-every-steps "${SAVE_EVERY_STEPS}" \
  --save-token-milestones "${SAVE_TOKEN_MILESTONES}" \
  --max-checkpoints-to-keep "${MAX_CHECKPOINTS_TO_KEEP}" \
  "${RESUME_ARGS[@]}" \
  "${EVAL_ARGS[@]}" \
  "${STOP_ARGS[@]}"
