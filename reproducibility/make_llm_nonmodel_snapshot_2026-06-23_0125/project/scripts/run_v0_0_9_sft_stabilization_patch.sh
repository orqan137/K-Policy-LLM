#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
MEMORY_GUARD="${MEMORY_GUARD:-/DATA/castle/projects/workspace/scripts/memory_guard.sh}"
PATCH_PACK="${PATCH_PACK:-${PROJECT}/data/05_datasets/posttrain/v0_0_9_sft_stabilization_patch_2026-06-15_0541}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model}"
MODEL_CONFIG="${MODEL_CONFIG:-${PROJECT}/configs/02_model/make_llm_1.2b_v0_0_9_80k.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT}/results/02_training_runs}"
LOG_DIR="${LOG_DIR:-${PROJECT}/results/run_logs}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
TRAIN_GPU="${TRAIN_GPU:-0}"

: "${BASE_CHECKPOINT:?Set BASE_CHECKPOINT to the main SFT checkpoint to stabilize.}"

SEQ_LEN="${SEQ_LEN:-4096}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
LEARNING_RATE="${LEARNING_RATE:-5e-6}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
MAX_STEPS="${MAX_STEPS:-1072}"
MAX_EVAL_BATCHES="${MAX_EVAL_BATCHES:-64}"
EVAL_EVERY_STEPS="${EVAL_EVERY_STEPS:-250}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-500}"
MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP:-4}"
MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-96}"
RUN_ID_PREFIX="${RUN_ID_PREFIX:-v0_0_9_sft_stabilized}"

require_under_castle() {
  local path="$1"
  case "${path}" in
    /DATA/castle/*) ;;
    *) echo "path escapes /DATA/castle: ${path}" >&2; exit 2 ;;
  esac
}

for path in "${PYTHON}" "${MEMORY_GUARD}" "${PATCH_PACK}" "${TOKENIZER}" "${MODEL_CONFIG}" "${BASE_CHECKPOINT}" "${OUTPUT_ROOT}" "${LOG_DIR}"; do
  require_under_castle "${path}"
done

for path in "${PYTHON}" "${MEMORY_GUARD}" "${PATCH_PACK}" "${TOKENIZER}" "${MODEL_CONFIG}" "${BASE_CHECKPOINT}"; do
  if [ ! -e "${path}" ]; then
    echo "missing required path: ${path}" >&2
    exit 2
  fi
done

mkdir -p "${OUTPUT_ROOT}" "${LOG_DIR}"

LOG_PATH="${LOG_DIR}/v0_0_9_sft_stabilization_${RUN_STAMP}.log"
GUARD_LOG="${LOG_DIR}/v0_0_9_sft_stabilization_${RUN_STAMP}.memory_guard.log"

{
  echo "sft_stabilization_started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "base_checkpoint=${BASE_CHECKPOINT}"
  echo "patch_pack=${PATCH_PACK}"
  echo "train_gpu=${TRAIN_GPU}"
  echo "max_steps=${MAX_STEPS}"
  echo "effective_batch_size=$((MICRO_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))"
  free -h
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
} | tee "${LOG_PATH}"

cd "${PROJECT}"

LOG_PATH="${GUARD_LOG}" \
MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
"${MEMORY_GUARD}" wrap -- \
  env CUDA_VISIBLE_DEVICES="${TRAIN_GPU}" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  "${PYTHON}" -u scripts/train_tiny_reasoning_sft.py \
    --train-jsonl "${PATCH_PACK}/sft/train.jsonl" \
    --eval-jsonl "${PATCH_PACK}/sft/val.jsonl" \
    --tokenizer "${TOKENIZER}" \
    --model-config "${MODEL_CONFIG}" \
    --base-checkpoint "${BASE_CHECKPOINT}" \
    --output-root "${OUTPUT_ROOT}" \
    --device cuda:0 \
    --seq-len "${SEQ_LEN}" \
    --micro-batch-size "${MICRO_BATCH_SIZE}" \
    --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}" \
    --learning-rate "${LEARNING_RATE}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --max-steps "${MAX_STEPS}" \
    --max-eval-batches "${MAX_EVAL_BATCHES}" \
    --eval-every-steps "${EVAL_EVERY_STEPS}" \
    --save-every-steps "${SAVE_EVERY_STEPS}" \
    --max-checkpoints-to-keep "${MAX_CHECKPOINTS_TO_KEEP}" \
    --best-checkpoint-name checkpoint_best_eval \
    --best-min-delta 0.001 \
    --gradient-checkpointing \
    --run-id-prefix "${RUN_ID_PREFIX}" \
    --run-type v0_0_9_sft_stabilization \
    --seed 909 \
  2>&1 | tee -a "${LOG_PATH}"

echo "sft_stabilization_finished_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "${LOG_PATH}"
