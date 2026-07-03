#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"
cd "${PROJECT}"

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
LOG_DIR="${PROJECT}/results/02_training_runs/logs"
mkdir -p "${LOG_DIR}"

TRAIN_JSONL="${TRAIN_JSONL:-data/05_datasets/sft/election_grounded_v0_0_3/train.jsonl}"
EVAL_JSONL="${EVAL_JSONL:-data/05_datasets/sft/election_grounded_v0_0_3/val.jsonl}"
TOKENIZER="${TOKENIZER:-data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/02_model/make_llm_1.2b.yaml}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-results/02_training_runs/pretrain_1p2b_v0_0_3_scratch_full_election_overnight_2026-05-27_122051/checkpoint_step_00019200}"
SEQ_LEN="${SEQ_LEN:-4096}"
MAX_STEPS="${MAX_STEPS:-120}"
EVAL_EVERY_STEPS="${EVAL_EVERY_STEPS:-30}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-30}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
MAX_EVAL_BATCHES="${MAX_EVAL_BATCHES:-8}"
EVAL_PAIR_BATCH_SIZE="${EVAL_PAIR_BATCH_SIZE:-16}"
MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-64}"
POLL_SECONDS="${POLL_SECONDS:-30}"
BREACH_COUNT="${BREACH_COUNT:-2}"
TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS:-30}"
RUN_TAG="${RUN_TAG:-${STAMP}}"

LR_LIST=(${LR_LIST:-5e-7 1e-6 2e-6 5e-6})
CHECKPOINTS=(
  checkpoint_step_00000030
  checkpoint_step_00000060
  checkpoint_step_00000090
  checkpoint_step_00000120
  checkpoint_best_eval
  checkpoint_final
)

for LR in "${LR_LIST[@]}"; do
  LR_TAG="${LR//./p}"
  LR_TAG="${LR_TAG//-/_}"
  PREFIX="v0_0_3_macrobest_sft_lr${LR_TAG}"
  TRAIN_LOG="${LOG_DIR}/${PREFIX}_memory_guard_${RUN_TAG}.log"
  echo "[${PREFIX}] start train $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  LOG_PATH="${TRAIN_LOG}" \
  MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
  POLL_SECONDS="${POLL_SECONDS}" \
  BREACH_COUNT="${BREACH_COUNT}" \
  TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS}" \
  SCOPE_ROOT="${PROJECT}" \
  "${MEMORY_GUARD}" wrap -- \
    /DATA/castle/envs/make_llm/.venv/bin/python -u scripts/train_tiny_reasoning_sft.py \
      --train-jsonl "${TRAIN_JSONL}" \
      --eval-jsonl "${EVAL_JSONL}" \
      --tokenizer "${TOKENIZER}" \
      --model-config "${MODEL_CONFIG}" \
      --base-checkpoint "${BASE_CHECKPOINT}" \
      --device cuda:0 \
      --seq-len "${SEQ_LEN}" \
      --micro-batch-size 1 \
      --gradient-accumulation-steps "${GRAD_ACCUM}" \
      --learning-rate "${LR}" \
      --max-steps "${MAX_STEPS}" \
      --max-eval-batches "${MAX_EVAL_BATCHES}" \
      --eval-every-steps "${EVAL_EVERY_STEPS}" \
      --save-every-steps "${SAVE_EVERY_STEPS}" \
      --max-checkpoints-to-keep 8 \
      --best-checkpoint-name checkpoint_best_eval \
      --gradient-checkpointing \
      --run-id-prefix "${PREFIX}" \
      --run-type "election_grounded_sft_v0_0_3_macrobest_lr_sweep"

  RUN_DIR="$(find results/02_training_runs -maxdepth 1 -type d -name "${PREFIX}_*" -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)"
  if [ -z "${RUN_DIR}" ] || [ ! -d "${RUN_DIR}" ]; then
    echo "[${PREFIX}] missing run dir" >&2
    exit 1
  fi
  echo "[${PREFIX}] run_dir=${RUN_DIR}"

  for CHECKPOINT in "${CHECKPOINTS[@]}"; do
    if [ ! -d "${RUN_DIR}/${CHECKPOINT}" ]; then
      continue
    fi
    EVAL_LOG="${LOG_DIR}/${PREFIX}_${CHECKPOINT}_matched50_${RUN_TAG}.log"
    echo "[${PREFIX}] eval ${CHECKPOINT} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    /DATA/castle/envs/make_llm/.venv/bin/python -u scripts/evaluate_public_benchmarks.py \
      --checkpoint-dir "${RUN_DIR}/${CHECKPOINT}" \
      --tokenizer "${TOKENIZER}" \
      --max-examples-per-benchmark 50 \
      --device cuda:0 \
      --eval-tier "matched50_macrobest_sft_${LR_TAG}" \
      --run-alias "make_llm_${PREFIX}" \
      --checkpoint-alias "${CHECKPOINT}" \
      --pair-batch-size "${EVAL_PAIR_BATCH_SIZE}" \
      >"${EVAL_LOG}" 2>&1
  done
done

echo "[v0_0_3_macrobest_sft_sweep] finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

