#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
cd "${PROJECT}"

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${TARGET_CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

TRAIN_CONFIG="${TRAIN_CONFIG:-configs/03_train/pretrain_1b_v0_0_7_full_unique_22b_fast_resume_b3.yaml}"
DATASET_DIR="${DATASET_DIR:-data/05_datasets/pretrain/v0_0_7_all_sources_full_unique_2026-06-01_080232}"
RESUME_FROM="${RESUME_FROM:-results/02_training_runs/pretrain_1b_v0_0_7_full_unique_22b_2026-06-02_033203/checkpoint_step_00196608}"
MAX_STEPS="${MAX_STEPS:-1934901}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-8190}"
SAVE_TOKEN_MILESTONES="${SAVE_TOKEN_MILESTONES:-3b,6b,9b,12b,15b,18b,21b}"
MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP:-12}"
STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS:-}"
ENABLE_PUBLIC_EVAL="${ENABLE_PUBLIC_EVAL:-1}"
EVAL_MAX_EXAMPLES_PER_BENCHMARK="${EVAL_MAX_EXAMPLES_PER_BENCHMARK:-50}"
EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-1}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda:0}"
EVAL_PAIR_BATCH_SIZE="${EVAL_PAIR_BATCH_SIZE:-1}"
PUBLIC_EVAL_MONITOR_METRIC="${PUBLIC_EVAL_MONITOR_METRIC:-overall_avg}"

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
    --best-checkpoint-name checkpoint_best_public_macro
  )
fi

STOP_ARGS=()
if [ -n "${STOP_AFTER_SECONDS}" ]; then
  STOP_ARGS=(--stop-after-seconds "${STOP_AFTER_SECONDS}")
fi

"${PYTHON}" -u scripts/train_tiny_pretrain.py \
  --train-config "${TRAIN_CONFIG}" \
  --dataset "${DATASET_DIR}" \
  --tokenizer data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model \
  --model-config configs/02_model/make_llm_1.0b.yaml \
  --device cuda:0 \
  --prefer-shards \
  --resume-from "${RESUME_FROM}" \
  --max-steps "${MAX_STEPS}" \
  --save-every-steps "${SAVE_EVERY_STEPS}" \
  --save-token-milestones "${SAVE_TOKEN_MILESTONES}" \
  --max-checkpoints-to-keep "${MAX_CHECKPOINTS_TO_KEEP}" \
  "${EVAL_ARGS[@]}" \
  "${STOP_ARGS[@]}"
