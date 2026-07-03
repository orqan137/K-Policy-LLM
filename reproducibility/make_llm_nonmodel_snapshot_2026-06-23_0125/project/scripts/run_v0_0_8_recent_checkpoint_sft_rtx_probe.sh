#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"

BASE_CHECKPOINT="${BASE_CHECKPOINT:-${PROJECT}/results/02_training_runs/pretrain_1p2b_v0_0_8_14shard_official_flash_compile_max_autotune_nocg_b4_accum3_2026-06-08_020728/checkpoint_step_00190464}"
POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v0_0_9_posttrain_final_source_grounded_dedup_2026-06-12_0500}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
MODEL_CONFIG="${MODEL_CONFIG:-${PROJECT}/configs/02_model/make_llm_1.2b.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT}/results/02_training_runs}"

cd "${PROJECT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

"${PYTHON}" -u scripts/train_tiny_reasoning_sft.py \
  --train-jsonl "${POSTTRAIN_PACK}/sft/train.jsonl" \
  --eval-jsonl "${POSTTRAIN_PACK}/sft/val.jsonl" \
  --tokenizer "${TOKENIZER}" \
  --model-config "${MODEL_CONFIG}" \
  --base-checkpoint "${BASE_CHECKPOINT}" \
  --output-root "${OUTPUT_ROOT}" \
  --device cuda:0 \
  --seq-len 2048 \
  --micro-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-5 \
  --weight-decay 0.01 \
  --max-steps 1000 \
  --max-eval-batches 8 \
  --eval-every-steps 200 \
  --save-every-steps 250 \
  --max-checkpoints-to-keep 4 \
  --best-checkpoint-name checkpoint_best_eval \
  --best-min-delta 0.001 \
  --gradient-checkpointing \
  --run-id-prefix v0_0_8_step190464_post_sft_rtx_probe \
  --run-type v0_0_8_recent_checkpoint_sft_rtx_probe \
  --seed 42
