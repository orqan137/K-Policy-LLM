#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"

CPT_CHECKPOINT="${CPT_CHECKPOINT:-${PROJECT}/results/02_training_runs/pretrain_1p2b_v0_0_8_step190464_cpt_law_policy_rtx_initweights_2026-06-12_051709/checkpoint_final}"
POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v0_0_9_posttrain_final_source_grounded_dedup_2026-06-12_0500}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT}/results/02_training_runs}"

cd "${PROJECT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

"${PYTHON}" -u scripts/train_reasoning_dpo.py \
  --train-jsonl "${POSTTRAIN_PACK}/dpo/train.jsonl" \
  --eval-jsonl "${POSTTRAIN_PACK}/dpo/val.jsonl" \
  --tokenizer "${TOKENIZER}" \
  --policy-checkpoint "${CPT_CHECKPOINT}" \
  --reference-checkpoint "${CPT_CHECKPOINT}" \
  --output-root "${OUTPUT_ROOT}" \
  --device cuda:0 \
  --seq-len 1536 \
  --micro-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 5e-6 \
  --weight-decay 0.0 \
  --beta 0.1 \
  --max-steps 512 \
  --max-eval-batches 8 \
  --gradient-checkpointing \
  --run-id-prefix v0_0_8_step190464_cpt_direct_dpo_compare \
  --run-type v0_0_8_cpt_direct_dpo_compare \
  --seed 42
