#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"

TRAIN_CONFIG="${TRAIN_CONFIG:-${PROJECT}/configs/03_train/pretrain_1p2b_v0_0_8_step190464_cpt_law_policy_rtx.yaml}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${PROJECT}/results/02_training_runs/pretrain_1p2b_v0_0_8_14shard_official_flash_compile_max_autotune_nocg_b4_accum3_2026-06-08_020728/checkpoint_step_00190464}"
CPT_DATASET="${CPT_DATASET:-${PROJECT}/data/05_datasets/cpt/v0_0_8_step190464_64k_cpt_2026-06-12_051505/combined_2048_shuffle}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
MODEL_CONFIG="${MODEL_CONFIG:-${PROJECT}/configs/02_model/make_llm_1.2b.yaml}"

cd "${PROJECT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

"${PYTHON}" -u scripts/train_tiny_pretrain.py \
  --train-config "${TRAIN_CONFIG}" \
  --dataset "${CPT_DATASET}" \
  --tokenizer "${TOKENIZER}" \
  --model-config "${MODEL_CONFIG}" \
  --resume-from "${BASE_CHECKPOINT}" \
  --resume-model-only \
  --device cuda:0 \
  --max-steps 3496 \
  --save-every-steps 872 \
  --max-checkpoints-to-keep 4
