#!/usr/bin/env bash
set -euo pipefail

cd /DATA/castle

RUN_STAMP="v009_15b_cpt_sft_dpo_v17_full1ep_$(date -u +%Y-%m-%d_%H%M)"

BASE_CHECKPOINT=/DATA/castle/projects/make_llm/results/02_training_runs/v0_0_9_15b/checkpoint \
POSTTRAIN_PACK=/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_general_policy_sft_mega_v17_refusal_phrase_cleanup_2026-06-15_1630 \
RUN_STAMP="${RUN_STAMP}" \
CUDA_VISIBLE_DEVICES=0 \
RUN_GRPO_NUMERIC=0 \
CPT_PREFIX=pretrain_1p2b_v0_0_9_targeted_clean_cpt \
SFT_PREFIX=v0_0_9_15b_v17_cpt_sft_full1ep \
DPO_PREFIX=v0_0_9_15b_v17_cpt_sft_dpo_full1ep \
CPT_MAX_STEPS=4408 \
CPT_SAVE_EVERY_STEPS=1104 \
SFT_SEQ_LEN=1024 \
SFT_MICRO_BATCH_SIZE=4 \
SFT_GRADIENT_ACCUMULATION_STEPS=2 \
SFT_MAX_STEPS=97862 \
SFT_EVAL_EVERY_STEPS=5000 \
SFT_SAVE_EVERY_STEPS=10000 \
SFT_MAX_EVAL_BATCHES=128 \
DPO_SEQ_LEN=2048 \
DPO_MICRO_BATCH_SIZE=2 \
DPO_GRADIENT_ACCUMULATION_STEPS=4 \
DPO_MAX_STEPS=11632 \
DPO_MAX_EVAL_BATCHES=64 \
TARGET_EVAL_LIMIT_PER_TASK=80 \
TARGET_EVAL_MAX_NEW_TOKENS=220 \
/DATA/castle/projects/make_llm/scripts/run_v0_0_9_targeted_posttrain_cpt_sft_dpo_grpo.sh
