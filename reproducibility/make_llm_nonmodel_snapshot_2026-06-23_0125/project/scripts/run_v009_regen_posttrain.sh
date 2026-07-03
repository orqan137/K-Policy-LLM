#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"

export POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v009_regen_posttrain_20260615_0631_audited}"
export TARGET_EVAL_DIR="${TARGET_EVAL_DIR:-${POSTTRAIN_PACK}/target_eval}"

export RUN_STAMP="${RUN_STAMP:-v009_regen_$(date -u +%Y-%m-%d_%H%M)}"
export SFT_PREFIX="${SFT_PREFIX:-v0_0_9_regen_cpt_sft}"
export DPO_PREFIX="${DPO_PREFIX:-v0_0_9_regen_cpt_sft_dpo}"
export GRPO_PREFIX="${GRPO_PREFIX:-v0_0_9_regen_cpt_sft_dpo_grpo_numeric}"

# One epoch over the regenerated 9,004-row SFT train split with effective batch 8.
export SFT_MAX_STEPS="${SFT_MAX_STEPS:-1126}"
export SFT_EVAL_EVERY_STEPS="${SFT_EVAL_EVERY_STEPS:-188}"
export SFT_SAVE_EVERY_STEPS="${SFT_SAVE_EVERY_STEPS:-376}"
export SFT_MAX_EVAL_BATCHES="${SFT_MAX_EVAL_BATCHES:-64}"

export DPO_MAX_STEPS="${DPO_MAX_STEPS:-$(wc -l < "${POSTTRAIN_PACK}/dpo/train.jsonl")}"
export GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-$(wc -l < "${POSTTRAIN_PACK}/grpo_numeric/train.jsonl")}"

export PIPE_LOG="${PIPE_LOG:-${PROJECT}/results/run_logs/v009_regen_posttrain_${RUN_STAMP}.log}"
export GUARD_LOG="${GUARD_LOG:-${PROJECT}/results/run_logs/v009_regen_posttrain_${RUN_STAMP}.memory_guard.log}"
export LAUNCH_MANIFEST="${LAUNCH_MANIFEST:-${PROJECT}/results/run_manifests/v009_regen_posttrain_${RUN_STAMP}.launch.json}"

exec "${PROJECT}/scripts/run_v0_0_9_targeted_posttrain_cpt_sft_dpo_grpo.sh"
