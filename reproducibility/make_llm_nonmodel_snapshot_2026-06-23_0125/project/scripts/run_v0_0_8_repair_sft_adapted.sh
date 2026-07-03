#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"

BASE_CHECKPOINT="${PROJECT}/results/02_training_runs/pretrain_1p2b_v0_0_8_step190464_cpt_law_policy_rtx_initweights_2026-06-12_051709/checkpoint_final"
SFT_PACK="${PROJECT}/data/05_datasets/posttrain/v0_0_8_adapted_sft_repair_curriculum_64k_seq2048_2026-06-12_0801"
TOKENIZER="${PROJECT}/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model"
MODEL_CONFIG="${PROJECT}/configs/02_model/make_llm_1.2b.yaml"
OUTPUT_ROOT="${PROJECT}/results/02_training_runs"

cd "${PROJECT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-64}"
export POLL_SECONDS="${POLL_SECONDS:-10}"
export BREACH_COUNT="${BREACH_COUNT:-3}"
export LOG_PATH="${LOG_PATH:-${PROJECT}/results/run_logs/v0_0_8_step190464_cpt_sft_repair64k_adapted.memory_guard.log}"

"${MEMORY_GUARD}" wrap -- \
  "${PYTHON}" -u scripts/train_tiny_reasoning_sft.py \
    --train-jsonl "${SFT_PACK}/sft/train.jsonl" \
    --eval-jsonl "${SFT_PACK}/sft/val.jsonl" \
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
    --max-steps 6000 \
    --max-eval-batches 64 \
    --eval-every-steps 500 \
    --save-every-steps 1000 \
    --max-checkpoints-to-keep 4 \
    --best-checkpoint-name checkpoint_best_eval \
    --best-min-delta 0.003 \
    --gradient-checkpointing \
    --run-id-prefix v0_0_8_step190464_cpt_sft_repair64k_adapted \
    --run-type v0_0_8_cpt_sft_repair64k_adapted \
    --seed 42
