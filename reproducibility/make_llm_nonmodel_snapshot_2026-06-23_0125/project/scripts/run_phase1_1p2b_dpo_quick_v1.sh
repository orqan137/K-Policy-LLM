#!/usr/bin/env bash
set -euo pipefail

cd /DATA/castle/projects/make_llm

RUN_TAG="${RUN_TAG:-2026-05-21_heuristic_dpo_quick_v1}"
LOG_DIR="results/02_training_runs/logs"
mkdir -p "${LOG_DIR}"

SFT_CHECKPOINT="${SFT_CHECKPOINT:-results/02_training_runs/phase1_1p2b_reasoning_sft_v1_2026-05-21_073011/checkpoint_final}"
TOKENIZER="${TOKENIZER:-data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
DPO_DIR="${DPO_DIR:-data/05_datasets/dpo/heuristic_preference_v1}"
SEQ_LEN="${SEQ_LEN:-2048}"
MAX_STEPS="${MAX_STEPS:-358}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LR="${LR:-5e-6}"
BETA="${BETA:-0.1}"

echo "[${RUN_TAG}] export heuristic DPO dataset $(date -u +%Y-%m-%dT%H:%M:%SZ)"
/DATA/castle/envs/make_llm/.venv/bin/python scripts/export_heuristic_dpo.py \
  --sft-dir data/05_datasets/sft/reasoning_full_v1 \
  --output-dir "${DPO_DIR}" \
  --splits train val

echo "[${RUN_TAG}] start DPO $(date -u +%Y-%m-%dT%H:%M:%SZ)"
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/DATA/castle/projects/workspace/scripts/memory_guard.sh wrap -- \
  /DATA/castle/envs/make_llm/.venv/bin/python -u scripts/train_reasoning_dpo.py \
    --train-jsonl "${DPO_DIR}/train.jsonl" \
    --eval-jsonl "${DPO_DIR}/val.jsonl" \
    --tokenizer "${TOKENIZER}" \
    --policy-checkpoint "${SFT_CHECKPOINT}" \
    --reference-checkpoint "${SFT_CHECKPOINT}" \
    --device cuda:0 \
    --seq-len "${SEQ_LEN}" \
    --micro-batch-size 1 \
    --gradient-accumulation-steps "${GRAD_ACCUM}" \
    --learning-rate "${LR}" \
    --beta "${BETA}" \
    --max-steps "${MAX_STEPS}" \
    --max-eval-batches 8 \
    --gradient-checkpointing \
    --run-id-prefix phase1_1p2b_reasoning_dpo_quick_v1 \
    --run-type heuristic_preference_dpo_quick_v1 \
  2>&1 | tee "${LOG_DIR}/phase1_1p2b_reasoning_dpo_quick_v1_${RUN_TAG}.log"

echo "[${RUN_TAG}] finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
