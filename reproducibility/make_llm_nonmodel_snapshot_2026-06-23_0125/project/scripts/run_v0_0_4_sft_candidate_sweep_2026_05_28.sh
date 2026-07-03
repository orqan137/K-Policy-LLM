#!/usr/bin/env bash
set -euo pipefail

cd /DATA/castle/projects/make_llm

RUN_TAG="${RUN_TAG:-$(date -u +%Y-%m-%d_%H%M%S)}"
LOG_DIR="results/02_training_runs/logs"
mkdir -p "${LOG_DIR}"

BASE_CHECKPOINT="${BASE_CHECKPOINT:-results/02_training_runs/pretrain_3b_v0_0_4_scratch_full_election_overnight_2026-05-27_214005/checkpoint_best_public}"
TOKENIZER="${TOKENIZER:-data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/02_model/make_llm_3.00b_2560h_48l_probe.yaml}"
TRAIN_JSONL="${TRAIN_JSONL:-data/05_datasets/sft/election_grounded_v0_0_3/train.jsonl}"
EVAL_JSONL="${EVAL_JSONL:-data/05_datasets/sft/election_grounded_v0_0_3/val.jsonl}"
MAX_STEPS="${MAX_STEPS:-90}"
PUBLIC_PAIR_BATCH_SIZE="${PUBLIC_PAIR_BATCH_SIZE:-1}"

LRS=("${@:-5e-7 1e-6 2e-6 5e-6}")
if [ "$#" -eq 0 ]; then
  LRS=("5e-7" "1e-6" "2e-6" "5e-6")
fi

for LR in "${LRS[@]}"; do
  LR_TAG="${LR//./p}"
  LR_TAG="${LR_TAG//-/_}"
  PREFIX="v0_0_4_sft_bestpublic_lr${LR_TAG}"
  echo "[${PREFIX}] start train $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  LOG_PATH="${LOG_DIR}/${PREFIX}_memory_guard_${RUN_TAG}.log" \
  MIN_MEM_AVAILABLE_GIB=64 \
  POLL_SECONDS=30 \
  BREACH_COUNT=2 \
  TERM_GRACE_SECONDS=30 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /DATA/castle/projects/workspace/scripts/memory_guard.sh wrap -- \
    /DATA/castle/envs/make_llm/.venv/bin/python -u scripts/train_tiny_reasoning_sft.py \
      --train-jsonl "${TRAIN_JSONL}" \
      --eval-jsonl "${EVAL_JSONL}" \
      --tokenizer "${TOKENIZER}" \
      --model-config "${MODEL_CONFIG}" \
      --base-checkpoint "${BASE_CHECKPOINT}" \
      --device cuda:0 \
      --seq-len 4096 \
      --micro-batch-size 1 \
      --gradient-accumulation-steps 16 \
      --learning-rate "${LR}" \
      --max-steps "${MAX_STEPS}" \
      --max-eval-batches 8 \
      --eval-every-steps 30 \
      --save-every-steps 30 \
      --max-checkpoints-to-keep 8 \
      --best-checkpoint-name checkpoint_best_eval \
      --gradient-checkpointing \
      --run-id-prefix "${PREFIX}" \
      --run-type election_grounded_sft_v0_0_4_candidate_sweep

  RUN_DIR="$(find results/02_training_runs -maxdepth 1 -type d -name "${PREFIX}_*" -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
  echo "[${PREFIX}] run_dir=${RUN_DIR}"

  for CHECKPOINT_NAME in checkpoint_step_00000030 checkpoint_step_00000060 checkpoint_step_00000090 checkpoint_best_eval checkpoint_final; do
    CHECKPOINT="${RUN_DIR}/${CHECKPOINT_NAME}"
    if [ ! -d "${CHECKPOINT}" ]; then
      continue
    fi
    echo "[${PREFIX}] public eval ${CHECKPOINT_NAME} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=0 \
    /DATA/castle/envs/make_llm/.venv/bin/python scripts/evaluate_public_benchmarks.py \
      --checkpoint-dir "${CHECKPOINT}" \
      --tokenizer "${TOKENIZER}" \
      --run-alias "make_llm_${PREFIX}" \
      --checkpoint-alias "${CHECKPOINT_NAME}" \
      --eval-tier "matched50_sft_${LR_TAG}" \
      --max-examples-per-benchmark 50 \
      --device cuda:0 \
      --pair-batch-size "${PUBLIC_PAIR_BATCH_SIZE}" \
      2>&1 | tee "${LOG_DIR}/${PREFIX}_${CHECKPOINT_NAME}_matched50_${RUN_TAG}.log"

    echo "[${PREFIX}] private loss ${CHECKPOINT_NAME} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES=0 \
    /DATA/castle/envs/make_llm/.venv/bin/python scripts/evaluate_sft_jsonl_loss.py \
      --checkpoint-dir "${CHECKPOINT}" \
      --jsonl data/05_datasets/eval/election_grounded_v0_0_3/eval.jsonl \
      --tokenizer "${TOKENIZER}" \
      --run-alias "make_llm_${PREFIX}" \
      --checkpoint-alias "${CHECKPOINT_NAME}" \
      --eval-name heldout_eval_max128 \
      --device cuda:0 \
      --seq-len 4096 \
      --batch-size 1 \
      --max-examples 128 \
      2>&1 | tee "${LOG_DIR}/${PREFIX}_${CHECKPOINT_NAME}_heldout_loss_${RUN_TAG}.log"
  done
done

echo "[v0_0_4_sft_candidate_sweep] finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
