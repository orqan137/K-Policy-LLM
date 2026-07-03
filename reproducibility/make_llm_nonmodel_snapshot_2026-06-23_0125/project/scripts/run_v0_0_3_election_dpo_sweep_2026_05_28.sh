#!/usr/bin/env bash
set -euo pipefail

cd /DATA/castle/projects/make_llm

RUN_TAG="${RUN_TAG:-$(date -u +%Y-%m-%d_%H%M%S)}"
LOG_DIR="results/02_training_runs/logs"
mkdir -p "${LOG_DIR}"

BASE_POLICY="${BASE_POLICY:-results/02_training_runs/v0_0_3_macrobest_sft_lr5e_6_2026-05-28_112130/checkpoint_best_public_matched50_macro}"
TOKENIZER="${TOKENIZER:-data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
DPO_DIR="${DPO_DIR:-data/05_datasets/dpo/election_grounded_preference_v0_0_3_2026-05-28_1146}"
SEQ_LEN="${SEQ_LEN:-2048}"
MAX_STEPS="${MAX_STEPS:-768}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
MAX_EVAL_BATCHES="${MAX_EVAL_BATCHES:-16}"
PUBLIC_PAIR_BATCH_SIZE="${PUBLIC_PAIR_BATCH_SIZE:-16}"

echo "[v0_0_3_election_dpo_sweep] export DPO dataset ${RUN_TAG} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
/DATA/castle/envs/make_llm/.venv/bin/python scripts/export_election_grounded_dpo_v0_0_3.py \
  --sft-dir data/05_datasets/sft/election_grounded_v0_0_3 \
  --output-dir "${DPO_DIR}" \
  --splits train val

VARIANTS=(
  "lr5e_7_beta0_05:5e-7:0.05"
  "lr1e_6_beta0_10:1e-6:0.10"
)

for spec in "${VARIANTS[@]}"; do
  IFS=":" read -r NAME LR BETA <<< "${spec}"
  PREFIX="v0_0_3_election_dpo_${NAME}"
  echo "[${PREFIX}] start train $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  LOG_PATH="${LOG_DIR}/${PREFIX}_memory_guard_${RUN_TAG}.log" \
  MIN_MEM_AVAILABLE_GIB=64 \
  POLL_SECONDS=30 \
  BREACH_COUNT=2 \
  TERM_GRACE_SECONDS=30 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /DATA/castle/projects/workspace/scripts/memory_guard.sh wrap -- \
    /DATA/castle/envs/make_llm/.venv/bin/python -u scripts/train_reasoning_dpo.py \
      --train-jsonl "${DPO_DIR}/train.jsonl" \
      --eval-jsonl "${DPO_DIR}/val.jsonl" \
      --tokenizer "${TOKENIZER}" \
      --policy-checkpoint "${BASE_POLICY}" \
      --reference-checkpoint "${BASE_POLICY}" \
      --device cuda:0 \
      --seq-len "${SEQ_LEN}" \
      --micro-batch-size 1 \
      --gradient-accumulation-steps "${GRAD_ACCUM}" \
      --learning-rate "${LR}" \
      --beta "${BETA}" \
      --max-steps "${MAX_STEPS}" \
      --max-eval-batches "${MAX_EVAL_BATCHES}" \
      --gradient-checkpointing \
      --run-id-prefix "${PREFIX}" \
      --run-type election_grounded_dpo_v0_0_3_heuristic

  RUN_DIR="$(find results/02_training_runs -maxdepth 1 -type d -name "${PREFIX}_*" -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
  CHECKPOINT="${RUN_DIR}/checkpoint_final"
  echo "[${PREFIX}] run_dir=${RUN_DIR}"

  echo "[${PREFIX}] public matched50 eval $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=1 \
  /DATA/castle/envs/make_llm/.venv/bin/python scripts/evaluate_public_benchmarks.py \
    --checkpoint-dir "${CHECKPOINT}" \
    --tokenizer "${TOKENIZER}" \
    --run-alias "make_llm_${PREFIX}" \
    --checkpoint-alias checkpoint_final \
    --eval-tier "matched50_dpo_${NAME}" \
    --max-examples-per-benchmark 50 \
    --device cuda:0 \
    --pair-batch-size "${PUBLIC_PAIR_BATCH_SIZE}" \
    2>&1 | tee "${LOG_DIR}/${PREFIX}_checkpoint_final_matched50_${RUN_TAG}.log"

  echo "[${PREFIX}] private election heldout loss $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=1 \
  /DATA/castle/envs/make_llm/.venv/bin/python scripts/evaluate_sft_jsonl_loss.py \
    --checkpoint-dir "${CHECKPOINT}" \
    --jsonl data/05_datasets/eval/election_grounded_v0_0_3/eval.jsonl \
    --tokenizer "${TOKENIZER}" \
    --run-alias "make_llm_${PREFIX}" \
    --checkpoint-alias checkpoint_final \
    --eval-name heldout_eval_max128 \
    --device cuda:0 \
    --seq-len 4096 \
    --batch-size 1 \
    --max-examples 128 \
    2>&1 | tee "${LOG_DIR}/${PREFIX}_checkpoint_final_heldout_loss_${RUN_TAG}.log"

  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=1 \
  /DATA/castle/envs/make_llm/.venv/bin/python scripts/evaluate_sft_jsonl_loss.py \
    --checkpoint-dir "${CHECKPOINT}" \
    --jsonl data/05_datasets/eval/election_grounded_v0_0_3/numeric_eval.jsonl \
    --tokenizer "${TOKENIZER}" \
    --run-alias "make_llm_${PREFIX}" \
    --checkpoint-alias checkpoint_final \
    --eval-name numeric_eval_full \
    --device cuda:0 \
    --seq-len 4096 \
    --batch-size 1 \
    2>&1 | tee "${LOG_DIR}/${PREFIX}_checkpoint_final_numeric_loss_${RUN_TAG}.log"
done

echo "[v0_0_3_election_dpo_sweep] finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
