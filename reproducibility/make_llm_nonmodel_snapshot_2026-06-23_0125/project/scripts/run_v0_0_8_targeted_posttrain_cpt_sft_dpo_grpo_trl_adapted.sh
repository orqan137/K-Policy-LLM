#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"

RUN_STAMP="${RUN_STAMP:-$(date -u +%Y-%m-%d_%H%M)}"
TRAIN_CONFIG="${TRAIN_CONFIG:-${PROJECT}/configs/03_train/pretrain_1p2b_v0_0_8_step190464_cpt_law_policy_rtx.yaml}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${PROJECT}/results/02_training_runs/pretrain_1p2b_v0_0_8_14shard_official_flash_compile_max_autotune_nocg_b4_accum3_2026-06-08_020728/checkpoint_step_00190464}"
CPT_DATASET="${CPT_DATASET:-${PROJECT}/data/05_datasets/cpt/v0_0_8_step190464_targeted_clean_cpt_64k_2026-06-15_010827/combined_2048_shuffle}"
POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v0_0_8_adapted_targeted_posttrain_64k_2026-06-15_010611}"
SFT_PACK="${SFT_PACK:-${POSTTRAIN_PACK}}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
MODEL_CONFIG="${MODEL_CONFIG:-${PROJECT}/configs/02_model/make_llm_1.2b.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT}/results/02_training_runs}"

DPO_TRAIN="${DPO_TRAIN:-${POSTTRAIN_PACK}/dpo/train.jsonl}"
DPO_VAL="${DPO_VAL:-${POSTTRAIN_PACK}/dpo/val.jsonl}"
GRPO_TRAIN="${GRPO_TRAIN:-${POSTTRAIN_PACK}/grpo_numeric/train.jsonl}"
GRPO_VAL="${GRPO_VAL:-${POSTTRAIN_PACK}/grpo_numeric/val.jsonl}"

CPT_MAX_STEPS="${CPT_MAX_STEPS:-3337}"
CPT_SAVE_EVERY_STEPS="${CPT_SAVE_EVERY_STEPS:-834}"
CPT_MAX_CHECKPOINTS_TO_KEEP="${CPT_MAX_CHECKPOINTS_TO_KEEP:-4}"
SFT_MAX_STEPS="${SFT_MAX_STEPS:-8500}"
SFT_SEQ_LEN="${SFT_SEQ_LEN:-2048}"
SFT_EVAL_EVERY_STEPS="${SFT_EVAL_EVERY_STEPS:-500}"
SFT_SAVE_EVERY_STEPS="${SFT_SAVE_EVERY_STEPS:-1000}"
SFT_MAX_EVAL_BATCHES="${SFT_MAX_EVAL_BATCHES:-64}"
SFT_MAX_TRAIN_EXAMPLES="${SFT_MAX_TRAIN_EXAMPLES:-}"
SFT_MAX_EVAL_EXAMPLES="${SFT_MAX_EVAL_EXAMPLES:-}"
DPO_MAX_STEPS="${DPO_MAX_STEPS:-$(wc -l < "${DPO_TRAIN}")}"
DPO_SEQ_LEN="${DPO_SEQ_LEN:-1536}"
DPO_MAX_TRAIN_EXAMPLES="${DPO_MAX_TRAIN_EXAMPLES:-}"
DPO_MAX_EVAL_EXAMPLES="${DPO_MAX_EVAL_EXAMPLES:-}"
DPO_MAX_EVAL_BATCHES="${DPO_MAX_EVAL_BATCHES:-64}"
GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-$(wc -l < "${GRPO_TRAIN}")}"
GRPO_MAX_TRAIN_EXAMPLES="${GRPO_MAX_TRAIN_EXAMPLES:-}"
GRPO_MAX_EVAL_EXAMPLES="${GRPO_MAX_EVAL_EXAMPLES:-128}"
GRPO_NUM_GENERATIONS="${GRPO_NUM_GENERATIONS:-2}"
GRPO_PER_DEVICE_BATCH="${GRPO_PER_DEVICE_BATCH:-${GRPO_NUM_GENERATIONS}}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"

LOG_DIR="${PROJECT}/results/run_logs"
PIPE_LOG="${PIPE_LOG:-${LOG_DIR}/v0_0_8_step190464_targeted_posttrain_cpt_sft_dpo_grpo_trl_adapted_${RUN_STAMP}.tmux.log}"
GUARD_LOG="${GUARD_LOG:-${LOG_DIR}/v0_0_8_step190464_targeted_posttrain_cpt_sft_dpo_grpo_trl_adapted_${RUN_STAMP}.memory_guard.log}"
CPT_PREFIX="${CPT_PREFIX:-pretrain_1p2b_v0_0_8_step190464_cpt_targeted_clean_rtx_initweights}"
SFT_PREFIX="${SFT_PREFIX:-v0_0_8_step190464_targeted_cpt_sft_adapted}"
DPO_PREFIX="${DPO_PREFIX:-v0_0_8_step190464_targeted_cpt_sft_dpo_adapted}"
GRPO_PREFIX="${GRPO_PREFIX:-v0_0_8_step190464_targeted_cpt_sft_dpo_grpo_trl_numeric_adapted}"

mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}"
exec > >(tee -a "${PIPE_LOG}") 2>&1

cd "${PROJECT}"

export CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-64}"
export POLL_SECONDS="${POLL_SECONDS:-10}"
export BREACH_COUNT="${BREACH_COUNT:-3}"
export LOG_PATH="${GUARD_LOG}"

echo "run_stamp=${RUN_STAMP}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
echo "base_checkpoint=${BASE_CHECKPOINT}"
echo "train_config=${TRAIN_CONFIG}"
echo "cpt_dataset=${CPT_DATASET}"
echo "sft_pack=${SFT_PACK}"
echo "posttrain_pack=${POSTTRAIN_PACK}"
echo "dpo_train=${DPO_TRAIN}"
echo "dpo_val=${DPO_VAL}"
echo "grpo_train=${GRPO_TRAIN}"
echo "grpo_val=${GRPO_VAL}"
echo "cpt_max_steps=${CPT_MAX_STEPS}"
echo "sft_max_steps=${SFT_MAX_STEPS}"
echo "sft_seq_len=${SFT_SEQ_LEN}"
echo "dpo_max_steps=${DPO_MAX_STEPS}"
echo "dpo_seq_len=${DPO_SEQ_LEN}"
echo "grpo_max_steps=${GRPO_MAX_STEPS}"
echo "grpo_num_generations=${GRPO_NUM_GENERATIONS}"
echo "grpo_per_device_batch=${GRPO_PER_DEVICE_BATCH}"
echo "pipe_log=${PIPE_LOG}"
echo "guard_log=${GUARD_LOG}"

for path in \
  "${PYTHON}" \
  "${MEMORY_GUARD}" \
  "${TRAIN_CONFIG}" \
  "${BASE_CHECKPOINT}" \
  "${CPT_DATASET}" \
  "${SFT_PACK}/sft/train.jsonl" \
  "${SFT_PACK}/sft/val.jsonl" \
  "${POSTTRAIN_PACK}" \
  "${TOKENIZER}" \
  "${MODEL_CONFIG}" \
  "${DPO_TRAIN}" \
  "${DPO_VAL}" \
  "${GRPO_TRAIN}" \
  "${GRPO_VAL}"; do
  if [ ! -e "${path}" ]; then
    echo "missing required path: ${path}" >&2
    exit 1
  fi
done

find_latest_checkpoint() {
  local prefix="$1"
  OUTPUT_ROOT="${OUTPUT_ROOT}" RUN_PREFIX="${prefix}" "${PYTHON}" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["OUTPUT_ROOT"])
prefix = os.environ["RUN_PREFIX"] + "_"
candidates = sorted(root.glob(prefix + "*"), key=lambda path: path.stat().st_mtime, reverse=True)
for run_dir in candidates:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        continue
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checkpoint = summary.get("checkpoint")
    if checkpoint and Path(checkpoint).exists():
        print(checkpoint)
        raise SystemExit(0)
raise SystemExit(f"could not find checkpoint for prefix={prefix!r}")
PY
}

echo "stage=cpt status=started"
"${MEMORY_GUARD}" wrap -- \
  "${PYTHON}" -u scripts/train_tiny_pretrain.py \
    --train-config "${TRAIN_CONFIG}" \
    --dataset "${CPT_DATASET}" \
    --tokenizer "${TOKENIZER}" \
    --model-config "${MODEL_CONFIG}" \
    --resume-from "${BASE_CHECKPOINT}" \
    --resume-model-only \
    --device cuda:0 \
    --max-steps "${CPT_MAX_STEPS}" \
    --save-every-steps "${CPT_SAVE_EVERY_STEPS}" \
    --max-checkpoints-to-keep "${CPT_MAX_CHECKPOINTS_TO_KEEP}"

CPT_CHECKPOINT="$(find_latest_checkpoint "${CPT_PREFIX}")"
echo "stage=cpt status=completed checkpoint=${CPT_CHECKPOINT}"

SFT_EXTRA_ARGS=()
if [ -n "${SFT_MAX_TRAIN_EXAMPLES}" ]; then
  SFT_EXTRA_ARGS+=(--max-train-examples "${SFT_MAX_TRAIN_EXAMPLES}")
fi
if [ -n "${SFT_MAX_EVAL_EXAMPLES}" ]; then
  SFT_EXTRA_ARGS+=(--max-eval-examples "${SFT_MAX_EVAL_EXAMPLES}")
fi

echo "stage=sft status=started"
"${MEMORY_GUARD}" wrap -- \
  "${PYTHON}" -u scripts/train_tiny_reasoning_sft.py \
    --train-jsonl "${SFT_PACK}/sft/train.jsonl" \
    --eval-jsonl "${SFT_PACK}/sft/val.jsonl" \
    --tokenizer "${TOKENIZER}" \
    --model-config "${MODEL_CONFIG}" \
    --base-checkpoint "${CPT_CHECKPOINT}" \
    --output-root "${OUTPUT_ROOT}" \
    --device cuda:0 \
    --seq-len "${SFT_SEQ_LEN}" \
    --micro-batch-size 1 \
    --gradient-accumulation-steps 8 \
    --learning-rate 1e-5 \
    --weight-decay 0.01 \
    --max-steps "${SFT_MAX_STEPS}" \
    --max-eval-batches "${SFT_MAX_EVAL_BATCHES}" \
    --eval-every-steps "${SFT_EVAL_EVERY_STEPS}" \
    --save-every-steps "${SFT_SAVE_EVERY_STEPS}" \
    --max-checkpoints-to-keep 4 \
    --best-checkpoint-name checkpoint_best_eval \
    --best-min-delta 0.003 \
    --gradient-checkpointing \
    --run-id-prefix "${SFT_PREFIX}" \
    --run-type v0_0_8_targeted_cpt_sft_adapted \
    --allow-cross-version-base-checkpoint \
    --seed 42 \
    "${SFT_EXTRA_ARGS[@]}"

SFT_CHECKPOINT="$(find_latest_checkpoint "${SFT_PREFIX}")"
echo "stage=sft status=completed checkpoint=${SFT_CHECKPOINT}"

DPO_EXTRA_ARGS=()
if [ -n "${DPO_MAX_TRAIN_EXAMPLES}" ]; then
  DPO_EXTRA_ARGS+=(--max-train-examples "${DPO_MAX_TRAIN_EXAMPLES}")
fi
if [ -n "${DPO_MAX_EVAL_EXAMPLES}" ]; then
  DPO_EXTRA_ARGS+=(--max-eval-examples "${DPO_MAX_EVAL_EXAMPLES}")
fi

echo "stage=dpo status=started"
"${MEMORY_GUARD}" wrap -- \
  "${PYTHON}" -u scripts/train_reasoning_dpo.py \
    --train-jsonl "${DPO_TRAIN}" \
    --eval-jsonl "${DPO_VAL}" \
    --tokenizer "${TOKENIZER}" \
    --policy-checkpoint "${SFT_CHECKPOINT}" \
    --reference-checkpoint "${SFT_CHECKPOINT}" \
    --output-root "${OUTPUT_ROOT}" \
    --device cuda:0 \
    --seq-len "${DPO_SEQ_LEN}" \
    --micro-batch-size 1 \
    --gradient-accumulation-steps 8 \
    --learning-rate 5e-6 \
    --weight-decay 0.0 \
    --beta 0.1 \
    --max-steps "${DPO_MAX_STEPS}" \
    --max-eval-batches "${DPO_MAX_EVAL_BATCHES}" \
    --gradient-checkpointing \
    --run-id-prefix "${DPO_PREFIX}" \
    --run-type v0_0_8_targeted_cpt_sft_dpo_adapted \
    --seed 42 \
    "${DPO_EXTRA_ARGS[@]}"

DPO_CHECKPOINT="$(find_latest_checkpoint "${DPO_PREFIX}")"
echo "stage=dpo status=completed checkpoint=${DPO_CHECKPOINT}"

GRPO_EXTRA_ARGS=()
if [ -n "${GRPO_MAX_TRAIN_EXAMPLES}" ]; then
  GRPO_EXTRA_ARGS+=(--max-train-examples "${GRPO_MAX_TRAIN_EXAMPLES}")
fi

echo "stage=grpo status=started"
"${MEMORY_GUARD}" wrap -- \
  "${PYTHON}" -u scripts/train_grpo_numeric_trl.py \
    --train-jsonl "${GRPO_TRAIN}" \
    --eval-jsonl "${GRPO_VAL}" \
    --tokenizer "${TOKENIZER}" \
    --policy-checkpoint "${DPO_CHECKPOINT}" \
    --output-root "${OUTPUT_ROOT}" \
    --run-id-prefix "${GRPO_PREFIX}" \
    --run-type v0_0_8_targeted_cpt_sft_dpo_grpo_trl_numeric_adapted \
    --max-eval-examples "${GRPO_MAX_EVAL_EXAMPLES}" \
    --max-steps "${GRPO_MAX_STEPS}" \
    --per-device-train-batch-size "${GRPO_PER_DEVICE_BATCH}" \
    --per-device-eval-batch-size "${GRPO_PER_DEVICE_BATCH}" \
    --gradient-accumulation-steps 1 \
    --num-generations "${GRPO_NUM_GENERATIONS}" \
    --max-prompt-length 512 \
    --max-completion-length 64 \
    --learning-rate 2e-6 \
    --weight-decay 0.0 \
    --beta 0.03 \
    --epsilon 0.2 \
    --loss-type grpo \
    --temperature 0.8 \
    --top-p 0.9 \
    --top-k 50 \
    --repetition-penalty 1.08 \
    --logging-steps 1 \
    --save-steps 0 \
    --bf16 \
    --gradient-checkpointing \
    --seed 42 \
    "${GRPO_EXTRA_ARGS[@]}"

GRPO_CHECKPOINT="$(find_latest_checkpoint "${GRPO_PREFIX}")"
echo "stage=grpo status=completed checkpoint=${GRPO_CHECKPOINT}"
echo "completed targeted_full_posttrain_cpt_sft_dpo_grpo_trl run_stamp=${RUN_STAMP}"
