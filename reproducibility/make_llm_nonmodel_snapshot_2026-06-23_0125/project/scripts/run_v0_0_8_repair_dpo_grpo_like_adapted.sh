#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"

RUN_STAMP="${RUN_STAMP:-$(date -u +%Y-%m-%d_%H%M)}"
POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v0_0_9_posttrain_repair_curriculum_2026-06-12_074210}"
SFT_CHECKPOINT="${SFT_CHECKPOINT:-${PROJECT}/results/02_training_runs/v0_0_8_step190464_cpt_sft_repair64k_adapted_2026-06-12_080927/checkpoint_final}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT}/results/02_training_runs}"

DPO_TRAIN="${DPO_TRAIN:-${POSTTRAIN_PACK}/dpo/train.jsonl}"
DPO_VAL="${DPO_VAL:-${POSTTRAIN_PACK}/dpo/val.jsonl}"
GRPO_TRAIN="${GRPO_TRAIN:-${POSTTRAIN_PACK}/grpo_numeric/train.jsonl}"
GRPO_VAL="${GRPO_VAL:-${POSTTRAIN_PACK}/grpo_numeric/val.jsonl}"

DPO_MAX_STEPS="${DPO_MAX_STEPS:-$(wc -l < "${DPO_TRAIN}")}"
GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-$(wc -l < "${GRPO_TRAIN}")}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"

LOG_DIR="${PROJECT}/results/run_logs"
PIPE_LOG="${PIPE_LOG:-${LOG_DIR}/v0_0_8_step190464_repair_dpo_grpo_like_adapted_${RUN_STAMP}.tmux.log}"
GUARD_LOG="${GUARD_LOG:-${LOG_DIR}/v0_0_8_step190464_repair_dpo_grpo_like_adapted_${RUN_STAMP}.memory_guard.log}"
DPO_PREFIX="${DPO_PREFIX:-v0_0_8_step190464_repair_dpo_full_adapted}"
GRPO_PREFIX="${GRPO_PREFIX:-v0_0_8_step190464_repair_dpo_grpo_like_numeric_fullpass_adapted}"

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
echo "sft_checkpoint=${SFT_CHECKPOINT}"
echo "posttrain_pack=${POSTTRAIN_PACK}"
echo "dpo_train=${DPO_TRAIN}"
echo "dpo_val=${DPO_VAL}"
echo "grpo_train=${GRPO_TRAIN}"
echo "grpo_val=${GRPO_VAL}"
echo "dpo_max_steps=${DPO_MAX_STEPS}"
echo "grpo_max_steps=${GRPO_MAX_STEPS}"
echo "pipe_log=${PIPE_LOG}"
echo "guard_log=${GUARD_LOG}"

for path in "${SFT_CHECKPOINT}" "${TOKENIZER}" "${DPO_TRAIN}" "${DPO_VAL}" "${GRPO_TRAIN}" "${GRPO_VAL}"; do
  if [ ! -e "${path}" ]; then
    echo "missing required path: ${path}" >&2
    exit 1
  fi
done

"${MEMORY_GUARD}" wrap -- \
  "${PYTHON}" -u scripts/train_reasoning_dpo.py \
    --train-jsonl "${DPO_TRAIN}" \
    --eval-jsonl "${DPO_VAL}" \
    --tokenizer "${TOKENIZER}" \
    --policy-checkpoint "${SFT_CHECKPOINT}" \
    --reference-checkpoint "${SFT_CHECKPOINT}" \
    --output-root "${OUTPUT_ROOT}" \
    --device cuda:0 \
    --seq-len 1536 \
    --micro-batch-size 1 \
    --gradient-accumulation-steps 8 \
    --learning-rate 5e-6 \
    --weight-decay 0.0 \
    --beta 0.1 \
    --max-steps "${DPO_MAX_STEPS}" \
    --max-eval-batches 64 \
    --gradient-checkpointing \
    --run-id-prefix "${DPO_PREFIX}" \
    --run-type v0_0_8_repair_dpo_full_adapted \
    --seed 42

DPO_CHECKPOINT="$(
  OUTPUT_ROOT="${OUTPUT_ROOT}" DPO_PREFIX="${DPO_PREFIX}" "${PYTHON}" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["OUTPUT_ROOT"])
prefix = os.environ["DPO_PREFIX"] + "_"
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
raise SystemExit("could not find DPO checkpoint")
PY
)"
echo "dpo_checkpoint=${DPO_CHECKPOINT}"

"${MEMORY_GUARD}" wrap -- \
  "${PYTHON}" -u scripts/train_numeric_reward_policy.py \
    --mode grpo_like \
    --train-jsonl "${GRPO_TRAIN}" \
    --eval-jsonl "${GRPO_VAL}" \
    --tokenizer "${TOKENIZER}" \
    --policy-checkpoint "${DPO_CHECKPOINT}" \
    --output-root "${OUTPUT_ROOT}" \
    --device cuda:0 \
    --dtype bf16 \
    --max-train-examples "${GRPO_MAX_STEPS}" \
    --max-eval-examples 778 \
    --eval-sample-limit 64 \
    --max-steps "${GRPO_MAX_STEPS}" \
    --prompt-batch-size 1 \
    --num-generations 4 \
    --max-prompt-tokens 512 \
    --max-new-tokens 64 \
    --max-seq-len 768 \
    --learning-rate 2e-6 \
    --weight-decay 0.0 \
    --advantage-clip 3.0 \
    --temperature 0.8 \
    --top-p 0.9 \
    --top-k 50 \
    --repetition-penalty 1.08 \
    --no-repeat-ngram-size 4 \
    --gradient-checkpointing \
    --run-id-prefix "${GRPO_PREFIX}" \
    --run-type v0_0_8_repair_dpo_grpo_like_numeric_probe_fullpass_adapted \
    --seed 42

echo "completed dpo_then_grpo_like run_stamp=${RUN_STAMP}"
