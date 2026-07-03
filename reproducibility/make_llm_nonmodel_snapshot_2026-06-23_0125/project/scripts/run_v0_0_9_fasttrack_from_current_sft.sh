#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
MEMORY_GUARD="${MEMORY_GUARD:-/DATA/castle/projects/workspace/scripts/memory_guard.sh}"

POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v0_0_9_posttrain_targeted_opendataloader_improvement_2026-06-15_0130}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT}/results/02_training_runs}"
LOG_DIR="${LOG_DIR:-${PROJECT}/results/run_logs}"
EVAL_ROOT="${EVAL_ROOT:-${PROJECT}/results/03_evals}"
SFT_RUN_DIR="${SFT_RUN_DIR:-${OUTPUT_ROOT}/v0_0_9_targeted_cpt_sft_2026-06-15_030729}"
TARGET_EVAL_DIR="${TARGET_EVAL_DIR:-${POSTTRAIN_PACK}/target_eval}"

RUN_STAMP="${RUN_STAMP:-$(date -u +%Y-%m-%d_fasttrack_%H%M%S)}"
FAST_GPU="${FAST_GPU:-1}"
FAST_EVAL_GPUS_CSV="${FAST_EVAL_GPUS_CSV:-2,3,4}"

FAST_DPO_MAX_STEPS="${FAST_DPO_MAX_STEPS:-3000}"
FAST_DPO_SEQ_LEN="${FAST_DPO_SEQ_LEN:-2048}"
FAST_DPO_GRAD_ACCUM="${FAST_DPO_GRAD_ACCUM:-8}"
FAST_DPO_MAX_EVAL_BATCHES="${FAST_DPO_MAX_EVAL_BATCHES:-32}"

FAST_GRPO_MAX_STEPS="${FAST_GRPO_MAX_STEPS:-1000}"
FAST_GRPO_MAX_EVAL_EXAMPLES="${FAST_GRPO_MAX_EVAL_EXAMPLES:-256}"
FAST_GRPO_NUM_GENERATIONS="${FAST_GRPO_NUM_GENERATIONS:-2}"
FAST_GRPO_PER_DEVICE_BATCH="${FAST_GRPO_PER_DEVICE_BATCH:-2}"

RUN_TARGET_EVAL="${RUN_TARGET_EVAL:-1}"
FAST_TARGET_EVAL_LIMIT_PER_TASK="${FAST_TARGET_EVAL_LIMIT_PER_TASK:-20}"
FAST_TARGET_EVAL_MAX_NEW_TOKENS="${FAST_TARGET_EVAL_MAX_NEW_TOKENS:-512}"

RUN_PUBLIC_EVAL="${RUN_PUBLIC_EVAL:-1}"
FAST_PUBLIC_EVAL_MAX_EXAMPLES="${FAST_PUBLIC_EVAL_MAX_EXAMPLES:-200}"
FAST_PUBLIC_EVAL_BENCHMARKS_CSV="${FAST_PUBLIC_EVAL_BENCHMARKS_CSV:-kmmlu_pro,kobalt_700,click}"
FAST_PUBLIC_EVAL_PAIR_BATCH_SIZE="${FAST_PUBLIC_EVAL_PAIR_BATCH_SIZE:-16}"
FAST_PUBLIC_EVAL_MAX_LENGTH="${FAST_PUBLIC_EVAL_MAX_LENGTH:-4096}"

MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-96}"
POLL_SECONDS="${POLL_SECONDS:-10}"
BREACH_COUNT="${BREACH_COUNT:-3}"

mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}" "${EVAL_ROOT}/target_posttrain_tasks"
LOG_PATH="${LOG_DIR}/v0_0_9_fasttrack_from_current_sft_${RUN_STAMP}.log"
if [ "${NO_TEE:-0}" = "1" ]; then
  exec >> "${LOG_PATH}" 2>&1
else
  exec > >(tee -a "${LOG_PATH}") 2>&1
fi

cd "${PROJECT}"

require_under_castle() {
  local path="$1"
  case "${path}" in
    /DATA/castle/*) ;;
    *) echo "refusing path outside /DATA/castle: ${path}" >&2; exit 2 ;;
  esac
}

split_csv() {
  local csv="$1"
  local -n out_ref="$2"
  IFS=',' read -r -a out_ref <<< "${csv}"
}

find_latest_checkpoint() {
  local prefix="$1"
  find "${OUTPUT_ROOT}" -maxdepth 2 -type d -name checkpoint_final \
    | grep "/${prefix}_" \
    | sort \
    | tail -n 1
}

require_under_castle "${PROJECT}"
require_under_castle "${POSTTRAIN_PACK}"
require_under_castle "${TOKENIZER}"
require_under_castle "${OUTPUT_ROOT}"
require_under_castle "${SFT_RUN_DIR}"
require_under_castle "${TARGET_EVAL_DIR}"

if [ -z "${SFT_CHECKPOINT:-}" ]; then
  latest_name="$(find "${SFT_RUN_DIR}" -maxdepth 1 -type d -name 'checkpoint_best_eval_step_*' -printf '%f\n' | sort | tail -n 1)"
  if [ -z "${latest_name}" ]; then
    echo "no checkpoint_best_eval_step_* found under ${SFT_RUN_DIR}" >&2
    exit 1
  fi
  SFT_CHECKPOINT="${SFT_RUN_DIR}/${latest_name}"
fi
require_under_castle "${SFT_CHECKPOINT}"

DPO_TRAIN="${DPO_TRAIN:-${POSTTRAIN_PACK}/dpo/train.jsonl}"
DPO_VAL="${DPO_VAL:-${POSTTRAIN_PACK}/dpo/val.jsonl}"
GRPO_TRAIN="${GRPO_TRAIN:-${POSTTRAIN_PACK}/grpo_numeric/train.jsonl}"
GRPO_VAL="${GRPO_VAL:-${POSTTRAIN_PACK}/grpo_numeric/val.jsonl}"

DPO_PREFIX="${DPO_PREFIX:-v0_0_9_fasttrack_partial_dpo}"
GRPO_PREFIX="${GRPO_PREFIX:-v0_0_9_fasttrack_partial_grpo_numeric}"

echo "fasttrack_started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "log_path=${LOG_PATH}"
echo "sft_checkpoint=${SFT_CHECKPOINT}"
echo "fast_gpu=${FAST_GPU}"
echo "fast_dpo_max_steps=${FAST_DPO_MAX_STEPS}"
echo "fast_grpo_max_steps=${FAST_GRPO_MAX_STEPS}"
echo "note=fast-track partial candidate; official full pipeline is separate"

FAST_STAGE_GUARD_LOG="${LOG_DIR}/v0_0_9_fasttrack_train_${RUN_STAMP}.memory_guard.log"
if [ -z "${DPO_CHECKPOINT:-}" ]; then
  (
    export CUDA_VISIBLE_DEVICES="${FAST_GPU}"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}"
    export POLL_SECONDS="${POLL_SECONDS}"
    export BREACH_COUNT="${BREACH_COUNT}"
    export LOG_PATH="${FAST_STAGE_GUARD_LOG}"
    "${MEMORY_GUARD}" wrap -- \
      "${PYTHON}" -u scripts/train_reasoning_dpo.py \
        --train-jsonl "${DPO_TRAIN}" \
        --eval-jsonl "${DPO_VAL}" \
        --tokenizer "${TOKENIZER}" \
        --policy-checkpoint "${SFT_CHECKPOINT}" \
        --reference-checkpoint "${SFT_CHECKPOINT}" \
        --output-root "${OUTPUT_ROOT}" \
        --device cuda:0 \
        --seq-len "${FAST_DPO_SEQ_LEN}" \
        --micro-batch-size 1 \
        --gradient-accumulation-steps "${FAST_DPO_GRAD_ACCUM}" \
        --learning-rate 5e-6 \
        --weight-decay 0.0 \
        --beta 0.1 \
        --max-steps "${FAST_DPO_MAX_STEPS}" \
        --max-eval-batches "${FAST_DPO_MAX_EVAL_BATCHES}" \
        --gradient-checkpointing \
        --run-id-prefix "${DPO_PREFIX}" \
        --run-type v0_0_9_fasttrack_partial_dpo \
        --seed 42
  )

  DPO_CHECKPOINT="$(find_latest_checkpoint "${DPO_PREFIX}")"
else
  echo "dpo_status=using_existing_checkpoint"
fi
if [ -z "${DPO_CHECKPOINT}" ]; then
  echo "DPO checkpoint not found for prefix=${DPO_PREFIX}" >&2
  exit 1
fi
echo "dpo_checkpoint=${DPO_CHECKPOINT}"

(
  export CUDA_VISIBLE_DEVICES="${FAST_GPU}"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}"
  export POLL_SECONDS="${POLL_SECONDS}"
  export BREACH_COUNT="${BREACH_COUNT}"
  export LOG_PATH="${FAST_STAGE_GUARD_LOG}"
  "${MEMORY_GUARD}" wrap -- \
    "${PYTHON}" -u scripts/train_grpo_numeric_trl.py \
      --train-jsonl "${GRPO_TRAIN}" \
      --eval-jsonl "${GRPO_VAL}" \
      --tokenizer "${TOKENIZER}" \
      --policy-checkpoint "${DPO_CHECKPOINT}" \
      --output-root "${OUTPUT_ROOT}" \
      --run-id-prefix "${GRPO_PREFIX}" \
      --run-type v0_0_9_fasttrack_partial_grpo_numeric \
      --max-eval-examples "${FAST_GRPO_MAX_EVAL_EXAMPLES}" \
      --max-steps "${FAST_GRPO_MAX_STEPS}" \
      --per-device-train-batch-size "${FAST_GRPO_PER_DEVICE_BATCH}" \
      --per-device-eval-batch-size "${FAST_GRPO_PER_DEVICE_BATCH}" \
      --gradient-accumulation-steps 1 \
      --num-generations "${FAST_GRPO_NUM_GENERATIONS}" \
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
      --logging-steps 10 \
      --save-steps 0 \
      --bf16 \
      --gradient-checkpointing \
      --seed 42
)

GRPO_CHECKPOINT="$(find_latest_checkpoint "${GRPO_PREFIX}")"
if [ -z "${GRPO_CHECKPOINT}" ]; then
  echo "GRPO checkpoint not found for prefix=${GRPO_PREFIX}" >&2
  exit 1
fi
echo "grpo_checkpoint=${GRPO_CHECKPOINT}"

FINAL_CHECKPOINT="${GRPO_CHECKPOINT}"

if [ "${RUN_TARGET_EVAL}" = "1" ]; then
  TARGET_OUT="${EVAL_ROOT}/target_posttrain_tasks/v0_0_9_fasttrack_final_target_eval_${RUN_STAMP}"
  TARGET_GUARD_LOG="${LOG_DIR}/v0_0_9_fasttrack_target_eval_${RUN_STAMP}.memory_guard.log"
  (
    export CUDA_VISIBLE_DEVICES="${FAST_GPU}"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}"
    export POLL_SECONDS="${POLL_SECONDS}"
    export BREACH_COUNT="${BREACH_COUNT}"
    export LOG_PATH="${TARGET_GUARD_LOG}"
    "${MEMORY_GUARD}" wrap -- \
      "${PYTHON}" -u scripts/evaluate_target_posttrain_tasks.py \
        --target-eval-dir "${TARGET_EVAL_DIR}" \
        --tokenizer "${TOKENIZER}" \
        --checkpoint-dir "${FINAL_CHECKPOINT}" \
        --output-dir "${TARGET_OUT}" \
        --device cuda:0 \
        --dtype bf16 \
        --max-input-tokens 4096 \
        --max-new-tokens "${FAST_TARGET_EVAL_MAX_NEW_TOKENS}" \
        --temperature 0.0 \
        --repetition-penalty 1.05 \
        --limit-per-task "${FAST_TARGET_EVAL_LIMIT_PER_TASK}"
  )
  echo "target_eval_output=${TARGET_OUT}"
fi

if [ "${RUN_PUBLIC_EVAL}" = "1" ]; then
  benchmarks=()
  eval_gpus=()
  split_csv "${FAST_PUBLIC_EVAL_BENCHMARKS_CSV}" benchmarks
  split_csv "${FAST_EVAL_GPUS_CSV}" eval_gpus
  pids=()
  idx=0
  for benchmark in "${benchmarks[@]}"; do
    gpu="${eval_gpus[$((idx % ${#eval_gpus[@]}))]}"
    eval_guard_log="${LOG_DIR}/v0_0_9_fasttrack_public_${benchmark}_${RUN_STAMP}.memory_guard.log"
    echo "public_eval_launch benchmark=${benchmark} gpu=${gpu}"
    (
      export CUDA_VISIBLE_DEVICES="${gpu}"
      export CUDA_DEVICE_ORDER=PCI_BUS_ID
      export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
      export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}"
      export POLL_SECONDS="${POLL_SECONDS}"
      export BREACH_COUNT="${BREACH_COUNT}"
      export LOG_PATH="${eval_guard_log}"
      "${MEMORY_GUARD}" wrap -- \
        "${PYTHON}" -u scripts/evaluate_public_benchmarks.py \
          --checkpoint-dir "${FINAL_CHECKPOINT}" \
          --tokenizer "${TOKENIZER}" \
          --benchmark "${benchmark}" \
          --run-alias v0_0_9_fasttrack_partial \
          --checkpoint-alias "$(basename "$(dirname "${FINAL_CHECKPOINT}")")" \
          --eval-tier "fasttrack_${benchmark}" \
          --device cuda:0 \
          --max-length "${FAST_PUBLIC_EVAL_MAX_LENGTH}" \
          --dtype bf16 \
          --pair-batch-size "${FAST_PUBLIC_EVAL_PAIR_BATCH_SIZE}" \
          --max-examples-per-benchmark "${FAST_PUBLIC_EVAL_MAX_EXAMPLES}"
    ) &
    pids+=("$!")
    idx=$((idx + 1))
  done
  failed=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      failed=1
    fi
  done
  if [ "${failed}" != "0" ]; then
    echo "one or more public eval jobs failed" >&2
    exit 1
  fi
fi

SUMMARY_PATH="${OUTPUT_ROOT}/v0_0_9_fasttrack_from_current_sft_${RUN_STAMP}.summary.json"
"${PYTHON}" - <<PY
import json
from pathlib import Path
summary = {
    "run_stamp": "${RUN_STAMP}",
    "mode": "fasttrack_partial_candidate",
    "official_full_pipeline_separate": True,
    "sft_checkpoint": "${SFT_CHECKPOINT}",
    "dpo_checkpoint": "${DPO_CHECKPOINT}",
    "grpo_checkpoint": "${GRPO_CHECKPOINT}",
    "final_checkpoint": "${FINAL_CHECKPOINT}",
    "log_path": "${LOG_PATH}",
    "fast_gpu": "${FAST_GPU}",
    "eval_gpus_csv": "${FAST_EVAL_GPUS_CSV}",
    "dpo_max_steps": int("${FAST_DPO_MAX_STEPS}"),
    "dpo_seq_len": int("${FAST_DPO_SEQ_LEN}"),
    "grpo_max_steps": int("${FAST_GRPO_MAX_STEPS}"),
    "public_eval_max_examples": int("${FAST_PUBLIC_EVAL_MAX_EXAMPLES}"),
    "target_eval_limit_per_task": int("${FAST_TARGET_EVAL_LIMIT_PER_TASK}"),
}
Path("${SUMMARY_PATH}").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY

echo "fasttrack_completed_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "summary_path=${SUMMARY_PATH}"
