#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
MEMORY_GUARD="${MEMORY_GUARD:-/DATA/castle/projects/workspace/scripts/memory_guard.sh}"

POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v0_0_9_posttrain_targeted_opendataloader_improvement_2026-06-15_0130}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT}/results/02_training_runs}"
EVAL_ROOT="${EVAL_ROOT:-${PROJECT}/results/03_evals}"
LOG_DIR="${LOG_DIR:-${PROJECT}/results/run_logs}"
TARGET_EVAL_DIR="${TARGET_EVAL_DIR:-${POSTTRAIN_PACK}/target_eval}"

RUN_STAMP="${RUN_STAMP:-$(date -u +%Y-%m-%d_official_accel_%H%M%S)}"
TRAIN_GPU="${TRAIN_GPU:-0}"
TARGET_EVAL_GPU="${TARGET_EVAL_GPU:-1}"
PUBLIC_EVAL_GPUS_CSV="${PUBLIC_EVAL_GPUS_CSV:-2,3,4}"
PUBLIC_EVAL_BENCHMARKS_CSV="${PUBLIC_EVAL_BENCHMARKS_CSV:-kmmlu_pro,kobalt_700,click}"
PUBLIC_SAMPLE_GPU="${PUBLIC_SAMPLE_GPU:-4}"
PUBLIC_SAMPLE_PER_BENCHMARK="${PUBLIC_SAMPLE_PER_BENCHMARK:-10}"

SFT_RUN_DIR="${SFT_RUN_DIR:-${OUTPUT_ROOT}/v0_0_9_targeted_cpt_sft_2026-06-15_030729}"
SFT_CHECKPOINT="${SFT_CHECKPOINT:-${SFT_RUN_DIR}/checkpoint_final}"
DPO_TRAIN="${DPO_TRAIN:-${POSTTRAIN_PACK}/dpo/train.jsonl}"
DPO_VAL="${DPO_VAL:-${POSTTRAIN_PACK}/dpo/val.jsonl}"
GRPO_TRAIN="${GRPO_TRAIN:-${POSTTRAIN_PACK}/grpo_numeric/train.jsonl}"
GRPO_VAL="${GRPO_VAL:-${POSTTRAIN_PACK}/grpo_numeric/val.jsonl}"

DPO_TRAIN_EXAMPLES="${DPO_TRAIN_EXAMPLES:-$(wc -l < "${DPO_TRAIN}")}"
DPO_EFFECTIVE_BATCH_SIZE="${DPO_EFFECTIVE_BATCH_SIZE:-8}"
DPO_MICRO_BATCH_SIZE="${DPO_MICRO_BATCH_SIZE:-2}"
DPO_GRAD_ACCUM_STEPS="${DPO_GRAD_ACCUM_STEPS:-4}"
DPO_MAX_STEPS="${DPO_MAX_STEPS:-$((DPO_TRAIN_EXAMPLES / DPO_MICRO_BATCH_SIZE))}"
GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-$(wc -l < "${GRPO_TRAIN}")}"
GRPO_MAX_EVAL_EXAMPLES="${GRPO_MAX_EVAL_EXAMPLES:-256}"
TARGET_EVAL_MAX_NEW_TOKENS="${TARGET_EVAL_MAX_NEW_TOKENS:-420}"
PUBLIC_EVAL_PAIR_BATCH_SIZE="${PUBLIC_EVAL_PAIR_BATCH_SIZE:-16}"
PUBLIC_EVAL_MAX_LENGTH="${PUBLIC_EVAL_MAX_LENGTH:-4096}"

MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-96}"
POLL_SECONDS="${POLL_SECONDS:-10}"
BREACH_COUNT="${BREACH_COUNT:-3}"

DPO_PREFIX="${DPO_PREFIX:-v0_0_9_targeted_cpt_sft_dpo}"
GRPO_PREFIX="${GRPO_PREFIX:-v0_0_9_targeted_cpt_sft_dpo_grpo_numeric}"

mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}" "${EVAL_ROOT}/target_posttrain_tasks"
LOG_PATH="${LOG_DIR}/v0_0_9_official_accelerated_after_sft_${RUN_STAMP}.log"
exec >> "${LOG_PATH}" 2>&1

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

kill_original_wrapper_after_sft() {
  # Stop only the orchestration wrappers so GPU0 does not spend time on blocking
  # target eval before DPO. Do not kill the completed SFT checkpoint.
  local pid
  for pid in $(pgrep -f "bash ${PROJECT}/scripts/run_v0_0_9_targeted_posttrain_cpt_sft_dpo_grpo.sh" || true); do
    echo "killing_original_inner_wrapper pid=${pid}"
    kill "${pid}" 2>/dev/null || true
  done
  for pid in $(pgrep -f "bash ${PROJECT}/scripts/run_v0_0_9_posttrain_with_public_evals.sh" || true); do
    echo "killing_original_outer_wrapper pid=${pid}"
    kill "${pid}" 2>/dev/null || true
  done
  for pid in $(pgrep -f "evaluate_target_posttrain_tasks.py .*2026-06-15_full_posttrain_eval" || true); do
    echo "killing_original_blocking_target_eval pid=${pid}"
    kill "${pid}" 2>/dev/null || true
  done
}

run_target_eval_async() {
  local stage="$1"
  local checkpoint="$2"
  local gpu="$3"
  local out_dir="${EVAL_ROOT}/target_posttrain_tasks/v0_0_9_${stage}_target_eval_${RUN_STAMP}"
  local guard_log="${LOG_DIR}/v0_0_9_${stage}_target_eval_${RUN_STAMP}.memory_guard.log"
  echo "target_eval_async stage=${stage} checkpoint=${checkpoint} gpu=${gpu} out_dir=${out_dir}" >&2
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}"
    export POLL_SECONDS="${POLL_SECONDS}"
    export BREACH_COUNT="${BREACH_COUNT}"
    export LOG_PATH="${guard_log}"
    "${MEMORY_GUARD}" wrap -- \
      "${PYTHON}" -u scripts/evaluate_target_posttrain_tasks.py \
        --target-eval-dir "${TARGET_EVAL_DIR}" \
        --tokenizer "${TOKENIZER}" \
        --checkpoint-dir "${checkpoint}" \
        --output-dir "${out_dir}" \
        --device cuda:0 \
        --dtype bf16 \
        --max-input-tokens 4096 \
        --max-new-tokens "${TARGET_EVAL_MAX_NEW_TOKENS}" \
        --temperature 0.0 \
        --repetition-penalty 1.05
  ) &
  echo "$!"
}

run_public_eval_parallel() {
  local checkpoint="$1"
  local run_alias="$2"
  local checkpoint_alias="$3"
  local stage="$4"
  local benchmarks=()
  local gpus=()
  split_csv "${PUBLIC_EVAL_BENCHMARKS_CSV}" benchmarks
  split_csv "${PUBLIC_EVAL_GPUS_CSV}" gpus
  local pids=()
  local idx=0
  for benchmark in "${benchmarks[@]}"; do
    local gpu="${gpus[$((idx % ${#gpus[@]}))]}"
    local guard_log="${LOG_DIR}/v0_0_9_${stage}_${benchmark}_${RUN_STAMP}.memory_guard.log"
    echo "public_eval_async stage=${stage} benchmark=${benchmark} gpu=${gpu}" >&2
    (
      export CUDA_VISIBLE_DEVICES="${gpu}"
      export CUDA_DEVICE_ORDER=PCI_BUS_ID
      export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
      export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}"
      export POLL_SECONDS="${POLL_SECONDS}"
      export BREACH_COUNT="${BREACH_COUNT}"
      export LOG_PATH="${guard_log}"
      "${MEMORY_GUARD}" wrap -- \
        "${PYTHON}" -u scripts/evaluate_public_benchmarks.py \
          --checkpoint-dir "${checkpoint}" \
          --tokenizer "${TOKENIZER}" \
          --benchmark "${benchmark}" \
          --run-alias "${run_alias}" \
          --checkpoint-alias "${checkpoint_alias}" \
          --eval-tier "official_accel_${stage}_${benchmark}" \
          --device cuda:0 \
          --max-length "${PUBLIC_EVAL_MAX_LENGTH}" \
          --dtype bf16 \
          --pair-batch-size "${PUBLIC_EVAL_PAIR_BATCH_SIZE}"
    ) &
    pids+=("$!")
    idx=$((idx + 1))
  done
  echo "${pids[@]}"
}

run_public_samples() {
  local checkpoint="$1"
  local checkpoint_alias="$2"
  local gpu="$3"
  local benchmarks=()
  local benchmark_args=()
  split_csv "${PUBLIC_EVAL_BENCHMARKS_CSV}" benchmarks
  for benchmark in "${benchmarks[@]}"; do
    benchmark_args+=(--benchmark "${benchmark}")
  done
  local guard_log="${LOG_DIR}/v0_0_9_final_public_samples_${RUN_STAMP}.memory_guard.log"
  echo "public_sample_generation checkpoint=${checkpoint} gpu=${gpu} samples_per_benchmark=${PUBLIC_SAMPLE_PER_BENCHMARK}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}"
    export POLL_SECONDS="${POLL_SECONDS}"
    export BREACH_COUNT="${BREACH_COUNT}"
    export LOG_PATH="${guard_log}"
    "${MEMORY_GUARD}" wrap -- \
      "${PYTHON}" -u scripts/generate_public_eval_samples.py \
        --checkpoint-dir "${checkpoint}" \
        --tokenizer "${TOKENIZER}" \
        "${benchmark_args[@]}" \
        --run-alias "v0_0_9_final_public_samples" \
        --checkpoint-alias "${checkpoint_alias}" \
        --samples-per-benchmark "${PUBLIC_SAMPLE_PER_BENCHMARK}" \
        --device cuda:0 \
        --dtype bf16
  )
}

require_under_castle "${PROJECT}"
require_under_castle "${POSTTRAIN_PACK}"
require_under_castle "${TOKENIZER}"
require_under_castle "${SFT_RUN_DIR}"
require_under_castle "${TARGET_EVAL_DIR}"

if [ $((DPO_MICRO_BATCH_SIZE * DPO_GRAD_ACCUM_STEPS)) -ne "${DPO_EFFECTIVE_BATCH_SIZE}" ]; then
  echo "DPO effective batch mismatch: micro=${DPO_MICRO_BATCH_SIZE} grad_accum=${DPO_GRAD_ACCUM_STEPS} effective=${DPO_EFFECTIVE_BATCH_SIZE}" >&2
  exit 2
fi
if [ $((DPO_TRAIN_EXAMPLES % DPO_MICRO_BATCH_SIZE)) -ne 0 ]; then
  echo "DPO train examples are not divisible by micro batch: examples=${DPO_TRAIN_EXAMPLES} micro=${DPO_MICRO_BATCH_SIZE}" >&2
  exit 2
fi

echo "official_accelerated_controller_started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "log_path=${LOG_PATH}"
echo "waiting_for_sft_checkpoint=${SFT_CHECKPOINT}"
echo "dpo_train_examples=${DPO_TRAIN_EXAMPLES}"
echo "dpo_micro_batch_size=${DPO_MICRO_BATCH_SIZE}"
echo "dpo_gradient_accumulation_steps=${DPO_GRAD_ACCUM_STEPS}"
echo "dpo_effective_batch_size=${DPO_EFFECTIVE_BATCH_SIZE}"
echo "dpo_max_steps=${DPO_MAX_STEPS}"

while pgrep -f "train_tiny_reasoning_sft.py .*v0_0_9_targeted_cpt_sft" >/dev/null; do
  sleep 30
done

if [ ! -d "${SFT_CHECKPOINT}" ]; then
  echo "SFT training process ended but checkpoint_final not found: ${SFT_CHECKPOINT}" >&2
  exit 1
fi

echo "sft_checkpoint_ready=${SFT_CHECKPOINT}"
kill_original_wrapper_after_sft

sft_eval_pid="$(run_target_eval_async "sft" "${SFT_CHECKPOINT}" "${TARGET_EVAL_GPU}")"
echo "sft_target_eval_pid=${sft_eval_pid}"

echo "stage=dpo status=started official_accelerated"
DPO_GUARD_LOG="${LOG_DIR}/v0_0_9_official_accelerated_dpo_${RUN_STAMP}.memory_guard.log"
(
  export CUDA_VISIBLE_DEVICES="${TRAIN_GPU}"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}"
  export POLL_SECONDS="${POLL_SECONDS}"
  export BREACH_COUNT="${BREACH_COUNT}"
  export LOG_PATH="${DPO_GUARD_LOG}"
  "${MEMORY_GUARD}" wrap -- \
    "${PYTHON}" -u scripts/train_reasoning_dpo.py \
      --train-jsonl "${DPO_TRAIN}" \
      --eval-jsonl "${DPO_VAL}" \
      --tokenizer "${TOKENIZER}" \
      --policy-checkpoint "${SFT_CHECKPOINT}" \
      --reference-checkpoint "${SFT_CHECKPOINT}" \
      --output-root "${OUTPUT_ROOT}" \
      --device cuda:0 \
      --seq-len 3072 \
      --micro-batch-size "${DPO_MICRO_BATCH_SIZE}" \
      --gradient-accumulation-steps "${DPO_GRAD_ACCUM_STEPS}" \
      --learning-rate 5e-6 \
      --weight-decay 0.0 \
      --beta 0.1 \
      --max-steps "${DPO_MAX_STEPS}" \
      --max-eval-batches 64 \
      --gradient-checkpointing \
      --run-id-prefix "${DPO_PREFIX}" \
      --run-type v0_0_9_targeted_cpt_sft_dpo \
      --seed 42
)

DPO_CHECKPOINT="$(find_latest_checkpoint "${DPO_PREFIX}")"
if [ -z "${DPO_CHECKPOINT}" ]; then
  echo "DPO checkpoint not found" >&2
  exit 1
fi
echo "dpo_checkpoint=${DPO_CHECKPOINT}"

dpo_eval_pid="$(run_target_eval_async "dpo" "${DPO_CHECKPOINT}" "${TARGET_EVAL_GPU}")"
echo "dpo_target_eval_pid=${dpo_eval_pid}"

echo "stage=grpo_numeric status=started official_accelerated"
GRPO_GUARD_LOG="${LOG_DIR}/v0_0_9_official_accelerated_grpo_${RUN_STAMP}.memory_guard.log"
(
  export CUDA_VISIBLE_DEVICES="${TRAIN_GPU}"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}"
  export POLL_SECONDS="${POLL_SECONDS}"
  export BREACH_COUNT="${BREACH_COUNT}"
  export LOG_PATH="${GRPO_GUARD_LOG}"
  "${MEMORY_GUARD}" wrap -- \
    "${PYTHON}" -u scripts/train_grpo_numeric_trl.py \
      --train-jsonl "${GRPO_TRAIN}" \
      --eval-jsonl "${GRPO_VAL}" \
      --tokenizer "${TOKENIZER}" \
      --policy-checkpoint "${DPO_CHECKPOINT}" \
      --output-root "${OUTPUT_ROOT}" \
      --run-id-prefix "${GRPO_PREFIX}" \
      --run-type v0_0_9_targeted_cpt_sft_dpo_grpo_numeric_probe \
      --max-eval-examples "${GRPO_MAX_EVAL_EXAMPLES}" \
      --max-steps "${GRPO_MAX_STEPS}" \
      --per-device-train-batch-size 2 \
      --per-device-eval-batch-size 2 \
      --gradient-accumulation-steps 1 \
      --num-generations 2 \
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
      --seed 42
)

GRPO_CHECKPOINT="$(find_latest_checkpoint "${GRPO_PREFIX}")"
if [ -z "${GRPO_CHECKPOINT}" ]; then
  echo "GRPO checkpoint not found" >&2
  exit 1
fi
echo "grpo_checkpoint=${GRPO_CHECKPOINT}"

grpo_eval_pid="$(run_target_eval_async "grpo_numeric" "${GRPO_CHECKPOINT}" "${TARGET_EVAL_GPU}")"
echo "grpo_target_eval_pid=${grpo_eval_pid}"
public_eval_pids="$(run_public_eval_parallel "${GRPO_CHECKPOINT}" "v0_0_9_targeted_posttrain" "$(basename "${GRPO_CHECKPOINT}")" "final")"
echo "public_eval_pids=${public_eval_pids}"

for pid in ${sft_eval_pid} ${dpo_eval_pid} ${grpo_eval_pid} ${public_eval_pids}; do
  if [ -n "${pid}" ]; then
    wait "${pid}" || echo "async_job_failed pid=${pid}"
  fi
done

run_public_samples "${GRPO_CHECKPOINT}" "$(basename "${GRPO_CHECKPOINT}")" "${PUBLIC_SAMPLE_GPU}"
PUBLIC_SAMPLE_RUN_DIR="$(find "${EVAL_ROOT}/public_benchmark_samples" -maxdepth 1 -type d -name "v0_0_9_final_public_samples_*" | sort | tail -n 1 || true)"

SUMMARY_PATH="${OUTPUT_ROOT}/v0_0_9_official_accelerated_after_sft_${RUN_STAMP}.summary.json"
"${PYTHON}" - <<PY
import json
from pathlib import Path
summary = {
    "run_stamp": "${RUN_STAMP}",
    "mode": "official_accelerated_after_sft",
    "acceleration": "move read-only target/public evaluation off the training-critical GPU path",
    "training_hparams_changed": False,
    "sft_checkpoint": "${SFT_CHECKPOINT}",
    "dpo_checkpoint": "${DPO_CHECKPOINT}",
    "grpo_checkpoint": "${GRPO_CHECKPOINT}",
    "final_checkpoint": "${GRPO_CHECKPOINT}",
    "log_path": "${LOG_PATH}",
    "train_gpu": "${TRAIN_GPU}",
    "target_eval_gpu": "${TARGET_EVAL_GPU}",
    "public_eval_gpus_csv": "${PUBLIC_EVAL_GPUS_CSV}",
    "public_sample_gpu": "${PUBLIC_SAMPLE_GPU}",
    "public_sample_run_dir": "${PUBLIC_SAMPLE_RUN_DIR}",
    "dpo_train_examples": int("${DPO_TRAIN_EXAMPLES}"),
    "dpo_micro_batch_size": int("${DPO_MICRO_BATCH_SIZE}"),
    "dpo_gradient_accumulation_steps": int("${DPO_GRAD_ACCUM_STEPS}"),
    "dpo_effective_batch_size": int("${DPO_EFFECTIVE_BATCH_SIZE}"),
    "dpo_max_steps": int("${DPO_MAX_STEPS}"),
    "grpo_max_steps": int("${GRPO_MAX_STEPS}"),
}
Path("${SUMMARY_PATH}").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY

echo "official_accelerated_controller_completed_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "summary_path=${SUMMARY_PATH}"
