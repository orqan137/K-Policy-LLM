#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"

RUN_STAMP="${RUN_STAMP:-$(date -u +%Y-%m-%d_%H%M)}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model}"
POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v009_regen_posttrain_20260615_0631_audited}"
TARGET_EVAL_DIR="${TARGET_EVAL_DIR:-${POSTTRAIN_PACK}/target_eval}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT}/results/02_training_runs}"
EVAL_ROOT="${EVAL_ROOT:-${PROJECT}/results/03_evals/target_posttrain_tasks}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
MIN_EVAL_GPU_FREE_GIB="${MIN_EVAL_GPU_FREE_GIB:-10}"

SFT_PREFIX="${SFT_PREFIX:-v0_0_9_audited_14b_cpt_sft}"
DPO_PREFIX="${DPO_PREFIX:-v0_0_9_audited_14b_cpt_sft_dpo}"
GRPO_PREFIX="${GRPO_PREFIX:-v0_0_9_audited_14b_cpt_sft_dpo_grpo_numeric}"

WAIT_SECONDS="${WAIT_SECONDS:-60}"
TARGET_EVAL_LIMIT_PER_TASK="${TARGET_EVAL_LIMIT_PER_TASK:-}"
TARGET_EVAL_MAX_NEW_TOKENS="${TARGET_EVAL_MAX_NEW_TOKENS:-420}"

LOG_DIR="${PROJECT}/results/run_logs"
MANIFEST_DIR="${PROJECT}/results/run_manifests"
WATCH_LOG="${WATCH_LOG:-${LOG_DIR}/v009_audited_target_eval_async_${RUN_STAMP}.log}"
GUARD_LOG="${GUARD_LOG:-${LOG_DIR}/v009_audited_target_eval_async_${RUN_STAMP}.memory_guard.log}"
LAUNCH_MANIFEST="${LAUNCH_MANIFEST:-${MANIFEST_DIR}/v009_audited_target_eval_async_${RUN_STAMP}.launch.json}"
WATCH_START_EPOCH="${WATCH_START_EPOCH:-$(date +%s)}"

mkdir -p "${LOG_DIR}" "${MANIFEST_DIR}" "${EVAL_ROOT}"
exec > >(tee -a "${WATCH_LOG}") 2>&1

cd "${PROJECT}"

export CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER PYTORCH_CUDA_ALLOC_CONF
export MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-64}"
export POLL_SECONDS="${POLL_SECONDS:-10}"
export BREACH_COUNT="${BREACH_COUNT:-3}"
export LOG_PATH="${GUARD_LOG}"

echo "run_stamp=${RUN_STAMP}"
echo "watch_start_epoch=${WATCH_START_EPOCH}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
echo "target_eval_dir=${TARGET_EVAL_DIR}"
echo "watch_log=${WATCH_LOG}"
echo "guard_log=${GUARD_LOG}"
echo
echo "== free -h =="
free -h
echo
echo "== nvidia-smi =="
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader || true
echo

FIRST_VISIBLE_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
if [[ "${FIRST_VISIBLE_GPU}" =~ ^[0-9]+$ ]]; then
  GPU_FREE_MIB="$(nvidia-smi -i "${FIRST_VISIBLE_GPU}" --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  MIN_GPU_FREE_MIB=$((MIN_EVAL_GPU_FREE_GIB * 1024))
  echo "selected_eval_gpu=${FIRST_VISIBLE_GPU} gpu_free_mib=${GPU_FREE_MIB} min_eval_gpu_free_mib=${MIN_GPU_FREE_MIB}"
  if [ "${GPU_FREE_MIB}" -lt "${MIN_GPU_FREE_MIB}" ]; then
    echo "selected eval GPU does not have enough free memory." >&2
    exit 4
  fi
fi
echo

for path in \
  "${PYTHON}" \
  "${MEMORY_GUARD}" \
  "${TOKENIZER}" \
  "${TARGET_EVAL_DIR}"; do
  if [ ! -e "${path}" ]; then
    echo "missing required path: ${path}" >&2
    exit 1
  fi
done

cat > "${LAUNCH_MANIFEST}" <<JSON
{
  "run_stamp": "${RUN_STAMP}",
  "stage": "v0.0.9_audited_async_target_eval",
  "project": "${PROJECT}",
  "canonical_env": "${PYTHON}",
  "start_time_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "watch_start_epoch": "${WATCH_START_EPOCH}",
  "tokenizer": "${TOKENIZER}",
  "posttrain_pack": "${POSTTRAIN_PACK}",
  "target_eval_dir": "${TARGET_EVAL_DIR}",
  "watch_log": "${WATCH_LOG}",
  "memory_guard_log": "${GUARD_LOG}",
  "output_root": "${OUTPUT_ROOT}",
  "eval_root": "${EVAL_ROOT}",
  "cuda_visible_devices": "${CUDA_VISIBLE_DEVICES}",
  "scope": "/DATA/castle only",
  "method": "watch SFT/DPO/GRPO summaries and run target_eval asynchronously on a non-training GPU"
}
JSON

find_latest_checkpoint_after_start() {
  local prefix="$1"
  OUTPUT_ROOT="${OUTPUT_ROOT}" RUN_PREFIX="${prefix}" WATCH_START_EPOCH="${WATCH_START_EPOCH}" "${PYTHON}" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["OUTPUT_ROOT"])
prefix = os.environ["RUN_PREFIX"] + "_"
watch_start = float(os.environ["WATCH_START_EPOCH"])
candidates = sorted(root.glob(prefix + "*"), key=lambda path: path.stat().st_mtime, reverse=True)
for run_dir in candidates:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        continue
    if summary_path.stat().st_mtime < watch_start:
        continue
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in ("best_eval_checkpoint", "checkpoint"):
        checkpoint = summary.get(key)
        if checkpoint and Path(checkpoint).exists():
            print(checkpoint)
            raise SystemExit(0)
raise SystemExit(1)
PY
}

wait_for_checkpoint() {
  local stage="$1"
  local prefix="$2"
  local checkpoint=""
  echo "stage=${stage} wait=started prefix=${prefix}"
  while true; do
    if checkpoint="$(find_latest_checkpoint_after_start "${prefix}")"; then
      echo "stage=${stage} wait=completed checkpoint=${checkpoint}"
      printf '%s\n' "${checkpoint}"
      return 0
    fi
    sleep "${WAIT_SECONDS}"
  done
}

run_target_eval() {
  local stage="$1"
  local checkpoint="$2"
  local out_dir="${EVAL_ROOT}/v0_0_9_audited_async_${stage}_target_eval_${RUN_STAMP}"
  local extra_args=()
  if [ -n "${TARGET_EVAL_LIMIT_PER_TASK}" ]; then
    extra_args+=(--limit-per-task "${TARGET_EVAL_LIMIT_PER_TASK}")
  fi
  echo "stage=${stage} target_eval=started checkpoint=${checkpoint} output_dir=${out_dir}"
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
      --repetition-penalty 1.05 \
      "${extra_args[@]}"
  echo "stage=${stage} target_eval=completed output_dir=${out_dir}"
}

SFT_CHECKPOINT="$(wait_for_checkpoint sft "${SFT_PREFIX}")"
run_target_eval sft "${SFT_CHECKPOINT}"

DPO_CHECKPOINT="$(wait_for_checkpoint dpo "${DPO_PREFIX}")"
run_target_eval dpo "${DPO_CHECKPOINT}"

GRPO_CHECKPOINT="$(wait_for_checkpoint grpo_numeric "${GRPO_PREFIX}")"
run_target_eval grpo_numeric "${GRPO_CHECKPOINT}"

echo "async_target_eval=completed"
