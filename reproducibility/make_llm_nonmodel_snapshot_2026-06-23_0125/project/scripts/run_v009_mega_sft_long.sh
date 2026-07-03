#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"

RUN_STAMP="${RUN_STAMP:-v009_mega_sft_$(date -u +%Y-%m-%d_%H%M)}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-}"
POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v009_general_policy_sft_mega_v17_refusal_phrase_cleanup_2026-06-15_1630}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model}"
MODEL_CONFIG="${MODEL_CONFIG:-${PROJECT}/configs/02_model/make_llm_1.2b_v0_0_9_80k.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT}/results/02_training_runs}"
EVAL_ROOT="${EVAL_ROOT:-${PROJECT}/results/03_evals/target_posttrain_tasks}"
TARGET_EVAL_DIR="${TARGET_EVAL_DIR:-${POSTTRAIN_PACK}/target_eval}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SFT_PREFIX="${SFT_PREFIX:-v0_0_9_mega_sft_long}"
SFT_SEQ_LEN="${SFT_SEQ_LEN:-4096}"
SFT_MICRO_BATCH_SIZE="${SFT_MICRO_BATCH_SIZE:-1}"
SFT_GRAD_ACCUM="${SFT_GRAD_ACCUM:-8}"
SFT_LR="${SFT_LR:-1e-5}"
SFT_WEIGHT_DECAY="${SFT_WEIGHT_DECAY:-0.01}"
SFT_MAX_STEPS="${SFT_MAX_STEPS:-50000}"
SFT_EVAL_EVERY_STEPS="${SFT_EVAL_EVERY_STEPS:-2000}"
SFT_SAVE_EVERY_STEPS="${SFT_SAVE_EVERY_STEPS:-5000}"
SFT_MAX_EVAL_BATCHES="${SFT_MAX_EVAL_BATCHES:-128}"
SFT_MAX_CHECKPOINTS_TO_KEEP="${SFT_MAX_CHECKPOINTS_TO_KEEP:-8}"
SFT_MAX_TRAIN_EXAMPLES="${SFT_MAX_TRAIN_EXAMPLES:-}"
SFT_MAX_EVAL_EXAMPLES="${SFT_MAX_EVAL_EXAMPLES:-}"

RUN_TARGET_EVAL="${RUN_TARGET_EVAL:-1}"
TARGET_EVAL_LIMIT_PER_TASK="${TARGET_EVAL_LIMIT_PER_TASK:-}"
TARGET_EVAL_MAX_NEW_TOKENS="${TARGET_EVAL_MAX_NEW_TOKENS:-420}"

MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-64}"
MIN_GPU_FREE_GIB="${MIN_GPU_FREE_GIB:-42}"

LOG_DIR="${PROJECT}/results/run_logs"
MANIFEST_DIR="${PROJECT}/results/run_manifests"
PIPE_LOG="${PIPE_LOG:-${LOG_DIR}/v009_mega_sft_long_${RUN_STAMP}.log}"
GUARD_LOG="${GUARD_LOG:-${LOG_DIR}/v009_mega_sft_long_${RUN_STAMP}.memory_guard.log}"
LAUNCH_MANIFEST="${LAUNCH_MANIFEST:-${MANIFEST_DIR}/v009_mega_sft_long_${RUN_STAMP}.launch.json}"

mkdir -p "${LOG_DIR}" "${MANIFEST_DIR}" "${OUTPUT_ROOT}" "${EVAL_ROOT}"
exec > >(tee -a "${PIPE_LOG}") 2>&1

cd "${PROJECT}"

export CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER PYTORCH_CUDA_ALLOC_CONF
export MIN_MEM_AVAILABLE_GIB
export POLL_SECONDS="${POLL_SECONDS:-10}"
export BREACH_COUNT="${BREACH_COUNT:-3}"
export LOG_PATH="${GUARD_LOG}"

echo "run_stamp=${RUN_STAMP}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
echo "base_checkpoint=${BASE_CHECKPOINT:-<unset>}"
echo "posttrain_pack=${POSTTRAIN_PACK}"
echo "tokenizer=${TOKENIZER}"
echo "model_config=${MODEL_CONFIG}"
echo "pipe_log=${PIPE_LOG}"
echo "guard_log=${GUARD_LOG}"
echo
echo "== free -h =="
free -h
echo
echo "== nvidia-smi =="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
echo
echo "== df -h /DATA/castle =="
df -h /DATA/castle
echo

if [ -z "${BASE_CHECKPOINT}" ]; then
  echo "missing BASE_CHECKPOINT. Provide a v0.0.9 checkpoint path." >&2
  exit 2
fi

for path in \
  "${PYTHON}" \
  "${MEMORY_GUARD}" \
  "${BASE_CHECKPOINT}" \
  "${TOKENIZER}" \
  "${MODEL_CONFIG}" \
  "${POSTTRAIN_PACK}/manifest.json" \
  "${POSTTRAIN_PACK}/sft/train.jsonl" \
  "${POSTTRAIN_PACK}/sft/val.jsonl" \
  "${TARGET_EVAL_DIR}"; do
  if [ ! -e "${path}" ]; then
    echo "missing required path: ${path}" >&2
    exit 1
  fi
done

if [[ "${BASE_CHECKPOINT}" != *"v0_0_9"* && "${BASE_CHECKPOINT}" != *"v0.0.9"* ]]; then
  echo "BASE_CHECKPOINT does not look like v0.0.9 lineage: ${BASE_CHECKPOINT}" >&2
  echo "Refusing to run; use a v0.0.9 checkpoint or create a separately named ablation launcher." >&2
  exit 3
fi

FIRST_VISIBLE_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
if [[ "${FIRST_VISIBLE_GPU}" =~ ^[0-9]+$ ]]; then
  GPU_FREE_MIB="$(nvidia-smi -i "${FIRST_VISIBLE_GPU}" --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  MIN_GPU_FREE_MIB=$((MIN_GPU_FREE_GIB * 1024))
  echo "selected_gpu=${FIRST_VISIBLE_GPU} gpu_free_mib=${GPU_FREE_MIB} min_gpu_free_mib=${MIN_GPU_FREE_MIB}"
  if [ "${GPU_FREE_MIB}" -lt "${MIN_GPU_FREE_MIB}" ]; then
    echo "selected GPU does not have enough free memory for this long SFT launcher." >&2
    echo "Use a freer 48GB-class GPU/H200, or explicitly lower MIN_GPU_FREE_GIB for a documented ablation." >&2
    exit 4
  fi
fi

cat > "${LAUNCH_MANIFEST}" <<JSON
{
  "run_stamp": "${RUN_STAMP}",
  "stage": "v0.0.9_mega_sft_long",
  "project": "${PROJECT}",
  "canonical_env": "${PYTHON}",
  "start_time_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "base_checkpoint": "${BASE_CHECKPOINT}",
  "tokenizer": "${TOKENIZER}",
  "model_config": "${MODEL_CONFIG}",
  "posttrain_pack": "${POSTTRAIN_PACK}",
  "target_eval_dir": "${TARGET_EVAL_DIR}",
  "pipeline_log": "${PIPE_LOG}",
  "memory_guard_log": "${GUARD_LOG}",
  "output_root": "${OUTPUT_ROOT}",
  "eval_root": "${EVAL_ROOT}",
  "cuda_visible_devices": "${CUDA_VISIBLE_DEVICES}",
  "sft_max_steps": "${SFT_MAX_STEPS}",
  "sft_eval_every_steps": "${SFT_EVAL_EVERY_STEPS}",
  "sft_save_every_steps": "${SFT_SAVE_EVERY_STEPS}",
  "scope": "/DATA/castle only",
  "method": "long SFT on v0.0.9 mega SFT pack; completion-only loss"
}
JSON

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
    --train-jsonl "${POSTTRAIN_PACK}/sft/train.jsonl" \
    --eval-jsonl "${POSTTRAIN_PACK}/sft/val.jsonl" \
    --tokenizer "${TOKENIZER}" \
    --model-config "${MODEL_CONFIG}" \
    --base-checkpoint "${BASE_CHECKPOINT}" \
    --output-root "${OUTPUT_ROOT}" \
    --device cuda:0 \
    --seq-len "${SFT_SEQ_LEN}" \
    --micro-batch-size "${SFT_MICRO_BATCH_SIZE}" \
    --gradient-accumulation-steps "${SFT_GRAD_ACCUM}" \
    --learning-rate "${SFT_LR}" \
    --weight-decay "${SFT_WEIGHT_DECAY}" \
    --max-steps "${SFT_MAX_STEPS}" \
    --max-eval-batches "${SFT_MAX_EVAL_BATCHES}" \
    --eval-every-steps "${SFT_EVAL_EVERY_STEPS}" \
    --save-every-steps "${SFT_SAVE_EVERY_STEPS}" \
    --max-checkpoints-to-keep "${SFT_MAX_CHECKPOINTS_TO_KEEP}" \
    --best-checkpoint-name checkpoint_best_eval \
    --best-min-delta 0.003 \
    --gradient-checkpointing \
    --run-id-prefix "${SFT_PREFIX}" \
    --run-type v0_0_9_mega_sft_long \
    --seed 42 \
    "${SFT_EXTRA_ARGS[@]}"

SFT_CHECKPOINT="$(
  OUTPUT_ROOT="${OUTPUT_ROOT}" RUN_PREFIX="${SFT_PREFIX}" "${PYTHON}" - <<'PY'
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
    for key in ("best_eval_checkpoint", "checkpoint"):
        checkpoint = summary.get(key)
        if checkpoint and Path(checkpoint).exists():
            print(checkpoint)
            raise SystemExit(0)
raise SystemExit(f"could not find checkpoint for prefix={prefix!r}")
PY
)"
echo "stage=sft status=completed checkpoint=${SFT_CHECKPOINT}"

if [ "${RUN_TARGET_EVAL}" = "1" ]; then
  OUT_DIR="${EVAL_ROOT}/v0_0_9_mega_sft_long_target_eval_${RUN_STAMP}"
  TARGET_EXTRA_ARGS=()
  if [ -n "${TARGET_EVAL_LIMIT_PER_TASK}" ]; then
    TARGET_EXTRA_ARGS+=(--limit-per-task "${TARGET_EVAL_LIMIT_PER_TASK}")
  fi
  echo "stage=target_eval status=started checkpoint=${SFT_CHECKPOINT}"
  "${MEMORY_GUARD}" wrap -- \
    "${PYTHON}" -u scripts/evaluate_target_posttrain_tasks.py \
      --target-eval-dir "${TARGET_EVAL_DIR}" \
      --tokenizer "${TOKENIZER}" \
      --checkpoint-dir "${SFT_CHECKPOINT}" \
      --output-dir "${OUT_DIR}" \
      --device cuda:0 \
      --dtype bf16 \
      --max-input-tokens 4096 \
      --max-new-tokens "${TARGET_EVAL_MAX_NEW_TOKENS}" \
      --temperature 0.0 \
      --repetition-penalty 1.05 \
      "${TARGET_EXTRA_ARGS[@]}"
  echo "stage=target_eval status=completed output_dir=${OUT_DIR}"
else
  OUT_DIR=""
  echo "stage=target_eval status=skipped"
fi

SUMMARY="${OUTPUT_ROOT}/v0_0_9_mega_sft_long_${RUN_STAMP}.summary.json"
cat > "${SUMMARY}" <<JSON
{
  "run_stamp": "${RUN_STAMP}",
  "base_checkpoint": "${BASE_CHECKPOINT}",
  "sft_checkpoint": "${SFT_CHECKPOINT}",
  "posttrain_pack": "${POSTTRAIN_PACK}",
  "target_eval_dir": "${TARGET_EVAL_DIR}",
  "target_eval_output": "${OUT_DIR}",
  "pipeline_log": "${PIPE_LOG}",
  "memory_guard_log": "${GUARD_LOG}",
  "launch_manifest": "${LAUNCH_MANIFEST}",
  "completed_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON
echo "summary=${SUMMARY}"
