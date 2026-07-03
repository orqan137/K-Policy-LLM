#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
cd "${PROJECT}"

CASTLE_ROOT="/DATA/castle"
require_under_castle() {
  local label="$1"
  local raw_path="$2"
  local resolved
  resolved="$(realpath -sm "${raw_path}")"
  case "${resolved}" in
    "${CASTLE_ROOT}"|"${CASTLE_ROOT}"/*) ;;
    *)
      echo "${label} must stay under ${CASTLE_ROOT}: ${raw_path} -> ${resolved}" >&2
      exit 6
      ;;
  esac
}

STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
LOG_DIR="${PROJECT}/results/02_training_runs/logs"
PID_DIR="${PROJECT}/results/02_training_runs/pids"
mkdir -p "${LOG_DIR}" "${PID_DIR}"

RUN_LOG="${LOG_DIR}/pretrain_1p2b_v0_0_8_14shard_official_compile_max_launcher_${STAMP}.log"
GUARD_LOG="${LOG_DIR}/pretrain_1p2b_v0_0_8_14shard_official_compile_max_memory_guard_${STAMP}.log"
PID_FILE="${PID_DIR}/pretrain_1p2b_v0_0_8_14shard_official_compile_max_${STAMP}.pid"
META_FILE="${PID_DIR}/pretrain_1p2b_v0_0_8_14shard_official_compile_max_${STAMP}.json"

MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-96}"
POLL_SECONDS="${POLL_SECONDS:-30}"
BREACH_COUNT="${BREACH_COUNT:-2}"
TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS:-60}"
TARGET_CUDA_VISIBLE_DEVICES="${TARGET_CUDA_VISIBLE_DEVICES:-0}"
MAX_GPU_USED_MB="${MAX_GPU_USED_MB:-1024}"
TRAIN_CONFIG="${TRAIN_CONFIG:-${PROJECT}/configs/03_train/pretrain_1p2b_v0_0_8_14shard_official_flash_compile_max_autotune_nocg_b4_accum3.yaml}"
DATASET_DIR="${DATASET_DIR:-${PROJECT}/data/05_datasets/pretrain/v0_0_8_single_ratio_fineweb2_14shards_2026-06-06_1605}"
MODEL_CONFIG="${MODEL_CONFIG:-${PROJECT}/configs/02_model/make_llm_1.2b.yaml}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
RESUME_FROM="${RESUME_FROM:-}"
MAX_STEPS="${MAX_STEPS:-2073729}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-6144}"
SAVE_TOKEN_MILESTONES="${SAVE_TOKEN_MILESTONES:-0.5b,1b,1.5b,2b,2.5b,3b,3.5b,4b,4.5b,5b,5.5b,6b,6.5b,7b,7.5b,8b,8.5b,9b,9.5b,10b,10.5b,11b,11.5b,12b,12.5b,13b,13.5b,14b,14.5b,15b,15.5b,16b,16.5b,17b,17.5b,18b,18.5b,19b,19.5b,20b,20.5b,21b,21.5b,22b,22.5b,23b,23.5b,24b,24.5b,25b,25.5b,26b,26.5b,27b,27.5b,28b,28.5b,29b,29.5b,30b,30.5b,31b,31.5b,32b,32.5b,33b,33.5b}"
MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP:-12}"
STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS:-}"
ENABLE_PUBLIC_EVAL="${ENABLE_PUBLIC_EVAL:-1}"
EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-1}"
CACHE_ROOT="${CACHE_ROOT:-/DATA/castle/common/cache/make_llm/v0_0_8_official}"
TMP_ROOT="${TMP_ROOT:-${PROJECT}/results/tmp/v0_0_8_official}"

require_under_castle "PROJECT" "${PROJECT}"
require_under_castle "MEMORY_GUARD" "${MEMORY_GUARD}"
require_under_castle "PYTHON" "${PYTHON}"
require_under_castle "TRAIN_CONFIG" "${TRAIN_CONFIG}"
require_under_castle "DATASET_DIR" "${DATASET_DIR}"
require_under_castle "MODEL_CONFIG" "${MODEL_CONFIG}"
require_under_castle "TOKENIZER" "${TOKENIZER}"
require_under_castle "CACHE_ROOT" "${CACHE_ROOT}"
require_under_castle "TMP_ROOT" "${TMP_ROOT}"
require_under_castle "LOG_DIR" "${LOG_DIR}"
require_under_castle "PID_DIR" "${PID_DIR}"
if [ -n "${RESUME_FROM}" ]; then
  require_under_castle "RESUME_FROM" "${RESUME_FROM}"
  if [ ! -f "${RESUME_FROM}/training_state.pt" ]; then
    echo "RESUME_FROM must be a full trainer checkpoint containing training_state.pt: ${RESUME_FROM}" >&2
    exit 7
  fi
fi

if [ ! -x "${MEMORY_GUARD}" ]; then
  echo "missing executable memory guard: ${MEMORY_GUARD}" >&2
  exit 2
fi
if [ ! -x "${PROJECT}/scripts/run_pretrain_1p2b_v0_0_8_14shard_official.sh" ]; then
  echo "missing executable runner: ${PROJECT}/scripts/run_pretrain_1p2b_v0_0_8_14shard_official.sh" >&2
  exit 2
fi
if [ ! -f "${DATASET_DIR}/manifest.json" ] || [ ! -f "${DATASET_DIR}/validation_report_only.json" ]; then
  echo "missing validated v0.0.8 14-shard dataset metadata: ${DATASET_DIR}" >&2
  exit 3
fi

available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
min_kib="$((MIN_MEM_AVAILABLE_GIB * 1024 * 1024))"
if [ "${available_kib}" -lt "${min_kib}" ]; then
  echo "MemAvailable below launch threshold: ${available_kib} KiB < ${min_kib} KiB" >&2
  exit 4
fi

gpu_used_mb="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${TARGET_CUDA_VISIBLE_DEVICES}" | tr -d ' ')"
if [ "${gpu_used_mb}" -gt "${MAX_GPU_USED_MB}" ] && [ "${ALLOW_BUSY_A6000:-0}" != "1" ]; then
  echo "refusing to overlap GPU ${TARGET_CUDA_VISIBLE_DEVICES}: memory.used=${gpu_used_mb}MiB > ${MAX_GPU_USED_MB}MiB" >&2
  echo "Stop the current GPU0 run first, or set ALLOW_BUSY_A6000=1 only after an explicit review." >&2
  exit 5
fi

setsid env \
  PROJECT="${PROJECT}" \
  PYTHON="${PYTHON}" \
  MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
  POLL_SECONDS="${POLL_SECONDS}" \
  BREACH_COUNT="${BREACH_COUNT}" \
  TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS}" \
  TARGET_CUDA_VISIBLE_DEVICES="${TARGET_CUDA_VISIBLE_DEVICES}" \
  CACHE_ROOT="${CACHE_ROOT}" \
  TMP_ROOT="${TMP_ROOT}" \
  TRAIN_CONFIG="${TRAIN_CONFIG}" \
  DATASET_DIR="${DATASET_DIR}" \
  MODEL_CONFIG="${MODEL_CONFIG}" \
  TOKENIZER="${TOKENIZER}" \
  RESUME_FROM="${RESUME_FROM}" \
  MAX_STEPS="${MAX_STEPS}" \
  SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS}" \
  SAVE_TOKEN_MILESTONES="${SAVE_TOKEN_MILESTONES}" \
  MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP}" \
  STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS}" \
  ENABLE_PUBLIC_EVAL="${ENABLE_PUBLIC_EVAL}" \
  EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES}" \
  LOG_PATH="${GUARD_LOG}" \
  SCOPE_ROOT="${PROJECT}" \
  bash -lc 'cd "${PROJECT}" && exec /DATA/castle/projects/workspace/scripts/memory_guard.sh wrap -- "${PROJECT}/scripts/run_pretrain_1p2b_v0_0_8_14shard_official.sh"' \
  >>"${RUN_LOG}" 2>&1 </dev/null &

LAUNCHER_PID=$!
disown "${LAUNCHER_PID}" 2>/dev/null || true
printf '%s\n' "${LAUNCHER_PID}" >"${PID_FILE}"
cat >"${META_FILE}" <<EOF
{
  "created_at_utc": "$(date -u --iso-8601=seconds)",
  "launcher_pid": ${LAUNCHER_PID},
  "run_log": "${RUN_LOG}",
  "memory_guard_log": "${GUARD_LOG}",
  "pid_file": "${PID_FILE}",
  "command": "${MEMORY_GUARD} wrap -- ${PROJECT}/scripts/run_pretrain_1p2b_v0_0_8_14shard_official.sh",
  "project": "${PROJECT}",
  "version": "v0.0.8",
  "config": "${TRAIN_CONFIG}",
  "dataset": "${DATASET_DIR}",
  "model_config": "${MODEL_CONFIG}",
  "tokenizer": "${TOKENIZER}",
  "target_cuda_visible_devices": "${TARGET_CUDA_VISIBLE_DEVICES}",
  "training_method": "from_scratch_official_14shard_pretrain",
  "cache_root": "${CACHE_ROOT}",
  "tmp_root": "${TMP_ROOT}",
  "resume_from": "${RESUME_FROM}",
  "resume_strict_data_state": "enabled_when_RESUME_FROM_is_set",
  "optimization": {
    "precision": "bf16",
    "attention_backend": "flash_attention_2",
    "optimizer_fused": true,
    "allow_tf32": true,
    "torch_compile": true,
    "torch_compile_mode": "max-autotune-no-cudagraphs",
    "micro_batch_size": 4,
    "gradient_accumulation_steps": 3,
    "loss_chunk_tokens": 256
  },
  "max_steps": ${MAX_STEPS},
  "target_packed_tokens": 33976008704,
  "covered_tokens": 33975975936,
  "save_every_steps": ${SAVE_EVERY_STEPS},
  "save_token_milestones": "${SAVE_TOKEN_MILESTONES}",
  "max_checkpoints_to_keep": ${MAX_CHECKPOINTS_TO_KEEP},
  "public_eval": {
    "enabled": "${ENABLE_PUBLIC_EVAL}",
    "async": true,
    "milestone_and_final_only": true,
    "eval_cuda_visible_devices": "${EVAL_CUDA_VISIBLE_DEVICES}",
    "best_checkpoint_name": "checkpoint_best_public_macro",
    "generation_grounded_numeric_gate": "not_automatic_run_separately_for_candidate_milestones"
  },
  "stop_after_seconds": "${STOP_AFTER_SECONDS}",
  "min_mem_available_gib": ${MIN_MEM_AVAILABLE_GIB},
  "poll_seconds": ${POLL_SECONDS},
  "breach_count": ${BREACH_COUNT},
  "term_grace_seconds": ${TERM_GRACE_SECONDS},
  "scope": "/DATA/castle only"
}
EOF

echo "${META_FILE}"
