#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
cd "${PROJECT}"

STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
LOG_DIR="${PROJECT}/results/02_training_runs/logs"
PID_DIR="${PROJECT}/results/02_training_runs/pids"
mkdir -p "${LOG_DIR}" "${PID_DIR}"

RUN_LOG="${LOG_DIR}/pretrain_1b_v0_0_7_fast_resume_launcher_${STAMP}.log"
GUARD_LOG="${LOG_DIR}/pretrain_1b_v0_0_7_fast_resume_memory_guard_${STAMP}.log"
PID_FILE="${PID_DIR}/pretrain_1b_v0_0_7_fast_resume_${STAMP}.pid"
META_FILE="${PID_DIR}/pretrain_1b_v0_0_7_fast_resume_${STAMP}.json"

MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-96}"
POLL_SECONDS="${POLL_SECONDS:-30}"
BREACH_COUNT="${BREACH_COUNT:-2}"
TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS:-60}"
TARGET_CUDA_VISIBLE_DEVICES="${TARGET_CUDA_VISIBLE_DEVICES:-0}"
TRAIN_CONFIG="${TRAIN_CONFIG:-${PROJECT}/configs/03_train/pretrain_1b_v0_0_7_full_unique_22b_fast_resume_b3.yaml}"
DATASET_DIR="${DATASET_DIR:-${PROJECT}/data/05_datasets/pretrain/v0_0_7_all_sources_full_unique_2026-06-01_080232}"
RESUME_FROM="${RESUME_FROM:-${PROJECT}/results/02_training_runs/pretrain_1b_v0_0_7_full_unique_22b_2026-06-02_033203/checkpoint_step_00196608}"
MAX_STEPS="${MAX_STEPS:-1934901}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-8190}"
SAVE_TOKEN_MILESTONES="${SAVE_TOKEN_MILESTONES:-3b,6b,9b,12b,15b,18b,21b}"
MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP:-12}"
STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS:-}"
ENABLE_PUBLIC_EVAL="${ENABLE_PUBLIC_EVAL:-1}"
EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-1}"

if [ ! -x "${MEMORY_GUARD}" ]; then
  echo "missing executable memory guard: ${MEMORY_GUARD}" >&2
  exit 2
fi
if [ ! -x "${PROJECT}/scripts/run_pretrain_1b_v0_0_7_fast_resume.sh" ]; then
  echo "missing executable runner: ${PROJECT}/scripts/run_pretrain_1b_v0_0_7_fast_resume.sh" >&2
  exit 2
fi
available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
min_kib="$((MIN_MEM_AVAILABLE_GIB * 1024 * 1024))"
if [ "${available_kib}" -lt "${min_kib}" ]; then
  echo "MemAvailable below launch threshold: ${available_kib} KiB < ${min_kib} KiB" >&2
  exit 3
fi

setsid env \
  PROJECT="${PROJECT}" \
  MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
  POLL_SECONDS="${POLL_SECONDS}" \
  BREACH_COUNT="${BREACH_COUNT}" \
  TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS}" \
  TARGET_CUDA_VISIBLE_DEVICES="${TARGET_CUDA_VISIBLE_DEVICES}" \
  TRAIN_CONFIG="${TRAIN_CONFIG}" \
  DATASET_DIR="${DATASET_DIR}" \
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
  bash -lc 'cd "${PROJECT}" && exec /DATA/castle/projects/workspace/scripts/memory_guard.sh wrap -- "${PROJECT}/scripts/run_pretrain_1b_v0_0_7_fast_resume.sh"' \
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
  "command": "${MEMORY_GUARD} wrap -- ${PROJECT}/scripts/run_pretrain_1b_v0_0_7_fast_resume.sh",
  "project": "${PROJECT}",
  "version": "v0.0.7",
  "config": "${TRAIN_CONFIG}",
  "dataset": "${DATASET_DIR}",
  "target_cuda_visible_devices": "${TARGET_CUDA_VISIBLE_DEVICES}",
  "training_method": "adapted_fast_resume_from_v0_0_7_checkpoint_step_00196608",
  "resume_from": "${RESUME_FROM}",
  "resume_model_only": false,
  "resume_strict_data_state": false,
  "data_cursor_exact_resume": false,
  "resume_caveat": "source checkpoint lacks data_iterator state; model, optimizer, scheduler, and RNG are restored, but packed-data cursor restarts under the updated iterator",
  "optimization": {
    "gradient_checkpointing": false,
    "attention_backend": "sdpa",
    "optimizer_fused": true,
    "allow_tf32": true,
    "torch_compile": false,
    "micro_batch_size": 3,
    "gradient_accumulation_steps": 3,
    "max_optimizer_steps_override": 604007,
    "log_every_steps": 10
  },
  "max_steps": ${MAX_STEPS},
  "save_every_steps": ${SAVE_EVERY_STEPS},
  "save_token_milestones": "${SAVE_TOKEN_MILESTONES}",
  "max_checkpoints_to_keep": ${MAX_CHECKPOINTS_TO_KEEP},
  "public_eval": {
    "enabled": "${ENABLE_PUBLIC_EVAL}",
    "async": true,
    "milestone_and_final_only": true,
    "eval_cuda_visible_devices": "${EVAL_CUDA_VISIBLE_DEVICES}",
    "best_checkpoint_name": "checkpoint_best_public_macro"
  },
  "stop_after_seconds": "${STOP_AFTER_SECONDS}",
  "min_mem_available_gib": ${MIN_MEM_AVAILABLE_GIB},
  "poll_seconds": ${POLL_SECONDS},
  "breach_count": ${BREACH_COUNT},
  "term_grace_seconds": ${TERM_GRACE_SECONDS}
}
EOF

echo "${META_FILE}"
