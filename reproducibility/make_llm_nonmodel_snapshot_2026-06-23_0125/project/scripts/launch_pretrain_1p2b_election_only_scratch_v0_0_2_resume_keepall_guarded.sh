#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"
cd "${PROJECT}"

STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
LOG_DIR="${PROJECT}/results/02_training_runs/logs"
PID_DIR="${PROJECT}/results/02_training_runs/pids"
mkdir -p "${LOG_DIR}" "${PID_DIR}"

RUN_LOG="${LOG_DIR}/pretrain_1p2b_election_only_scratch_v0_0_2_resume_keepall_launcher_${STAMP}.log"
GUARD_LOG="${LOG_DIR}/pretrain_1p2b_election_only_scratch_v0_0_2_resume_keepall_memory_guard_${STAMP}.log"
PID_FILE="${PID_DIR}/pretrain_1p2b_election_only_scratch_v0_0_2_resume_keepall_${STAMP}.pid"
META_FILE="${PID_DIR}/pretrain_1p2b_election_only_scratch_v0_0_2_resume_keepall_${STAMP}.json"

MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-64}"
POLL_SECONDS="${POLL_SECONDS:-30}"
BREACH_COUNT="${BREACH_COUNT:-2}"
TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS:-60}"
DEADLINE_UTC="${DEADLINE_UTC:-2026-05-26T00:00:00Z}"
SAFETY_SECONDS="${SAFETY_SECONDS:-1800}"
RESUME_FROM="${RESUME_FROM:-${PROJECT}/results/02_training_runs/pretrain_1p2b_election_only_scratch_v0_0_2_preserved_best_2026-05-25_1016/checkpoint_step_00146227}"
MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP:-1000}"
EVAL_MAX_EXAMPLES_PER_BENCHMARK="${EVAL_MAX_EXAMPLES_PER_BENCHMARK:-50}"
EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-1}"
EVAL_PAIR_BATCH_SIZE="${EVAL_PAIR_BATCH_SIZE:-4}"

env \
  MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
  POLL_SECONDS="${POLL_SECONDS}" \
  BREACH_COUNT="${BREACH_COUNT}" \
  TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS}" \
  DEADLINE_UTC="${DEADLINE_UTC}" \
  SAFETY_SECONDS="${SAFETY_SECONDS}" \
  RESUME_FROM="${RESUME_FROM}" \
  MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP}" \
  EVAL_MAX_EXAMPLES_PER_BENCHMARK="${EVAL_MAX_EXAMPLES_PER_BENCHMARK}" \
  EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES}" \
  EVAL_PAIR_BATCH_SIZE="${EVAL_PAIR_BATCH_SIZE}" \
  LOG_PATH="${GUARD_LOG}" \
  SCOPE_ROOT="${PROJECT}" \
  setsid "${MEMORY_GUARD}" wrap -- "${PROJECT}/scripts/run_pretrain_1p2b_election_only_scratch_v0_0_2_resume_keepall.sh" >"${RUN_LOG}" 2>&1 </dev/null &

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
  "command": "${MEMORY_GUARD} wrap -- ${PROJECT}/scripts/run_pretrain_1p2b_election_only_scratch_v0_0_2_resume_keepall.sh",
  "project": "${PROJECT}",
  "config": "${PROJECT}/configs/03_train/pretrain_1p2b_election_only_scratch_v0_0_2.yaml",
  "dataset": "${PROJECT}/data/05_datasets/pretrain/election_only_full_seq4096_2026-05-22_1325",
  "resume_from": "${RESUME_FROM}",
  "resume_reason": "continue scratch run after correcting checkpoint retention",
  "max_checkpoints_to_keep": ${MAX_CHECKPOINTS_TO_KEEP},
  "preserved_best_dir": "${PROJECT}/results/02_training_runs/pretrain_1p2b_election_only_scratch_v0_0_2_preserved_best_2026-05-25_1016",
  "deadline_utc": "${DEADLINE_UTC}",
  "safety_seconds": ${SAFETY_SECONDS},
  "min_mem_available_gib": ${MIN_MEM_AVAILABLE_GIB},
  "poll_seconds": ${POLL_SECONDS},
  "breach_count": ${BREACH_COUNT},
  "term_grace_seconds": ${TERM_GRACE_SECONDS}
}
EOF

echo "${META_FILE}"
