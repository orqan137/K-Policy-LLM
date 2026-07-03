#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"
cd "${PROJECT}"

STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
LOG_DIR="${PROJECT}/results/02_training_runs/logs"
PID_DIR="${PROJECT}/results/02_training_runs/pids"
mkdir -p "${LOG_DIR}" "${PID_DIR}"

RUN_LOG="${LOG_DIR}/pretrain_1p2b_v0_0_2_election_700m_launcher_${STAMP}.log"
GUARD_LOG="${LOG_DIR}/pretrain_1p2b_v0_0_2_election_700m_memory_guard_${STAMP}.log"
PID_FILE="${PID_DIR}/pretrain_1p2b_v0_0_2_election_700m_${STAMP}.pid"
META_FILE="${PID_DIR}/pretrain_1p2b_v0_0_2_election_700m_${STAMP}.json"

MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-64}"
POLL_SECONDS="${POLL_SECONDS:-30}"
BREACH_COUNT="${BREACH_COUNT:-2}"
TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS:-60}"
STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS:-286000}"

env \
  MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
  POLL_SECONDS="${POLL_SECONDS}" \
  BREACH_COUNT="${BREACH_COUNT}" \
  TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS}" \
  STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS}" \
  LOG_PATH="${GUARD_LOG}" \
  SCOPE_ROOT="${PROJECT}" \
  setsid "${MEMORY_GUARD}" wrap -- "${PROJECT}/scripts/run_pretrain_1p2b_v0_0_2_election_700m.sh" >"${RUN_LOG}" 2>&1 </dev/null &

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
  "command": "${MEMORY_GUARD} wrap -- ${PROJECT}/scripts/run_pretrain_1p2b_v0_0_2_election_700m.sh",
  "project": "${PROJECT}",
  "config": "${PROJECT}/configs/03_train/pretrain_1p2b_v0_0_2_election_700m.yaml",
  "dataset": "${PROJECT}/data/05_datasets/pretrain/phase1_1p2b_700m_election2p5_2026-05-22_1320",
  "resume_from": "${PROJECT}/results/02_training_runs/pretrain_1p2b_phase1_monday_2026-05-18_092651/checkpoint_final",
  "resume_model_only": true,
  "min_mem_available_gib": ${MIN_MEM_AVAILABLE_GIB},
  "poll_seconds": ${POLL_SECONDS},
  "breach_count": ${BREACH_COUNT},
  "term_grace_seconds": ${TERM_GRACE_SECONDS},
  "stop_after_seconds": ${STOP_AFTER_SECONDS}
}
EOF

echo "${META_FILE}"
