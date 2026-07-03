#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
cd "${PROJECT}"

STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
LOG_DIR="${PROJECT}/results/02_training_runs/logs"
PID_DIR="${PROJECT}/results/02_training_runs/pids"
mkdir -p "${LOG_DIR}" "${PID_DIR}"

QUEUE_LOG="${LOG_DIR}/queue_3b_v0_0_4_after_1p2b_v0_0_3_${STAMP}.log"
QUEUE_PID_FILE="${PID_DIR}/queue_3b_v0_0_4_after_1p2b_v0_0_3_${STAMP}.pid"
QUEUE_META_FILE="${PID_DIR}/queue_3b_v0_0_4_after_1p2b_v0_0_3_${STAMP}.json"

WAIT_PID="${WAIT_PID:-2170190}"
WAIT_RUN_DIR="${WAIT_RUN_DIR:-${PROJECT}/results/02_training_runs/pretrain_1p2b_v0_0_3_scratch_full_election_overnight_2026-05-27_122051}"
POLL_SECONDS="${POLL_SECONDS:-300}"
MAX_SUMMARY_WAIT_SECONDS="${MAX_SUMMARY_WAIT_SECONDS:-600}"
POST_WAIT_SLEEP_SECONDS="${POST_WAIT_SLEEP_SECONDS:-60}"
THREE_B_LAUNCHER="${THREE_B_LAUNCHER:-${PROJECT}/scripts/launch_pretrain_3b_v0_0_4_scratch_full_election_overnight_guarded.sh}"

THREE_B_MAX_STEPS="${THREE_B_MAX_STEPS:-7200}"
THREE_B_SAVE_EVERY_STEPS="${THREE_B_SAVE_EVERY_STEPS:-1200}"
THREE_B_STOP_AFTER_SECONDS="${THREE_B_STOP_AFTER_SECONDS:-28800}"
THREE_B_EVAL_MAX_EXAMPLES_PER_BENCHMARK="${THREE_B_EVAL_MAX_EXAMPLES_PER_BENCHMARK:-50}"
THREE_B_EVAL_PAIR_BATCH_SIZE="${THREE_B_EVAL_PAIR_BATCH_SIZE:-1}"
THREE_B_MIN_MEM_AVAILABLE_GIB="${THREE_B_MIN_MEM_AVAILABLE_GIB:-96}"

env \
  WAIT_PID="${WAIT_PID}" \
  WAIT_RUN_DIR="${WAIT_RUN_DIR}" \
  POLL_SECONDS="${POLL_SECONDS}" \
  MAX_SUMMARY_WAIT_SECONDS="${MAX_SUMMARY_WAIT_SECONDS}" \
  POST_WAIT_SLEEP_SECONDS="${POST_WAIT_SLEEP_SECONDS}" \
  THREE_B_LAUNCHER="${THREE_B_LAUNCHER}" \
  MAX_STEPS="${THREE_B_MAX_STEPS}" \
  SAVE_EVERY_STEPS="${THREE_B_SAVE_EVERY_STEPS}" \
  STOP_AFTER_SECONDS="${THREE_B_STOP_AFTER_SECONDS}" \
  EVAL_MAX_EXAMPLES_PER_BENCHMARK="${THREE_B_EVAL_MAX_EXAMPLES_PER_BENCHMARK}" \
  EVAL_PAIR_BATCH_SIZE="${THREE_B_EVAL_PAIR_BATCH_SIZE}" \
  MIN_MEM_AVAILABLE_GIB="${THREE_B_MIN_MEM_AVAILABLE_GIB}" \
  setsid "${PROJECT}/scripts/wait_then_launch_pretrain_3b_v0_0_4.sh" >"${QUEUE_LOG}" 2>&1 </dev/null &

QUEUE_PID=$!
disown "${QUEUE_PID}" 2>/dev/null || true
printf '%s\n' "${QUEUE_PID}" >"${QUEUE_PID_FILE}"
cat >"${QUEUE_META_FILE}" <<EOF
{
  "created_at_utc": "$(date -u --iso-8601=seconds)",
  "queue_pid": ${QUEUE_PID},
  "queue_log": "${QUEUE_LOG}",
  "queue_pid_file": "${QUEUE_PID_FILE}",
  "wait_pid": ${WAIT_PID},
  "wait_run_dir": "${WAIT_RUN_DIR}",
  "target_version": "v0.0.4",
  "poll_seconds": ${POLL_SECONDS},
  "max_summary_wait_seconds": ${MAX_SUMMARY_WAIT_SECONDS},
  "post_wait_sleep_seconds": ${POST_WAIT_SLEEP_SECONDS},
  "three_b_launcher": "${THREE_B_LAUNCHER}",
  "three_b_max_steps": ${THREE_B_MAX_STEPS},
  "three_b_save_every_steps": ${THREE_B_SAVE_EVERY_STEPS},
  "three_b_stop_after_seconds": ${THREE_B_STOP_AFTER_SECONDS},
  "three_b_eval_max_examples_per_benchmark": ${THREE_B_EVAL_MAX_EXAMPLES_PER_BENCHMARK},
  "three_b_eval_pair_batch_size": ${THREE_B_EVAL_PAIR_BATCH_SIZE},
  "three_b_min_mem_available_gib": ${THREE_B_MIN_MEM_AVAILABLE_GIB}
}
EOF

echo "${QUEUE_META_FILE}"
