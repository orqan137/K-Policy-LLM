#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"
cd "${PROJECT}"

STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
LOG_DIR="${PROJECT}/results/02_training_runs/logs"
PID_DIR="${PROJECT}/results/02_training_runs/pids"
mkdir -p "${LOG_DIR}" "${PID_DIR}"

RUN_LOG="${LOG_DIR}/pretrain_3b_v0_0_4_one_epoch_cpt_launcher_${STAMP}.log"
GUARD_LOG="${LOG_DIR}/pretrain_3b_v0_0_4_one_epoch_cpt_memory_guard_${STAMP}.log"
PID_FILE="${PID_DIR}/pretrain_3b_v0_0_4_one_epoch_cpt_${STAMP}.pid"
META_FILE="${PID_DIR}/pretrain_3b_v0_0_4_one_epoch_cpt_${STAMP}.json"

MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-96}"
POLL_SECONDS="${POLL_SECONDS:-30}"
BREACH_COUNT="${BREACH_COUNT:-2}"
TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS:-60}"
STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS:-432000}"
DATASET_DIR="${DATASET_DIR:-${PROJECT}/data/05_datasets/pretrain/phase1_1p2b_361m_election_full_v0_0_3_2026-05-27_103921}"
TRAIN_CONFIG="${TRAIN_CONFIG:-${PROJECT}/configs/03_train/pretrain_3b_v0_0_4_one_epoch_cpt.yaml}"
RESUME_FROM="${RESUME_FROM:-${PROJECT}/results/02_training_runs/pretrain_3b_v0_0_4_scratch_full_election_overnight_2026-05-27_214005/checkpoint_final}"
MAX_STEPS="${MAX_STEPS:-88208}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-8824}"
MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP:-1000}"
PUBLIC_EVAL_MONITOR_METRIC="${PUBLIC_EVAL_MONITOR_METRIC:-overall_avg}"
EVAL_MAX_EXAMPLES_PER_BENCHMARK="${EVAL_MAX_EXAMPLES_PER_BENCHMARK:-50}"
EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-1}"
EVAL_PAIR_BATCH_SIZE="${EVAL_PAIR_BATCH_SIZE:-1}"
DATASET_BLOCKS="${DATASET_BLOCKS:-88208}"
DATASET_TOKENS="${DATASET_TOKENS:-361299968}"

env \
  MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
  POLL_SECONDS="${POLL_SECONDS}" \
  BREACH_COUNT="${BREACH_COUNT}" \
  TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS}" \
  STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS}" \
  DATASET_DIR="${DATASET_DIR}" \
  TRAIN_CONFIG="${TRAIN_CONFIG}" \
  RESUME_FROM="${RESUME_FROM}" \
  MAX_STEPS="${MAX_STEPS}" \
  SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS}" \
  MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP}" \
  PUBLIC_EVAL_MONITOR_METRIC="${PUBLIC_EVAL_MONITOR_METRIC}" \
  EVAL_MAX_EXAMPLES_PER_BENCHMARK="${EVAL_MAX_EXAMPLES_PER_BENCHMARK}" \
  EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES}" \
  EVAL_PAIR_BATCH_SIZE="${EVAL_PAIR_BATCH_SIZE}" \
  LOG_PATH="${GUARD_LOG}" \
  SCOPE_ROOT="${PROJECT}" \
  setsid "${MEMORY_GUARD}" wrap -- "${PROJECT}/scripts/run_pretrain_3b_v0_0_4_one_epoch_cpt.sh" >"${RUN_LOG}" 2>&1 </dev/null &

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
  "command": "${MEMORY_GUARD} wrap -- ${PROJECT}/scripts/run_pretrain_3b_v0_0_4_one_epoch_cpt.sh",
  "project": "${PROJECT}",
  "version": "v0.0.4",
  "config": "${TRAIN_CONFIG}",
  "dataset": "${DATASET_DIR}",
  "dataset_blocks": ${DATASET_BLOCKS},
  "dataset_tokens": ${DATASET_TOKENS},
  "training_method": "same_lineage_3b_continued_pretraining_one_full_dataset_pass",
  "resume_from": "${RESUME_FROM}",
  "resume_model_only": true,
  "data_method": "phase1_base_all_blocks_plus_full_election_packed_once_shuffled",
  "max_steps": ${MAX_STEPS},
  "save_every_steps": ${SAVE_EVERY_STEPS},
  "max_checkpoints_to_keep": ${MAX_CHECKPOINTS_TO_KEEP},
  "best_checkpoint_name": "checkpoint_best_public_macro",
  "public_eval_monitor_metric": "${PUBLIC_EVAL_MONITOR_METRIC}",
  "early_stop": false,
  "stop_after_seconds": ${STOP_AFTER_SECONDS},
  "min_mem_available_gib": ${MIN_MEM_AVAILABLE_GIB},
  "poll_seconds": ${POLL_SECONDS},
  "breach_count": ${BREACH_COUNT},
  "term_grace_seconds": ${TERM_GRACE_SECONDS}
}
EOF

echo "${META_FILE}"
