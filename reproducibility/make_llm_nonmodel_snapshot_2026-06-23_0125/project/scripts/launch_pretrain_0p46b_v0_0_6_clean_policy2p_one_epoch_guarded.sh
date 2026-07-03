#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"
cd "${PROJECT}"

STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
LOG_DIR="${PROJECT}/results/02_training_runs/logs"
PID_DIR="${PROJECT}/results/02_training_runs/pids"
mkdir -p "${LOG_DIR}" "${PID_DIR}"

RUN_LOG="${LOG_DIR}/pretrain_0p46b_v0_0_6_clean_policy2p_one_epoch_launcher_${STAMP}.log"
GUARD_LOG="${LOG_DIR}/pretrain_0p46b_v0_0_6_clean_policy2p_one_epoch_memory_guard_${STAMP}.log"
PID_FILE="${PID_DIR}/pretrain_0p46b_v0_0_6_clean_policy2p_one_epoch_${STAMP}.pid"
META_FILE="${PID_DIR}/pretrain_0p46b_v0_0_6_clean_policy2p_one_epoch_${STAMP}.json"

MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-64}"
POLL_SECONDS="${POLL_SECONDS:-30}"
BREACH_COUNT="${BREACH_COUNT:-2}"
TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS:-60}"
STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS:-432000}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-3}"
DATASET_DIR="${DATASET_DIR:-${PROJECT}/data/05_datasets/pretrain/phase1_1p2b_350m_policy2p_clean_v0_0_6_2026-05-31_120118}"
TRAIN_CONFIG="${TRAIN_CONFIG:-${PROJECT}/configs/03_train/pretrain_0p46b_v0_0_6_clean_policy2p_one_epoch.yaml}"
MAX_STEPS="${MAX_STEPS:-85448}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-8544}"
MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP:-1000}"
PUBLIC_EVAL_MONITOR_METRIC="${PUBLIC_EVAL_MONITOR_METRIC:-overall_avg}"
EVAL_MAX_EXAMPLES_PER_BENCHMARK="${EVAL_MAX_EXAMPLES_PER_BENCHMARK:-50}"
EVAL_PAIR_BATCH_SIZE="${EVAL_PAIR_BATCH_SIZE:-4}"
DATASET_BLOCKS="${DATASET_BLOCKS:-85449}"
DATASET_TOKENS="${DATASET_TOKENS:-349999104}"

env \
  MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
  POLL_SECONDS="${POLL_SECONDS}" \
  BREACH_COUNT="${BREACH_COUNT}" \
  TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS}" \
  STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS}" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES}" \
  DATASET_DIR="${DATASET_DIR}" \
  TRAIN_CONFIG="${TRAIN_CONFIG}" \
  MAX_STEPS="${MAX_STEPS}" \
  SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS}" \
  MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP}" \
  PUBLIC_EVAL_MONITOR_METRIC="${PUBLIC_EVAL_MONITOR_METRIC}" \
  EVAL_MAX_EXAMPLES_PER_BENCHMARK="${EVAL_MAX_EXAMPLES_PER_BENCHMARK}" \
  EVAL_PAIR_BATCH_SIZE="${EVAL_PAIR_BATCH_SIZE}" \
  LOG_PATH="${GUARD_LOG}" \
  SCOPE_ROOT="${PROJECT}" \
  setsid "${MEMORY_GUARD}" wrap -- "${PROJECT}/scripts/run_pretrain_0p46b_v0_0_6_clean_policy2p_one_epoch.sh" >"${RUN_LOG}" 2>&1 </dev/null &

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
  "command": "${MEMORY_GUARD} wrap -- ${PROJECT}/scripts/run_pretrain_0p46b_v0_0_6_clean_policy2p_one_epoch.sh",
  "project": "${PROJECT}",
  "version": "v0.0.6",
  "config": "${TRAIN_CONFIG}",
  "dataset": "${DATASET_DIR}",
  "dataset_blocks": ${DATASET_BLOCKS},
  "dataset_tokens": ${DATASET_TOKENS},
  "training_method": "scratch_0p46b_grad_aligned_clean_near_one_pass_candidate",
  "resume_from": null,
  "resume_model_only": false,
  "data_method": "phase1_base_plus_policy_only_election_2p_clean",
  "excluded_data": ["turnout_table", "turnout_analysis", "election_compendium", "xlsx_sheets", "turnout_numeric_qa_review"],
  "train_gpu": "physical GPU ${CUDA_VISIBLE_DEVICES}",
  "eval_gpu": "physical GPU ${EVAL_CUDA_VISIBLE_DEVICES}",
  "max_steps": ${MAX_STEPS},
  "save_every_steps": ${SAVE_EVERY_STEPS},
  "max_checkpoints_to_keep": ${MAX_CHECKPOINTS_TO_KEEP},
  "best_checkpoint_name": "checkpoint_best_public_macro",
  "public_eval_monitor_metric": "${PUBLIC_EVAL_MONITOR_METRIC}",
  "early_stop": false,
  "stop_after_seconds": ${STOP_AFTER_SECONDS},
  "min_mem_available_gib": ${MIN_MEM_AVAILABLE_GIB},
  "expected_host_ram_gib": 8,
  "observed_peak_rss_gib": null,
  "min_mem_available_gib_observed_at_launch": null,
  "overlap_assessment": "do not overlap with another high-host-RAM data build; may run alongside v0.0.5 GPU0 training if GPU2/GPU3 remain free"
}
EOF

echo "${META_FILE}"
