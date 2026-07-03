#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"
cd "${PROJECT}"

STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
LOG_DIR="${PROJECT}/results/run_logs"
PID_DIR="${PROJECT}/results/run_pids"
mkdir -p "${LOG_DIR}" "${PID_DIR}"

OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT}/data/05_datasets/pretrain/v0_0_7_all_sources_full_unique_${STAMP}}"
RUN_LOG="${LOG_DIR}/build_v0_0_7_all_sources_full_unique_${STAMP}.log"
GUARD_LOG="${LOG_DIR}/build_v0_0_7_all_sources_full_unique_memory_guard_${STAMP}.log"
PID_FILE="${PID_DIR}/build_v0_0_7_all_sources_full_unique_${STAMP}.pid"
META_FILE="${PID_DIR}/build_v0_0_7_all_sources_full_unique_${STAMP}.json"

MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-96}"
POLL_SECONDS="${POLL_SECONDS:-30}"
BREACH_COUNT="${BREACH_COUNT:-2}"
TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS:-60}"
SHARD_TOKENS="${SHARD_TOKENS:-8388608}"
SEQ_LEN="${SEQ_LEN:-4096}"
SAMPLE_DECODES="${SAMPLE_DECODES:-64}"

COMMAND=(
  /DATA/castle/envs/make_llm/.venv/bin/python
  scripts/build_v0_0_7_streaming_pretrain_pack.py
  --mode all_sources_full_english
  --split train
  --output-dir "${OUTPUT_DIR}"
  --target-tokens 0
  --shard-tokens "${SHARD_TOKENS}"
  --seq-len "${SEQ_LEN}"
  --sample-decodes "${SAMPLE_DECODES}"
)

env \
  MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
  POLL_SECONDS="${POLL_SECONDS}" \
  BREACH_COUNT="${BREACH_COUNT}" \
  TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS}" \
  LOG_PATH="${GUARD_LOG}" \
  SCOPE_ROOT="${PROJECT}" \
  setsid "${MEMORY_GUARD}" wrap -- "${COMMAND[@]}" >"${RUN_LOG}" 2>&1 </dev/null &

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
  "command": "${MEMORY_GUARD} wrap -- ${COMMAND[*]}",
  "project": "${PROJECT}",
  "version": "v0.0.7",
  "output_dir": "${OUTPUT_DIR}",
  "mode": "all_sources_full_english",
  "target_tokens": 0,
  "data_method": "all unique train records from legacy phase1, election policy, AIHub 121 Korean/RaG, AIHub 121 English external, and Nemotron Korea",
  "exact_dedup": "sha256(remove_all_whitespace(text))",
  "repeated_tokens": 0,
  "shard_tokens": ${SHARD_TOKENS},
  "seq_len": ${SEQ_LEN},
  "min_mem_available_gib": ${MIN_MEM_AVAILABLE_GIB},
  "poll_seconds": ${POLL_SECONDS},
  "breach_count": ${BREACH_COUNT},
  "term_grace_seconds": ${TERM_GRACE_SECONDS}
}
EOF

echo "${META_FILE}"
