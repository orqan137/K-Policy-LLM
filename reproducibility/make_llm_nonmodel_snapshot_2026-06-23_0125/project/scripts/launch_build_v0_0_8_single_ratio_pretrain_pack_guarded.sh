#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
WORKSPACE="/DATA/castle/projects/workspace"
MEMORY_GUARD="${WORKSPACE}/scripts/memory_guard.sh"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
STAMP="${STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
RUN_ID="${RUN_ID:-build_v0_0_8_single_ratio_pretrain_pack_${STAMP}}"
MIN_LAUNCH_MEM_AVAILABLE_GIB="${MIN_LAUNCH_MEM_AVAILABLE_GIB:-96}"
GUARD_MIN_MEM_AVAILABLE_GIB="${GUARD_MIN_MEM_AVAILABLE_GIB:-64}"
ALLOW_PARALLEL_BUILDS="${ALLOW_PARALLEL_BUILDS:-0}"

LOG_DIR="${PROJECT}/results/run_logs"
PID_DIR="${PROJECT}/results/run_pids"
RUN_LOG="${LOG_DIR}/${RUN_ID}.log"
GUARD_LOG="${LOG_DIR}/${RUN_ID}_memory_guard.log"
PID_FILE="${PID_DIR}/${RUN_ID}.pid"
META_FILE="${PID_DIR}/${RUN_ID}.json"

cd "${PROJECT}"

if [ ! -x "${MEMORY_GUARD}" ]; then
  echo "missing executable memory guard: ${MEMORY_GUARD}" >&2
  exit 2
fi
if [ ! -x "${PROJECT}/scripts/run_build_v0_0_8_single_ratio_pretrain_pack.sh" ]; then
  echo "missing executable single ratio runner" >&2
  exit 2
fi
if [ "${ALLOW_PARALLEL_BUILDS}" != "1" ] && pgrep -af "run_build_v0_0_8_single_ratio_pretrain_pack.sh" >/dev/null; then
  echo "refusing to launch: single-ratio v0.0.8 pack builder already appears to be running" >&2
  pgrep -af "run_build_v0_0_8_single_ratio_pretrain_pack.sh" >&2
  exit 2
fi
if pgrep -af "run_build_v0_0_8_tiered_pretrain_packs.sh" >/dev/null; then
  echo "refusing to launch: old tiered v0.0.8 pack builder is still running" >&2
  pgrep -af "run_build_v0_0_8_tiered_pretrain_packs.sh" >&2
  exit 2
fi

available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
min_kib="$((MIN_LAUNCH_MEM_AVAILABLE_GIB * 1024 * 1024))"
if [ "${available_kib}" -lt "${min_kib}" ]; then
  echo "MemAvailable below launch threshold: ${available_kib} KiB < ${min_kib} KiB" >&2
  exit 3
fi

mkdir -p "${LOG_DIR}" "${PID_DIR}"

COMMAND=(
  nice -n 10
  ionice -c2 -n7
  env
  PYTHON="${PYTHON}"
  STAMP="${STAMP}"
  FINEWEB2_FILES="${FINEWEB2_FILES:-20}"
  FINEWEB2_WAIT_SECONDS="${FINEWEB2_WAIT_SECONDS:-43200}"
  FINEWEB2_POLL_SECONDS="${FINEWEB2_POLL_SECONDS:-60}"
  FINEWEB2_STABLE_POLLS="${FINEWEB2_STABLE_POLLS:-2}"
  FINEWEB2_TOTAL_RATIO="${FINEWEB2_TOTAL_RATIO:-0.58}"
  TARGET_TOKENS="${TARGET_TOKENS:-0}"
  bash
  "${PROJECT}/scripts/run_build_v0_0_8_single_ratio_pretrain_pack.sh"
)

setsid env \
  LOG_PATH="${GUARD_LOG}" \
  MIN_MEM_AVAILABLE_GIB="${GUARD_MIN_MEM_AVAILABLE_GIB}" \
  SCOPE_ROOT="${PROJECT}" \
  "${MEMORY_GUARD}" wrap -- "${COMMAND[@]}" >"${RUN_LOG}" 2>&1 < /dev/null &
PID="$!"
disown "${PID}" 2>/dev/null || true
printf '%s\n' "${PID}" >"${PID_FILE}"

cat >"${META_FILE}" <<JSON
{
  "run_id": "${RUN_ID}",
  "pid": ${PID},
  "started_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "command": "${MEMORY_GUARD} wrap -- ${COMMAND[*]}",
  "log_path": "${RUN_LOG}",
  "guard_log_path": "${GUARD_LOG}",
  "project": "${PROJECT}",
  "purpose": "Build one v0.0.8 single-ratio pretrain pack after ${FINEWEB2_FILES:-20} FineWeb2 Korean shards. No 15B/24B/30B tier gates.",
  "expected_host_ram_gib": 16,
  "min_launch_mem_available_gib": ${MIN_LAUNCH_MEM_AVAILABLE_GIB},
  "guard_min_mem_available_gib": ${GUARD_MIN_MEM_AVAILABLE_GIB},
  "parallel_builds_allowed": "${ALLOW_PARALLEL_BUILDS}",
  "scope": "/DATA/castle only"
}
JSON

echo "launched ${RUN_ID}"
echo "pid=${PID}"
echo "log=${RUN_LOG}"
echo "guard_log=${GUARD_LOG}"
