#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
WORKSPACE="/DATA/castle/projects/workspace"
MEMORY_GUARD="${WORKSPACE}/scripts/memory_guard.sh"
RUN_ID="${RUN_ID:-build_v0_0_8_fineweb_korean_official_pretrain_pack_$(date -u +%Y-%m-%d_%H%M%S)}"
LOG_DIR="${PROJECT}/results/run_logs"
PID_DIR="${PROJECT}/results/run_pids"
LOG_PATH="${LOG_DIR}/${RUN_ID}.log"
GUARD_LOG_PATH="${LOG_DIR}/${RUN_ID}_memory_guard.log"
PID_PATH="${PID_DIR}/${RUN_ID}.json"
MIN_LAUNCH_MEM_AVAILABLE_GIB="${MIN_LAUNCH_MEM_AVAILABLE_GIB:-96}"
GUARD_MIN_MEM_AVAILABLE_GIB="${GUARD_MIN_MEM_AVAILABLE_GIB:-64}"

mkdir -p "${LOG_DIR}" "${PID_DIR}"
cd "${PROJECT}"

if [ ! -x "${MEMORY_GUARD}" ]; then
  echo "missing executable memory guard: ${MEMORY_GUARD}" >&2
  exit 2
fi

if pgrep -af "run_build_v0_0_8_fineweb_korean_official_pretrain_pack.sh" >/dev/null; then
  echo "refusing to launch: v0.0.8 FineWeb official pack builder already appears to be running" >&2
  pgrep -af "run_build_v0_0_8_fineweb_korean_official_pretrain_pack.sh" >&2
  exit 2
fi

available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
min_kib="$((MIN_LAUNCH_MEM_AVAILABLE_GIB * 1024 * 1024))"
if [ "${available_kib}" -lt "${min_kib}" ]; then
  echo "MemAvailable below launch threshold: ${available_kib} KiB < ${min_kib} KiB" >&2
  exit 3
fi

COMMAND=(
  nice -n 10
  ionice -c2 -n7
  env
  PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"
  bash
  "${PROJECT}/scripts/run_build_v0_0_8_fineweb_korean_official_pretrain_pack.sh"
)

echo "[launch] run_id=${RUN_ID}"
echo "[launch] log=${LOG_PATH}"
echo "[launch] guard_log=${GUARD_LOG_PATH}"
echo "[launch] command=${COMMAND[*]}"

setsid env \
  LOG_PATH="${GUARD_LOG_PATH}" \
  MIN_MEM_AVAILABLE_GIB="${GUARD_MIN_MEM_AVAILABLE_GIB}" \
  SCOPE_ROOT="${PROJECT}" \
  "${MEMORY_GUARD}" wrap -- "${COMMAND[@]}" >"${LOG_PATH}" 2>&1 < /dev/null &
PID="$!"
disown "${PID}" 2>/dev/null || true

cat >"${PID_PATH}" <<JSON
{
  "run_id": "${RUN_ID}",
  "pid": ${PID},
  "started_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "command": "${MEMORY_GUARD} wrap -- ${COMMAND[*]}",
  "log_path": "${LOG_PATH}",
  "guard_log_path": "${GUARD_LOG_PATH}",
  "project": "${PROJECT}",
  "purpose": "Wait for 10 FineWeb2 Korean shards, estimate quality, build and validate v0.0.8 Korean-heavy official pretrain pack.",
  "expected_host_ram_gib": 16,
  "min_launch_mem_available_gib": ${MIN_LAUNCH_MEM_AVAILABLE_GIB},
  "guard_min_mem_available_gib": ${GUARD_MIN_MEM_AVAILABLE_GIB},
  "detached": "setsid_memory_guard",
  "memory_guard": "wrapped; kills this pack builder process group if MemAvailable stays below threshold",
  "output_pattern": "${PROJECT}/data/05_datasets/pretrain/v0_0_8_fineweb_korean_official_26b_*",
  "scope": "/DATA/castle only"
}
JSON

echo "[launch] pid=${PID}"
echo "[launch] pid_path=${PID_PATH}"
