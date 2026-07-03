#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
STAMP_UTC="$(date -u +%Y-%m-%d_%H%M%S)"
MAP_WORKERS="${MAP_WORKERS:-16}"
RUN_ID="v0_0_9_mapreduce_pack_${MAP_WORKERS}w_${STAMP_UTC}"
LOG_DIR="${PROJECT}/results/run_logs"
RUN_LOG="${LOG_DIR}/${RUN_ID}.log"
GUARD_LOG="${LOG_DIR}/${RUN_ID}_manual_guard.log"
PID_PATH="${LOG_DIR}/${RUN_ID}.pid"
CHILD_PID_PATH="${LOG_DIR}/${RUN_ID}_child.pid"
LAUNCH_JSON="${LOG_DIR}/${RUN_ID}_launch.json"
RUNNER="${PROJECT}/scripts/run_v0_0_9_mapreduce_pack_12w.sh"
MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-96}"
POLL_SECONDS="${POLL_SECONDS:-30}"
BREACH_COUNT="${BREACH_COUNT:-3}"
TERM_GRACE_SECONDS="${TERM_GRACE_SECONDS:-20}"

timestamp() {
  date -u +"%Y-%m-%dT%H:%M:%SZ"
}

log_guard() {
  mkdir -p "$(dirname "${GUARD_LOG}")"
  printf '[%s] %s\n' "$(timestamp)" "$*" | tee -a "${GUARD_LOG}"
}

available_mem_gib() {
  awk '/MemAvailable:/ {printf "%.0f", $2/1024/1024}' /proc/meminfo
}

require_under_castle() {
  local label="$1"
  local raw_path="$2"
  local resolved
  resolved="$(realpath -sm "${raw_path}")"
  case "${resolved}" in
    /DATA/castle|/DATA/castle/*) ;;
    *)
      echo "${label} must stay under /DATA/castle: ${raw_path} -> ${resolved}" >&2
      exit 6
      ;;
  esac
}

cd "${PROJECT}"
mkdir -p "${LOG_DIR}"
for item in "${PROJECT}" "${LOG_DIR}" "${RUN_LOG}" "${GUARD_LOG}" "${PID_PATH}" "${CHILD_PID_PATH}" "${LAUNCH_JSON}" "${RUNNER}"; do
  require_under_castle "path" "${item}"
done

if pgrep -af "run_v0_0_9_mapreduce_pack_12w.sh|build_v0_0_9_mapreduce_pretrain_pack.py" >/dev/null; then
  echo "mapreduce pack already appears to be running" >&2
  pgrep -af "run_v0_0_9_mapreduce_pack_12w.sh|build_v0_0_9_mapreduce_pretrain_pack.py" >&2
  exit 2
fi

mem_available="$(available_mem_gib)"
if [ "${mem_available}" -lt "${MIN_MEM_AVAILABLE_GIB}" ]; then
  echo "not enough MemAvailable for guarded launch: ${mem_available}GiB < ${MIN_MEM_AVAILABLE_GIB}GiB" >&2
  exit 4
fi

{
  printf '{\n'
  printf '  "run_id": "%s",\n' "${RUN_ID}"
  printf '  "created_at_utc": "%s",\n' "$(timestamp)"
  printf '  "runner": "%s",\n' "${RUNNER}"
  printf '  "run_log": "%s",\n' "${RUN_LOG}"
  printf '  "guard_log": "%s",\n' "${GUARD_LOG}"
  printf '  "min_mem_available_gib": %s,\n' "${MIN_MEM_AVAILABLE_GIB}"
  printf '  "observed_mem_available_gib_at_launch": %s,\n' "${mem_available}"
  printf '  "scope": "/DATA/castle/projects/make_llm",\n'
  printf '  "map_workers": %s\n' "${MAP_WORKERS}"
  printf '}\n'
} >"${LAUNCH_JSON}"

printf '%s\n' "$$" >"${PID_PATH}"
log_guard "manual guard start run_id=${RUN_ID} threshold_gib=${MIN_MEM_AVAILABLE_GIB} poll_seconds=${POLL_SECONDS} breach_count=${BREACH_COUNT}"
setsid /bin/bash "${RUNNER}" >"${RUN_LOG}" 2>&1 &
child_pid="$!"
printf '%s\n' "${child_pid}" >"${CHILD_PID_PATH}"
log_guard "launched child_pid=${child_pid} process_group=${child_pid}"

breaches=0
while kill -0 "${child_pid}" 2>/dev/null; do
  mem_available="$(available_mem_gib)"
  log_guard "mem_available_gib=${mem_available} threshold_gib=${MIN_MEM_AVAILABLE_GIB}"
  if [ "${mem_available}" -lt "${MIN_MEM_AVAILABLE_GIB}" ]; then
    breaches=$((breaches + 1))
    log_guard "breach_count=${breaches}/${BREACH_COUNT}"
  else
    breaches=0
  fi
  if [ "${breaches}" -ge "${BREACH_COUNT}" ]; then
    log_guard "threshold breached repeatedly; sending TERM to process_group=-${child_pid}"
    kill -TERM -- "-${child_pid}" 2>/dev/null || true
    sleep "${TERM_GRACE_SECONDS}"
    if kill -0 "${child_pid}" 2>/dev/null; then
      log_guard "child still alive; sending KILL to process_group=-${child_pid}"
      kill -KILL -- "-${child_pid}" 2>/dev/null || true
    fi
    wait "${child_pid}" || true
    log_guard "manual guard finished after memory emergency"
    exit 9
  fi
  sleep "${POLL_SECONDS}"
done

set +e
wait "${child_pid}"
exit_code="$?"
set -e
log_guard "manual guard finished child_pid=${child_pid} exit_code=${exit_code}"
exit "${exit_code}"
