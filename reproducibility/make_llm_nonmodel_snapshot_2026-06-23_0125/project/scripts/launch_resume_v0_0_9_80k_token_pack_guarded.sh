#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
STAMP_UTC="$(date -u +%Y-%m-%d_%H%M%S)"
RUN_ID="resume_v0_0_9_80k_token_pack_${STAMP_UTC}"
LOG_DIR="${PROJECT}/results/run_logs"
LOG_PATH="${LOG_DIR}/${RUN_ID}.log"
GUARD_LOG_PATH="${LOG_DIR}/${RUN_ID}_memory_guard.log"
PID_PATH="${LOG_DIR}/${RUN_ID}.pid"
LAUNCH_JSON="${LOG_DIR}/${RUN_ID}_launch.json"
RUNNER="${PROJECT}/scripts/resume_v0_0_9_80k_token_pack_after_audit_review.sh"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"
MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-96}"
POLL_SECONDS="${POLL_SECONDS:-30}"
BREACH_COUNT="${BREACH_COUNT:-3}"

cd "${PROJECT}"
mkdir -p "${LOG_DIR}"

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

for item in "${PROJECT}" "${LOG_DIR}" "${LOG_PATH}" "${GUARD_LOG_PATH}" "${PID_PATH}" "${LAUNCH_JSON}" "${RUNNER}" "${MEMORY_GUARD}"; do
  require_under_castle "path" "${item}"
done

if pgrep -af "resume_v0_0_9_80k_token_pack_after_audit_review.sh" >/dev/null; then
  echo "resume runner already appears to be running" >&2
  pgrep -af "resume_v0_0_9_80k_token_pack_after_audit_review.sh" >&2
  exit 2
fi
if pgrep -af "build_v0_0_7_streaming_pretrain_pack.py" | grep -F "v0_0_9_80k_single_ratio_fineweb2_15shards_2026-06-08_092211" >/dev/null 2>&1; then
  echo "v0.0.9 pack builder already appears to be running" >&2
  exit 3
fi

MEM_AVAILABLE_GIB="$(awk '/MemAvailable:/ {printf "%.0f", $2/1024/1024}' /proc/meminfo)"
if [ "${MEM_AVAILABLE_GIB}" -lt "${MIN_MEM_AVAILABLE_GIB}" ]; then
  echo "not enough MemAvailable for guarded launch: ${MEM_AVAILABLE_GIB}GiB < ${MIN_MEM_AVAILABLE_GIB}GiB" >&2
  exit 4
fi

{
  printf '{\n'
  printf '  "run_id": "%s",\n' "${RUN_ID}"
  printf '  "created_at_utc": "%s",\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '  "runner": "%s",\n' "${RUNNER}"
  printf '  "log_path": "%s",\n' "${LOG_PATH}"
  printf '  "guard_log_path": "%s",\n' "${GUARD_LOG_PATH}"
  printf '  "pid_path": "%s",\n' "${PID_PATH}"
  printf '  "min_mem_available_gib": %s,\n' "${MIN_MEM_AVAILABLE_GIB}"
  printf '  "observed_mem_available_gib_at_launch": %s,\n' "${MEM_AVAILABLE_GIB}"
  printf '  "scope": "/DATA/castle/projects/make_llm",\n'
  printf '  "purpose": "resume v0.0.9 80K token pack generation after reviewed tokenizer audit exception"\n'
  printf '}\n'
} >"${LAUNCH_JSON}"

nohup env \
  MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
  POLL_SECONDS="${POLL_SECONDS}" \
  BREACH_COUNT="${BREACH_COUNT}" \
  LOG_PATH="${GUARD_LOG_PATH}" \
  "${MEMORY_GUARD}" wrap -- "${RUNNER}" >"${LOG_PATH}" 2>&1 &
PID="$!"
printf '%s\n' "${PID}" >"${PID_PATH}"

echo "launched ${RUN_ID} pid=${PID}"
echo "log=${LOG_PATH}"
echo "guard_log=${GUARD_LOG_PATH}"
echo "launch_json=${LAUNCH_JSON}"
