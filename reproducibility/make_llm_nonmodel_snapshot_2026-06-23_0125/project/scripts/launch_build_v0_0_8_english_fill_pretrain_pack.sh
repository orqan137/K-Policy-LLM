#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"
STAMP="${STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
TARGET_TOKENS="${TARGET_TOKENS:-25000000000}"
MIN_PACKED_TOKENS="${MIN_PACKED_TOKENS:-24000000000}"
MAX_ENGLISH_RATIO="${MAX_ENGLISH_RATIO:-0.55}"
MIN_LAUNCH_MEM_AVAILABLE_GIB="${MIN_LAUNCH_MEM_AVAILABLE_GIB:-96}"
GUARD_MIN_MEM_AVAILABLE_GIB="${GUARD_MIN_MEM_AVAILABLE_GIB:-64}"

RUNNER="${PROJECT}/scripts/run_build_v0_0_8_english_fill_pretrain_pack.sh"
OUTPUT_DIR="${PROJECT}/data/05_datasets/pretrain/v0_0_8_english_fill_min24b_${STAMP}"
ESTIMATE_DIR="${OUTPUT_DIR}_estimate"
RUN_LOG="${PROJECT}/results/run_logs/build_v0_0_8_english_fill_pretrain_pack_${STAMP}.log"
GUARD_LOG="${PROJECT}/results/run_logs/build_v0_0_8_english_fill_pretrain_pack_${STAMP}_memory_guard.log"
PID_DIR="${PROJECT}/results/run_pids"
PID_FILE="${PID_DIR}/build_v0_0_8_english_fill_pretrain_pack_${STAMP}.pid"
META_FILE="${PID_DIR}/build_v0_0_8_english_fill_pretrain_pack_${STAMP}.json"

cd "${PROJECT}"

if [ ! -x "${MEMORY_GUARD}" ]; then
  echo "missing executable memory guard: ${MEMORY_GUARD}" >&2
  exit 2
fi
if [ ! -x "${RUNNER}" ]; then
  echo "missing executable runner: ${RUNNER}" >&2
  exit 2
fi
if [ -e "${OUTPUT_DIR}" ] || [ -e "${ESTIMATE_DIR}" ]; then
  echo "refusing to reuse output path: ${OUTPUT_DIR} or ${ESTIMATE_DIR}" >&2
  exit 2
fi

available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
min_kib="$((MIN_LAUNCH_MEM_AVAILABLE_GIB * 1024 * 1024))"
if [ "${available_kib}" -lt "${min_kib}" ]; then
  echo "MemAvailable below launch threshold: ${available_kib} KiB < ${min_kib} KiB" >&2
  exit 3
fi

mkdir -p "$(dirname "${RUN_LOG}")" "${PID_DIR}"

cat > "${META_FILE}" <<EOF
{
  "run_id": "build_v0_0_8_english_fill_pretrain_pack_${STAMP}",
  "created_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "project": "${PROJECT}",
  "canonical_env": "${PYTHON}",
  "runner": "${RUNNER}",
  "output_dir": "${OUTPUT_DIR}",
  "estimate_dir": "${ESTIMATE_DIR}",
  "run_log": "${RUN_LOG}",
  "guard_log": "${GUARD_LOG}",
  "pid_file": "${PID_FILE}",
  "target_tokens": ${TARGET_TOKENS},
  "min_packed_tokens": ${MIN_PACKED_TOKENS},
  "max_english_ratio": ${MAX_ENGLISH_RATIO},
  "expected_host_ram_gib": 8,
  "min_mem_available_gib": ${MIN_LAUNCH_MEM_AVAILABLE_GIB},
  "guard_min_mem_available_gib": ${GUARD_MIN_MEM_AVAILABLE_GIB},
  "launch_decision": "launch English-fill estimate-first guarded build",
  "overlap_assessment": "v0.0.7 uses GPU0; this pack build is CPU/disk heavy and wrapped by memory guard",
  "policy_summary": "Use all available Korean/general/domain data first, do not increase synthetic data, fill remaining token budget with English external data up to max_english_ratio."
}
EOF

setsid env \
  PROJECT="${PROJECT}" \
  RUNNER="${RUNNER}" \
  PYTHON="${PYTHON}" \
  STAMP="${STAMP}" \
  TARGET_TOKENS="${TARGET_TOKENS}" \
  MIN_PACKED_TOKENS="${MIN_PACKED_TOKENS}" \
  MAX_ENGLISH_RATIO="${MAX_ENGLISH_RATIO}" \
  OUTPUT_DIR="${OUTPUT_DIR}" \
  ESTIMATE_DIR="${ESTIMATE_DIR}" \
  LOG_PATH="${GUARD_LOG}" \
  MIN_MEM_AVAILABLE_GIB="${GUARD_MIN_MEM_AVAILABLE_GIB}" \
  SCOPE_ROOT="${PROJECT}" \
  bash -lc 'cd "${PROJECT}" && exec /DATA/castle/projects/workspace/scripts/memory_guard.sh wrap -- nice -n 10 ionice -c2 -n7 "${RUNNER}"' \
  >> "${RUN_LOG}" 2>&1 &

pid="$!"
echo "${pid}" > "${PID_FILE}"

"${PYTHON}" - <<PY
import json
from pathlib import Path
path = Path("${META_FILE}")
data = json.loads(path.read_text(encoding="utf-8"))
data["pid"] = ${pid}
path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
PY

echo "launched build_v0_0_8_english_fill_pretrain_pack_${STAMP}"
echo "pid=${pid}"
echo "log=${RUN_LOG}"
echo "guard_log=${GUARD_LOG}"
echo "estimate_dir=${ESTIMATE_DIR}"
echo "output_dir=${OUTPUT_DIR}"
