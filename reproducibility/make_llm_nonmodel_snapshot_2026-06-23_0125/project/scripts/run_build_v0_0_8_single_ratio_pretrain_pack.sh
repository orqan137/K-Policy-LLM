#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
STAMP="${STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
FINEWEB2_FILES="${FINEWEB2_FILES:-20}"
FINEWEB2_WAIT_SECONDS="${FINEWEB2_WAIT_SECONDS:-43200}"
FINEWEB2_POLL_SECONDS="${FINEWEB2_POLL_SECONDS:-60}"
FINEWEB2_STABLE_POLLS="${FINEWEB2_STABLE_POLLS:-2}"
FINEWEB2_TOTAL_RATIO="${FINEWEB2_TOTAL_RATIO:-0.58}"
TARGET_TOKENS="${TARGET_TOKENS:-0}"

MAX_ENGLISH_RATIO="${MAX_ENGLISH_RATIO:-0.12}"
MIN_KOREAN_RATIO="${MIN_KOREAN_RATIO:-0.85}"
MIN_DOMAIN_RATIO="${MIN_DOMAIN_RATIO:-0.08}"
MAX_SYNTHETIC_RATIO="${MAX_SYNTHETIC_RATIO:-0.05}"

FINEWEB2_DIR="${FINEWEB2_DIR:-${PROJECT}/data/00_raw_external/huggingface/fineweb2_kor_hang_subset/data/kor_Hang/train}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT}/data/05_datasets/pretrain/v0_0_8_single_ratio_fineweb2_${FINEWEB2_FILES}shards_${STAMP}}"
QUALITY_JSON="${QUALITY_JSON:-${PROJECT}/results/01_data_audits/fineweb2_kor_hang_quality_${STAMP}_${FINEWEB2_FILES}shards_single_ratio.json}"
QUALITY_MD="${QUALITY_MD:-${PROJECT}/results/01_data_audits/fineweb2_kor_hang_quality_${STAMP}_${FINEWEB2_FILES}shards_single_ratio.md}"
SUMMARY_JSONL="${SUMMARY_JSONL:-${PROJECT}/results/run_logs/build_v0_0_8_single_ratio_pretrain_pack_${STAMP}_summary.jsonl}"

cd "${PROJECT}"
mkdir -p "$(dirname "${QUALITY_JSON}")" "$(dirname "${SUMMARY_JSONL}")"

log_event() {
  local payload="$1"
  printf '%s\n' "${payload}" | tee -a "${SUMMARY_JSONL}"
}

if [ -e "${OUTPUT_DIR}" ]; then
  echo "refusing to reuse OUTPUT_DIR: ${OUTPUT_DIR}" >&2
  exit 2
fi

start_epoch="$(date +%s)"
last_shard_signature=""
stable_polls=0
while true; do
  shard_listing="$(
    find "${FINEWEB2_DIR}" -maxdepth 1 -type f -name '*.parquet' -printf '%f:%s\n' 2>/dev/null | sort
  )"
  shard_count="$(printf '%s\n' "${shard_listing}" | sed '/^$/d' | wc -l | tr -d ' ')"
  nonempty_count="$(printf '%s\n' "${shard_listing}" | awk -F: '$2 > 0 {count += 1} END {print count + 0}')"
  shard_signature="$(printf '%s\n' "${shard_listing}" | sha256sum | awk '{print $1}')"
  if [ "${shard_count}" -ge "${FINEWEB2_FILES}" ] && [ "${nonempty_count}" -ge "${FINEWEB2_FILES}" ]; then
    if [ "${shard_signature}" = "${last_shard_signature}" ]; then
      stable_polls=$((stable_polls + 1))
    else
      stable_polls=1
    fi
  else
    stable_polls=0
  fi
  echo "[v0.0.8 single ratio pack] fineweb2 shard_count=${shard_count}/${FINEWEB2_FILES} nonempty=${nonempty_count}/${FINEWEB2_FILES} stable_polls=${stable_polls}/${FINEWEB2_STABLE_POLLS}"
  if [ "${shard_count}" -ge "${FINEWEB2_FILES}" ] && [ "${nonempty_count}" -ge "${FINEWEB2_FILES}" ] && [ "${stable_polls}" -ge "${FINEWEB2_STABLE_POLLS}" ]; then
    break
  fi
  last_shard_signature="${shard_signature}"
  now_epoch="$(date +%s)"
  if [ $((now_epoch - start_epoch)) -ge "${FINEWEB2_WAIT_SECONDS}" ]; then
    echo "timeout waiting for FineWeb2 shards: have ${shard_count}, need ${FINEWEB2_FILES}" >&2
    exit 3
  fi
  sleep "${FINEWEB2_POLL_SECONDS}"
done

log_event "{\"event\":\"single_ratio_build_start\",\"created_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"stamp\":\"${STAMP}\",\"fineweb2_files\":${FINEWEB2_FILES},\"policy\":\"single pack only; no 15B/24B/30B tier gates; target_tokens is a ratio cap, not a pass criterion\"}"

echo "[v0.0.8 single ratio pack] quality estimate start: ${QUALITY_JSON}"
"${PYTHON}" -u scripts/estimate_fineweb2_kor_hang_quality.py \
  --output-json "${QUALITY_JSON}" \
  --output-samples-md "${QUALITY_MD}" \
  --max-files "${FINEWEB2_FILES}" \
  --row-group-stride 300 \
  --max-row-groups-per-file 12 \
  --desired-fineweb2-tokens 0 \
  --sample-previews 0

if [ "${TARGET_TOKENS}" = "0" ]; then
  TARGET_TOKENS="$(
    "${PYTHON}" - "${QUALITY_JSON}" "${FINEWEB2_TOTAL_RATIO}" <<'PY'
import json
import math
import sys

quality_path = sys.argv[1]
fineweb2_ratio = float(sys.argv[2])
data = json.loads(open(quality_path, encoding="utf-8").read())
estimated = int((data.get("totals") or {}).get("estimated_tokens") or 0)
if estimated <= 0:
    raise SystemExit("missing FineWeb2 estimated_tokens in quality json")
if fineweb2_ratio <= 0 or fineweb2_ratio >= 1:
    raise SystemExit(f"invalid FineWeb2 ratio: {fineweb2_ratio}")
print(int(math.ceil(estimated / fineweb2_ratio / 1_000_000)) * 1_000_000)
PY
  )"
fi

log_event "{\"event\":\"target_tokens_selected\",\"target_tokens\":${TARGET_TOKENS},\"fineweb2_total_ratio\":${FINEWEB2_TOTAL_RATIO},\"quality_json\":\"${QUALITY_JSON}\"}"

echo "[v0.0.8 single ratio pack] full pack start: ${OUTPUT_DIR}"
"${PYTHON}" -u scripts/build_v0_0_7_streaming_pretrain_pack.py \
  --manifest-version v0.0.8 \
  --mode official_korean_focused \
  --split train \
  --output-dir "${OUTPUT_DIR}" \
  --target-tokens "${TARGET_TOKENS}" \
  --include-029 \
  --include-maywell-pretrain \
  --include-added-korean \
  --include-fineweb2-kor-hang \
  --fineweb2-max-files "${FINEWEB2_FILES}" \
  --drop-safety-patterns \
  --drop-mojibake-suspect \
  --sample-decodes 0

echo "[v0.0.8 single ratio pack] report-only validation start"
set +e
"${PYTHON}" -u scripts/validate_v0_0_8_pretrain_pack_manifest.py \
  --manifest "${OUTPUT_DIR}/manifest.json" \
  --report-json "${OUTPUT_DIR}/validation_report_only.json" \
  --tokens-field packed_tokens \
  --min-tokens 0 \
  --max-english-ratio "${MAX_ENGLISH_RATIO}" \
  --min-korean-ratio "${MIN_KOREAN_RATIO}" \
  --min-domain-ratio "${MIN_DOMAIN_RATIO}" \
  --max-synthetic-ratio "${MAX_SYNTHETIC_RATIO}"
validation_status="$?"
set -e

log_event "{\"event\":\"single_ratio_build_finished\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"output_dir\":\"${OUTPUT_DIR}\",\"validation_exit_code\":${validation_status}}"

echo "[v0.0.8 single ratio pack] complete: ${OUTPUT_DIR}"
