#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
STAMP="${STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
TARGET_TOKENS="${TARGET_TOKENS:-26000000000}"
MIN_PACKED_TOKENS="${MIN_PACKED_TOKENS:-24000000000}"
MAX_ENGLISH_RATIO="${MAX_ENGLISH_RATIO:-0.12}"
MIN_KOREAN_RATIO="${MIN_KOREAN_RATIO:-0.85}"
MIN_DOMAIN_RATIO="${MIN_DOMAIN_RATIO:-0.08}"
MAX_SYNTHETIC_RATIO="${MAX_SYNTHETIC_RATIO:-0.05}"
FINEWEB2_FILES="${FINEWEB2_FILES:-10}"
FINEWEB2_WAIT_SECONDS="${FINEWEB2_WAIT_SECONDS:-21600}"
FINEWEB2_POLL_SECONDS="${FINEWEB2_POLL_SECONDS:-60}"
FINEWEB2_STABLE_POLLS="${FINEWEB2_STABLE_POLLS:-2}"
DESIRED_FINEWEB2_TOKENS="${DESIRED_FINEWEB2_TOKENS:-15000000000}"

FINEWEB2_DIR="${FINEWEB2_DIR:-${PROJECT}/data/00_raw_external/huggingface/fineweb2_kor_hang_subset/data/kor_Hang/train}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT}/data/05_datasets/pretrain/v0_0_8_fineweb_korean_official_26b_${STAMP}}"
ESTIMATE_DIR="${ESTIMATE_DIR:-${OUTPUT_DIR}_estimate}"
QUALITY_JSON="${QUALITY_JSON:-${PROJECT}/results/01_data_audits/fineweb2_kor_hang_quality_${STAMP}.json}"
QUALITY_MD="${QUALITY_MD:-${PROJECT}/results/01_data_audits/fineweb2_kor_hang_quality_${STAMP}.md}"

cd "${PROJECT}"

if [ -e "${OUTPUT_DIR}" ]; then
  echo "refusing to reuse OUTPUT_DIR: ${OUTPUT_DIR}" >&2
  exit 2
fi
if [ -e "${ESTIMATE_DIR}" ]; then
  echo "refusing to reuse ESTIMATE_DIR: ${ESTIMATE_DIR}" >&2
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
  echo "[v0.0.8 fineweb official pack] fineweb2 shard_count=${shard_count}/${FINEWEB2_FILES} nonempty=${nonempty_count}/${FINEWEB2_FILES} stable_polls=${stable_polls}/${FINEWEB2_STABLE_POLLS}"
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

echo "[v0.0.8 fineweb official pack] quality estimate start: ${QUALITY_JSON}"
"${PYTHON}" -u scripts/estimate_fineweb2_kor_hang_quality.py \
  --output-json "${QUALITY_JSON}" \
  --output-samples-md "${QUALITY_MD}" \
  --max-files "${FINEWEB2_FILES}" \
  --row-group-stride 300 \
  --max-row-groups-per-file 12 \
  --desired-fineweb2-tokens "${DESIRED_FINEWEB2_TOKENS}" \
  --sample-previews 0

echo "[v0.0.8 fineweb official pack] estimate pack start: ${ESTIMATE_DIR}"
"${PYTHON}" -u scripts/build_v0_0_7_streaming_pretrain_pack.py \
  --manifest-version v0.0.8 \
  --mode official_korean_focused \
  --split train \
  --output-dir "${ESTIMATE_DIR}" \
  --target-tokens "${TARGET_TOKENS}" \
  --include-029 \
  --include-maywell-pretrain \
  --include-added-korean \
  --include-fineweb2-kor-hang \
  --fineweb2-max-files "${FINEWEB2_FILES}" \
  --drop-safety-patterns \
  --drop-mojibake-suspect \
  --sample-decodes 0 \
  --estimate-only

echo "[v0.0.8 fineweb official pack] estimate validation start"
"${PYTHON}" -u scripts/validate_v0_0_8_pretrain_pack_manifest.py \
  --manifest "${ESTIMATE_DIR}/manifest.json" \
  --report-json "${ESTIMATE_DIR}/validation_raw_tokens_after_dedup.json" \
  --tokens-field raw_tokens_after_dedup \
  --min-tokens "${MIN_PACKED_TOKENS}" \
  --max-english-ratio "${MAX_ENGLISH_RATIO}" \
  --min-korean-ratio "${MIN_KOREAN_RATIO}" \
  --min-domain-ratio "${MIN_DOMAIN_RATIO}" \
  --max-synthetic-ratio "${MAX_SYNTHETIC_RATIO}"

echo "[v0.0.8 fineweb official pack] full pack start: ${OUTPUT_DIR}"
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

echo "[v0.0.8 fineweb official pack] full pack validation start"
"${PYTHON}" -u scripts/validate_v0_0_8_pretrain_pack_manifest.py \
  --manifest "${OUTPUT_DIR}/manifest.json" \
  --report-json "${OUTPUT_DIR}/validation_packed_tokens.json" \
  --tokens-field packed_tokens \
  --min-tokens "${MIN_PACKED_TOKENS}" \
  --max-english-ratio "${MAX_ENGLISH_RATIO}" \
  --min-korean-ratio "${MIN_KOREAN_RATIO}" \
  --min-domain-ratio "${MIN_DOMAIN_RATIO}" \
  --max-synthetic-ratio "${MAX_SYNTHETIC_RATIO}"

echo "[v0.0.8 fineweb official pack] complete: ${OUTPUT_DIR}"
