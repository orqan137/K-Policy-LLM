#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
STAMP="${STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
TARGET_TOKENS="${TARGET_TOKENS:-25000000000}"
MIN_PACKED_TOKENS="${MIN_PACKED_TOKENS:-24000000000}"
MAX_ENGLISH_RATIO="${MAX_ENGLISH_RATIO:-0.15}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT}/data/05_datasets/pretrain/v0_0_8_official_strict_capped_25b_${STAMP}}"
ESTIMATE_DIR="${ESTIMATE_DIR:-${OUTPUT_DIR}_estimate}"

cd "${PROJECT}"

if [ -e "${OUTPUT_DIR}" ]; then
  echo "refusing to reuse OUTPUT_DIR: ${OUTPUT_DIR}" >&2
  exit 2
fi
if [ -e "${ESTIMATE_DIR}" ]; then
  echo "refusing to reuse ESTIMATE_DIR: ${ESTIMATE_DIR}" >&2
  exit 2
fi

echo "[v0.0.8 pack] estimate start: ${ESTIMATE_DIR}"
"${PYTHON}" -u scripts/build_v0_0_7_streaming_pretrain_pack.py \
  --manifest-version v0.0.8 \
  --mode official_korean_focused \
  --split train \
  --output-dir "${ESTIMATE_DIR}" \
  --target-tokens "${TARGET_TOKENS}" \
  --include-029 \
  --include-maywell-pretrain \
  --drop-safety-patterns \
  --drop-mojibake-suspect \
  --sample-decodes 0 \
  --estimate-only

echo "[v0.0.8 pack] estimate validation start"
"${PYTHON}" -u scripts/validate_v0_0_8_pretrain_pack_manifest.py \
  --manifest "${ESTIMATE_DIR}/manifest.json" \
  --report-json "${ESTIMATE_DIR}/validation_raw_tokens_after_dedup.json" \
  --tokens-field raw_tokens_after_dedup \
  --min-tokens "${MIN_PACKED_TOKENS}" \
  --max-english-ratio "${MAX_ENGLISH_RATIO}"

echo "[v0.0.8 pack] full pack start: ${OUTPUT_DIR}"
"${PYTHON}" -u scripts/build_v0_0_7_streaming_pretrain_pack.py \
  --manifest-version v0.0.8 \
  --mode official_korean_focused \
  --split train \
  --output-dir "${OUTPUT_DIR}" \
  --target-tokens "${TARGET_TOKENS}" \
  --include-029 \
  --include-maywell-pretrain \
  --drop-safety-patterns \
  --drop-mojibake-suspect \
  --sample-decodes 0

echo "[v0.0.8 pack] full pack validation start"
"${PYTHON}" -u scripts/validate_v0_0_8_pretrain_pack_manifest.py \
  --manifest "${OUTPUT_DIR}/manifest.json" \
  --report-json "${OUTPUT_DIR}/validation_packed_tokens.json" \
  --tokens-field packed_tokens \
  --min-tokens "${MIN_PACKED_TOKENS}" \
  --max-english-ratio "${MAX_ENGLISH_RATIO}"

echo "[v0.0.8 pack] complete: ${OUTPUT_DIR}"
