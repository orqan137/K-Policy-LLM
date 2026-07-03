#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
STAMP="${STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
TARGET_TOKENS="${TARGET_TOKENS:-25000000000}"
MIN_PACKED_TOKENS="${MIN_PACKED_TOKENS:-24000000000}"
MAX_ENGLISH_RATIO="${MAX_ENGLISH_RATIO:-0.55}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT}/data/05_datasets/pretrain/v0_0_8_added_korean_source_min24b_${STAMP}}"
ESTIMATE_DIR="${ESTIMATE_DIR:-${OUTPUT_DIR}_estimate}"

WEIGHT_ARGS=(
  --weight ko_legacy_news=0.148
  --weight ko_legacy_web=0.079
  --weight ko_legacy_law=0.001
  --weight ko_legacy_assembly=0.002
  --weight ko_legacy_parliament_minutes=0.004
  --weight ko_legacy_assembly_summary=0.0001
  --weight ko_policy_rss=0.0001
  --weight ko_election_policy=0.0001
  --weight ko_121=0.133
  --weight ko_rag=0.028
  --weight ko_029_books=0.055
  --weight ko_synthetic=0.024
  --weight ko_maywell_pretrain=0.031
  --weight ko_added_expert=0.001
  --weight ko_added_topic_dialog=0.0008
  --weight ko_added_civil=0.0002
  --weight ko_added_xlsx_dialog=0.0001
  --weight en_external=0.4926
)

cd "${PROJECT}"

if [ -e "${OUTPUT_DIR}" ]; then
  echo "refusing to reuse OUTPUT_DIR: ${OUTPUT_DIR}" >&2
  exit 2
fi
if [ -e "${ESTIMATE_DIR}" ]; then
  echo "refusing to reuse ESTIMATE_DIR: ${ESTIMATE_DIR}" >&2
  exit 2
fi

echo "[v0.0.8 added-korean-source pack] estimate start: ${ESTIMATE_DIR}"
"${PYTHON}" -u scripts/build_v0_0_7_streaming_pretrain_pack.py \
  --manifest-version v0.0.8 \
  --mode official_korean_focused \
  --split train \
  --output-dir "${ESTIMATE_DIR}" \
  --target-tokens "${TARGET_TOKENS}" \
  "${WEIGHT_ARGS[@]}" \
  --include-029 \
  --include-maywell-pretrain \
  --include-added-korean \
  --drop-safety-patterns \
  --drop-mojibake-suspect \
  --sample-decodes 0 \
  --estimate-only

echo "[v0.0.8 added-korean-source pack] estimate validation start"
"${PYTHON}" -u scripts/validate_v0_0_8_pretrain_pack_manifest.py \
  --manifest "${ESTIMATE_DIR}/manifest.json" \
  --report-json "${ESTIMATE_DIR}/validation_raw_tokens_after_dedup.json" \
  --tokens-field raw_tokens_after_dedup \
  --min-tokens "${MIN_PACKED_TOKENS}" \
  --max-english-ratio "${MAX_ENGLISH_RATIO}"

echo "[v0.0.8 added-korean-source pack] full pack start: ${OUTPUT_DIR}"
"${PYTHON}" -u scripts/build_v0_0_7_streaming_pretrain_pack.py \
  --manifest-version v0.0.8 \
  --mode official_korean_focused \
  --split train \
  --output-dir "${OUTPUT_DIR}" \
  --target-tokens "${TARGET_TOKENS}" \
  "${WEIGHT_ARGS[@]}" \
  --include-029 \
  --include-maywell-pretrain \
  --include-added-korean \
  --drop-safety-patterns \
  --drop-mojibake-suspect \
  --sample-decodes 0

echo "[v0.0.8 added-korean-source pack] full pack validation start"
"${PYTHON}" -u scripts/validate_v0_0_8_pretrain_pack_manifest.py \
  --manifest "${OUTPUT_DIR}/manifest.json" \
  --report-json "${OUTPUT_DIR}/validation_packed_tokens.json" \
  --tokens-field packed_tokens \
  --min-tokens "${MIN_PACKED_TOKENS}" \
  --max-english-ratio "${MAX_ENGLISH_RATIO}"

echo "[v0.0.8 added-korean-source pack] complete: ${OUTPUT_DIR}"
