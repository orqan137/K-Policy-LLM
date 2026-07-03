#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
STAMP="${STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
FINEWEB2_FILES="${FINEWEB2_FILES:-20}"
FINEWEB2_WAIT_SECONDS="${FINEWEB2_WAIT_SECONDS:-43200}"
FINEWEB2_POLL_SECONDS="${FINEWEB2_POLL_SECONDS:-60}"
FINEWEB2_STABLE_POLLS="${FINEWEB2_STABLE_POLLS:-2}"
FINEWEB2_DIR="${FINEWEB2_DIR:-${PROJECT}/data/00_raw_external/huggingface/fineweb2_kor_hang_subset/data/kor_Hang/train}"
BASE_OUTPUT_ROOT="${BASE_OUTPUT_ROOT:-${PROJECT}/data/05_datasets/pretrain}"
QUALITY_JSON="${QUALITY_JSON:-${PROJECT}/results/01_data_audits/fineweb2_kor_hang_quality_${STAMP}_20shards.json}"
QUALITY_MD="${QUALITY_MD:-${PROJECT}/results/01_data_audits/fineweb2_kor_hang_quality_${STAMP}_20shards.md}"
SUMMARY_JSONL="${SUMMARY_JSONL:-${PROJECT}/results/run_logs/build_v0_0_8_tiered_pretrain_packs_${STAMP}_summary.jsonl}"

MAX_ENGLISH_RATIO="${MAX_ENGLISH_RATIO:-0.12}"
MIN_KOREAN_RATIO="${MIN_KOREAN_RATIO:-0.85}"
MIN_DOMAIN_RATIO="${MIN_DOMAIN_RATIO:-0.08}"
MAX_SYNTHETIC_RATIO="${MAX_SYNTHETIC_RATIO:-0.05}"

cd "${PROJECT}"

mkdir -p "$(dirname "${SUMMARY_JSONL}")" "$(dirname "${QUALITY_JSON}")"

log_event() {
  local payload="$1"
  printf '%s\n' "${payload}" | tee -a "${SUMMARY_JSONL}"
}

wait_for_fineweb2() {
  local start_epoch
  local last_shard_signature=""
  local stable_polls=0
  start_epoch="$(date +%s)"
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
    echo "[tiered v0.0.8 pack] fineweb2 shard_count=${shard_count}/${FINEWEB2_FILES} nonempty=${nonempty_count}/${FINEWEB2_FILES} stable_polls=${stable_polls}/${FINEWEB2_STABLE_POLLS}"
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
}

run_builder() {
  local output_dir="$1"
  local target_tokens="$2"
  local estimate_flag="$3"
  local args=(
    "${PYTHON}" -u scripts/build_v0_0_7_streaming_pretrain_pack.py
    --manifest-version v0.0.8
    --mode official_korean_focused
    --split train
    --output-dir "${output_dir}"
    --target-tokens "${target_tokens}"
    --include-029
    --include-maywell-pretrain
    --include-added-korean
    --include-fineweb2-kor-hang
    --fineweb2-max-files "${FINEWEB2_FILES}"
    --drop-safety-patterns
    --drop-mojibake-suspect
    --sample-decodes 0
  )
  if [ "${estimate_flag}" = "estimate" ]; then
    args+=(--estimate-only)
  fi
  "${args[@]}"
}

validate_manifest() {
  local manifest="$1"
  local report_json="$2"
  local tokens_field="$3"
  local min_tokens="$4"
  "${PYTHON}" -u scripts/validate_v0_0_8_pretrain_pack_manifest.py \
    --manifest "${manifest}" \
    --report-json "${report_json}" \
    --tokens-field "${tokens_field}" \
    --min-tokens "${min_tokens}" \
    --max-english-ratio "${MAX_ENGLISH_RATIO}" \
    --min-korean-ratio "${MIN_KOREAN_RATIO}" \
    --min-domain-ratio "${MIN_DOMAIN_RATIO}" \
    --max-synthetic-ratio "${MAX_SYNTHETIC_RATIO}"
}

run_tier() {
  local tier_name="$1"
  local target_tokens="$2"
  local min_tokens="$3"
  local output_dir="${BASE_OUTPUT_ROOT}/v0_0_8_tier_${tier_name}_target${target_tokens}_${STAMP}"
  local estimate_dir="${output_dir}_estimate"

  if [ -e "${output_dir}" ] || [ -e "${estimate_dir}" ]; then
    log_event "{\"event\":\"tier_refused_existing_path\",\"tier\":\"${tier_name}\",\"output_dir\":\"${output_dir}\",\"estimate_dir\":\"${estimate_dir}\"}"
    return 1
  fi

  log_event "{\"event\":\"tier_estimate_start\",\"tier\":\"${tier_name}\",\"target_tokens\":${target_tokens},\"min_tokens\":${min_tokens},\"estimate_dir\":\"${estimate_dir}\"}"
  if ! run_builder "${estimate_dir}" "${target_tokens}" estimate; then
    log_event "{\"event\":\"tier_estimate_failed\",\"tier\":\"${tier_name}\"}"
    return 1
  fi

  if ! validate_manifest "${estimate_dir}/manifest.json" "${estimate_dir}/validation_raw_tokens_after_dedup.json" raw_tokens_after_dedup "${min_tokens}"; then
    log_event "{\"event\":\"tier_estimate_validation_failed\",\"tier\":\"${tier_name}\",\"manifest\":\"${estimate_dir}/manifest.json\"}"
    return 1
  fi

  log_event "{\"event\":\"tier_full_start\",\"tier\":\"${tier_name}\",\"output_dir\":\"${output_dir}\"}"
  if ! run_builder "${output_dir}" "${target_tokens}" full; then
    log_event "{\"event\":\"tier_full_failed\",\"tier\":\"${tier_name}\"}"
    return 1
  fi

  if ! validate_manifest "${output_dir}/manifest.json" "${output_dir}/validation_packed_tokens.json" packed_tokens "${min_tokens}"; then
    log_event "{\"event\":\"tier_full_validation_failed\",\"tier\":\"${tier_name}\",\"manifest\":\"${output_dir}/manifest.json\"}"
    return 1
  fi

  log_event "{\"event\":\"tier_complete\",\"tier\":\"${tier_name}\",\"output_dir\":\"${output_dir}\",\"estimate_dir\":\"${estimate_dir}\"}"
  return 0
}

log_event "{\"event\":\"tiered_build_start\",\"created_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"stamp\":\"${STAMP}\",\"fineweb2_files\":${FINEWEB2_FILES},\"policy\":\"same nominal source weights; min15/min24/min30 are separate candidates; 24B is official minimum\"}"

wait_for_fineweb2

echo "[tiered v0.0.8 pack] quality estimate start: ${QUALITY_JSON}"
"${PYTHON}" -u scripts/estimate_fineweb2_kor_hang_quality.py \
  --output-json "${QUALITY_JSON}" \
  --output-samples-md "${QUALITY_MD}" \
  --max-files "${FINEWEB2_FILES}" \
  --row-group-stride 300 \
  --max-row-groups-per-file 12 \
  --desired-fineweb2-tokens 30000000000 \
  --sample-previews 0

failures=0
run_tier "min15" 16000000000 15000000000 || failures=$((failures + 1))
run_tier "min24_official" 26000000000 24000000000 || failures=$((failures + 1))
run_tier "min30_stretch" 35000000000 30000000000 || failures=$((failures + 1))

log_event "{\"event\":\"tiered_build_finished\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"failures\":${failures}}"

if [ "${failures}" -ge 3 ]; then
  exit 1
fi
