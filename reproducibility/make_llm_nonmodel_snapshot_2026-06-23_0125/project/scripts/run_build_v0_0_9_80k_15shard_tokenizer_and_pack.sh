#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
STAMP="${STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
FINEWEB2_FILES="${FINEWEB2_FILES:-15}"
FINEWEB2_WAIT_SECONDS="${FINEWEB2_WAIT_SECONDS:-43200}"
FINEWEB2_POLL_SECONDS="${FINEWEB2_POLL_SECONDS:-60}"
FINEWEB2_STABLE_POLLS="${FINEWEB2_STABLE_POLLS:-2}"
TOKENIZER_CORPUS_CHARS="${TOKENIZER_CORPUS_CHARS:-3000000000}"
SP_INPUT_SENTENCE_SIZE="${SP_INPUT_SENTENCE_SIZE:-2000000}"
VOCAB_SIZE="${VOCAB_SIZE:-80000}"
TARGET_TOKENS="${TARGET_TOKENS:-35500000000}"
MIN_PACKED_TOKENS="${MIN_PACKED_TOKENS:-24000000000}"
WARN_PACKED_TOKENS="${WARN_PACKED_TOKENS:-34000000000}"

FINEWEB2_DIR="${PROJECT}/data/00_raw_external/huggingface/fineweb2_kor_hang_subset/data/kor_Hang/train"
TOKENIZER_CORPUS_DIR="${PROJECT}/data/02_clean/tokenizer/v0_0_9_80k_15shard_official_${STAMP}"
TOKENIZER_DIR="${PROJECT}/data/04_tokenizer/v0_0_9_80k_15shard_official_${STAMP}"
PACK_DIR="${PROJECT}/data/05_datasets/pretrain/v0_0_9_80k_single_ratio_fineweb2_${FINEWEB2_FILES}shards_${STAMP}"
AUDIT_DIR="${PROJECT}/results/01_data_audits/v0_0_9_80k_tokenizer_${STAMP}"
SUMMARY_JSONL="${PROJECT}/results/run_logs/build_v0_0_9_80k_15shard_${STAMP}_summary.jsonl"

cd "${PROJECT}"
mkdir -p "$(dirname "${SUMMARY_JSONL}")" "${AUDIT_DIR}"

log_event() {
  printf '%s\n' "$1" | tee -a "${SUMMARY_JSONL}"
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

for item in "${PROJECT}" "${PYTHON}" "${FINEWEB2_DIR}" "${TOKENIZER_CORPUS_DIR}" "${TOKENIZER_DIR}" "${PACK_DIR}" "${AUDIT_DIR}" "${SUMMARY_JSONL}"; do
  require_under_castle "path" "${item}"
done

for item in "${TOKENIZER_CORPUS_DIR}" "${TOKENIZER_DIR}" "${PACK_DIR}"; do
  if [ -e "${item}" ]; then
    echo "refusing to reuse output path: ${item}" >&2
    exit 2
  fi
done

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
  echo "[v0.0.9] fineweb2 shard_count=${shard_count}/${FINEWEB2_FILES} nonempty=${nonempty_count}/${FINEWEB2_FILES} stable_polls=${stable_polls}/${FINEWEB2_STABLE_POLLS}"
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

log_event "{\"event\":\"v0_0_9_start\",\"created_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"fineweb2_files\":${FINEWEB2_FILES},\"vocab_size\":${VOCAB_SIZE},\"target_tokens\":${TARGET_TOKENS},\"hard_min_packed_tokens\":${MIN_PACKED_TOKENS},\"warn_packed_tokens\":${WARN_PACKED_TOKENS}}"

echo "[v0.0.9] tokenizer corpus build start: ${TOKENIZER_CORPUS_DIR}"
"${PYTHON}" -u scripts/build_v0_0_9_tokenizer_corpus.py \
  --output-dir "${TOKENIZER_CORPUS_DIR}" \
  --target-chars "${TOKENIZER_CORPUS_CHARS}" \
  --fineweb2-max-files "${FINEWEB2_FILES}" \
  --drop-safety-patterns \
  --drop-mojibake-suspect
log_event "{\"event\":\"tokenizer_corpus_done\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"output_dir\":\"${TOKENIZER_CORPUS_DIR}\"}"

echo "[v0.0.9] tokenizer train start: ${TOKENIZER_DIR}"
"${PYTHON}" -u scripts/train_tokenizer.py \
  --input "${TOKENIZER_CORPUS_DIR}/train.txt" \
  --output-dir "${TOKENIZER_DIR}" \
  --model-prefix tokenizer \
  --vocab-size "${VOCAB_SIZE}" \
  --input-sentence-size "${SP_INPUT_SENTENCE_SIZE}" \
  --character-coverage 0.9995 \
  --normalization-rule-name identity
log_event "{\"event\":\"tokenizer_train_done\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"tokenizer\":\"${TOKENIZER_DIR}/tokenizer.model\"}"

echo "[v0.0.9] tokenizer audit start"
"${PYTHON}" -u scripts/audit_v0_0_9_tokenizer.py \
  --tokenizer "${TOKENIZER_DIR}/tokenizer.model" \
  --sample-jsonl "${TOKENIZER_CORPUS_DIR}/audit_samples.jsonl" \
  --output-json "${AUDIT_DIR}/audit.json" \
  --output-md "${AUDIT_DIR}/audit.md" \
  --expected-vocab-size "${VOCAB_SIZE}"
log_event "{\"event\":\"tokenizer_audit_done\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"audit_json\":\"${AUDIT_DIR}/audit.json\"}"

echo "[v0.0.9] token pack build start: ${PACK_DIR}"
"${PYTHON}" -u scripts/build_v0_0_7_streaming_pretrain_pack.py \
  --manifest-version v0.0.9 \
  --mode official_korean_focused \
  --split train \
  --output-dir "${PACK_DIR}" \
  --tokenizer "${TOKENIZER_DIR}/tokenizer.model" \
  --target-tokens "${TARGET_TOKENS}" \
  --include-029 \
  --include-maywell-pretrain \
  --include-added-korean \
  --include-fineweb2-kor-hang \
  --fineweb2-max-files "${FINEWEB2_FILES}" \
  --drop-safety-patterns \
  --drop-mojibake-suspect \
  --sample-decodes 0
log_event "{\"event\":\"token_pack_done\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"pack_dir\":\"${PACK_DIR}\"}"

echo "[v0.0.9] token pack validation start"
"${PYTHON}" -u scripts/validate_v0_0_8_pretrain_pack_manifest.py \
  --manifest "${PACK_DIR}/manifest.json" \
  --report-json "${PACK_DIR}/validation_report_only.json" \
  --require-version v0.0.9 \
  --tokens-field packed_tokens \
  --min-tokens "${MIN_PACKED_TOKENS}" \
  --max-english-ratio 0.12 \
  --min-korean-ratio 0.85 \
  --min-domain-ratio 0.08 \
  --max-synthetic-ratio 0.05 \
  --expected-tokenizer-vocab-size "${VOCAB_SIZE}" \
  --forbid-tokenizer-path-substring phase1_1p2b_64k \
  --forbid-tokenizer-path-substring v0_0_8
log_event "{\"event\":\"validation_done\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"validation\":\"${PACK_DIR}/validation_report_only.json\"}"

PACK_TOKEN_STATUS="$(
  PACK_MANIFEST="${PACK_DIR}/manifest.json" \
  WARN_PACKED_TOKENS="${WARN_PACKED_TOKENS}" \
  "${PYTHON}" - <<'PY'
import json
import os
from pathlib import Path

manifest = json.loads(Path(os.environ["PACK_MANIFEST"]).read_text(encoding="utf-8"))
packed = int(manifest.get("packed_tokens") or 0)
warn = int(os.environ["WARN_PACKED_TOKENS"])
payload = {
    "event": "packed_token_warning_check",
    "packed_tokens": packed,
    "warn_packed_tokens": warn,
    "status": "warn" if packed < warn else "pass",
}
if packed < warn:
    payload["warning"] = "packed_tokens_below_34b_goal_not_hard_fail"
print(json.dumps(payload, ensure_ascii=False))
PY
)"
log_event "${PACK_TOKEN_STATUS}"

cat >"${PACK_DIR}/v0_0_9_h200_transfer_manifest.json" <<JSON
{
  "created_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "version": "v0.0.9",
  "tokenizer_dir": "${TOKENIZER_DIR}",
  "tokenizer_model": "${TOKENIZER_DIR}/tokenizer.model",
  "tokenizer_manifest": "${TOKENIZER_DIR}/tokenizer.manifest.json",
  "model_config": "${PROJECT}/configs/02_model/make_llm_1.2b_v0_0_9_80k.yaml",
  "pretrain_pack_dir": "${PACK_DIR}",
  "pack_manifest": "${PACK_DIR}/manifest.json",
  "validation_report": "${PACK_DIR}/validation_report_only.json",
  "tokenizer_audit": "${AUDIT_DIR}/audit.json",
  "hard_min_packed_tokens": ${MIN_PACKED_TOKENS},
  "warn_packed_tokens": ${WARN_PACKED_TOKENS},
  "notes": "Transfer tokenizer_dir, model_config, pretrain_pack_dir, training scripts/configs, and eval/posttrain data to H200. Raw source data is not required for H200 training when this pack is accepted."
}
JSON

echo "[v0.0.9] complete: ${PACK_DIR}"
