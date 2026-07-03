#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
STAMP="${STAMP:-2026-06-09_0145_parallel12}"
FINEWEB2_FILES="${FINEWEB2_FILES:-15}"
VOCAB_SIZE="${VOCAB_SIZE:-80000}"
TARGET_TOKENS="${TARGET_TOKENS:-35500000000}"
MIN_PACKED_TOKENS="${MIN_PACKED_TOKENS:-24000000000}"
WARN_PACKED_TOKENS="${WARN_PACKED_TOKENS:-34000000000}"
TOKENIZER_WORKERS="${TOKENIZER_WORKERS:-12}"
TOKENIZE_BATCH_SIZE="${TOKENIZE_BATCH_SIZE:-256}"
MAX_INFLIGHT_BATCHES="${MAX_INFLIGHT_BATCHES:-24}"
TOKENIZER_DIR="${PROJECT}/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211"
PACK_DIR="${PROJECT}/data/05_datasets/pretrain/v0_0_9_80k_single_ratio_fineweb2_${FINEWEB2_FILES}shards_${STAMP}"
SUMMARY_JSONL="${PROJECT}/results/run_logs/build_v0_0_9_80k_parallel12_${STAMP}_summary.jsonl"

cd "${PROJECT}"
mkdir -p "$(dirname "${SUMMARY_JSONL}")"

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

for item in "${PROJECT}" "${PYTHON}" "${TOKENIZER_DIR}" "${PACK_DIR}" "${SUMMARY_JSONL}"; do
  require_under_castle "path" "${item}"
done
if [ -e "${PACK_DIR}" ] && [ -n "$(find "${PACK_DIR}" -mindepth 1 -print -quit)" ]; then
  echo "refusing to reuse non-empty pack dir: ${PACK_DIR}" >&2
  exit 2
fi

log_event "{\"event\":\"parallel_pack_start\",\"created_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"fineweb2_files\":${FINEWEB2_FILES},\"vocab_size\":${VOCAB_SIZE},\"target_tokens\":${TARGET_TOKENS},\"workers\":${TOKENIZER_WORKERS},\"tokenize_batch_size\":${TOKENIZE_BATCH_SIZE}}"

"${PYTHON}" -u scripts/build_v0_0_9_parallel_pretrain_pack.py \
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
  --sample-decodes 0 \
  --tokenizer-workers "${TOKENIZER_WORKERS}" \
  --tokenize-batch-size "${TOKENIZE_BATCH_SIZE}" \
  --max-inflight-batches "${MAX_INFLIGHT_BATCHES}"
log_event "{\"event\":\"parallel_token_pack_done\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"pack_dir\":\"${PACK_DIR}\"}"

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
log_event "{\"event\":\"parallel_validation_done\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"validation\":\"${PACK_DIR}/validation_report_only.json\"}"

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
    "event": "parallel_packed_token_warning_check",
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
  "tokenizer_pack_gate_audit": "${PROJECT}/results/01_data_audits/v0_0_9_80k_tokenizer_2026-06-08_092211/audit_pack_gate.json",
  "tokenizer_audit_acceptance": "${PROJECT}/results/01_data_audits/v0_0_9_80k_tokenizer_2026-06-08_092211/audit_acceptance_after_review.json",
  "hard_min_packed_tokens": ${MIN_PACKED_TOKENS},
  "warn_packed_tokens": ${WARN_PACKED_TOKENS},
  "parallel_tokenization_workers": ${TOKENIZER_WORKERS}
}
JSON

echo "[v0.0.9] parallel complete: ${PACK_DIR}"
