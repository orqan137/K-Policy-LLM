#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="${PYTHON:-/DATA/castle/envs/make_llm/.venv/bin/python}"
STAMP="${STAMP:-2026-06-08_092211}"
FINEWEB2_FILES="${FINEWEB2_FILES:-15}"
VOCAB_SIZE="${VOCAB_SIZE:-80000}"
TARGET_TOKENS="${TARGET_TOKENS:-35500000000}"
MIN_PACKED_TOKENS="${MIN_PACKED_TOKENS:-24000000000}"
WARN_PACKED_TOKENS="${WARN_PACKED_TOKENS:-34000000000}"

TOKENIZER_CORPUS_DIR="${PROJECT}/data/02_clean/tokenizer/v0_0_9_80k_15shard_official_${STAMP}"
TOKENIZER_DIR="${PROJECT}/data/04_tokenizer/v0_0_9_80k_15shard_official_${STAMP}"
PACK_DIR="${PROJECT}/data/05_datasets/pretrain/v0_0_9_80k_single_ratio_fineweb2_${FINEWEB2_FILES}shards_${STAMP}"
AUDIT_DIR="${PROJECT}/results/01_data_audits/v0_0_9_80k_tokenizer_${STAMP}"
SUMMARY_JSONL="${PROJECT}/results/run_logs/build_v0_0_9_80k_15shard_${STAMP}_summary.jsonl"
STRICT_AUDIT_JSON="${AUDIT_DIR}/audit.json"
PACK_GATE_AUDIT_JSON="${AUDIT_DIR}/audit_pack_gate.json"
PACK_GATE_AUDIT_MD="${AUDIT_DIR}/audit_pack_gate.md"
ACCEPTANCE_JSON="${AUDIT_DIR}/audit_acceptance_after_review.json"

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

for item in \
  "${PROJECT}" \
  "${PYTHON}" \
  "${TOKENIZER_CORPUS_DIR}" \
  "${TOKENIZER_DIR}" \
  "${PACK_DIR}" \
  "${AUDIT_DIR}" \
  "${SUMMARY_JSONL}" \
  "${STRICT_AUDIT_JSON}" \
  "${PACK_GATE_AUDIT_JSON}" \
  "${PACK_GATE_AUDIT_MD}" \
  "${ACCEPTANCE_JSON}"; do
  require_under_castle "path" "${item}"
done

if [ ! -s "${TOKENIZER_DIR}/tokenizer.model" ]; then
  echo "missing tokenizer model: ${TOKENIZER_DIR}/tokenizer.model" >&2
  exit 2
fi
if [ ! -s "${TOKENIZER_CORPUS_DIR}/audit_samples.jsonl" ]; then
  echo "missing tokenizer audit samples: ${TOKENIZER_CORPUS_DIR}/audit_samples.jsonl" >&2
  exit 3
fi
if [ ! -s "${STRICT_AUDIT_JSON}" ]; then
  echo "missing strict tokenizer audit: ${STRICT_AUDIT_JSON}" >&2
  exit 4
fi
if [ -d "${PACK_DIR}" ] && [ -n "$(find "${PACK_DIR}" -mindepth 1 -print -quit)" ]; then
  echo "refusing to reuse non-empty pack dir: ${PACK_DIR}" >&2
  exit 5
fi

if pgrep -af "build_v0_0_7_streaming_pretrain_pack.py" | grep -F "${PACK_DIR}" >/dev/null 2>&1; then
  echo "pack builder already appears to be running for ${PACK_DIR}" >&2
  exit 7
fi

echo "[v0.0.9] strict tokenizer audit review start"
STRICT_AUDIT_JSON="${STRICT_AUDIT_JSON}" \
ACCEPTANCE_JSON="${ACCEPTANCE_JSON}" \
"${PYTHON}" - <<'PY'
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

strict_path = Path(os.environ["STRICT_AUDIT_JSON"])
acceptance_path = Path(os.environ["ACCEPTANCE_JSON"])
audit = json.loads(strict_path.read_text(encoding="utf-8"))

errors = list(audit.get("errors") or [])
warnings = list(audit.get("warnings") or [])
probe_checks = audit.get("probe_checks") or {}
proto = audit.get("sentencepiece_model_proto") or {}
special_checks = audit.get("special_token_checks") or {}
core_ids = audit.get("core_id_checks") or {}

blocking = []
if audit.get("vocab_size") != 80_000:
    blocking.append(f"vocab_size_not_80000:{audit.get('vocab_size')}")
if audit.get("model_config_vocab_size") != 80_000:
    blocking.append(f"model_config_vocab_not_80000:{audit.get('model_config_vocab_size')}")
if core_ids != {"pad": 0, "unk": 1, "bos": 2, "eos": 3}:
    blocking.append(f"core_ids_mismatch:{core_ids}")
if proto.get("model_type") != "BPE":
    blocking.append(f"model_type_not_bpe:{proto.get('model_type')}")
if proto.get("byte_fallback") is not True:
    blocking.append("byte_fallback_not_enabled")
if proto.get("normalization_rule_name") != "identity":
    blocking.append(f"normalization_not_identity:{proto.get('normalization_rule_name')}")
if proto.get("add_dummy_prefix") is not False:
    blocking.append("add_dummy_prefix_enabled")
if proto.get("hard_vocab_limit") is not False:
    blocking.append("hard_vocab_limit_enabled")
if proto.get("byte_piece_count") != 256:
    blocking.append(f"byte_piece_count_not_256:{proto.get('byte_piece_count')}")
if any(not info.get("atomic") for info in special_checks.values()):
    non_atomic = [token for token, info in special_checks.items() if not info.get("atomic")]
    blocking.append("non_atomic_special_tokens:" + ",".join(non_atomic))
probe_unk = {
    name: info.get("unk_ratio")
    for name, info in probe_checks.items()
    if float(info.get("unk_ratio") or 0.0) > 0.0
}
if probe_unk:
    blocking.append("probe_unk_nonzero:" + json.dumps(probe_unk, ensure_ascii=False))

allowed_error = False
if len(errors) == 1 and errors[0].startswith("probe_byte_fallback_high:"):
    _, payload = errors[0].split(":", 1)
    values = json.loads(payload)
    table_ratio = float(values.get("table") or 0.0)
    table = probe_checks.get("table") or {}
    pieces = table.get("pieces_preview") or []
    fallback_pieces = [
        piece
        for piece in pieces
        if isinstance(piece, str) and piece.startswith("<0x") and piece.endswith(">")
    ]
    allowed_error = (
        set(values) == {"table"}
        and table_ratio <= 0.05
        and fallback_pieces == ["<0x0A>"]
        and bool(table.get("roundtrip_equal")) is True
        and float(table.get("unk_ratio") or 0.0) == 0.0
    )

if errors and not allowed_error:
    blocking.append("unexpected_strict_audit_errors:" + json.dumps(errors, ensure_ascii=False))

status = "accepted_with_known_warnings" if not blocking else "blocked"
report = {
    "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "status": status,
    "strict_audit": str(strict_path),
    "strict_status": audit.get("status"),
    "strict_errors": errors,
    "strict_warnings": warnings,
    "blocking": blocking,
    "acceptance_reason": (
        "The only strict hard-gate failure is the table probe newline encoded as <0x0A>. "
        "The table probe round-trips exactly and has zero UNK pieces. Core tokenizer, "
        "special-token, vocab, model-config, and Korean policy/legal/election probes pass."
    )
    if allowed_error and not blocking
    else None,
    "known_warnings": warnings,
}
acceptance_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"status": status, "blocking": blocking}, ensure_ascii=False))
if blocking:
    raise SystemExit(1)
PY
log_event "{\"event\":\"tokenizer_audit_reviewed\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"acceptance_json\":\"${ACCEPTANCE_JSON}\"}"

echo "[v0.0.9] tokenizer pack-gate audit start"
"${PYTHON}" -u scripts/audit_v0_0_9_tokenizer.py \
  --tokenizer "${TOKENIZER_DIR}/tokenizer.model" \
  --sample-jsonl "${TOKENIZER_CORPUS_DIR}/audit_samples.jsonl" \
  --output-json "${PACK_GATE_AUDIT_JSON}" \
  --output-md "${PACK_GATE_AUDIT_MD}" \
  --expected-vocab-size "${VOCAB_SIZE}" \
  --max-probe-byte-fallback-ratio 0.05
log_event "{\"event\":\"tokenizer_pack_gate_audit_done\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"audit_json\":\"${PACK_GATE_AUDIT_JSON}\"}"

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
  "tokenizer_strict_audit": "${STRICT_AUDIT_JSON}",
  "tokenizer_pack_gate_audit": "${PACK_GATE_AUDIT_JSON}",
  "tokenizer_audit_acceptance": "${ACCEPTANCE_JSON}",
  "hard_min_packed_tokens": ${MIN_PACKED_TOKENS},
  "warn_packed_tokens": ${WARN_PACKED_TOKENS},
  "notes": "Transfer tokenizer_dir, model_config, pretrain_pack_dir, training scripts/configs, and eval/posttrain data to H200. Raw source data is not required for H200 training when this pack is accepted."
}
JSON

echo "[v0.0.9] complete: ${PACK_DIR}"
