#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"
STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-v0_0_9_posttrain_suite_${STAMP}}"
PACK_DIR="${PROJECT}/data/05_datasets/posttrain/${RUN_NAME}"
TOKENIZER="${PROJECT}/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model"
PRETRAIN_MANIFEST="${PROJECT}/data/05_datasets/pretrain/v0_0_9_80k_mapreduce_ratio_fineweb2_15shards_2026-06-09_023724_fast24_1p25/manifest.json"
PRETRAIN_VALIDATION="${PROJECT}/data/05_datasets/pretrain/v0_0_9_80k_mapreduce_ratio_fineweb2_15shards_2026-06-09_023724_fast24_1p25/validation_report_only.json"
BASE_POSTTRAIN="${PROJECT}/data/05_datasets/posttrain/v0_0_9_posttrain_candidate_2026-06-09_144957"
LOG_DIR="${PROJECT}/results/run_logs"
LOG_PATH="${LOG_DIR}/${RUN_NAME}.log"

mkdir -p "${LOG_DIR}"
cd "${PROJECT}"

{
  echo "{\"event\":\"v0_0_9_posttrain_suite_start\",\"created_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"run_name\":\"${RUN_NAME}\",\"pack_dir\":\"${PACK_DIR}\"}"
  echo "[v0.0.9 posttrain suite] hardware snapshot"
  free -h
  df -h /DATA/castle

  test -x "${PYTHON}"
  test -s "${TOKENIZER}"
  test -s "${PRETRAIN_MANIFEST}"
  test -s "${PRETRAIN_VALIDATION}"
  test -d "${BASE_POSTTRAIN}"

  "${PYTHON}" - <<'PY'
import json
from pathlib import Path
report = json.loads(Path("data/05_datasets/pretrain/v0_0_9_80k_mapreduce_ratio_fineweb2_15shards_2026-06-09_023724_fast24_1p25/validation_report_only.json").read_text(encoding="utf-8"))
if report.get("status") != "pass":
    raise SystemExit(f"pretrain validation is not pass: {report.get('status')}")
print({"event": "pretrain_validation_gate_pass", "status": report.get("status"), "korean_ratio": report.get("korean_ratio"), "english_ratio": report.get("english_ratio")})
PY

  "${PYTHON}" -m py_compile \
    scripts/build_v0_0_9_posttrain_suite.py \
    scripts/validate_v0_0_8_posttrain_pack.py \
    scripts/validate_v0_0_9_posttrain_tokenizer_smoke.py \
    scripts/audit_v0_0_9_posttrain_lineage.py

  "${PYTHON}" -u scripts/build_v0_0_9_posttrain_suite.py \
    --run-name "${RUN_NAME}" \
    --base-posttrain-pack "${BASE_POSTTRAIN}" \
    --pretrain-manifest "${PRETRAIN_MANIFEST}" \
    --tokenizer "${TOKENIZER}" \
    --schema-version-label v0_0_9 \
    --purpose-version v0.0.9

  "${PYTHON}" -u scripts/validate_v0_0_8_posttrain_pack.py \
    --pack-dir "${PACK_DIR}" \
    --write-report

  "${PYTHON}" -u scripts/validate_v0_0_9_posttrain_tokenizer_smoke.py \
    --pack-dir "${PACK_DIR}" \
    --tokenizer "${TOKENIZER}" \
    --seq-len 4096 \
    --require-tokenizer-vocab-size 80000 \
    --require-schema-label v0_0_9 \
    --write-report

  "${PYTHON}" -u scripts/audit_v0_0_9_posttrain_lineage.py \
    --pretrain-manifest "${PRETRAIN_MANIFEST}" \
    --posttrain-pack-dir "${PACK_DIR}" \
    --write-report

  du -sh "${PACK_DIR}"
  echo "{\"event\":\"v0_0_9_posttrain_suite_done\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"run_name\":\"${RUN_NAME}\",\"pack_dir\":\"${PACK_DIR}\",\"log_path\":\"${LOG_PATH}\"}"
} 2>&1 | tee -a "${LOG_PATH}"

