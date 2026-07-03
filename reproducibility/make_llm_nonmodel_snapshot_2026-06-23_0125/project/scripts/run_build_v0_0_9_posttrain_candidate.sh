#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"
STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-v0_0_9_posttrain_candidate_${STAMP}}"
PACK_DIR="${PROJECT}/data/05_datasets/posttrain/${RUN_NAME}"
TOKENIZER="${PROJECT}/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model"
PRETRAIN_MANIFEST="${PROJECT}/data/05_datasets/pretrain/v0_0_9_80k_mapreduce_ratio_fineweb2_15shards_2026-06-09_023724_fast24_1p25/manifest.json"
LOG_DIR="${PROJECT}/results/run_logs"
LOG_PATH="${LOG_DIR}/${RUN_NAME}.log"

mkdir -p "${LOG_DIR}"
cd "${PROJECT}"

{
  echo "{\"event\":\"v0_0_9_posttrain_start\",\"created_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"run_name\":\"${RUN_NAME}\",\"pack_dir\":\"${PACK_DIR}\"}"
  echo "[v0.0.9 posttrain] hardware snapshot"
  free -h
  df -h /DATA/castle

  test -x "${PYTHON}"
  test -s "${TOKENIZER}"
  test -s "${PRETRAIN_MANIFEST}"

  "${PYTHON}" -u scripts/build_v0_0_8_posttrain_packs.py \
    --run-name "${RUN_NAME}" \
    --schema-version-label v0_0_9 \
    --purpose-version v0.0.9 \
    --aihub121-sft-train-cap 4000 \
    --aihub121-sft-val-cap 600 \
    --maywell-sft-train-cap 1000 \
    --maywell-sft-val-cap 150 \
    --numeric-sft-train-cap 6000 \
    --numeric-sft-val-cap 1000 \
    --numeric-sft-eval-cap 1000 \
    --aihub121-dpo-train-cap 1800 \
    --aihub121-dpo-val-cap 300 \
    --generated-shortqa-train-cap 5000 \
    --generated-shortqa-val-cap 600 \
    --generated-shortqa-eval-cap 600 \
    --generated-format-train-cap 1200 \
    --generated-format-val-cap 160 \
    --generated-format-eval-cap 160 \
    --generated-refusal-train-cap 2200 \
    --generated-refusal-val-cap 300 \
    --generated-refusal-eval-cap 300 \
    --generated-current-train-cap 3 \
    --generated-current-val-cap 0 \
    --generated-current-eval-cap 0 \
    --generated-dpo-train-cap 1400 \
    --generated-dpo-val-cap 200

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
  echo "{\"event\":\"v0_0_9_posttrain_done\",\"finished_at_utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"run_name\":\"${RUN_NAME}\",\"pack_dir\":\"${PACK_DIR}\",\"log_path\":\"${LOG_PATH}\"}"
} 2>&1 | tee -a "${LOG_PATH}"
