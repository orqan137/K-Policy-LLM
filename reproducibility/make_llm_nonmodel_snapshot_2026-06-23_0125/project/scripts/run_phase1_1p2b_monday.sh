#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
ENV_PY="/DATA/castle/envs/make_llm/.venv/bin/python"
cd "${PROJECT}"

STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
RUN_LABEL="phase1_1p2b_monday_${STAMP}"
LOG_DIR="${PROJECT}/results/02_training_runs/logs"
mkdir -p "${LOG_DIR}"

TARGET_TOKENIZER_LINES="${TARGET_TOKENIZER_LINES:-300000}"
TARGET_TOKENS="${TARGET_TOKENS:-350000000}"
MAX_STEPS="${MAX_STEPS:-85449}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-10000}"
BUILD_SPLIT_MANIFEST="${BUILD_SPLIT_MANIFEST:-0}"

TOKENIZER_CORPUS_DIR="${PROJECT}/data/02_clean/tokenizer/phase1_1p2b_64k_${STAMP}"
SPLIT_DIR="${PROJECT}/data/02_clean/splits/phase1_1p2b_${STAMP}"
TOKENIZER_DIR="${PROJECT}/data/04_tokenizer/phase1_1p2b_64k_${STAMP}"
TOKENIZER_STABLE_DIR="${PROJECT}/data/04_tokenizer/phase1_1p2b_64k"
DATASET_DIR="${PROJECT}/data/05_datasets/pretrain/phase1_1p2b_350m_${STAMP}"
DATASET_STABLE_DIR="${PROJECT}/data/05_datasets/pretrain/phase1_1p2b_350m"

echo "[${RUN_LABEL}] start $(date -u --iso-8601=seconds)"
echo "[${RUN_LABEL}] project=${PROJECT}"
echo "[${RUN_LABEL}] tokenizer_corpus_dir=${TOKENIZER_CORPUS_DIR}"
echo "[${RUN_LABEL}] split_dir=${SPLIT_DIR}"
echo "[${RUN_LABEL}] tokenizer_dir=${TOKENIZER_DIR}"
echo "[${RUN_LABEL}] dataset_dir=${DATASET_DIR}"
echo "[${RUN_LABEL}] build_split_manifest=${BUILD_SPLIT_MANIFEST}"

TOKENIZER_SPLIT_ARGS=(--split-assignment-mode streaming)
DATASET_SPLIT_ARGS=(--split-assignment-mode streaming)
if [ "${BUILD_SPLIT_MANIFEST}" = "1" ]; then
  "${ENV_PY}" scripts/build_phase1_split_manifest.py \
    --output-dir "${SPLIT_DIR}" \
    --selection-mode hash
  TOKENIZER_SPLIT_ARGS=(--split-group-manifest "${SPLIT_DIR}/split_group_manifest.jsonl")
  DATASET_SPLIT_ARGS=(--split-group-manifest "${SPLIT_DIR}/split_group_manifest.jsonl")
else
  mkdir -p "${SPLIT_DIR}"
  cat >"${SPLIT_DIR}/manifest.json" <<EOF
{
  "created_at_utc": "$(date -u --iso-8601=seconds)",
  "split_policy": "streaming_hash_threshold",
  "reason": "Avoid full-corpus pre-scan for large NIKL newspaper JSON files."
}
EOF
fi

"${ENV_PY}" scripts/build_phase1_tokenizer_corpus.py \
  --output-dir "${TOKENIZER_CORPUS_DIR}" \
  --target-lines "${TARGET_TOKENIZER_LINES}" \
  --selection-mode hash \
  "${TOKENIZER_SPLIT_ARGS[@]}"

mkdir -p "${TOKENIZER_DIR}"
"${ENV_PY}" scripts/train_tokenizer.py \
  --input "${TOKENIZER_CORPUS_DIR}/train.txt" \
  --output-dir "${TOKENIZER_DIR}" \
  --model-prefix tokenizer \
  --vocab-size 64000 \
  --input-sentence-size 300000 \
  --max-sentence-length 131072

rm -rf "${TOKENIZER_STABLE_DIR}"
ln -s "${TOKENIZER_DIR}" "${TOKENIZER_STABLE_DIR}"

"${ENV_PY}" scripts/build_weighted_pretrain_dataset.py \
  --tokenizer "${TOKENIZER_DIR}/tokenizer.model" \
  --output-dir "${DATASET_DIR}" \
  --target-tokens "${TARGET_TOKENS}" \
  --seq-len 4096 \
  --selection-mode hash \
  "${DATASET_SPLIT_ARGS[@]}" \
  --shuffle-blocks

rm -rf "${DATASET_STABLE_DIR}"
ln -s "${DATASET_DIR}" "${DATASET_STABLE_DIR}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

"${ENV_PY}" scripts/train_tiny_pretrain.py \
  --train-config configs/03_train/pretrain_1p2b_phase1_monday.yaml \
  --dataset "${DATASET_DIR}" \
  --tokenizer "${TOKENIZER_DIR}/tokenizer.model" \
  --model-config configs/02_model/make_llm_1.2b.yaml \
  --device cuda:0 \
  --max-steps "${MAX_STEPS}" \
  --save-every-steps "${SAVE_EVERY_STEPS}" \
  --eval-public-on-save \
  --eval-max-examples-per-benchmark 5 \
  --eval-cuda-visible-devices 1 \
  --eval-device cuda:0

echo "[${RUN_LABEL}] finished $(date -u --iso-8601=seconds)"
