#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
cd "${PROJECT}"

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

DATASET_DIR="data/05_datasets/pretrain/election_only_full_seq4096_2026-05-22_1325"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-$(/DATA/castle/envs/make_llm/.venv/bin/python - <<'PY'
import json
from pathlib import Path
manifest = Path("data/05_datasets/pretrain/election_only_full_seq4096_2026-05-22_1325/manifest.json")
print(json.loads(manifest.read_text(encoding="utf-8"))["blocks"])
PY
)}"
MAX_STEPS="${MAX_STEPS:-55180}"
MAX_CHECKPOINTS_TO_KEEP="${MAX_CHECKPOINTS_TO_KEEP:-1000}"
EVAL_MAX_EXAMPLES_PER_BENCHMARK="${EVAL_MAX_EXAMPLES_PER_BENCHMARK:-50}"
EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-1}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda:0}"
EVAL_PAIR_BATCH_SIZE="${EVAL_PAIR_BATCH_SIZE:-4}"
PUBLIC_EVAL_MONITOR_METRIC="${PUBLIC_EVAL_MONITOR_METRIC:-kr_avg}"
EARLY_STOP_PUBLIC_PATIENCE="${EARLY_STOP_PUBLIC_PATIENCE:-4}"
EARLY_STOP_MIN_CHECKPOINTS="${EARLY_STOP_MIN_CHECKPOINTS:-6}"
EARLY_STOP_MIN_DELTA="${EARLY_STOP_MIN_DELTA:-0.005}"

DEADLINE_UTC="${DEADLINE_UTC:-2026-05-26T00:00:00Z}"
SAFETY_SECONDS="${SAFETY_SECONDS:-1800}"
if [ -z "${STOP_AFTER_SECONDS:-}" ]; then
  now_epoch="$(date -u +%s)"
  deadline_epoch="$(date -u -d "${DEADLINE_UTC}" +%s)"
  STOP_AFTER_SECONDS="$((deadline_epoch - now_epoch - SAFETY_SECONDS))"
  if [ "${STOP_AFTER_SECONDS}" -lt 3600 ]; then
    STOP_AFTER_SECONDS=3600
  fi
fi
export STOP_AFTER_SECONDS

/DATA/castle/envs/make_llm/.venv/bin/python -u scripts/train_tiny_pretrain.py \
  --train-config configs/03_train/pretrain_1p2b_election_only_scratch_v0_0_2_earlystop.yaml \
  --dataset "${DATASET_DIR}" \
  --tokenizer data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model \
  --model-config configs/02_model/make_llm_1.2b.yaml \
  --device cuda:0 \
  --max-steps "${MAX_STEPS}" \
  --save-every-steps "${SAVE_EVERY_STEPS}" \
  --max-checkpoints-to-keep "${MAX_CHECKPOINTS_TO_KEEP}" \
  --eval-public-on-save \
  --eval-benchmark arc_challenge \
  --eval-benchmark arc_easy \
  --eval-benchmark boolq \
  --eval-benchmark click \
  --eval-benchmark commonsenseqa \
  --eval-benchmark hellaswag \
  --eval-benchmark kmmlu_pro \
  --eval-benchmark kobalt_700 \
  --eval-benchmark mmlu \
  --eval-benchmark mmlu_pro \
  --eval-benchmark openbookqa \
  --eval-benchmark truthfulqa_mc1 \
  --eval-benchmark winogrande \
  --eval-max-examples-per-benchmark "${EVAL_MAX_EXAMPLES_PER_BENCHMARK}" \
  --eval-cuda-visible-devices "${EVAL_CUDA_VISIBLE_DEVICES}" \
  --eval-device "${EVAL_DEVICE}" \
  --eval-pair-batch-size "${EVAL_PAIR_BATCH_SIZE}" \
  --public-eval-monitor-metric "${PUBLIC_EVAL_MONITOR_METRIC}" \
  --early-stop-public-patience "${EARLY_STOP_PUBLIC_PATIENCE}" \
  --early-stop-min-checkpoints "${EARLY_STOP_MIN_CHECKPOINTS}" \
  --early-stop-min-delta "${EARLY_STOP_MIN_DELTA}" \
  --best-checkpoint-name checkpoint_best_public \
  --stop-after-seconds "${STOP_AFTER_SECONDS}"
