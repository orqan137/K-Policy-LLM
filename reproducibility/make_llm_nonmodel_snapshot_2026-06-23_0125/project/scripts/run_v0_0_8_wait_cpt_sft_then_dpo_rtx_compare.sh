#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"

POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v0_0_9_posttrain_final_source_grounded_dedup_2026-06-12_0500}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT}/results/02_training_runs}"
SFT_GLOB="${SFT_GLOB:-v0_0_8_step190464_cpt_sft_compare_*}"
POLL_SECONDS="${POLL_SECONDS:-60}"
GPU_INDEX_FOR_NVIDIA_SMI="${GPU_INDEX_FOR_NVIDIA_SMI:-1}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-28800}"

cd "${PROJECT}"

find_sft_checkpoint() {
  "${PYTHON}" - <<'PY'
import json
from pathlib import Path

root = Path("/DATA/castle/projects/make_llm/results/02_training_runs")
candidates = sorted(root.glob("v0_0_8_step190464_cpt_sft_compare_*"), key=lambda p: p.stat().st_mtime, reverse=True)
for run_dir in candidates:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        continue
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        continue
    checkpoint = summary.get("checkpoint")
    if checkpoint and Path(checkpoint).exists():
        print(checkpoint)
        raise SystemExit(0)
raise SystemExit(1)
PY
}

started_at=$(date +%s)
sft_checkpoint=""
while true; do
  if sft_checkpoint="$(find_sft_checkpoint)"; then
    break
  fi
  now=$(date +%s)
  if (( now - started_at > MAX_WAIT_SECONDS )); then
    echo "timed out waiting for CPT->SFT checkpoint_final" >&2
    exit 1
  fi
  echo "waiting_for_cpt_sft_checkpoint $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  sleep "${POLL_SECONDS}"
done

while true; do
  used_mb=$(nvidia-smi -i "${GPU_INDEX_FOR_NVIDIA_SMI}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [[ "${used_mb}" =~ ^[0-9]+$ ]] && (( used_mb < 1000 )); then
    break
  fi
  echo "waiting_for_gpu${GPU_INDEX_FOR_NVIDIA_SMI}_free used_mb=${used_mb} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  sleep "${POLL_SECONDS}"
done

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

"${PYTHON}" -u scripts/train_reasoning_dpo.py \
  --train-jsonl "${POSTTRAIN_PACK}/dpo/train.jsonl" \
  --eval-jsonl "${POSTTRAIN_PACK}/dpo/val.jsonl" \
  --tokenizer "${TOKENIZER}" \
  --policy-checkpoint "${sft_checkpoint}" \
  --reference-checkpoint "${sft_checkpoint}" \
  --output-root "${OUTPUT_ROOT}" \
  --device cuda:0 \
  --seq-len 1536 \
  --micro-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 5e-6 \
  --weight-decay 0.0 \
  --beta 0.1 \
  --max-steps 512 \
  --max-eval-batches 8 \
  --gradient-checkpointing \
  --run-id-prefix v0_0_8_step190464_cpt_sft_then_dpo_compare \
  --run-type v0_0_8_cpt_sft_then_dpo_compare \
  --seed 42
