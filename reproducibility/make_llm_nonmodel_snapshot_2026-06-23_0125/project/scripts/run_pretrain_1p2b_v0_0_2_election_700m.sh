#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
cd "${PROJECT}"

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

/DATA/castle/envs/make_llm/.venv/bin/python -u scripts/train_tiny_pretrain.py \
  --train-config configs/03_train/pretrain_1p2b_v0_0_2_election_700m.yaml \
  --dataset data/05_datasets/pretrain/phase1_1p2b_700m_election2p5_2026-05-22_1320 \
  --tokenizer data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model \
  --model-config configs/02_model/make_llm_1.2b.yaml \
  --device cuda:0 \
  --resume-from results/02_training_runs/pretrain_1p2b_phase1_monday_2026-05-18_092651/checkpoint_final \
  --resume-model-only \
  --save-every-steps 10000 \
  --max-checkpoints-to-keep 4 \
  --stop-after-seconds "${STOP_AFTER_SECONDS:-286000}"
