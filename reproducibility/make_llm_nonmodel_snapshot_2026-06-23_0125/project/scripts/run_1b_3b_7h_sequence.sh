#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
ENV_PY="/DATA/castle/envs/make_llm/.venv/bin/python"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"

RUN_STAMP="${RUN_STAMP:-$(date -u +%Y-%m-%d_%H%M)}"
SEGMENT_SECONDS="${SEGMENT_SECONDS:-25200}"
MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-96}"
POLL_SECONDS="${POLL_SECONDS:-60}"
CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

DATASET="${DATASET:-data/05_datasets/pretrain/reasoning_64k_seq4096_test_v1}"
TOKENIZER="${TOKENIZER:-data/04_tokenizer/reasoning_64k_test_v1/tokenizer.model}"

RESULT_ROOT="${PROJECT}/results/02_training_runs"
SEQ_DIR="${RESULT_ROOT}/sequence_1b_3b_7h_${RUN_STAMP}"
mkdir -p "${SEQ_DIR}"

echo "$$" > "${SEQ_DIR}/controller.pid"
exec > >(tee -a "${SEQ_DIR}/controller.log") 2>&1

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

run_segment() {
  local segment="$1"
  local train_config="$2"
  local guard_log="${SEQ_DIR}/memory_guard_${segment}.log"
  local status

  log "segment_start name=${segment} seconds=${SEGMENT_SECONDS} train_config=${train_config}"
  log "segment_command ${MEMORY_GUARD} wrap -- ${ENV_PY} -u scripts/train_tiny_pretrain.py --train-config ${train_config} --dataset ${DATASET} --tokenizer ${TOKENIZER} --stop-after-seconds ${SEGMENT_SECONDS}"

  set +e
  (
    cd "${PROJECT}"
    MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB}" \
    POLL_SECONDS="${POLL_SECONDS}" \
    LOG_PATH="${guard_log}" \
    CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER}" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF}" \
    "${MEMORY_GUARD}" wrap -- \
      "${ENV_PY}" -u scripts/train_tiny_pretrain.py \
        --train-config "${train_config}" \
        --dataset "${DATASET}" \
        --tokenizer "${TOKENIZER}" \
        --stop-after-seconds "${SEGMENT_SECONDS}"
  )
  status=$?
  set -e

  log "segment_finished name=${segment} exit_code=${status}"
  if [ "${status}" -ne 0 ]; then
    log "sequence_abort failed_segment=${segment}"
    exit "${status}"
  fi
}

cd "${PROJECT}"
log "sequence_start stamp=${RUN_STAMP} segment_seconds=${SEGMENT_SECONDS}"
log "controller_pid=$$"
log "seq_dir=${SEQ_DIR}"
log "cuda_device_order=${CUDA_DEVICE_ORDER} cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
free -h
nvidia-smi

run_segment "1b_7h" "configs/03_train/pretrain_1b_7h_test.yaml"
run_segment "3b_7h" "configs/03_train/pretrain_3b_7h_test.yaml"

log "sequence_complete"
free -h
nvidia-smi
