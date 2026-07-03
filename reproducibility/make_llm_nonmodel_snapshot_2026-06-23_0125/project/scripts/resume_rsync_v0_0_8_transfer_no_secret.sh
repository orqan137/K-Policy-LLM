#!/usr/bin/env bash
set -euo pipefail

ROOT="/DATA/castle"
PROJECT="${ROOT}/projects/make_llm"
LOG_DIR="${PROJECT}/results/run_logs"
STAMP="${STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/rsync_v0_0_8_transfer_resume_${STAMP}.log}"
PID_PATH="${PID_PATH:-${LOG_DIR}/rsync_v0_0_8_transfer_resume_${STAMP}.pid}"

: "${REMOTE_DEST:?Set REMOTE_DEST to the destination, for example user@host:/DATA/castle}"
SSH_CMD="${SSH_CMD:-ssh}"

mkdir -p "${LOG_DIR}"

case "$(realpath -sm "${LOG_PATH}")" in
  /DATA/castle/*) ;;
  *)
    echo "LOG_PATH must stay under /DATA/castle: ${LOG_PATH}" >&2
    exit 2
    ;;
esac

cd "${ROOT}"

{
  echo "[rsync] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "[rsync] root=${ROOT}"
  echo "[rsync] log=${LOG_PATH}"
  echo "[rsync] pid_path=${PID_PATH}"
  echo "[rsync] remote_dest=${REMOTE_DEST}"
  echo "[rsync] ssh_cmd_is_set=yes"
} >>"${LOG_PATH}"

echo "$$" >"${PID_PATH}"

exec >>"${LOG_PATH}" 2>&1

rsync -aH \
  --partial \
  --append-verify \
  --info=progress2 \
  -R \
  -e "${SSH_CMD}" \
  projects/make_llm/data/05_datasets/pretrain/v0_0_8_single_ratio_fineweb2_14shards_2026-06-06_1605 \
  projects/make_llm/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140 \
  projects/make_llm/configs/02_model/make_llm_1.2b.yaml \
  projects/make_llm/configs/03_train/pretrain_1p2b_v0_0_8_14shard_official_flash_compile_max_autotune_nocg_b4_accum3.yaml \
  projects/make_llm/scripts/run_pretrain_1p2b_v0_0_8_14shard_official.sh \
  projects/make_llm/scripts/launch_pretrain_1p2b_v0_0_8_14shard_official_guarded.sh \
  "${REMOTE_DEST}"

echo "[rsync] finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
