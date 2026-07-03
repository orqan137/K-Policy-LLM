#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PY="/DATA/castle/envs/make_llm/.venv/bin/python"
MEMORY_GUARD="/DATA/castle/projects/workspace/scripts/memory_guard.sh"

RUN_NAME="${RUN_NAME:-v0_0_9_legal_cpt_$(date -u +%Y-%m-%d_%H%M%S)}"
OUTPUT_DIR="$PROJECT/data/05_datasets/cpt/$RUN_NAME"
LOG_DIR="$PROJECT/results/run_logs"
PID_DIR="$PROJECT/results/run_pids"
MANIFEST_DIR="$PROJECT/results/run_manifests"
LOG_PATH="$LOG_DIR/${RUN_NAME}.log"
LAUNCH_MANIFEST="$MANIFEST_DIR/${RUN_NAME}.launch.json"

mkdir -p "$LOG_DIR" "$PID_DIR" "$MANIFEST_DIR"

cat > "$LAUNCH_MANIFEST" <<JSON
{
  "run_name": "$RUN_NAME",
  "stage": "cpt_pack_build",
  "project": "$PROJECT",
  "canonical_env": "$PY",
  "start_time_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "log_path": "$LOG_PATH",
  "output_dir": "$OUTPUT_DIR",
  "script": "$PROJECT/scripts/build_v0_0_9_legal_cpt_pack.py",
  "tokenizer": "$PROJECT/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model",
  "scope": "/DATA/castle only",
  "resource_policy": "CPU/IO build; nice=10; ionice=best-effort-7; memory_guard threshold=64GiB poll=60s if available"
}
JSON

{
  echo "run_name=$RUN_NAME"
  echo "start_time_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "output_dir=$OUTPUT_DIR"
  echo "log_path=$LOG_PATH"
  echo "launch_manifest=$LAUNCH_MANIFEST"
  echo
  echo "== free -h =="
  free -h
  echo
  echo "== df -h /DATA/castle =="
  df -h /DATA/castle
  echo
  echo "== nvidia-smi =="
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
  echo
  echo "== command =="
  echo "$PY -u $PROJECT/scripts/build_v0_0_9_legal_cpt_pack.py --run-name $RUN_NAME"
  echo
} | tee "$LOG_PATH"

CMD=(
  nice -n 10
  ionice -c2 -n7
  "$PY" -u "$PROJECT/scripts/build_v0_0_9_legal_cpt_pack.py"
  --run-name "$RUN_NAME"
)

if [[ -x "$MEMORY_GUARD" ]]; then
  CMD=(
    env
    "LOG_PATH=$LOG_PATH"
    "MIN_MEM_AVAILABLE_GIB=${MIN_MEM_AVAILABLE_GIB:-64}"
    "POLL_SECONDS=${POLL_SECONDS:-60}"
    "$MEMORY_GUARD" wrap -- "${CMD[@]}"
  )
fi

printf '%s\n' "$$" > "$PID_DIR/${RUN_NAME}.pid"
(
  cd "$PROJECT"
  "${CMD[@]}"
) 2>&1 | tee -a "$LOG_PATH"

{
  echo
  echo "end_time_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "status=completed"
} | tee -a "$LOG_PATH"
