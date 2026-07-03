#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
SERVER_BIN="$PROJECT/source/llama.cpp/build/bin/llama-server"
MODEL="$PROJECT/results/04_exports/llama_cpp/make_llm_1p2b_heuristic_dpo_quick_v1_final_2026-05-22/make_llm-1p2b-heuristic-dpo-q4_k_m.gguf"
LOG_DIR="$PROJECT/results/run_logs/llama_cpp"
LOG="$LOG_DIR/make_llm_llama_server_8622_2026-05-22.log"
PID_FILE="$LOG_DIR/make_llm_llama_server_8622_2026-05-22.pid"

mkdir -p "$LOG_DIR"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "llama-server already running: pid $(cat "$PID_FILE")"
  exit 0
fi

setsid "$SERVER_BIN" \
  --model "$MODEL" \
  --host 0.0.0.0 \
  --port 8622 \
  --ctx-size 4096 \
  --gpu-layers all \
  --device CUDA4 \
  --threads 16 \
  --batch-size 512 \
  --ubatch-size 128 \
  --flash-attn auto \
  > "$LOG" 2>&1 < /dev/null &

echo "$!" > "$PID_FILE"
echo "started llama-server pid $(cat "$PID_FILE") on port 8622"
echo "log: $LOG"
