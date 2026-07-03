#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
cd "${PROJECT}"

WAIT_PID="${WAIT_PID:?WAIT_PID is required}"
WAIT_RUN_DIR="${WAIT_RUN_DIR:?WAIT_RUN_DIR is required}"
THREE_B_LAUNCHER="${THREE_B_LAUNCHER:-${PROJECT}/scripts/launch_pretrain_3b_v0_0_4_scratch_full_election_overnight_guarded.sh}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MAX_SUMMARY_WAIT_SECONDS="${MAX_SUMMARY_WAIT_SECONDS:-600}"
POST_WAIT_SLEEP_SECONDS="${POST_WAIT_SLEEP_SECONDS:-60}"

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

log "queue start version=v0.0.4 wait_pid=${WAIT_PID} wait_run_dir=${WAIT_RUN_DIR}"
while kill -0 "${WAIT_PID}" 2>/dev/null; do
  if [ -f "${WAIT_RUN_DIR}/progress.jsonl" ]; then
    latest="$(tail -n 1 "${WAIT_RUN_DIR}/progress.jsonl" || true)"
    log "waiting current_run_latest=${latest}"
  else
    log "waiting current_run_progress_missing"
  fi
  sleep "${POLL_SECONDS}"
done

log "wait pid exited; waiting for summary"
elapsed=0
while [ ! -f "${WAIT_RUN_DIR}/summary.json" ] && [ "${elapsed}" -lt "${MAX_SUMMARY_WAIT_SECONDS}" ]; do
  sleep 30
  elapsed=$((elapsed + 30))
  log "summary wait elapsed=${elapsed}"
done

if [ ! -f "${WAIT_RUN_DIR}/summary.json" ]; then
  log "abort: current run summary missing"
  exit 20
fi

/DATA/castle/envs/make_llm/.venv/bin/python - "${WAIT_RUN_DIR}" <<'PY'
import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
allowed = {"max_steps", "stop_after_seconds", "early_stop_public_eval"}
stop_reason = summary.get("stop_reason")
if stop_reason not in allowed:
    raise SystemExit(f"current run ended with unexpected stop_reason={stop_reason!r}")
if not (run_dir / "checkpoint_best_public").exists():
    raise SystemExit("current run has no checkpoint_best_public")
print(json.dumps({
    "current_run_ok": True,
    "run_id": summary.get("run_id"),
    "stop_reason": stop_reason,
    "steps": summary.get("steps"),
    "best_public_score": summary.get("best_public_score"),
    "best_public_checkpoint": summary.get("best_public_checkpoint"),
}, ensure_ascii=False))
PY

log "current run accepted; sleeping ${POST_WAIT_SLEEP_SECONDS}s before v0.0.4 3B launch"
sleep "${POST_WAIT_SLEEP_SECONDS}"
log "pre-launch free"
free -h
log "pre-launch nvidia-smi"
nvidia-smi
log "launching v0.0.4 3B"
meta_path="$("${THREE_B_LAUNCHER}")"
log "v0.0.4 3B launch metadata=${meta_path}"
