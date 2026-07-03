#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date -u +%Y-%m-%d_%H%M%S)"
OUT_DIR="${1:-$ROOT/results/archive_readiness/repro_disposal_snapshot_$STAMP}"

mkdir -p "$OUT_DIR"

cd "$ROOT"

{
  echo "created_at_utc=$STAMP"
  echo "project_root=$ROOT"
  echo "host=$(hostname 2>/dev/null || true)"
  echo "user=$(id -un 2>/dev/null || true)"
  echo "kernel=$(uname -a 2>/dev/null || true)"
  echo "canonical_env=/DATA/castle/envs/make_llm/.venv"
  if [[ -x /DATA/castle/envs/make_llm/.venv/bin/python ]]; then
    /DATA/castle/envs/make_llm/.venv/bin/python --version
  fi
} > "$OUT_DIR/snapshot_context.txt"

du -h --max-depth=1 "$ROOT" 2>/dev/null | sort -h > "$OUT_DIR/top_level_sizes.txt"
du -h --max-depth=2 "$ROOT/data" 2>/dev/null | sort -h > "$OUT_DIR/data_sizes_depth2.txt"
du -h --max-depth=2 "$ROOT/results" 2>/dev/null | sort -h > "$OUT_DIR/results_sizes_depth2.txt"

find README.md pyproject.toml uv.lock validate_layout.sh configs scripts code notes plans \
  -type f \
  -not -path '*/__pycache__/*' \
  -not -path '*/.pytest_cache/*' \
  -printf '%s\t%p\n' \
  | sort -k2,2 > "$OUT_DIR/repro_source_files.tsv"

cut -f2 "$OUT_DIR/repro_source_files.tsv" \
  | xargs -r sha256sum > "$OUT_DIR/repro_source_files.sha256"

find data results \
  -maxdepth 5 \
  -type f \( \
    -name 'manifest.json' -o \
    -name '*manifest*.json' -o \
    -name '*validation*.json' -o \
    -name '*validation*.md' -o \
    -name '*summary*.json' -o \
    -name '*summary*.csv' -o \
    -name '*summary*.md' -o \
    -name '*report*.json' -o \
    -name '*report*.md' \
  \) \
  -printf '%s\t%p\n' \
  | sort -k2,2 > "$OUT_DIR/manifest_and_summary_files.tsv"

find results/02_training_runs \
  -maxdepth 2 \
  -type f \( -name 'summary.json' -o -name 'dataset_manifest.json' -o -name '*manifest*.json' \) \
  -printf '%s\t%p\n' \
  | sort -k2,2 > "$OUT_DIR/training_run_summary_files.tsv"

find results/03_evals \
  -maxdepth 4 \
  -type f \( -name '*.csv' -o -name '*.md' -o -name 'summary.json' -o -name '*summary*.json' \) \
  -printf '%s\t%p\n' \
  | sort -k2,2 > "$OUT_DIR/eval_summary_files.tsv"

find results/archive_readiness \
  -maxdepth 1 \
  -type f \( -name '*.tsv' -o -name '*.md' -o -name '*.json' \) \
  -printf '%s\t%p\n' \
  | sort -k2,2 > "$OUT_DIR/archive_readiness_files.tsv"

if [[ -d /DATA/castle/projects/k_policy_llm/source/K-Policy-LLM/.git ]]; then
  {
    cd /DATA/castle/projects/k_policy_llm/source/K-Policy-LLM
    echo "repo=/DATA/castle/projects/k_policy_llm/source/K-Policy-LLM"
    git status --short --branch
    git log --oneline --decorate --max-count=5
  } > "$OUT_DIR/public_repo_status.txt"
fi

{
  for repo_dir in "$ROOT"/source/*; do
    [[ -d "$repo_dir/.git" ]] || continue
    echo "== $repo_dir"
    git -C "$repo_dir" remote -v
    git -C "$repo_dir" rev-parse HEAD
    git -C "$repo_dir" status --short
    echo
  done
} > "$OUT_DIR/external_source_repos.txt"

{
  echo "# make_llm Reproducibility Disposal Snapshot"
  echo
  echo "- created_at_utc: $STAMP"
  echo "- project_root: $ROOT"
  echo "- this snapshot records small reproducibility metadata only"
  echo "- large raw data, packed tensors, checkpoints, and model weights are not checksummed"
  echo
  echo "## Files"
  echo
  printf -- "- %s\n" \
    "snapshot_context.txt" \
    "top_level_sizes.txt" \
    "data_sizes_depth2.txt" \
    "results_sizes_depth2.txt" \
    "repro_source_files.tsv" \
    "repro_source_files.sha256" \
    "manifest_and_summary_files.tsv" \
    "training_run_summary_files.tsv" \
    "eval_summary_files.tsv" \
    "archive_readiness_files.tsv" \
    "external_source_repos.txt" \
    "public_repo_status.txt, if the public repo checkout exists"
} > "$OUT_DIR/README.md"

mkdir -p "$ROOT/results/archive_readiness"
ln -sfn "$OUT_DIR" "$ROOT/results/archive_readiness/latest"

echo "$OUT_DIR"
