#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

required_dirs=(
  "code/make_llm/model"
  "code/make_llm/tokenizer"
  "code/make_llm/data"
  "code/make_llm/train"
  "code/make_llm/eval"
  "code/make_llm/utils"
  "configs/00_data"
  "configs/01_tokenizer"
  "configs/02_model"
  "configs/03_train"
  "configs/04_eval"
  "data/00_raw_zips"
  "data/01_extracted"
  "data/02_clean"
  "data/03_reviewed"
  "data/05_datasets/pretrain"
  "data/05_datasets/sft"
  "data/05_datasets/dpo"
  "data/05_datasets/eval"
  "data/04_tokenizer"
  "data/06_checkpoints"
  "data/07_exports"
  "data/manifests"
  "scripts"
  "notes"
  "plans"
  "results/00_data_audit"
  "results/01_smoke_runs"
  "results/02_training_runs"
  "results/03_evals"
  "results/04_exports"
)

required_files=(
  "README.md"
  "pyproject.toml"
  "code/make_llm/__init__.py"
  "configs/02_model/make_llm_1.2b.yaml"
  "configs/02_model/tiny.yaml"
  "configs/00_data/corpus.yaml"
  "configs/00_data/cleaning.yaml"
  "configs/01_tokenizer/tokenizer.yaml"
  "configs/03_train/pretrain_smoke.yaml"
  "configs/03_train/pretrain_pilot.yaml"
  "configs/03_train/sft.yaml"
  "configs/03_train/dpo.yaml"
  "configs/04_eval/public.yaml"
  "configs/04_eval/internal_qa.yaml"
  "scripts/sync_env.sh"
)

missing=0

printf 'project_root %s\n' "$PROJECT_ROOT"

for rel_path in "${required_dirs[@]}"; do
  if [ ! -d "$PROJECT_ROOT/$rel_path" ]; then
    printf 'missing_dir:%s\n' "$rel_path"
    missing=1
  fi
done

for rel_path in "${required_files[@]}"; do
  if [ ! -f "$PROJECT_ROOT/$rel_path" ]; then
    printf 'missing_file:%s\n' "$rel_path"
    missing=1
  fi
done

if [ "$missing" -ne 0 ]; then
  printf 'status FAIL\n'
  exit 1
fi

printf 'status OK\n'
