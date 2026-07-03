# make_llm scripts

사람이 직접 실행하는 진입점만 여기에 둡니다.

## 지금 실행 가능한 스크립트

| script | 목적 | 실행 예 |
|---|---|---|
| `sync_env.sh` | `/DATA/castle/envs/make_llm/.venv` 환경 동기화 | `bash scripts/sync_env.sh` |
| `analyze_023_raw.py` | 023 국회 회의록 raw zip의 파일 수, 라벨 구조, 길이 통계 분석 | `/DATA/castle/envs/make_llm/.venv/bin/python scripts/analyze_023_raw.py` |
| `build_clean_records.py` | 022/023/030 extracted raw를 `clean_record_v1`로 변환 | `python scripts/build_clean_records.py --max-records-per-dataset-split 20` |
| `assign_splits.py` | `split_group_id` 기준 deterministic train/val/eval 배정 | `python scripts/assign_splits.py` |
| `export_training_corpus.py` | split clean records에서 tokenizer/pretrain 입력 생성 | `python scripts/export_training_corpus.py` |
| `train_tokenizer.py` | SentencePiece BPE tokenizer 학습 | `python scripts/train_tokenizer.py --input data/02_clean/tokenizer/test_v1/train.txt --output-dir data/04_tokenizer/test_v1 --model-prefix tokenizer --vocab-size 8192` |
| `audit_tokenizer.py` | tokenizer special token, normalization, byte fallback audit | `python scripts/audit_tokenizer.py --tokenizer data/04_tokenizer/test_v1/tokenizer.model` |
| `pack_pretrain_dataset.py` | pretrain JSONL을 fixed-length token block으로 packing | `python scripts/pack_pretrain_dataset.py --input-jsonl data/02_clean/pretrain_text/test_v1/train.jsonl --tokenizer data/04_tokenizer/test_v1/tokenizer.model --output-dir data/05_datasets/pretrain/test_v1` |
| `train_tiny_pretrain.py` | tiny decoder-only pretrain smoke | `CUDA_VISIBLE_DEVICES=0 python scripts/train_tiny_pretrain.py --dataset data/05_datasets/pretrain/test_v1 --tokenizer data/04_tokenizer/test_v1/tokenizer.model` |

## 아직 없는 스크립트

아래 이름들은 계획된 작업 단위입니다. 파일이 생기기 전까지는 실행할 수 없습니다.

```text
clean_corpus.py
make_review_batch.py
apply_review.py
prepare_pretrain_data.py
pretrain.py
sft.py
dpo.py
eval.py
```

## 스크립트 추가 규칙

큰 작업을 실행하는 스크립트는 시작 전에 아래 정보를 `projects/make_llm/results/` 또는 `projects/make_llm/notes/`에 남겨야 합니다.

```text
command
canonical environment
start time
log path
output path
run id or process handle
```

메모리를 많이 쓸 수 있는 작업은 `free -h`, `nvidia-smi` 확인 후 필요하면 workspace memory guard로 감싸서 실행합니다.
