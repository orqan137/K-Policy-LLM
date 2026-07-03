# make_llm clean_record test_v1

## 목적

3개 하위 에이전트 토론을 병행하면서 `raw -> clean_record_v1 -> stable split -> tokenizer corpus -> tokenizer -> audit -> pretrain packing -> tiny train` 최소 본선 경로를 테스트했다.

## 반영한 토론 사항

- `.extraction_complete.json` marker는 parser에서 제외했다.
- 030은 `SJML.text[i]` 단위 record로 생성한다.
- 022는 `bill_id`를 `split_group_id`로 사용한다.
- 023은 `conference_number`를 `split_group_id`로 사용하고, `question_number`는 group key에 넣지 않는다.
- 023의 `question/answer`는 clean record와 SFT 후보로 보존하되, tokenizer/pretrain export에서는 `text_parts.include_in_pretrain=false`라 제외한다.
- tokenizer는 테스트용 8K vocab으로 분리하고, full 64K 산출물과 덮어쓰지 않는다.
- 법률 구조 보존 테스트를 위해 이번 tokenizer normalizer는 `identity`, `add_dummy_prefix=false`로 둔다.
- special/mask tokens는 SentencePiece `user_defined_symbols`로 추가하고 atomic encode를 audit한다.

## 실행 환경

- project: `/DATA/castle/projects/make_llm`
- env: `/DATA/castle/envs/make_llm/.venv`
- pre-check:
  - `MemAvailable`: 약 197 GiB
  - GPU 0: NVIDIA RTX A6000 49140 MiB

## 실행 명령

```bash
cd /DATA/castle/projects/make_llm
source /DATA/castle/envs/make_llm/.venv/bin/activate

python scripts/build_clean_records.py --max-records-per-dataset-split 20 --splits train --output-dir data/02_clean/clean_records/test_v1
python scripts/assign_splits.py --input data/02_clean/clean_records/test_v1/records.jsonl --output-dir data/02_clean/clean_records/test_v1
python scripts/export_training_corpus.py --input data/02_clean/clean_records/test_v1/records.split.jsonl --tokenizer-dir data/02_clean/tokenizer/test_v1 --pretrain-dir data/02_clean/pretrain_text/test_v1
python scripts/train_tokenizer.py --input data/02_clean/tokenizer/test_v1/train.txt --output-dir data/04_tokenizer/test_v1 --model-prefix tokenizer --vocab-size 8192 --input-sentence-size 200000 --normalization-rule-name identity
python scripts/audit_tokenizer.py --tokenizer data/04_tokenizer/test_v1/tokenizer.model --sample-jsonl data/02_clean/pretrain_text/test_v1/train.jsonl --output results/00_data_audit/tokenizer_test_v1/audit.json
python scripts/pack_pretrain_dataset.py --input-jsonl data/02_clean/pretrain_text/test_v1/train.jsonl --tokenizer data/04_tokenizer/test_v1/tokenizer.model --output-dir data/05_datasets/pretrain/test_v1 --seq-len 512 --max-docs 64
CUDA_VISIBLE_DEVICES=0 python scripts/train_tiny_pretrain.py --dataset data/05_datasets/pretrain/test_v1 --tokenizer data/04_tokenizer/test_v1/tokenizer.model
```

## 결과

Clean records:

```text
records: 60
source_dataset_counts: 022=20, 023=20, 030=20
decision_counts: approve=59, reject=1
groups: 58
split_counts:
  022: train=18, val=1, eval=1
  023: train=18, val=1, eval=1
  030: train=18, val=1, eval=1
```

Tokenizer export:

```text
tokenizer_lines: 54
tokenizer_leakage_violations: 0
tokenizer_source_dataset_chars:
  022: 43,333
  023: 78,817
  030: 19,264
```

Tokenizer audit:

```text
vocab_size: 8192
special tokens: all atomic
normalization probes: roundtrip_equal=true
unk_ratio: 0.0
byte_fallback_ratio: 0.010276
```

Packing:

```text
dataset: data/05_datasets/pretrain/test_v1
docs: 54
tokens: 52,736
blocks: 103
seq_len: 512
dropped_tail_ratio: 0.005844
source_dataset_tokens:
  022: 15,815
  023: 29,054
  030: 8,177
```

Tiny train:

```text
run_id: tiny_pretrain_smoke_2026-05-14_071144
checkpoint: results/02_training_runs/tiny_pretrain_smoke_2026-05-14_071144/checkpoint_final
steps: 10
effective_tokens_per_step: 1,024
first_loss: 9.090727806091309
last_loss: 8.775803565979004
peak_gpu_memory_mb: 210.25
```

Checkpoint reload smoke:

```text
loaded checkpoint forward loss: 8.745746612548828
packed tensor shape: [103, 512]
```

## 남은 리스크

- `source_turn_count`는 아직 `.xlsx`를 실제 파싱하지 않고 `None`으로 둔다. 023 source turn 보존은 다음 단계에서 `openpyxl` 또는 구조 분석을 붙여야 한다.
- `pack_pretrain_dataset.py`는 아직 단일 `.pt` 방식이다. pilot/full 전에는 shard/memmap 방식으로 바꿔야 한다.
- 현재 tokenizer는 8K 테스트 vocab이라 byte fallback ratio가 높다. full/large test에서는 16K 또는 64K로 재평가해야 한다.
- source mix는 record 수 균형 테스트이며 실제 학습용 weighted sampling은 아직 아니다.

## 다음 작업

1. 023 `.xlsx` source turn count/turn metadata 추출을 추가한다.
2. `--max-groups-per-source-split`, `--max-chars-per-source-split`, `--seed`를 builder에 추가해 더 재현성 있는 sampling을 만든다.
3. `export_pretrain_shards.py`를 별도로 만들어 binary shard/memmap packing으로 전환한다.
4. `test_v2`로 각 dataset 100~500 records 또는 0.5M~2M tokens 범위를 테스트한다.
