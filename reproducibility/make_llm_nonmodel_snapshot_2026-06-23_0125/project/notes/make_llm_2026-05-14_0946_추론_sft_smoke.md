# make_llm 추론 SFT smoke

## 목표

현재 확보한 022 법률안 검토자료와 023 국회 회의록 QA를 사용해 reasoning SFT 형식이 실제로 생성되고, reasoning special token이 tokenizer에서 atomic하게 잡히며, assistant completion에만 loss를 주는 tiny SFT 학습이 동작하는지 확인했다.

## 변경 파일

- `scripts/train_tokenizer.py`
  - reasoning token 추가: `<|think|>`, `<|final|>`, `<|verify|>`, `<|claim|>`, `<|stance|>`
- `scripts/audit_tokenizer.py`
  - reasoning token atomic audit 추가
- `scripts/export_reasoning_sft.py`
  - 022/023 clean record에서 `reasoning_sft_v1` JSONL 생성
- `scripts/train_tiny_reasoning_sft.py`
  - prompt는 loss mask, assistant completion만 loss 적용
  - checkpoint save, eval loss, summary 기록

## 실행

Tokenizer:

```bash
python scripts/train_tokenizer.py \
  --input data/02_clean/tokenizer/test_v2/train.txt \
  --output-dir data/04_tokenizer/reasoning_test_v1 \
  --model-prefix tokenizer \
  --vocab-size 16000 \
  --input-sentence-size 200000 \
  --normalization-rule-name identity
```

Audit:

```bash
python scripts/audit_tokenizer.py \
  --tokenizer data/04_tokenizer/reasoning_test_v1/tokenizer.model \
  --sample-jsonl data/02_clean/pretrain_text/test_v2/train.jsonl \
  --output results/00_data_audit/tokenizer_reasoning_test_v1/audit.json
```

SFT export:

```bash
python scripts/export_reasoning_sft.py \
  --input data/02_clean/clean_records/test_v2/records.split.jsonl \
  --output-dir data/05_datasets/sft/reasoning_test_v1 \
  --max-records-per-split 160 \
  --max-records-per-split-source 80
```

SFT smoke:

```bash
MIN_MEM_AVAILABLE_GIB=96 \
LOG_PATH=results/02_training_runs/memory_guard_reasoning_sft_test_v1_retry.log \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
/DATA/castle/projects/workspace/scripts/memory_guard.sh wrap -- \
/DATA/castle/envs/make_llm/.venv/bin/python scripts/train_tiny_reasoning_sft.py \
  --train-jsonl data/05_datasets/sft/reasoning_test_v1/train.jsonl \
  --eval-jsonl data/05_datasets/sft/reasoning_test_v1/val.jsonl \
  --tokenizer data/04_tokenizer/reasoning_test_v1/tokenizer.model \
  --model-config configs/02_model/tiny.yaml \
  --seq-len 1024 \
  --micro-batch-size 2 \
  --gradient-accumulation-steps 1 \
  --max-steps 30 \
  --learning-rate 3e-4
```

## 결과

Tokenizer audit:

- vocab: 16,000
- `unk_ratio`: 0.0
- `byte_fallback_ratio`: 0.0223
- all special tokens including reasoning tokens are atomic

SFT dataset:

- train: 160 examples
- val: 21 examples
- eval: 20 examples
- train balance: 022 80 / 023 80
- task balance: bill review reasoning 100 / assembly QA reasoning 101 across all splits
- schema: `reasoning_sft_v1`

SFT smoke run:

- run: `results/02_training_runs/tiny_reasoning_sft_2026-05-14_094557`
- checkpoint: `results/02_training_runs/tiny_reasoning_sft_2026-05-14_094557/checkpoint_final`
- train loss: `9.7400 -> 8.4891` over 30 steps
- eval loss: `9.7317 -> 8.4138`
- peak GPU memory: 620 MiB on NVIDIA RTX A6000
- checkpoint reload/generation path: passed
- sample generation report: `results/02_training_runs/tiny_reasoning_sft_2026-05-14_094557/sample_generation.json`

## 해석

이 smoke는 "reasoning 모델 품질" 검증이 아니라 "reasoning SFT 파이프라인 가능성" 검증이다. 결과적으로 다음은 확인됐다.

- tokenizer에 reasoning token을 넣을 수 있다.
- 022/023 데이터를 reasoning SFT 형식으로 변환할 수 있다.
- prompt/context를 loss에서 제외하고 assistant completion만 학습할 수 있다.
- tiny LLaMA 모델에서 loss가 정상적으로 감소한다.
- checkpoint 저장과 재로드가 동작한다.

한계:

- reasoning trace는 teacher 검증된 CoT가 아니라 휴리스틱/기존 label 기반 trace다.
- 30-step tiny 모델 생성 품질은 의미 없다.
- `seq_len=1024`라 일부 긴 예시는 잘린다. 실전 reasoning SFT는 4096 기준이어야 한다.
- 실제 목표는 2.5B-3.0B base checkpoint 위에서 SFT를 수행하는 것이다.

## 다음 단계

1. full 64K tokenizer에 reasoning token 반영.
2. SFT export에서 teacher-generated/heuristic trace를 구분하는 품질 필드 강화.
3. 022/023 외 공약, 정당정책, 법령 데이터를 reasoning task로 추가.
4. 2.5B-3.0B base pretrain checkpoint가 생기면 같은 SFT trainer를 scale-up.
5. DPO pair exporter와 내부 reasoning eval을 추가.
