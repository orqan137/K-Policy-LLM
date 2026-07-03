# make_llm

한국 정치/국회/정책 문서로 LLM을 만드는 프로젝트입니다. 폴더는 학습 과정 순서대로 읽히게 정리했습니다.

## Quick Start

```bash
cd /DATA/castle/projects/make_llm
bash validate_layout.sh
bash scripts/sync_env.sh
```

## LLM Pipeline

```text
data/
├─ 00_raw_zips/     # 받은 원본 zip
├─ 01_extracted/    # 압축 해제본
├─ 02_clean/        # 정제 JSONL
├─ 03_reviewed/     # 검수/채택 JSONL
├─ 04_tokenizer/    # tokenizer.model 등
├─ 05_datasets/     # pretrain/sft/dpo/eval dataset
├─ 06_checkpoints/  # 학습 체크포인트
├─ 07_exports/      # 최종 export
└─ manifests/       # 원본 hash, source manifest, 처리 이력
```

```text
configs/
├─ 00_data/         # raw/clean/reviewed/dataset 경로, 정제 규칙
├─ 01_tokenizer/    # tokenizer 학습 설정
├─ 02_model/        # tiny, 1.2B, scale probe 모델 설정
├─ 03_train/        # pretrain, SFT, DPO 설정
└─ 04_eval/         # 평가 설정
```

```text
results/
├─ 00_data_audit/   # raw 분석, manifest 검토, profile 결과
├─ 01_smoke_runs/   # 짧은 검증 실행 로그
├─ 02_training_runs/# 본 학습/파인튜닝 로그
├─ 03_evals/        # 평가 결과
└─ 04_exports/      # 보고/공유용 산출물
```

## Current Data

```text
022 법률안 검토 보고서 요약
  zip: data/00_raw_zips/022
  extracted: data/01_extracted/022
  use: summarization / SFT

023 국회 회의록 기반 지식검색
  zip: data/00_raw_zips/023
  extracted: data/01_extracted/023
  use: QA / SFT / assembly-domain pretrain text

030 웹데이터 기반 한국어 말뭉치
  zip: data/00_raw_zips/030
  extracted: data/01_extracted/030
  use: Korean web pretrain, optional NER auxiliary task
```

## Scripts

```text
scripts/sync_env.sh
  canonical Python env sync.

scripts/prepare_raw_archives.py
  data/00_raw_zips/<id> -> data/01_extracted/<id>.

scripts/analyze_023_raw.py
  023 zip inventory and label profile.

scripts/profile_extracted_raw.py
  022/030 extracted data profile.

scripts/build_stage02_text.py
  extracted raw data -> normalized pretrain text JSONL and tokenizer text.

scripts/build_clean_records.py
  extracted raw data -> clean_record_v1 JSONL with metadata, task fields, quality, and routing.

scripts/assign_splits.py
  deterministic group split for clean_record_v1.

scripts/export_training_corpus.py
  split clean records -> tokenizer train text and pretrain JSONL.

scripts/train_tokenizer.py
  SentencePiece BPE tokenizer training.

scripts/audit_tokenizer.py
  tokenizer special-token, byte-fallback, unk, and normalization audit.

scripts/pack_pretrain_dataset.py
  cleaned text JSONL -> fixed-length token blocks for causal LM pretraining.

scripts/train_tiny_pretrain.py
  tiny decoder-only pretrain smoke test.

scripts/export_reasoning_sft.py
  clean_record_v1 -> heuristic reasoning SFT JSONL for 022 bill review and 023 assembly QA.

scripts/train_tiny_reasoning_sft.py
  tiny reasoning SFT smoke test with assistant-completion-only loss masking.

scripts/estimate_model_size.py
  model config parameter count and rough training-state memory estimate.

scripts/probe_model_memory.py
  synthetic forward/backward/optimizer GPU memory probe for model configs.

scripts/export_hf_bundle.py
  checkpoint + SentencePiece tokenizer + manifests -> HF-style export bundle.
```

## Archive Readiness

성적 발표 후 용량 문제로 원본 작업공간 폐기를 검토할 수 있으므로, 삭제 전에는 아래 노트를 기준으로 최소 재현 묶음과 선택 보존 체크포인트를 먼저 확인한다.

```text
폐기 전 재현 준비 노트:
  notes/make_llm_2026-06-22_0240_폐기전_재현준비.md

폐기 전 상세 재검토 노트:
  notes/make_llm_2026-06-22_0253_폐기전_상세재검토.md

최종 계보 보존 manifest:
  results/archive_readiness/final_lineage_preservation_manifest_2026-06-22_0253.tsv

현재 메타데이터 스냅샷:
  results/archive_readiness/latest

스냅샷 재생성:
  scripts/create_repro_disposal_snapshot.sh
```

이 스냅샷은 코드/설정/노트/요약/manifest 중심의 작은 메타데이터만 기록하며, 대용량 raw data, packed tensors, checkpoints, model weights는 체크섬 대상에서 제외한다.

## Current Smoke Path

```bash
cd /DATA/castle/projects/make_llm
source /DATA/castle/envs/make_llm/.venv/bin/activate

python scripts/build_stage02_text.py --max-docs-per-dataset-split 10 --tokenizer-text
python scripts/train_tokenizer.py --input data/02_clean/tokenizer/train.txt --output-dir data/04_tokenizer --model-prefix tokenizer --vocab-size 8192 --input-sentence-size 200000
python scripts/pack_pretrain_dataset.py --input data/02_clean/pretrain_text/train.jsonl --tokenizer data/04_tokenizer/tokenizer.model --output-dir data/05_datasets/pretrain/smoke --seq-len 512
CUDA_VISIBLE_DEVICES=0 python scripts/train_tiny_pretrain.py
```

Latest smoke run:

```text
dataset: data/05_datasets/pretrain/smoke
checkpoint: results/02_training_runs/tiny_pretrain_smoke_2026-05-14_063806/checkpoint_final
loss: 9.0988 -> 8.3807 over 10 steps
```

Latest clean-record test run:

```text
clean records: data/02_clean/clean_records/test_v1/records.split.jsonl
tokenizer: data/04_tokenizer/test_v1/tokenizer.model
tokenizer audit: results/00_data_audit/tokenizer_test_v1/audit.json
packed dataset: data/05_datasets/pretrain/test_v1
checkpoint: results/02_training_runs/tiny_pretrain_smoke_2026-05-14_071144/checkpoint_final
loss: 9.0907 -> 8.7758 over 10 steps
```

Latest scale test run:

```text
clean records: data/02_clean/clean_records/test_v2/records.split.jsonl
tokenizer: data/04_tokenizer/test_v2/tokenizer.model
tokenizer audit: results/00_data_audit/tokenizer_test_v2/audit.json
packed dataset: data/05_datasets/pretrain/test_v2
checkpoint: results/02_training_runs/tiny_pretrain_smoke_2026-05-14_072621/checkpoint_final
export: data/07_exports/make_llm_test_v2_tiny_hf
loss: 9.7199 -> 9.0953 over 20 steps
```

Latest reasoning SFT smoke:

```text
tokenizer: data/04_tokenizer/reasoning_test_v1/tokenizer.model
dataset: data/05_datasets/sft/reasoning_test_v1
checkpoint: results/02_training_runs/tiny_reasoning_sft_2026-05-14_094557/checkpoint_final
train examples: 160
eval examples: 21
loss: 9.7400 -> 8.4891 over 30 steps
eval loss: 9.7317 -> 8.4138
```

Current scale probe:

```text
Use explicit A6000 ordering:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0

2.995B / seq4096 / batch1 / bf16 / backward+AdamW / gradient checkpointing
  peak GPU memory: 28.97 GiB on NVIDIA RTX A6000
  result: results/00_data_audit/model_memory_probe/a6000_3p00b_2560h_48l_seq4096_backward_gc_adamw.json

4.614B / seq4096 / batch1 / bf16 / backward+AdamW / gradient checkpointing
  peak GPU memory: 43.49 GiB on NVIDIA RTX A6000
  result: results/00_data_audit/model_memory_probe/a6000_4p61b_3072h_52l_seq4096_backward_gc_adamw.json

4.953B / seq4096 / batch1 / bf16 / backward+AdamW / gradient checkpointing
  status: CUDA OOM during optimizer.step on NVIDIA RTX A6000
  log: results/00_data_audit/model_memory_probe/memory_guard_a6000_4p95b.log
```

Latest 3B integrated smoke:

```text
tokenizer: data/04_tokenizer/reasoning_64k_test_v1/tokenizer.model
pretrain dataset: data/05_datasets/pretrain/reasoning_64k_seq4096_test_v1
reasoning SFT dataset: data/05_datasets/sft/reasoning_test_v1

pretrain:
  run: results/02_training_runs/pretrain_3b_smoke_2026-05-14_112629
  model: 2.995B params / seq4096 / bf16 / gradient checkpointing
  loss: 11.6267 -> 11.4055 over 2 steps
  peak GPU memory: 29,099 MiB on NVIDIA RTX A6000
  checkpoint: skipped

reasoning SFT:
  run: results/02_training_runs/reasoning_sft_3b_smoke_2026-05-14_112826
  model: 2.995B params / seq4096 / bf16 / gradient checkpointing
  train loss: 11.6938 -> 11.5097 over 2 steps
  eval loss: 11.7241 -> 11.5746
  peak GPU memory: 28,691 MiB on NVIDIA RTX A6000
  checkpoint: skipped

note: notes/make_llm_2026-05-14_1128_3b_통합_smoke.md
```

## Next Steps

1. Replace the single-file `.pt` packer path with sharded or memmap dataset writing before full-corpus training.
2. Expand the accepted corpus, then retrain the 64K tokenizer and rerun tokenizer audit on the fuller data.
3. Promote 023 QA and 022 summary fields into SFT/eval exports instead of mixing answer labels into pretraining.
4. Build the real pretraining trainer with gradient accumulation, eval perplexity, checkpoint resume, periodic safetensors checkpoints, and clear run manifests.
5. Use 2.5B-3.0B as the first realistic A6000 pilot scale; treat 3.6B as aggressive and 4.3B+ as memory-risk experiments.

Before long or memory-heavy work:

```bash
free -h
nvidia-smi
```
