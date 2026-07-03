# make_llm Non-Model Reproducibility Snapshot

작성일: 2026-06-23 01:25 UTC

이 디렉터리는 `/DATA/castle/projects/make_llm` 전체 2.8 TiB를 GitHub에 올릴 수 없기 때문에, 모델 가중치와 원자료를 제외하고도 프로젝트 계보, 전처리 방식, 패키징 방식, 실행 로그, 학습 코드와 설정을 나중에 확인할 수 있도록 만든 얇은 재현 스냅샷이다.

## 포함 범위

| 경로 | 내용 |
| --- | --- |
| `project/` | `README.md`, `pyproject.toml`, `uv.lock`, `configs/`, `scripts/`, `code/`, `plans/`, `notes/` |
| `evidence/data_manifest_files/` | `data/` 아래 manifest, inventory, metadata, schema, checksum 계열 파일만 보존 |
| `evidence/run_manifests/` | 실행 launch manifest |
| `evidence/run_logs/` | 학습, 패키징, 평가, 메모리 가드 로그 |
| `evidence/archive_readiness/` | 폐기 전 용량, source file, summary file, lineage 보존 manifest |
| `evidence/analysis/` | final source inventory와 posttrain audit 등 분석 산출물 |
| `evidence/00_data_audit/`, `01_data_audits/`, `01_data_preprocessing/` | 데이터 감사와 전처리 검증 결과 |
| `evidence/report_audit/` | 보고서 검토 산출물 |
| `evidence/final_lineage/` | v0.0.9 최종 `base -> CPT -> SFT -> DPO` 계보의 summary/config/eval evidence |
| `evidence/training_run_pids/` | 장기 실행 pid/command 추적 파일 |
| `MANIFEST.files.txt` | 스냅샷 파일 목록 |
| `MANIFEST.sha256` | 스냅샷 파일 SHA256 |

## 제외 범위

다음 항목은 의도적으로 제외했다.

| 제외 항목 | 이유 |
| --- | --- |
| `*.safetensors`, `*.pt`, `*.pth`, `*.bin`, `*.gguf` | 모델 가중치, optimizer state, binary training state |
| `*.parquet`, `*.arrow`, `*.npy`, `*.npz` | packed dataset 또는 대형 중간 산출물 가능성 |
| raw/extracted/clean corpus 본문 | 라이선스, 개인정보, 용량 문제 |
| pretrain/posttrain packed tensor 본문 | GitHub push 대상이 아닌 대용량 학습 입력 |

## 최종 계보 기준

최종 보고서 기준 계보는 다음과 같다.

```text
v0_0_9_15b/checkpoint
  -> pretrain_1p2b_v0_0_9_targeted_clean_cpt_initweights_2026-06-15_160758
  -> v0_0_9_15b_v17_cpt_sft_full1ep_2026-06-15_164003
  -> v0_0_9_15b_v17_cpt_sft_dpo_full1ep_2026-06-16_054138
```

계보 증명에는 `evidence/final_lineage/`, `evidence/run_manifests/`, `evidence/run_logs/`, `evidence/archive_readiness/final_lineage_preservation_manifest_2026-06-22_0253.tsv`를 함께 본다.

## 검증 메모

생성 직후 다음을 확인했다.

| 검사 | 결과 |
| --- | --- |
| 총 크기 | 약 155 MiB |
| 파일 수 | 1,467 |
| 50 MiB 초과 파일 | 없음 |
| 모델/packed data 확장자 | 없음 |
| secret/token 스캔 | 실제 비밀값 없음. llama.cpp 로그의 `<\|end\|>` 토큰 문자열만 false positive로 탐지됨 |

## 재현 가능 범위

이 스냅샷과 공개 저장소를 합치면 코드, 설정, 데이터 종류, 전처리/패키징 방식, 실행 계보, 보고서 근거를 검토할 수 있다. 다만 모델 가중치와 원자료 본문은 들어 있지 않으므로, 같은 checkpoint를 로드해 inference를 재현하거나 exact packed tensor를 byte-level로 재생성하는 것은 이 스냅샷만으로는 불가능하다.

모델 파일이 필요 없고 계보/절차/보고서 증명이 목적이라면, 이 스냅샷이 원 `make_llm` 작업 기록의 핵심 비모델 증거 역할을 한다.
