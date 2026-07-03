# Troubleshooting Logbook

작성일: 2026-07-03

이 문서는 `make_llm` 작업 중 겪은 시행착오, 실패, 우회, 재시작, 보고서 표현 정정 사항을 공개 repo에서 추적할 수 있게 정리한 로그북이다. 원문 데이터와 모델 파일은 포함하지 않지만, 당시 판단을 확인할 수 있는 노트와 실행 로그는 비모델 스냅샷 안에 보존했다.

## 어디를 보면 되는가

| 파일 | 역할 |
| --- | --- |
| `manifests/reproducibility/troubleshooting_case_index_2026-07-03.tsv` | 주요 시행착오 26건의 원인, 조치, 증거 경로 |
| `manifests/reproducibility/run_log_index_2026-07-03.tsv` | 보존된 run log 276개 파일 색인 |
| `manifests/reproducibility/work_note_index_2026-07-03.tsv` | 보존된 작업 노트 193개 파일 색인 |
| `reproducibility/make_llm_nonmodel_snapshot_2026-06-23_0125/evidence/run_logs/` | 실제 실행 로그 사본 |
| `reproducibility/make_llm_nonmodel_snapshot_2026-06-23_0125/project/notes/` | 당시 작업 노트 사본 |

## 큰 시행착오 흐름

| 구간 | 삽질/문제 | 정리된 결론 |
| --- | --- | --- |
| v0.0.1 | 학습, SFT/DPO, GGUF, llama.cpp serving까지 연결했지만 생성 품질은 낮았다. | 파이프라인이 도는 것과 모델이 쓸 만한 것은 다르다. |
| v0.0.2 | 작은 선거 corpus를 DAPT처럼 반복 노출하자 public eval이 초반 이후 떨어졌다. | 선거 표·통계 자료는 closed-book pretrain보다 grounded numeric SFT/eval에 가깝다. |
| v0.0.3-v0.0.6 | public score가 조금 좋아 보인 checkpoint도 생성형 QA, 반복, 숫자 계산에서 실패했다. | public benchmark는 보조 신호로 낮추고 generation health gate를 따로 둔다. |
| v0.0.4 | 3B continuation에서 scheduler/LR 계보 문제가 있었다. | exact resume, model-only continuation, adapted run을 명확히 구분한다. |
| v0.0.7 | all-source pack, fast resume, SFT/DPO/RL-like 실험을 했지만 weak base의 정답성이 회복되지 않았다. | 약한 base 위의 사후학습은 stop/repetition은 줄여도 정답성을 만들지 못한다. |
| v0.0.8 | FlashAttention2/compile/batch 최적화를 하며 GPU pinning, CUDAGraph, OOM, resume 문제를 겪었다. | 속도 최적화는 성공했지만 64K 계보 한계가 있어 v0.0.9 80K lineage로 재정리했다. |
| v0.0.9 token pack | tokenizer strict audit에서 newline byte fallback, 단일 builder 속도, memory guard wrap 문제가 이어졌다. | audit acceptance를 분리하고, manual guard와 deterministic map-reduce pack builder로 전환했다. |
| v0.0.9 posttrain | noisy PDF bucket, 짧은 SFT completion, singleton 답변, numeric 실패, 정치 엔티티 실패가 반복됐다. | raw bucket을 그대로 쓰지 않고 clean rescue, OpenDataLoader, regenerated SFT/DPO, repair packs로 보강했다. |
| 보고서 정리 | GRPO, DPO 개선, 내부평가, 16B 선택 같은 표현이 과장될 위험이 있었다. | final lineage는 `base -> CPT -> SFT -> DPO`; GRPO는 후속 후보, 내부평가는 규칙 기반 자동채점으로 적는다. |
| 폐기 준비 | 모델/데이터를 지우기 전에 계보 증거와 원본 재수집 seed가 부족했다. | 비모델 스냅샷, seed manifest, log/note index를 먼저 공개 repo에 남긴다. |

## 운영상 배운 것

1. GPU 번호는 항상 `CUDA_DEVICE_ORDER=PCI_BUS_ID`와 함께 기록한다.
2. 장기 run은 log path, output path, launch manifest, memory guard log를 먼저 정한다.
3. checkpoint alias만 남기지 않고, run id와 full lineage를 함께 기록한다.
4. public benchmark 점수와 생성형 품질을 섞어 해석하지 않는다.
5. raw PDF/OCR 결과는 깨진 글자, glyph mapping, 표 영역을 별도로 감사한다.
6. SFT/DPO 데이터는 짧은 singleton 답변, repetition, chosen/rejected 동일성, train/eval overlap을 gate로 막는다.
7. 실패 출력은 폐기하지 않고 DPO hard negative나 target repair 설계의 근거로 쓴다.
8. 사용자에게 보고할 때는 “성공한 모델”보다 “어떤 한계를 확인했고 무엇을 고쳤는가”를 중심에 둔다.

## 삭제 후 확인 방법

데이터 삭제 후 시행착오 기록을 복원하려면 다음 순서로 본다.

1. `troubleshooting_case_index_2026-07-03.tsv`에서 사례 ID를 찾는다.
2. `evidence_path`가 가리키는 note 또는 report를 연다.
3. 더 자세한 stdout/stderr가 필요하면 `run_log_index_2026-07-03.tsv`에서 같은 날짜나 run prefix의 로그를 찾는다.
4. 데이터 원본을 다시 받아야 하면 `data_reacquisition_seed_manifest_2026-07-03.tsv`로 넘어간다.
5. final model lineage가 궁금하면 `final_lineage_preservation_manifest_2026-06-22_0253.tsv`와 `migration_readiness.md`를 함께 본다.

## 남은 한계

이 로그북은 실패의 원문 출력과 전체 raw data를 재배포하지 않는다. 일부 로그에는 prompt와 generated output이 포함되어 있지만, 모델 가중치, optimizer state, packed tensor, 원문 corpus는 없다. 따라서 이 문서는 “무엇을 왜 바꿨는지”를 증명하는 운영 기록이며, 동일 checkpoint 재실행이나 byte-level data replay를 보장하는 백업은 아니다.
