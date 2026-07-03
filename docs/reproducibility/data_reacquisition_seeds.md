# Data Reacquisition Seeds

작성일: 2026-07-03

이 문서는 `make_llm`의 원본 데이터와 packed data를 지운 뒤에도 다시 찾을 수 있도록 남기는 공개용 seed 색인이다. 원문 데이터, 정제 JSONL, packed tensor, 모델 checkpoint는 포함하지 않는다.

가장 중요한 기계 판독용 표는 다음 세 파일이다.

| 파일 | 역할 |
| --- | --- |
| `manifests/reproducibility/data_reacquisition_seed_manifest_2026-07-03.tsv` | provider, dataset id/name, 재수집 URL 또는 검색 seed, 로컬 증거 경로 |
| `manifests/reproducibility/raw_pdf_file_seeds_2026-07-03.tsv` | 선거·정책 PDF/ZIP 원본 파일명 seed |
| `manifests/reproducibility/lawbook_file_seeds_2026-07-03.tsv` | 법전/법령 PDF 원본 파일명 seed |
| `manifests/reproducibility/repackaging_random_seeds_2026-07-03.tsv` | 재패키징과 학습에 필요한 seed/rule |

## 사용 순서

1. `data_reacquisition_seed_manifest_2026-07-03.tsv`에서 source group을 찾는다.
2. `access_seed_or_url`의 provider URL, dataset id, 정확한 파일명 또는 검색어로 원본을 다시 받는다.
3. `local_evidence_in_repo`의 manifest, script, note를 열어 당시 변환 방식과 제외 규칙을 확인한다.
4. 재패키징 단계에서는 `repackaging_random_seeds_2026-07-03.tsv`와 final lineage manifest를 함께 본다.
5. 새로 받은 데이터의 license, 개인정보, benchmark leakage 위험은 다시 검토한다.

## 삭제 후 남는 것과 남지 않는 것

남는 것:

- 원본 데이터 provider와 dataset id/name
- 선거·정책 PDF/ZIP와 법전 PDF의 정확한 파일명
- Hugging Face repo id, split/config, revision seed
- `korea.kr` RSS feed id와 URL
- `law.go.kr` API endpoint와 필요한 env var 이름
- 전처리/패키징 script, config, manifest, 실행 로그
- final `base -> CPT -> SFT -> DPO` 계보 evidence

남지 않는 것:

- 원문 데이터 본문
- 정제 JSONL 본문
- packed tensor
- 모델 가중치와 optimizer state
- API key나 gated dataset 승인 상태

## 주의

이 seed 색인은 2026-07-03 현재 로컬 작업 기록에서 추출한 재수집 지도다. 외부 provider의 파일명, 접근 정책, 라이선스, gated approval은 바뀔 수 있으므로, 재수집 시점에 다시 확인해야 한다. 특히 AIHub, NIKL, Hugging Face gated dataset, 법령 API는 계정·승인·라이선스 상태에 따라 다운로드 가능성이 달라질 수 있다.
