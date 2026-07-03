# make_llm opendataloader-pdf 재추출 계획

작성 시각: 2026-06-13 13:33 UTC

## 목적

기존 election-policy raw bucket은 PDF OCR/인코딩 노이즈가 높아 그대로 CPT에 넣기 어렵다고 판단하였다. 그러나 원천데이터를 다시 읽으면 정상 한글 본문과 공약·총람 서술을 더 복구할 수 있으므로 `opendataloader-pdf`로 재추출을 수행한다.

이번 재추출의 목적은 noisy raw bucket을 통째로 복원하는 것이 아니다. 원천 PDF를 다시 읽어 정상 한글 서술형 chunk만 선별하고, 깨진 표·수치 영역은 XLSX/HWP/OCR 후보로 분리하기 위함이다.

## 실행 조건

| 항목 | 값 |
|---|---|
| 작업 루트 | `/DATA/castle/projects/make_llm` |
| 원천 PDF | `/DATA/castle/projects/make_llm/data/00_raw_external/raw_pdf/*.pdf` |
| 출력 위치 | `/DATA/castle/projects/make_llm/data/01_extracted/external/election_raw_pdf_opendataloader_*` |
| 도구 소스 | `/DATA/castle/projects/make_llm/source/opendataloader-pdf` |
| Python 패키지 | `/DATA/castle/envs/make_llm/.venv` 내부 `opendataloader-pdf==2.4.7` |
| Java | `/DATA/castle/common/cache/temurin_jdk21/extracted/jdk-21.0.10+7` |
| CPU thread | 4 |
| GPU 사용 | 없음 |
| host RAM 상태 | `MemAvailable` 약 190GiB |
| 기존 GPU0 학습 | 건드리지 않음 |

## 사전 스모크

`제5회 지방선거 투표율분석.pdf`의 11, 51, 101쪽을 스모크하였다.

- 11쪽 정상 본문은 Markdown 구조로 추출되었다.
- 51, 101쪽 표 영역은 `glyph can not be mapped to Unicode` 경고가 대량 발생하였다.
- `opendataloader-pdf`도 깨진 PDF 문자 매핑을 완전히 복구하지는 못하였다.
- 따라서 표 수치 데이터는 PDF 텍스트가 아니라 XLSX/HWP/OCR 경로로 따로 다룬다.

## 후속 판단 기준

재추출 결과에서 다음 조건을 통과한 row만 post-training CPT 후보로 삼는다.

- 한글 본문이 충분할 것
- PDF glyph mapping 실패, `(cid:...)`, 대체문자, 비정상 CJK 문자열이 낮을 것
- 개인정보 의심 패턴이 없을 것
- 기존 post-training eval/SFT/DPO row와 exact text duplicate가 없을 것
- 표 수치만 나열된 chunk는 CPT 본문으로 넣지 말고 numeric/eval 또는 OCR 후보로 분리할 것

## 실행 결과

| 항목 | 값 |
|---|---:|
| 추출 산출물 | `/DATA/castle/projects/make_llm/data/01_extracted/external/election_raw_pdf_opendataloader_2026-06-13_1333` |
| 추출 PDF 수 | 18 |
| 실패 PDF 수 | 0 |
| 추출 산출물 크기 | 약 1.1GB |
| posttrain pack | `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v0_0_9_posttrain_clean_cpt_policy_opendataloader_rescue_2026-06-13_135300` |
| 추가 bucket | `cpt_policy_opendataloader_clean/` |
| 추가 train | 1,967 |
| 추가 val | 202 |
| 추가 total | 2,169 |
| validation | pass |
| tokenizer smoke | pass |
| max tokens | 1,824 |
| 4,096 초과 | 0 |

ODL 재추출 결과는 기존 `cpt_policy_raw_clean` 51건보다 훨씬 많은 정상 한글 서술 chunk를 복구하였다. 특히 공약집, 정당정책 모음집, 당선인 공약집, 제22대 국회의원선거 총람에서 유의미한 CPT 후보가 많이 나왔다.

| 원천 PDF | 복구 chunk |
|---|---:|
| `5회지선_정책정당 공약모음집.pdf` | 293 |
| `제6회 지방선거 당선인 선거공약 모음집(최종).pdf` | 280 |
| `제7회지선_당선인공약집_최종 파일.pdf` | 273 |
| `5회지선_당선자공약_본문_인쇄용.pdf` | 258 |
| `제8회_전국동시지방선거_당선인공약집.pdf` | 244 |
| `대통령선거__정당·후보자_정책공약_모음집(제15대~제21대).pdf` | 205 |
| `제6회 지선_정당_정책공약모음집_최종.pdf` | 202 |
| `제22대_국회의원선거_총람.pdf` | 199 |
| `제22대_국회의원선거_정당정책_모음집.pdf` | 112 |
| 그 외 투표율 분석·백서 PDF | 103 |

## 판단

사용자 지적대로 원천데이터 재추출을 통해 일부 자료를 살릴 수 있었다. 따라서 기존 표현은 “election-policy raw bucket은 OCR/인코딩 노이즈가 높아 제외하였다”가 아니라 다음처럼 고친다.

> election-policy PDF 원천은 `opendataloader-pdf`로 재추출하였다. 깨진 표 수치 영역과 목차·이미지 placeholder·반복어·비정상 인코딩 chunk는 제외하고, 정상 한글 서술형 chunk만 `cpt_policy_opendataloader_clean`으로 CPT 후보에 추가하였다.

다만 제5회·제6회 투표율 분석의 일부 표 페이지는 ODL에서도 `glyph can not be mapped to Unicode` 경고가 발생하였다. 이 영역은 PDF 텍스트 추출기로 복구하는 대상이 아니라 XLSX/HWP/OCR 경로로 분리해야 한다.

## 검증 파일

| 파일 | 내용 |
|---|---|
| `/DATA/castle/projects/make_llm/data/01_extracted/external/election_raw_pdf_opendataloader_2026-06-13_1333/manifest.json` | 18개 PDF 재추출 manifest |
| `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v0_0_9_posttrain_clean_cpt_policy_opendataloader_rescue_2026-06-13_135300/opendataloader_policy_rescue_report.json` | 복구 chunk 수, source별 분포, validation |
| `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v0_0_9_posttrain_clean_cpt_policy_opendataloader_rescue_2026-06-13_135300/opendataloader_policy_rescue_validation.json` | 추가 CPT bucket validation |
| `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v0_0_9_posttrain_clean_cpt_policy_opendataloader_rescue_2026-06-13_135300/tokenizer_smoke_report.json` | SFT/DPO/GRPO tokenizer smoke |
