# make_llm Migration Readiness

작성일: 2026-06-23

이 문서는 `/DATA/castle/projects/make_llm` 작업공간을 나중에 그대로 재현하기 위해 남기는 공개용 마이그레이션 정리다. 기존 공개 저장소 `orqan137/K-Policy-LLM`에는 최신 보고서, 모델 설명, 평가 요약, 주요 설정과 스크립트가 이미 반영되어 있으므로, 여기서는 공개 저장소에 없던 폐기 전 재현 정보, 데이터 재다운로드 목록, 전처리와 패키징 방식, 작은 manifest만 보강한다.

원시 데이터, 정제 JSONL 원문, packed tensor, checkpoint weight는 이 저장소에 포함하지 않는다. 다만 모델 파일이 필요 없고 계보 증명과 절차 재현이 목적이라는 기준에 맞춰, 코드, 설정, 노트, 작은 manifest, 실행 로그, 학습/eval summary를 별도 비모델 스냅샷으로 보강했다.

## 기준 상태

| 항목 | 값 |
| --- | --- |
| 공개 저장소 기준 | `orqan137/K-Policy-LLM`, `main` |
| 확인한 공개 저장소 commit | `dd85b6a33fe1db3105f0a34a0f62ea01a44a33a6` |
| 원 작업공간 | `/DATA/castle/projects/make_llm` |
| canonical Python env | `/DATA/castle/envs/make_llm/.venv` |
| 폐기 전 snapshot | `results/archive_readiness/repro_disposal_snapshot_2026-06-22_025543` |
| 최종 계보 manifest | `results/archive_readiness/final_lineage_preservation_manifest_2026-06-22_0253.tsv` |
| 비모델 재현 스냅샷 | `reproducibility/make_llm_nonmodel_snapshot_2026-06-23_0125` |

## 공개 저장소에 이미 있는 것

현재 공개 저장소는 최종 보고서와 v0.0.9 중심 산출물 설명을 담고 있다.

| 영역 | 공개 저장소 포함 상태 |
| --- | --- |
| 프로젝트 개요와 모델 구조 | 포함 |
| 사전학습, 사후학습, 평가 요약 | 포함 |
| v0.0.1-v0.0.8 개발 이력 | 포함 |
| 최종 보고서와 그림 | 포함 |
| 공개 벤치마크와 내부 평가 요약 CSV | 포함 |
| 주요 model/train/eval config | 포함 |
| 주요 train/eval/export/inference script | 포함 |
| tokenizer model/vocab 및 export metadata | 포함 |

이번 보강의 핵심은 위 항목을 반복하는 것이 아니라, 대용량 `make_llm` 폴더를 지우거나 옮기기 전에 무엇을 다시 받을 수 있고 무엇을 별도 백업해야 하는지 구분하는 것이다.

## 재현 수준

| 수준 | 필요한 것 | GitHub 포함 여부 | 설명 |
| --- | --- | --- | --- |
| 보고서 재현 | 공개 repo 문서, 결과표, 그림, 선택된 config/script | 포함 | 최종 보고서와 공개 설명을 재검토하는 수준 |
| 절차 재현 | 공개 repo + 이 문서의 데이터 재다운로드 목록 + 비모델 스냅샷 | 포함 | 원천 데이터를 다시 받아 전처리와 패키징을 재실행하는 경로를 확인하는 수준 |
| inference 재현 | 위 항목 + 최종 DPO checkpoint 약 2.3 GiB | 제외 | 모델 weight는 GitHub가 아니라 별도 release/storage 대상 |
| 학습 재개 | 최종 계보 checkpoint, optimizer state, posttrain/CPT pack | 제외 | 대용량이므로 GitHub push 대상이 아님 |
| exact pretraining replay | raw/extracted/clean corpus + 31.21B token pretrain pack + 모든 checkpoint | 제외 | 현재 `make_llm` 전체 2.8 TiB 중 대부분을 차지함 |

## 데이터 재다운로드 목록

아래 표는 원문을 포함하지 않고, 나중에 다시 받을 때 확인해야 할 데이터 계열만 정리한 것이다. 일부 데이터는 라이선스, 접근 권한, 다운로드 시점, API key에 따라 재현 가능성이 달라질 수 있다.

| 그룹 | 다시 받을 이름 또는 단서 | 로컬 관측 위치/크기 | 사용 의도 | 재수집 메모 |
| --- | --- | --- | --- | --- |
| AIHub 022 | 법률안 검토 보고서 요약 데이터 | `data/00_raw_zips/022`, `data/01_extracted/022` | 법률안 검토 원문은 pretrain, summary는 SFT/eval 후보 | source `.txt`와 label/sublabel을 분리한다. |
| AIHub 023 | 국회 회의록 기반 지식검색/QA 데이터 | `data/00_raw_zips/023`, `data/01_extracted/023` | 회의록 context는 pretrain, question/answer는 SFT/eval 후보 | NIKL 국회 회의록과 날짜 단위 holdout 겹침을 점검한다. |
| AIHub 030 | 웹데이터 기반 한국어 말뭉치 데이터 | `data/00_raw_zips/030`, `data/01_extracted/030` | 일반 한국어 웹 pretrain | 광고, 메뉴, 반복 문구 제거가 필요하다. |
| AIHub 020 | 주제별 텍스트 일상 대화 데이터 | `data/020.주제별 텍스트 일상 대화 데이터`, 약 257 MiB | 일반 대화 문체 보강 후보 | KAKAO/Facebook 등 source/label zip 구조를 유지한다. |
| AIHub 024 | 공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터 | `data/24.공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터`, 약 193 MiB | 공공 질의응답, instruction 후보 | 공개 가능 범위와 개인정보 필터를 재확인한다. |
| AIHub 029 | 대규모 구매도서 기반 한국어 말뭉치 데이터 | `data/029.대규모 구매도서 기반 한국어 말뭉치 데이터`, 약 17 GiB raw | 장문 한국어 pretrain | label JSON에서 pretrain text를 만들고, SFT 정규화 후보는 별도 분리한다. |
| AIHub 121 | 한국어 성능이 개선된 초거대AI 언어모델 개발 및 데이터 | `data/00_raw_external/121...`, raw 약 17 GiB, clean 약 53 GiB | pretrain, SFT, preference, RL prompt 후보 | 말뭉치, RAG, RLHF 데이터를 목적별로 분리한다. 영어 external은 cap 또는 제외 정책이 필요하다. |
| NIKL newspaper | NIKL_NEWSPAPER 2020-2024 및 v2.0 JSON | `data/00_raw_zips/NIKL_NEWSPAPER*`, extracted 약 32 GiB | tokenizer/pretrain | 2026-05-14 초기 manifest에는 v2.0 placeholder 기록이 있었으므로 재수집 시 zip 무결성을 다시 검증한다. |
| NIKL KParlty | `NIKL_KParlty_2021_v1.1_JSON.zip` | raw 약 317 MiB, extracted 약 2.2 GiB | 국회 회의록 pretrain | 023과 겹치는 날짜를 평가 holdout에서 조심한다. |
| NIKL SBSC/SC | `NIKL_SBSC_2023_v1.0.zip`, `NIKL_SC_v.1.0_JSON.zip` | raw 약 128 MiB, extracted 포함 | 국회 요약/분석, SFT/eval 후보 | 회의록 요약 자료로 023과 중복 가능성을 점검한다. |
| Hugging Face FineWeb2 | `HuggingFaceFW/fineweb-2` Korean/Hangul subset | `data/00_raw_external/huggingface/fineweb2_kor_hang_subset`, HF area 약 72 GiB | 한국어 일반 웹, policy keyword 보조 | 정책 keyword group은 내부 분류명이며 별도 공식 정치 데이터가 아니다. |
| Hugging Face Maywell | `maywell/koVast`, `maywell/korean_textbooks`, `maywell/ko_Ultrafeedback_binarized`, `maywell/ko_hh-rlhf-20k_filtered`, `maywell/ko_wikidata_QA`, `maywell/gpt4_evol_1.3k`, `maywell/ko-gpt3_14k`, `maywell/ko_youtube_transcription_sample` | clean 약 27 GiB | pretrain, SFT, preference 후보 | MMLU leakage 위험 config는 제외하고, 명시 라이선스가 없는 것은 `license_review_required`로 둔다. |
| Hugging Face Nemotron | NVIDIA Nemotron Personas Korea 계열 | `data/02_clean/nemotron_personas_korea`, 약 4 GiB | 제한적 pretrain 보강 | 합성 persona 비율이 과해지지 않게 낮은 비율로 제한한다. |
| 선거/정책 PDF와 통계 ZIP | 중앙선관위 선거총람, 투표율 분석, 정당정책/공약 모음집, 당선인 공약집 등 | `data/00_raw_external/raw_pdf`, 약 367 MiB | 선거공약, 정당정책, 표/수치 QA, CPT/SFT/eval | PDF/OCR noise가 있으므로 OpenDataLoader 재추출과 수동 검토 manifest를 함께 본다. |
| 정부 정책 RSS | `https://www.korea.kr/rss/*.xml` 16개 feed snapshot | `korea_policy_rss/2026-05-15_054036`, 762 records | 정책 보도 문체 보강 | RSS는 시점 의존 데이터다. 재수집 시 날짜가 달라진다. |
| 법령 open API seed | law.go.kr 계열 API seed | `law_open_api_seed`, 2026-05-15에는 API key 없음으로 skipped | 법령 seed 후보 | `LAW_OPEN_API_OC`, `LAW_GO_KR_OC`, `LAW_API_OC` 중 하나가 필요하다. |
| 법전 PDF | 헌법, 변호사시험 법전, 정치관계법규집, 지방의회 법령집 등 15개 PDF | `data/법전`, 약 295 MiB | CPT, 법률 SFT/eval | 원 PDF 출처와 공개 가능 범위 확인 후 별도 보존한다. |
| 법률/전문분야 ZIP | `Training/Validation` 아래 판례, 의안, 법령제개정, 자치법규, 행정규칙, 특허, 논문 등 | Training 약 13 GiB, Validation 약 0.95 GiB | 법률·정책 CPT/SFT 후보 | 특허/논문은 현재 목표와 직접성이 낮아 우선순위를 낮췄다. |
| 추가 한국어 대화 | `08.한국어대화` | 약 7.1 MiB | 소규모 한국어 대화 보강 후보 | v0.0.8 added Korean source 후보로만 낮은 비율 사용한다. |

## 전처리와 패키징 방식

| 단계 | 핵심 방식 | 남겨야 할 작은 증거 |
| --- | --- | --- |
| raw archive audit | zip 무결성, member 수, JSON/PDF 여부, sample path 기록 | `nikl_raw_archive_manifest_2026-05-14_1228.csv`, raw archive manifest |
| 022/023/030 extraction | AIHub source/label zip을 풀어 dataset별 구조 유지 | extraction manifest, `build_stage02_text.py` 계열 script |
| NIKL extraction | newspaper, KParlty, SBSC/SC를 별도 source family로 보존 | NIKL extraction manifest, source overlap audit |
| AIHub 121 staging | pretrain, RAG, SFT, preference, RL prompt를 분리 | `prepare_121_korean_llm_data.py` manifest와 validation summary |
| Maywell staging | dataset별 primary use를 pretrain/SFT/preference로 나누고 leakage 위험 config 제외 | `prepare_maywell_korean_datasets.py` manifest |
| 029 staging | label JSON 기반 pretrain text, 전화번호/RRN/짧은 문단/중복 제거 | `prepare_029_purchased_books.py` manifest |
| 선거 PDF 추출 | raw PDF/ZIP를 OpenDataLoader 및 OCR 보조로 재추출 | election raw PDF manifest, document summary |
| clean filtering | replacement char, mojibake, control char, email/RRN/phone, low diversity, exact duplicate 제거 | clean manifest, validation summary |
| tokenizer | SentencePiece BPE 80K, byte fallback, identity normalization, domain/user symbols | tokenizer model/vocab, tokenizer manifest, SHA256 |
| pretrain packing | map-reduce ratio pack, seq_len 4096, source group ratio, exact dedup, safety filter | pretrain manifest와 source/token ratio 요약 |
| CPT packing | lawbook, OpenDataLoader policy, synthetic policy, raw policy를 seq_len 2048로 pack 후 shuffle append | CPT manifest |
| SFT/DPO packing | 문서 구조화, 법률안 해설, 정책 비교, 근거 부족 고지, numeric/table, short direct answer를 분리 | posttrain manifest와 quality audit |
| evaluation | public MCQ와 internal target generation health를 분리 | public benchmark CSV, target eval summary |

## v0.0.9 최종 계보

최종 보고서 계보는 `v0.0.9 15B base -> CPT -> SFT -> DPO`다. `GRPO numeric`은 후보 데이터와 후속 실험 항목으로만 남았고 최종 성능 근거인 실행 계보에는 포함되지 않는다.

| 역할 | 로컬 기준 경로 |
| --- | --- |
| base checkpoint | `results/02_training_runs/v0_0_9_15b/checkpoint` |
| CPT checkpoint | `results/02_training_runs/pretrain_1p2b_v0_0_9_targeted_clean_cpt_initweights_2026-06-15_160758/checkpoint_final` |
| SFT checkpoint | `results/02_training_runs/v0_0_9_15b_v17_cpt_sft_full1ep_2026-06-15_164003/checkpoint_best_eval_step_00097862` |
| DPO/final checkpoint | `results/02_training_runs/v0_0_9_15b_v17_cpt_sft_dpo_full1ep_2026-06-16_054138/checkpoint_final` |
| posttrain pack | `data/05_datasets/posttrain/v009_general_policy_sft_mega_v17_refusal_phrase_cleanup_2026-06-15_1630` |
| CPT dataset | `data/05_datasets/cpt/v0_0_9_targeted_clean_cpt_80k_2026-06-15_0134/combined_2048_shuffle` |
| final target eval | `results/03_evals/target_posttrain_tasks/v0_0_9_dpo_target_eval_v009_15b_cpt_sft_dpo_v17_full1ep_2026-06-15_1607` |

확인된 checksum은 다음과 같다.

| 대상 | SHA256 |
| --- | --- |
| base 15B `model.safetensors` | `099539f8992a233215819352fceed91d3651004a140c57869011f538abc28692` |
| SFT best `model.safetensors` | `6d14c72c9b6a4f5db61b4d3b03b662b2350a6d880705fcdfa27e4d8dd3a08f4f` |
| final DPO `model.safetensors` | `bc95a3a7c6a97d1c53c22a64aba9aac9995116e93da8ea8a9f63c9dcc7da31b4` |
| v0.0.9 80K `tokenizer.model` | `313f809870a4e0edb688a5de36e985a3d1e1a688b9b8bb385e600aca5a12b297` |

## 작은 보존 파일

이번 마이그레이션 보강에서 공개 repo에 넣을 수 있는 작은 파일은 두 층으로 남겼다. 첫째, 빠르게 볼 수 있는 핵심 manifest는 `manifests/reproducibility/` 아래에 모았다. 둘째, 모델을 제외한 상세 증거는 `reproducibility/make_llm_nonmodel_snapshot_2026-06-23_0125/` 아래에 보존했다.

| 파일 | 역할 |
| --- | --- |
| `final_lineage_preservation_manifest_2026-06-22_0253.tsv` | 최종 계보와 보존 우선순위 |
| `data_reacquisition_seed_manifest_2026-07-03.tsv` | 원본 데이터 provider, dataset id/name, 재수집 URL 또는 검색 seed, 로컬 증거 경로 |
| `raw_pdf_file_seeds_2026-07-03.tsv` | 선거·정책 PDF/ZIP 원본 파일명 seed |
| `lawbook_file_seeds_2026-07-03.tsv` | 법전/법령 PDF 원본 파일명 seed |
| `repackaging_random_seeds_2026-07-03.tsv` | 재패키징과 학습에 필요한 seed/rule |
| `troubleshooting_case_index_2026-07-03.tsv` | 주요 실패·우회·재시작·repair 사례 색인 |
| `run_log_index_2026-07-03.tsv` | 비모델 스냅샷에 보존된 run log 전체 색인 |
| `work_note_index_2026-07-03.tsv` | 비모델 스냅샷에 보존된 작업 노트 전체 색인 |
| `nikl_raw_archive_manifest_2026-05-14_1228.csv` | NIKL raw zip 목록과 초기 무결성 메모 |
| `make_llm_top_level_sizes_2026-06-22_025543.txt` | make_llm 최상위 용량 |
| `make_llm_data_sizes_depth2_2026-06-22_025543.txt` | data 하위 용량 |
| `external_source_repos_2026-06-22_025543.txt` | 외부 source repo remote와 commit pin |
| `repro_source_files_2026-06-22_025543.tsv` | 작은 config/script/source 파일 목록 |
| `repro_source_files_2026-06-22_025543.sha256` | 작은 config/script/source 파일 checksum |
| `training_run_summary_files_2026-06-22_025543.tsv` | 학습 run 내부 summary/manifest/log 후보 목록 |
| `eval_summary_files_2026-06-22_025543.tsv` | 평가 summary 파일 목록 |

이 파일들은 원문 데이터나 모델 weight를 담지 않는다. 다만 공개 repo와 별도 백업 위치를 대조할 때 어떤 작은 파일이 누락되었는지 빠르게 확인하게 해 준다.

원본 재수집 seed의 읽는 방법은 [Data Reacquisition Seeds](data_reacquisition_seeds.md)에 따로 정리했다. 삭제 후에는 먼저 `data_reacquisition_seed_manifest_2026-07-03.tsv`에서 provider와 dataset id/name을 찾고, 선거·정책 PDF 또는 법전 PDF는 파일명 seed 표를 기준으로 원 출처를 다시 찾는다.

시행착오와 운영 로그를 읽는 방법은 [Troubleshooting Logbook](troubleshooting_logbook.md)에 따로 정리했다. 전체 stdout/stderr 로그는 `run_log_index_2026-07-03.tsv`, 작업 판단 노트는 `work_note_index_2026-07-03.tsv`, 주요 실패 사례는 `troubleshooting_case_index_2026-07-03.tsv`에서 찾는다.

## 비모델 재현 스냅샷

`reproducibility/make_llm_nonmodel_snapshot_2026-06-23_0125/`는 `make_llm` 폴더를 삭제하더라도 모델 파일을 제외한 작업 기록을 검토할 수 있도록 만든 상세 스냅샷이다.

| 경로 | 내용 |
| --- | --- |
| `project/` | `README.md`, `pyproject.toml`, `uv.lock`, `validate_layout.sh`, `configs/`, `scripts/`, `code/`, `plans/`, `notes/` |
| `evidence/data_manifest_files/` | `data/` 아래 manifest, inventory, metadata, schema, checksum 계열 파일 |
| `evidence/run_manifests/` | 실행 launch manifest |
| `evidence/run_logs/` | 학습, 패키징, 평가, memory guard 로그 |
| `evidence/archive_readiness/` | 폐기 전 용량, source file, summary file, lineage 보존 manifest |
| `evidence/analysis/` | final source inventory, posttrain audit 등 분석 산출물 |
| `evidence/00_data_audit/`, `01_data_audits/`, `01_data_preprocessing/` | 데이터 감사와 전처리 검증 결과 |
| `evidence/final_lineage/` | v0.0.9 최종 `base -> CPT -> SFT -> DPO` 계보의 summary/config/eval evidence |
| `evidence/report_audit/` | 보고서 검토 산출물 |
| `MANIFEST.files.txt`, `MANIFEST.sha256` | 스냅샷 파일 목록과 checksum |

생성 직후 검사 결과는 다음과 같다.

| 검사 | 결과 |
| --- | --- |
| 총 크기 | 약 155 MiB |
| 파일 수 | 1,467 |
| 50 MiB 초과 파일 | 없음 |
| 모델/packed data 확장자 | 없음 |
| secret/token 스캔 | 실제 비밀값 없음. llama.cpp 로그의 control-looking token 문자열 1건만 false positive |

이 스냅샷은 `*.safetensors`, `*.pt`, `*.pth`, `*.bin`, `*.gguf`, `*.parquet`, `*.arrow`, `*.npy`, `*.npz`를 제외했다. 따라서 모델 inference, 학습 재개, exact packed tensor byte-level 재생성은 불가능하지만, 계보 증명, 보고서 근거 검토, 데이터 재수집 계획, 전처리/패키징 재실행 경로 확인은 가능하다.

## GitHub에서 제외할 것

다음은 GitHub push 대상이 아니다.

| 제외 항목 | 이유 |
| --- | --- |
| `data/00_raw_*`, `data/01_extracted`, `data/02_clean` | 원문 또는 정제 원문 포함, 용량/라이선스/개인정보 위험 |
| `data/05_datasets/pretrain` | 약 709 GiB, packed tensor |
| `data/05_datasets/posttrain` | 약 60 GiB, 원문성 JSONL과 학습 pack 포함 |
| `results/02_training_runs` | 약 1.7 TiB, checkpoint와 optimizer state 포함 |
| `*.safetensors`, `*.pt`, `*.gguf` | GitHub가 아니라 release/storage 대상 |
| 새로 생기는 대형 운영 로그 | 이번 스냅샷에는 기존 핵심 로그를 포함했지만, 이후 생성되는 50 MiB 이상 로그는 별도 보존 대상 |

## 별도 백업 우선순위

GitHub와 별개로 실제 모델을 다시 띄울 가능성이 있으면 아래 순서로 백업한다. 현재 사용자 기준처럼 모델 파일이 필요 없다면 이 항목들은 필수가 아니라 선택 보존 대상이다.

1. final DPO checkpoint와 tokenizer/config/generation config
2. SFT best checkpoint와 base 15B checkpoint
3. final pipeline summary, launch manifest, final run log, memory guard log
4. final target eval output
5. final posttrain pack과 CPT dataset
6. 필요할 때만 CPT checkpoint, 전체 SFT run dir, pretrain 31.21B pack

## 보고서용 요약 문구

K-Policy-LLM 공개 저장소에는 최종 보고서, 평가 요약, 주요 설정, tokenizer와 참고 스크립트를 포함하였다. 대용량 원시 데이터, 정제 텍스트, packed tensor, checkpoint weight는 라이선스와 용량 문제로 포함하지 않았으며, 대신 데이터 재수집 목록, 전처리 및 패키징 절차, 최종 `CPT -> SFT -> DPO` 계보, checksum, 실행 로그, 코드/설정/노트 스냅샷을 재현 부록으로 남겼다. 따라서 모델 파일이 필요 없다는 기준에서는 `make_llm` 폴더를 삭제해도 보고서 근거와 비모델 계보 증명은 공개 저장소에서 확인 가능하다. 다만 inference, 학습 재개, exact packed tensor byte-level 재생성에는 별도 보관된 checkpoint와 데이터팩이 필요하다.
