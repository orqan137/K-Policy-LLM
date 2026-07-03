# Reproducibility Manifests

이 폴더는 `make_llm` 대용량 작업공간을 그대로 올리지 않고도 나중에 재현 범위를 판단할 수 있게 남긴 작은 manifest 모음이다. 원시 데이터, 정제 JSONL 원문, packed tensor, checkpoint weight는 포함하지 않는다.

| 파일 | 내용 |
| --- | --- |
| `final_lineage_preservation_manifest_2026-06-22_0253.tsv` | 최종 v0.0.9 `15B base -> CPT -> SFT -> DPO` 계보와 보존 우선순위 |
| `data_reacquisition_seed_manifest_2026-07-03.tsv` | 원본 데이터 provider, dataset id/name, 재수집 URL 또는 검색 seed, 로컬 증거 경로 |
| `raw_pdf_file_seeds_2026-07-03.tsv` | 선거·정책 PDF/ZIP 원본 파일명 seed |
| `lawbook_file_seeds_2026-07-03.tsv` | 법전/법령 PDF 원본 파일명 seed |
| `repackaging_random_seeds_2026-07-03.tsv` | 재패키징과 학습 재현에 필요한 seed/rule |
| `troubleshooting_case_index_2026-07-03.tsv` | 주요 실패·우회·재시작·repair 사례 색인 |
| `run_log_index_2026-07-03.tsv` | 비모델 스냅샷에 보존된 run log 전체 색인 |
| `work_note_index_2026-07-03.tsv` | 비모델 스냅샷에 보존된 작업 노트 전체 색인 |
| `nikl_raw_archive_manifest_2026-05-14_1228.csv` | NIKL raw archive 초기 목록과 무결성 메모 |
| `make_llm_top_level_sizes_2026-06-22_025543.txt` | 원 `make_llm` 작업공간 최상위 용량 |
| `make_llm_data_sizes_depth2_2026-06-22_025543.txt` | `data/` 하위 용량 |
| `external_source_repos_2026-06-22_025543.txt` | 외부 source repository remote와 commit pin |
| `repro_source_files_2026-06-22_025543.tsv` | 작은 config/script/source 파일 목록 |
| `repro_source_files_2026-06-22_025543.sha256` | 작은 config/script/source 파일 checksum |
| `training_run_summary_files_2026-06-22_025543.tsv` | 학습 run 안의 summary/manifest/log 후보 목록 |
| `eval_summary_files_2026-06-22_025543.tsv` | 평가 summary 파일 목록 |

상세한 읽는 방법은 [migration_readiness.md](../../docs/reproducibility/migration_readiness.md), [data_reacquisition_seeds.md](../../docs/reproducibility/data_reacquisition_seeds.md), [troubleshooting_logbook.md](../../docs/reproducibility/troubleshooting_logbook.md)를 본다.
