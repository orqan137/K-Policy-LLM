# make_llm FineWeb2 Korean 부분 수급 기록

작성 시각: 2026-06-06 13:41 UTC

## 목적

v0.0.8 official 후보는 한국어 정치 도메인 특화 LLM을 목표로 한다. 기존 v0.0.8 estimate는 dedup 후 약 16.7B tokens였고, 영어 비율이 약 26%였다. FineWeb2 Korean을 일부 추가하여 영어 fill을 줄이고 한국어 중심 24B-25B training-token schedule을 구성할 수 있는지 검토한다.

## 결정

FineWeb2 Korean `kor_Hang` 전체 train split은 약 98.5GiB, 25개 parquet 파일이다. 전체를 바로 받지 않고, 먼저 2개 shard만 내려받아 실제 프로젝트 토크나이저 기준 token 수와 품질, 기존 corpus와 중복 가능성을 추정한다.

| 항목 | 값 |
|---|---:|
| 원천 | `HuggingFaceFW/fineweb-2` |
| subset | `data/kor_Hang/train` |
| 전체 train 파일 수 | 25 |
| 전체 train 크기 | 약 98.5GiB |
| 이번 probe 파일 수 | 2 |
| 이번 probe 예상 크기 | 약 9.0GiB |
| test split | 받지 않음 |

## 최종 목표 비율 초안

25B pack 기준으로 FineWeb2 Korean은 전체를 쓰지 않고 약 9.5B-10.5B tokens만 균형 표본으로 사용하는 방향을 검토한다.

| 구성 | 권장 토큰 |
|---|---:|
| 로컬 일반 한국어 | 10.5B-11.2B |
| FineWeb2 Korean 표본 | 9.5B-10.5B |
| 영어 보조 | 2.5B-3.0B |
| 합성/persona/textbook | 1.0B-1.5B |
| 정치·법률·정책 원문/replay | 0.4B-0.8B |

## 실행 원칙

- 다운로드, 로그, manifest는 `/DATA/castle/projects/make_llm` 아래에만 둔다.
- Hugging Face 다운로드는 `max_workers=1`로 제한한다.
- 테스트 split은 pretrain 후보로 받지 않는다.
- 2-shard probe 이후 실제 token 수를 측정한 뒤 추가 shard 수를 결정한다.
- 기존 corpus와 exact hash 및 near-dedup 검토 없이 official pack에 바로 넣지 않는다.
## 2026-06-06 14:13 UTC 10-shard 확장 수급 계획

현재 FineWeb2 Korean Hang은 train shard 2개만 내려받은 상태이다.

- local dir: `data/00_raw_external/huggingface/fineweb2_kor_hang_subset`
- 보유 shard:
  - `data/kor_Hang/train/000_00000.parquet`
  - `data/kor_Hang/train/000_00001.parquet`
- 현재 크기: 약 9.1G

사용자 지시에 따라 약 10개 shard까지 확장한다. 각 shard는 약 4.84GB이므로 10개는 원본 parquet 기준 약 48.4GB이다. 이미 받은 2개를 제외하면 추가 다운로드는 약 38.8GB이다.

운영 기준은 다음과 같다.

- 기존 2개 shard를 덮어쓰지 않고 `snapshot_download` 재호출로 누락 shard만 받는다.
- HF download helper는 `max_workers=1`로 유지한다.
- `memory_guard`, `nice`, `ionice`를 적용한다.
- 출력은 모두 `/DATA/castle/projects/make_llm` 아래에 둔다.
- 다운로드 후 tokenizer 기준 token estimate를 별도로 산출하여 v0.0.8 pretrain pack에서 몇 shard까지 쓸지 결정한다.
- 10개 shard를 모두 학습에 넣는다고 확정하지 않는다. 비율이 넘치면 6개 또는 7개 일부만 사용하는 sampling/cap 정책을 manifest에 기록한다.

실행 예정 경로:

- log: `results/run_logs/download_fineweb2_kor_hang_10shards_2026-06-06_141350.log`
- pid/meta: `results/run_pids/download_fineweb2_kor_hang_10shards_2026-06-06_141350.json`
- manifest: `results/run_manifests/download_fineweb2_kor_hang_10shards_2026-06-06_141350.json`

