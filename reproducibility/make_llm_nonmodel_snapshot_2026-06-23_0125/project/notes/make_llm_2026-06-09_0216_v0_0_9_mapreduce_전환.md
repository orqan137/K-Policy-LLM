# make_llm v0.0.9 map-reduce token pack 전환

- 작성 시각: 2026-06-09 02:16 UTC
- 목적: v0.0.9 80k tokenizer 기반 pretrain token pack 생성을 단일 직렬 builder에서 12-worker map-reduce builder로 전환하였다.

## 전환 이유

기존 단일 builder는 Python main thread 1개가 약 99% CPU를 사용하며 약 0.38M token/s 수준으로 진행하였다. 단순 worker 방식은 main process와 IPC 병목 때문에 더 빨라지지 않았다. 이에 source/file 단위 map 단계와 deterministic reduce 단계를 분리하였다.

## 정합성 유지 방식

- map worker는 source-local filtering과 SentencePiece tokenization을 수행한다.
- reduce 단계가 global exact dedup, group token cap, total token cap, shard 생성, manifest accounting을 수행한다.
- exact dedup 기준은 `sha256(remove_all_whitespace(text))`로 유지하였다.
- reduce 순서는 `task_index -> chunk_index -> record order`로 고정하였다.
- pretrain input은 train split만 읽는다.
- sample decode는 남기지 않는다.
- safety filter는 email, RRN, control char, replacement char, mojibake suspect를 drop하도록 유지하였다.

## 추가 파일

- `scripts/build_v0_0_9_mapreduce_pretrain_pack.py`
- `scripts/run_v0_0_9_mapreduce_pack_12w.sh`
- `scripts/launch_v0_0_9_mapreduce_pack_12w_manual_guard.sh`

## smoke 결과

- smoke output: `data/05_datasets/pretrain/v0_0_9_80k_mapreduce12_smoke_100m_2026-06-09_020919`
- smoke log: `results/run_logs/v0_0_9_mapreduce12_smoke_100m_2026-06-09_020919.log`
- target: 100,000,000 raw tokens
- packed tokens: 99,999,744
- map elapsed: 111.135 seconds
- reduce elapsed: 12.678 seconds
- validation: pass
- Korean ratio: 0.92000001
- English ratio: 0.07999999
- domain ratio: 0.17899991
- synthetic/weakly-reviewed ratio: 0.02499998

## full 실행

- full runner: `scripts/run_v0_0_9_mapreduce_pack_12w.sh`
- memory monitor session: `v009_mr_monitor`
- run log: `results/run_logs/v0_0_9_mapreduce_pack_12w_2026-06-09_021422.log`
- guard log: `results/run_logs/v0_0_9_mapreduce_pack_12w_2026-06-09_021422_manual_guard.log`
- monitor log: `results/run_logs/v0_0_9_mapreduce_pack_12w_2026-06-09_021422_tmux_monitor.log`
- output: `data/05_datasets/pretrain/v0_0_9_80k_mapreduce_ratio_fineweb2_15shards_2026-06-09_021422`
- target tokens: 35,500,000,000
- hard validator minimum: 24,000,000,000
- warning threshold: 34,000,000,000
- map workers: 12
- map chunk tokens: 16,777,216
- map cap oversample: 2.0
- FineWeb2 map cap oversample: 2.0

## 기존 단일 builder 처리

- 기존 단일 output: `data/05_datasets/pretrain/v0_0_9_80k_single_ratio_fineweb2_15shards_2026-06-08_092211`
- 기존 단일 builder는 map-reduce full이 정상 시작된 뒤 중단하였다.
- 기존 partial output은 삭제하지 않았다.
- 중단 이유는 같은 v0.0.9 token pack 목적의 중복 CPU 사용을 피하기 위함이다.

## 현재 자원 상태 기록

2026-06-09 02:16 UTC 기준:

- MemAvailable: 약 183 GiB
- `/DATA` available: 약 6.4 TiB
- GPU0: v0.0.8 pretrain 유지 중
- v0.0.9 token pack: map-reduce full 1개만 진행 중
- 단일 v0.0.9 builder: 중단됨

## 다음 확인 사항

1. map 단계 종료 후 `reduce_start`가 로그에 찍히는지 확인한다.
2. reduce 완료 후 `manifest.json`과 `validation_report_only.json`이 생성되는지 확인한다.
3. validation pass 후 H200 전송 manifest가 생성되는지 확인한다.
4. 최종 pack의 `tokens_by_language`, `actual_mix_ratio`, `domain_token_breakdown`, `source_input_paths`를 보고서용 표로 정리한다.

## 2026-06-09 02:39 UTC 병렬화 재조정

초기 full map-reduce는 12 workers, oversample 2.0으로 시작하였다. 동작은 정상이었으나 35.5B packed tokens 생성을 위해 최대 약 71B 후보 토큰을 만들 수 있어 시간이 과도하게 길어질 수 있다고 판단하였다. 이후 16 workers, oversample 1.25로 전환했으나 CPU와 RAM 여유가 충분하여 다시 24 workers, oversample 1.25로 전환하였다.

- 중단한 16-worker partial output: `data/05_datasets/pretrain/v0_0_9_80k_mapreduce_ratio_fineweb2_15shards_2026-06-09_023312_fast16_1p25`
- 현재 24-worker run session: `v009_mr_fast24`
- 현재 24-worker monitor session: `v009_mr_fast24_monitor`
- 현재 24-worker log: `results/run_logs/v0_0_9_mapreduce_fast24_1p25_2026-06-09_023724_fast24_1p25.log`
- 현재 24-worker monitor log: `results/run_logs/v0_0_9_mapreduce_fast24_1p25_2026-06-09_023724_fast24_1p25_monitor.log`
- 현재 24-worker output: `data/05_datasets/pretrain/v0_0_9_80k_mapreduce_ratio_fineweb2_15shards_2026-06-09_023724_fast24_1p25`
- target tokens: 35,500,000,000
- hard validator minimum: 24,000,000,000
- warning threshold: 34,000,000,000
- map workers: 24
- map cap oversample: 1.25
- FineWeb2 map cap oversample: 1.25
- thread env: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`

2026-06-09 02:39 UTC 샘플 기준:

- elapsed: 107.9 seconds
- candidate tokens tokenized: 841,093,725
- candidate speed: 약 7.8M token/s
- tasks seen: 27 / 29
- chunks written: 52
- MemAvailable: 약 178 GiB
- load average: 24.90, 19.67, 14.98

판단: 24-worker run은 CPU tokenization 병목을 더 잘 사용하면서도 host RAM 기준 96 GiB 안전선을 충분히 넘겨 유지하였다. GPU0의 v0.0.8 pretrain은 건드리지 않았다. 더 높은 worker 수는 가능하나 전체 task 수가 29개이고 이미 대부분의 task가 시작되었으므로, 재시작에 따른 이득보다 운영 리스크가 크다고 판단하여 24 workers를 유지한다.
