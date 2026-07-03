# make_llm v0.0.7 fast resume 실행 기록

작성 시각: 2026-06-05 10:30 UTC

## 목적

v0.0.7 학습을 잠시 중단하고 A6000 활용 효율을 높인 adapted continuation 경로를 준비하였다. 이 작업은 v0.0.8 official from-scratch 학습과 구분한다.

## 중단 상태

2026-06-05 10:23 UTC에 기존 v0.0.7 학습 프로세스를 SIGTERM으로 정상 중지하였다. 마지막 저장 checkpoint는 다음과 같다.

| 항목 | 값 |
|---|---|
| source run | `results/02_training_runs/pretrain_1b_v0_0_7_full_unique_22b_2026-06-02_033203` |
| resume checkpoint | `checkpoint_step_00196608` |
| step | `196,608` |
| optimizer_steps | `24,576` |
| tokens_seen | `805,306,368` |
| created_at_utc | `2026-06-05T09:37:10Z` |

중단 직전 progress는 약 811M tokens 수준이었다. 따라서 마지막 checkpoint 이후의 약 5.8M tokens는 저장되지 않았으며, resume 기준은 805,306,368 tokens이다.

## resume 한계

`checkpoint_step_00196608/training_state.pt`에는 `optimizer`, `scheduler`, `torch_rng_state`, `cuda_rng_state_all`, `python_random_state`, `step`, `optimizer_steps`가 존재한다. 그러나 `data_iterator` 상태는 없다. 따라서 이번 재개는 모델/optimizer/scheduler/RNG를 이어받지만 데이터 cursor까지 정확히 이어받는 official exact resume은 아니다.

이 한계 때문에 새 run prefix는 `pretrain_1b_v0_0_7_full_unique_22b_fast_resume`으로 분리하였다.

## 적용한 효율 설정

| 항목 | 기존 | fast resume |
|---|---:|---:|
| micro_batch_size | 1 | 1 |
| gradient_checkpointing | true | false |
| flash_attention | false | false |
| attention_backend | default | sdpa |
| optimizer | AdamW | AdamW fused |
| TF32 | off | on |
| torch.compile | off | off |
| progress logging | every step | every 10 steps |
| public eval | rolling checkpoint마다 동기 실행 | milestone/final에서만 비동기 실행 |

micro_batch_size는 1로 유지하였다. 과거 checkpoint의 step 기반 token accounting을 흐리지 않기 위한 조치이다. A6000 batch 2 이상은 v0.0.8 from-scratch 설정 후보로 별도 probe한다.

## 추가된 파일

| 종류 | 경로 |
|---|---|
| trainer 수정 | `scripts/train_tiny_pretrain.py` |
| async eval wrapper | `scripts/evaluate_public_benchmarks_and_update_best.py` |
| fast resume config | `configs/03_train/pretrain_1b_v0_0_7_full_unique_22b_fast_resume.yaml` |
| fast resume runner | `scripts/run_pretrain_1b_v0_0_7_fast_resume.sh` |
| guarded launcher | `scripts/launch_pretrain_1b_v0_0_7_fast_resume_guarded.sh` |

## 평가와 checkpoint 정책

복구용 checkpoint는 `checkpoint_step_*`로 저장한다. token milestone은 `3B, 6B, 9B, 12B, 15B, 18B, 21B`에서 별도 보존한다. v0.0.7 데이터팩은 22.17B tokens이므로 24B milestone은 포함하지 않는다.

public eval은 `--eval-public-async-on-save`와 `--eval-public-on-token-milestones-only`를 사용한다. 따라서 rolling 복구 checkpoint에서는 평가를 돌리지 않고, milestone 및 final checkpoint에서만 RTX 평가 프로세스를 별도 실행한다. async evaluator는 평가가 끝나면 `checkpoint_best_public_macro`를 갱신한다.

## 다음 검증

1. trainer와 async eval wrapper 문법 검사를 수행한다.
2. A6000에서 짧은 `--skip-save` smoke resume을 수행하여 SDPA, fused AdamW, gradient checkpointing off 설정이 실제로 동작하는지 확인한다.
3. smoke가 통과하면 memory guard launcher로 장기 resume을 시작한다.

## 2026-06-05 10:30 UTC smoke 결과

저장 없이 `checkpoint_step_00196608`에서 8 micro-step resume smoke를 수행하였다. 결과는 통과하였다.

| 항목 | 값 |
|---|---|
| run_id | `pretrain_1b_v0_0_7_full_unique_22b_fast_resume_resume_2026-06-05_103011` |
| 저장 여부 | `--skip-save`, checkpoint 저장 없음 |
| attention_backend_actual | `sdpa` |
| optimizer_fused_actual | `true` |
| gradient_checkpointing | `false` |
| allow_tf32 | `true` |
| peak_gpu_memory_mb | `20,403` |
| data_iterator_state_loaded | `false` |

`data_iterator_state_loaded=false`는 예상된 결과이다. source checkpoint가 old format이라 data iterator가 없기 때문이다.

## 2026-06-05 10:31 UTC torch.compile probe 결과

저장 없이 `torch_compile=true`, `torch_compile_mode=reduce-overhead` probe를 수행하였다. 첫 progress까지 약 51초가 걸렸고, 두 번째 backward에서 CUDAGraph overwrite 오류가 발생하였다.

오류 요지는 다음과 같다.

```text
RuntimeError: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run
```

따라서 v0.0.7 fast resume 장기 실행에는 `torch.compile`을 적용하지 않는다. v0.0.8에서 compile을 다시 검토하려면 `torch.compiler.cudagraph_mark_step_begin()` 적용 또는 CUDAGraph 비활성 compile 모드를 별도 검증해야 한다.

## 2026-06-05 10:52 UTC batch3 장기 실행

사용자 지시에 따라 batch3 설정으로 장기 실행을 시작하였다. 실행은 memory guard로 감싸고 detached process group으로 띄웠으므로 터미널을 닫아도 계속 실행된다.

| 항목 | 값 |
|---|---|
| run_id | `pretrain_1b_v0_0_7_full_unique_22b_fast_resume_b3_resume_2026-06-05_105223` |
| launcher pid | `2628081` |
| train python pid | `2628113` |
| config | `configs/03_train/pretrain_1b_v0_0_7_full_unique_22b_fast_resume_b3.yaml` |
| resume_from | `results/02_training_runs/pretrain_1b_v0_0_7_full_unique_22b_2026-06-02_033203/checkpoint_step_00196608` |
| run log | `results/02_training_runs/logs/pretrain_1b_v0_0_7_fast_resume_launcher_2026-06-05_105204.log` |
| memory guard log | `results/02_training_runs/logs/pretrain_1b_v0_0_7_fast_resume_memory_guard_2026-06-05_105204.log` |
| pid/meta | `results/02_training_runs/pids/pretrain_1b_v0_0_7_fast_resume_2026-06-05_105204.json` |
| stop_after_seconds | 없음 |

batch3 설정은 `micro_batch_size=3`, `gradient_accumulation_steps=3`이다. 기존 v0.0.7의 update 단위 8 sequences보다 12.5% 큰 9 sequences/update이다. 이 실행은 v0.0.7 adapted continuation이며 official exact data-cursor resume은 아니다.

## 2026-06-05 10:55 UTC 하드웨어 상태

초기 3분 추적 결과 하드웨어 이상은 확인되지 않았다.

| 항목 | 값 |
|---|---|
| A6000 온도 | 약 76 C |
| A6000 전력 | 약 280 W / 300 W limit |
| A6000 utilization | 100% |
| A6000 VRAM | 약 45.1-48.5 GiB 사용 |
| thermal slowdown | `Not Active` |
| hardware slowdown | `Not Active` |
| SW power cap | `Active` |
| dmesg GPU/Xid error | 확인된 항목 없음 |
| MemAvailable | 약 188-195 GiB |
| memory guard threshold | 96 GiB |

`SW Power Cap Active`는 300W 전력 제한 안에서 학습 중이라는 의미이며, 과열 또는 하드웨어 오류로 보지 않는다.

## 2026-06-05 10:55 UTC 초기 속도

초기 progress 기준 처리량은 약 3.55K tokens/s이다. 기존 v0.0.7 장기 평균 약 2.86K tokens/s 대비 약 24% 빨라졌다.

| 구간 | tokens/s |
|---|---:|
| 기존 v0.0.7 장기 평균 | 약 2,864 |
| batch3 fast resume 초기 | 약 3,550 |

다만 이 속도도 24B급 from-scratch official 학습에는 여전히 느리다. v0.0.8 official은 DDP/FSDP 또는 더 큰 구조 변경 없이는 일정 압박이 크다.

## 2026-06-06 16:24 UTC 재시작 run 상태 점검

2026-06-06 14:06 UTC에 `checkpoint_step_00221130`에서 재시작한 batch3 run이 정상 실행 중이다.

| 항목 | 값 |
|---|---|
| launcher pid | `2749858` |
| train python pid | `2749883` |
| run_id | `pretrain_1b_v0_0_7_full_unique_22b_fast_resume_b3_resume_2026-06-06_140704` |
| resume_from | `pretrain_1b_v0_0_7_full_unique_22b_fast_resume_b3_resume_2026-06-05_105223/checkpoint_step_00221130` |
| latest logged step | `223480` |
| latest tokens_seen | `1,135,509,504` |
| latest loss / ppl | `1.7901` / `5.9902` |
| recent throughput | 약 `3,530-3,539 tok/s` |
| A6000 VRAM / util | 약 `45.1GiB`, `100%` |
| A6000 temp / power | 약 `76 C`, `263 W / 300 W` |
| MemAvailable | 약 `190 GiB` |
| memory guard threshold | `96 GiB` |

이전 run은 재시작 전 `step=224750`, `tokens_seen=1,151,115,264`까지 progress를 남겼고, 마지막 저장 checkpoint는 `step=221130`이었다. 현재 run은 이전 최고 진행점까지 약 `1,270` step, 약 `15.6M` token 남았으며 현재 속도 기준 약 `1.23`시간 뒤 따라잡는다.

다음 rolling checkpoint는 `step=229320`이며 현재 `step=223480` 기준 약 `5,840` step, 약 `71.8M` token 남았다. 현재 속도 기준 다음 checkpoint까지 약 `5.65`시간이다.
