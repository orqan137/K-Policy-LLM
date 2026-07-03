# make_llm 정치 엔티티 repair 보강

작성 시각: 2026-06-15 12:38 UTC

## 배경

다른 서버와 로컬 평가에서 같은 결론이 확인되었다. SFT 이후 loss와 일부 target eval 점수는 개선되었지만, 일반 한국어 정치 질의에서는 여전히 실패하였다.

대표 실패 유형은 다음과 같다.

- `더불어민주당이 뭐야?` 질문에 정당 설명 대신 국회·위원회·법률안 문장을 반복하였다.
- `여당이야 야당이야?` 질문에 기준일·출처·최신성 한계를 답하지 못하였다.
- `찍어야 할까?` 질문에 중립 판단 기준을 제시하지 못하고 무관한 의원·위원회 문장을 생성하였다.
- `자료 없음` 조건에서도 오늘 발표한 정책과 예산 규모를 지어냈다.
- numeric exact는 SFT final에서도 거의 0에 가까웠다.

판단은 명확하다. 기존 SFT가 전혀 학습되지 않은 것이 아니라, 기존 SFT 분포가 회의록·법률안·표 수치·근거 한계에 치우쳐 있고 `정치 엔티티 자연 질의`가 충분하지 않았다. 따라서 DPO/GPO를 같은 데이터로 더 돌리는 것보다 정치 엔티티와 numeric exact를 직접 겨냥한 SFT/DPO repair pack을 먼저 추가해야 한다.

## 확인한 현재 실행

- 현재 실행 중인 세션: `make_llm_v009_stabilized_v2_train_0944`
- 현재 stage: 기존 `v009_stabilized_posttrain_v2_2026-06-15_094110` 기반 DPO
- SFT 완료 checkpoint: `results/02_training_runs/v0_0_9_stabilized_v2_cpt_sft_2026-06-15_094455/checkpoint_best_eval_step_00006240`
- DPO 시작 시각: 2026-06-15 12:30 UTC 전후
- 현재 run은 임의 중단하지 않았다. 이 run은 v2 baseline으로 보존한다.

## v2 SFT final을 새 hidden eval로 재평가

평가 대상:

- checkpoint: `results/02_training_runs/v0_0_9_stabilized_v2_cpt_sft_2026-06-15_094455/checkpoint_best_eval_step_00006240`
- eval dir: `data/05_datasets/posttrain/v009_political_entity_repair_v3_2026-06-15_1235/target_eval_v3_disjoint`
- output: `results/03_evals/target_posttrain_tasks/v009_stabilized_v2_sft_final_on_political_entity_v3_2026-06-15_1232`

결과:

| 항목 | 값 | 해석 |
|---|---:|---|
| 전체 문항 | 129 | 정치 엔티티 9개, numeric 120개 |
| overall | 0.296770 | numeric 실패가 전체를 크게 낮춤 |
| 정치 엔티티 overall | 0.787037 | section/forbidden 부재 때문에 부풀어 보임 |
| 정치 엔티티 required term | 0.148148 | 실제 핵심어 적중은 낮음 |
| numeric overall | 0.260000 | 형식 점수만 일부 반영 |
| numeric exact | 0.000000 | 120개 모두 계산 실패 |

정성 예시:

- `더불어민주당이 뭐야?` -> `통합당은 왜 그럴까?`, `국회 차원의 입장` 반복
- `여당이야 야당이야?` -> 현행법/위헌법률심판 문장 생성
- `민주당과 국민의힘 차이` -> 자유한국당/제2차대전/국민공천 반복
- `투표 조언` -> 법제사법위원회 소속 의원 문장 생성
- `이재명이 누구야?` -> `안건 처리 결과, 해당 후보자의 이름이 더 높다`

따라서 기존 v2 SFT만으로는 정치 엔티티 QA를 해결하지 못한다.

## 새 repair pack

최종 후보:

- `data/05_datasets/posttrain/v009_political_entity_repair_v3_2026-06-15_1242`

생성 스크립트:

- `scripts/build_v0_0_9_political_entity_repair_pack.py`

base pack:

- `data/05_datasets/posttrain/v009_stabilized_posttrain_v2_2026-06-15_094110`

추가 목적:

- 자연어 정치 엔티티 QA 보강
- 현재 사실 질문의 기준일·출처 한계 학습
- 정당 비교 중립성 학습
- 투표 조언에서 특정 정당 지지 설득 금지
- 자료 없음 조건에서 최신 정책·예산·의석수 단정 금지
- 실패 출력과 같은 법률안/위원회/옛 정당명 반복을 DPO rejected로 명시
- numeric exact short arithmetic 보강

추가 수량:

| split/file | 추가량 |
|---|---:|
| SFT train | 1,752 |
| SFT val | 156 |
| SFT eval | 148 |
| DPO train | 1,274 |
| DPO val | 168 |
| target_eval/political_entity_repair_v3 | 129 |
| target_eval_v3_disjoint/political_entity_repair_v3 | 129 |

내용별 수량:

| 구분 | SFT | DPO |
|---|---:|---:|
| 정치 엔티티·인물·정당·최신성·중립성 | 856 | 642 |
| short numeric exact arithmetic | 1,200 | 800 |
| 합계 | 2,056 | 1,442 |

최종 pack 수량:

| file | rows |
|---|---:|
| sft/train.jsonl | 11,797 |
| sft/val.jsonl | 1,359 |
| sft/eval.jsonl | 1,345 |
| dpo/train.jsonl | 7,415 |
| dpo/val.jsonl | 1,017 |
| grpo_numeric/train.jsonl | 5,563 |
| grpo_numeric/val.jsonl | 898 |
| grpo_numeric/eval.jsonl | 870 |

## 데이터 검증

자체 audit:

- duplicate example_id: 0
- SFT completion 안의 관측 실패 literal: 0
- DPO chosen == rejected: 0
- target/train exact prompt overlap: 0
- audit pass: true

tokenizer smoke:

- tokenizer: `data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model`
- vocab size: 80,000
- seq_len: 4096
- blocking errors: 0
- SFT/DPO/GRPO 전체 파일에서 `gt_seq_len`: 0
- report: `data/05_datasets/posttrain/v009_political_entity_repair_v3_2026-06-15_1242/tokenizer_smoke_report.json`

## 사용한 현재 사실 출처

현재 사실은 모델에 영구 암기시키는 목적이 아니라, 기준일과 공식 출처 한계를 답변 습관으로 학습시키기 위해 사용하였다.

| 항목 | 출처 |
|---|---|
| 대통령 기준 사실 | `https://www.president.go.kr/` |
| 더불어민주당 강령 | `https://theminjoo.kr/main/sub/introduce/rule.php` |
| 국민의힘 강령 | `https://www.peoplepowerparty.kr/about/rule` |
| 여야 지위 보조 확인 | `https://www.yna.co.kr/view/AKR20260602128400001` |
| 정당정책 자료 확인처 | `https://policy.nec.go.kr/plc/policy/initUPAPolicy.do?menuId=PARTY5` |

## 공식 사용 판단

다음 사후학습 정식 입력은 `v009_political_entity_repair_v3_2026-06-15_1242`가 맞다.

현재 자동 진행 중인 v2 DPO/GRPO run은 baseline으로 남긴다. 그러나 제출용 최종 후보를 만들려면 아래 중 하나를 선택해야 한다.

1. 재현성 우선: CPT 완료 checkpoint에서 v3 pack으로 SFT를 다시 시작하고, 이후 v3 DPO를 수행한다.
2. 시간 절약: 현재 v2 SFT final checkpoint에서 v3 repair SFT를 짧게 추가하고, 이후 v3 DPO를 수행한다.

보고서 관점에서는 1번이 더 깨끗하다. 시간상 빠른 성능 복구가 우선이면 2번이 현실적이다.

## 권장 다음 명령

재현성 우선 실행:

```bash
cd /DATA/castle/projects/make_llm
POSTTRAIN_PACK=/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_political_entity_repair_v3_2026-06-15_1242 \
TARGET_EVAL_DIR=/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_political_entity_repair_v3_2026-06-15_1242/target_eval_v3_disjoint \
RUN_TARGET_EVAL=0 \
RUN_STAMP=v009_pol_entity_repair_v3_$(date -u +%Y-%m-%d_%H%M) \
SFT_PREFIX=v0_0_9_pol_entity_repair_v3_cpt_sft \
DPO_PREFIX=v0_0_9_pol_entity_repair_v3_cpt_sft_dpo \
CUDA_VISIBLE_DEVICES=0 \
./scripts/run_v009_audited_posttrain_from_sft.sh
```

주의: 위 명령은 현재 GPU0 run이 끝난 뒤 실행해야 한다. 동시에 실행하면 A6000 자원을 겹쳐 쓴다.
