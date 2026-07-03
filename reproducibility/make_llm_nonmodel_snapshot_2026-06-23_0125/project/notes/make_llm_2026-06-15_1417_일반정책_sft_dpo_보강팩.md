# make_llm 2026-06-15 1417 일반정책 SFT/DPO 보강팩

## 목표

v0.0.9 계열 14.5B pretraining 및 CPT 이후에도 자연 질의에서 반복, 환각, 무관한 법안/위원회 문구, 단답 실패, 복지·정책 질의 붕괴가 남아 있었다.

이번 작업의 목적은 CPT를 추가로 늘리는 것이 아니라 SFT와 DPO에 답변 습관 보강 데이터를 크게 추가하는 것이었다. 특히 다음 실패를 직접 겨냥하였다.

- 단답으로 답해야 하는 질문을 긴 무관 문장으로 이어 쓰는 문제
- 복지정책 질문에서 `사회보장제도다` 같은 반복으로 무너지는 문제
- 자료가 없는데 최신 복지 예산, 지급액, 대상자를 확정하는 문제
- 표 수치를 보고도 제공된 숫자를 쓰지 않고 임의 예산 문구를 만드는 문제
- 회의록 요약에서 안건/주요 발언/쟁점/결정 여부 구분이 흐려지는 문제
- 투표 조언 질문에서 특정 정당 지지 설득으로 흐를 수 있는 문제

## 최종 후보 팩

- 최종 사용 후보: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_general_policy_sft_dpo_barrage_v11_2026-06-15_1400`
- 빌더: `/DATA/castle/projects/make_llm/scripts/build_v0_0_9_general_policy_sft_dpo_barrage_pack.py`
- 기반 팩: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_political_entity_repair_v3_2026-06-15_1242`
- 토크나이저: `/DATA/castle/projects/make_llm/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model`
- 팩 크기: 약 372M

## 사용 금지 이력

아래 팩은 생성 후 감사에서 문법 또는 반복 위험이 확인되어 최종 후보에서 제외하였다. 파일은 재현성을 위해 보존하였고 각 디렉터리에 `DO_NOT_USE` 표시를 남겼다.

- `v009_general_policy_sft_dpo_barrage_v7_2026-06-15_1320`: 조사 오류와 welfare 비교문 반복 위험
- `v009_general_policy_sft_dpo_barrage_v8_2026-06-15_1330`: 조사 오류가 일부 잔존
- `v009_general_policy_sft_dpo_barrage_v9_2026-06-15_1340`: 회의록/정책 기준 문장 일부 조사 오류 잔존
- `v009_general_policy_sft_dpo_barrage_v10_2026-06-15_1350`: 회의록 chosen에 `기록를`, `시한를` 잔존

## 추가 데이터 구성

| 구분 | 추가 SFT 전체 | 추가 DPO 전체 | 목적 |
|---|---:|---:|---|
| short_direct_answer | 900 | 900 | 수도, 현재 대통령, 자료 없음 여부 같은 단답 질문을 짧게 끝내도록 학습 |
| policy_domain_explanation | 2,880 | 2,880 | 복지·고용·주거·교육·의료·기후·세제·지역개발 질문에서 일반 설명 능력 회복 |
| welfare_program_comparison | 2,200 | 2,200 | 기초연금, 아동수당, 생계급여 등 복지제도 비교 답변 학습 |
| unsupported_claim_refusal | 2,600 | 2,600 | 자료가 없을 때 예산·대상자·시행일을 확정하지 않는 습관 학습 |
| neutral_vote_advice | 1,600 | 1,600 | 특정 정당 지지 설득 대신 판단 기준을 제시하도록 학습 |
| numeric_budget_arithmetic | 4,200 | 4,200 | 표 수치 차이 계산, 단위 유지, 임의 예산문구 방지 |
| meeting_minutes_summary | 2,400 | 2,400 | 안건/주요 발언/쟁점/결정 여부/추가 확인 구조 학습 |
| failure_correction | 1,200 | 1,200 | 반복·무관 문구·환각 답변을 스스로 고치는 패턴 학습 |
| 합계 | 17,980 | 17,980 | SFT와 DPO 동시 보강 |

## 최종 파일 카운트

| split | count |
|---|---:|
| `sft/train.jsonl` | 27,249 |
| `sft/val.jsonl` | 2,617 |
| `sft/eval.jsonl` | 2,615 |
| `dpo/train.jsonl` | 23,263 |
| `dpo/val.jsonl` | 3,149 |
| `sft_general_policy_barrage_only/train.jsonl` | 15,452 |
| `sft_general_policy_barrage_only/val.jsonl` | 1,258 |
| `sft_general_policy_barrage_only/eval.jsonl` | 1,270 |
| `dpo_general_policy_barrage_only/train.jsonl` | 15,848 |
| `dpo_general_policy_barrage_only/val.jsonl` | 2,132 |
| `target_eval/general_policy_barrage_v7.jsonl` | 16 |

## 검증 결과

- 빌더 감사: pass
- duplicate example_id: 0
- target/train exact prompt overlap: 0
- DPO chosen equals rejected: 0
- SFT completion 내 관찰된 bad literal: 0
- completion/chosen 기준 조사 오류 grep: 0
- completion/chosen 기준 관찰 실패 문구 grep: 0
- tokenizer smoke: pass
- tokenizer vocab size: 80,000
- tokenizer sha256: `313f809870a4e0edb688a5de36e985a3d1e1a688b9b8bb385e600aca5a12b297`
- `seq_len=4096` 초과 행: 0
- `sft/train` token length max: 1,803
- `dpo/train` token length max: 1,571

## 학습 권장 순서

1. 14.5B pretraining 이후 CPT checkpoint 또는 CPT 이후 안정 checkpoint에서 시작한다.
2. 먼저 `sft/train.jsonl` 전체로 SFT를 1~2 epoch 수행한다.
3. SFT 후 `dpo/train.jsonl` 전체로 DPO를 0.5~1 epoch 수행한다.
4. 이미 다른 서버에서 SFT가 되어 있는 checkpoint를 보강하는 경우에는 `sft_general_policy_barrage_only/train.jsonl`와 기존 SFT 일부를 섞어 낮은 LR로 짧게 돌린다.
5. 단답 데이터만 따로 과하게 학습하지 않는다. 이전 실험에서 answer-control only 학습은 `96입니다` 같은 붕괴를 만들 수 있음을 확인하였다.
6. DPO는 SFT 이후에 수행한다. 현재 모델은 rejected와 chosen의 차이를 바로 일반화할 만큼 자연 답변 습관이 충분하지 않았기 때문이다.

## 평가 권장

기존 target eval만 보지 않는다. 이번 실패는 public/target eval 점수보다 자연 질의에서 드러났으므로 다음 네 묶음을 모두 본다.

- 기존 target eval 전체
- `target_eval/general_policy_barrage_v7.jsonl`
- 복지·정책 자연 질의 수동 프로브
- 반복/무관문구/자료 없음 환각 수동 리뷰

## 이관 메모

다른 서버에 보낼 때 최소 대상은 다음이다.

- 최종 팩 디렉터리: `projects/make_llm/data/05_datasets/posttrain/v009_general_policy_sft_dpo_barrage_v11_2026-06-15_1400`
- 80k 토크나이저: `projects/make_llm/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211`
- 학습 코드와 config: `projects/make_llm/code`, `projects/make_llm/scripts`, `projects/make_llm/configs`

팩 자체는 약 372M이므로 10MB/s 기준 전송 시간은 대략 40초 전후이며, SSH/파일 수 오버헤드를 포함하면 1~2분 정도로 보는 것이 안전하다.

