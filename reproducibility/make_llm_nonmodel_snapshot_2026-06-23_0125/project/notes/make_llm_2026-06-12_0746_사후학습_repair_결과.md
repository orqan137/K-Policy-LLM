# make_llm 2026-06-12 사후학습 repair 결과

## 결론

v0.0.9 사후학습 최종팩을 보존한 상태에서, 최근 생성 평가 실패를 겨냥한 repair curriculum pack을 새로 만들었다.

정식으로 사용할 새 경로는 다음과 같다.

`/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v0_0_9_posttrain_repair_curriculum_2026-06-12_074210`

이 pack은 기존 최종팩을 덮어쓰지 않고 복사한 뒤 보강 row를 추가한 것이다.

## 서브에이전트 검토 반영

| 검토 축 | 결론 | 반영 |
|---|---|---|
| 데이터 감사 | 기존 pack은 방향은 맞지만 실제 실패 출력 기반 DPO와 설명형 답변 보강이 부족하였다. | observed failure DPO, policy/legal structure SFT/DPO를 추가하였다. |
| SFT curriculum | SFT 구현은 completion-only masking으로 맞지만, raw QA robustness와 기초 정치·법률 단답이 부족하였다. | chat/raw 단답 QA, 산술, 국회·법률·선거제도 기초 QA를 추가하였다. |
| DPO/RL | 기존 DPO는 loss 개선만으로는 부족하며, 실제 실패 출력을 rejected로 써야 한다. | v0.0.8 user failure probe 출력 중 반복, 질문복사, 오답을 DPO rejected로 추가하였다. |
| 평가/검증 | schema, duplicate, PII, mojibake, tokenizer length, template, leakage 정책을 gate로 두어야 한다. | repair pack 자체 validation과 v0.0.9 tokenizer smoke를 통과시켰다. |

## 추가한 데이터

| 구분 | train | val | eval | 목적 |
|---|---:|---:|---:|---|
| SFT repair | 4,170 | 485 | 461 | 기초 단답, raw/chat 형식, 산술, 정책·법률 설명, 근거 부족 처리 |
| DPO repair | 1,131 | 148 | 0 | label-only, 환각 단정, 반복·질문복사 출력 억제 |

최종 pack 전체 크기와 수량은 다음과 같다.

| 파일 | rows | max tokens | p95 tokens | 검증 |
|---|---:|---:|---:|---|
| `sft/train.jsonl` | 45,248 | 2,277 | 1,075 | pass |
| `sft/val.jsonl` | 4,889 | 1,291 | 1,023 | pass |
| `sft/eval.jsonl` | 3,762 | 1,384 | 1,007 | pass |
| `dpo/train.jsonl` | 13,802 | 2,277 | 1,092 | pass |
| `dpo/val.jsonl` | 1,117 | 1,291 | 1,101 | pass |
| `grpo_numeric/train.jsonl` | 4,663 | 165 | 155 | pass |
| `grpo_numeric/val.jsonl` | 778 | 191 | 169 | pass |
| `grpo_numeric/eval.jsonl` | 750 | 197 | 175 | pass |

## 주요 보강 내용

| 보강 | 내용 |
|---|---|
| deterministic short QA | 수도, 국회 절차, 법률안 처리 단계, 선거제도, 정책분석, 헌법·개인정보 기본 개념을 짧게 답하게 하였다. |
| raw QA format | `질문:/답변:` 형식에서도 짧게 답하고 `<|end|>`로 종료하게 하였다. |
| arithmetic | 산술 단답과 종료를 보강하였다. |
| policy/legal structure | `찬성` 또는 `반대`만 말하는 collapse를 막기 위해 쟁점, 찬성 논거, 반대 또는 우려 논거, 한계를 갖춘 답변을 추가하였다. |
| grounding refusal | 없는 회의록, 명시되지 않은 정당 입장, 후속 의결 결과를 단정하지 않게 하였다. |
| observed failure DPO | 실제 v0.0.8 실패 출력을 rejected로 사용하였다. |
| current fact date anchor | 2026년 6월 11일 기준 한국/미국 대통령 문항을 소량 넣되, 기준일이 바뀌면 RAG/tool grounding이 필요하다고 metadata에 명시하였다. |

## 검증 결과

| 점검 | 결과 |
|---|---|
| repair builder syntax | pass |
| repair pack internal validation | pass |
| v0.0.9 80K tokenizer smoke | pass |
| blocking errors | 0 |
| duplicate example id | 0 |
| duplicate visible content | 0 |
| PII/mojibake/replacement hit | 0 |
| 4096 tokens 초과 | 0 |
| tokenizer vocab | 80,000 |
| pack size | 464 MB |

## 트러블슈팅

첫 실행은 정책 구조 합성 row가 중복 필터에 막혀 중단되었다. 같은 문장을 반복해 억지로 수량을 채우지 않고, 대상 독자, 분석 범위, 질문 의도를 다양화한 뒤 재실행하였다.

샘플 검토 중 `지역화폐 예산 확대은`처럼 조사 선택이 어색한 문장이 확인되었다. 스크립트에 받침 기반 `은/는` 선택 함수를 추가하고 새 pack을 재생성하였다.

## 한계

1. 이 pack은 base pretraining 부족을 대체하지 않는다. base generation health gate를 통과한 checkpoint에 적용해야 한다.
2. observed failure DPO에 사용한 user failure probe는 repair 학습 후 clean held-out 최종 평가로 쓰면 안 된다.
3. 현재 사실 QA는 날짜 고정 예시이다. 최신 사실은 모델 내부지식으로 해결하기보다 RAG 또는 tool grounding으로 답해야 한다.
4. policy/legal structure 합성 row는 실제 특정 정당의 공식 입장을 새로 주장하는 데이터가 아니라, 답변 구조를 가르치는 hypothetical policy summary이다.

## 다음 단계

1. v0.0.8 또는 v0.0.9 base checkpoint가 generation health gate를 통과하는지 먼저 평가한다.
2. 통과한 checkpoint에 CPT를 적용한다.
3. CPT 후 SFT는 이 repair pack의 `sft/train.jsonl`을 사용한다.
4. SFT 후 실제 생성 실패를 다시 모아 DPO hard-negative를 확장한다.
5. DPO 후에도 numeric/table 실패가 남으면 `grpo_numeric`을 별도 probe로 적용한다.
