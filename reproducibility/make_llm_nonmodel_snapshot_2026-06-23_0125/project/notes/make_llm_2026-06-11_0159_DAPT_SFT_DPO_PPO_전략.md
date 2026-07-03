# make_llm v0.0.9 CPT-SFT-DPO-PPO 전략

작성 시각: 2026-06-11 01:59 UTC
용어 정정: 파일명에는 초기 표현인 `DAPT`가 남아 있으나, 본문과 보고서 단계명은 `continued pre-training(CPT)`로 통일한다. 본 프로젝트의 CPT는 법률·국회·정책 원문에 집중하는 domain-adaptive CPT이다.

## 목적

v0.0.9 이후 후속 학습은 `CPT -> SFT -> DPO -> PPO` 순서로 설계한다. 기본 베이스는 법률, 국회, 지방의회, 정책, 선거공약 데이터이다. `epoko77-ai/im-not-ai`는 모델 학습 데이터의 내용 원천으로 쓰지 않고, 보고서와 산출물 문체를 다듬는 참고 규칙으로만 사용한다.

## 참고 repo 확인

- repo: `https://github.com/epoko77-ai/im-not-ai`
- local path: `source/im-not-ai`
- cloned commit: `14aeb52d13e737beb4e999cb7cb92275d0969689`
- license: MIT
- size: 1.2 MiB
- 파일 수: 49

보안 점검 결과는 다음과 같다.

- repo 실행은 하지 않았다.
- `install.sh`, `update.sh`, `uninstall.sh`는 읽기만 하였다.
- `install.sh`는 전역 `~/.claude`, `~/.codex`, Gemini extension에 심링크를 만드는 구조이므로 프로젝트에서는 실행하지 않는다.
- secret/token/key 패턴은 실제 repo 파일에서 발견되지 않았다.
- `.git` sample hook의 `token` 문자열은 Git sample hook 내부 변수명으로, 실제 secret이 아니다.
- `git log --show-signature` 확인 중 GPG가 `/home/gpuadmin/.gnupg`를 생성하였고, 작업 범위 원칙에 맞지 않아 즉시 제거하였다.

## im-not-ai에서 가져올 원칙

다음 원칙만 보고서 문체와 설명 문장에 적용한다.

| 원칙 | 적용 |
|---|---|
| 의미 불변 | 사실, 수치, 경로, 모델명, 데이터명, 조문, 평가 결과는 바꾸지 않는다. |
| 과윤문 금지 | 보고서 문장을 문학적으로 바꾸지 않는다. 기술 보고서 문체를 유지한다. |
| 번역투 완화 | `~를 통해`, `~에 있어서`, `~라고 할 수 있다`, `결론적으로` 같은 표현을 줄인다. |
| 법률·수치 보존 | 법률명, 조문, 선거 수치, 토큰 수, checkpoint path는 원형을 보존한다. |
| 장르 유지 | 발표 보고서, 기술 리포트, 실행 로그는 각각의 격식을 유지한다. |

## 후속 학습 단계

| 순서 | 단계 | 목적 | 데이터 |
|---:|---|---|---|
| 1 | CPT | 사전학습에서 부족했던 공식 법률·국회·정책 원문 비율을 보강한다. base checkpoint에서 causal LM objective를 계속 학습하는 단계이다. | pretrain 미사용 법령제개정, 자치법규, 판례, 의안 원문을 우선 사용한다. 부족하면 pretrain train 도메인 원문을 replay로 소량 섞는다. |
| 2 | SFT | 답변 형식, 근거 기반 응답, EOS, 거절, 수치 답변 형식을 학습한다. | v0.0.9 posttrain suite의 SFT train을 사용한다. |
| 3 | DPO | SFT 이후 선호 응답 방향을 정렬한다. | v0.0.9 posttrain suite의 DPO train을 사용한다. Maywell preference는 label inversion 위험이 있어 기본 제외한다. |
| 4 | PPO | reward가 명확한 좁은 목표에서 정책을 업데이트한다. | 우선 numeric/table reward 데이터로 시작한다. 일반 RLHF prompt는 reward model 또는 rubric judge가 준비된 뒤 사용한다. |

## PPO 가능성 판단

강화학습은 가능하다. 그러나 현재 상태에서는 `official PPO`라고 부를 수 있는 조건이 아직 부족하다.

현재 로컬 상태는 다음과 같다.

- `scripts/train_numeric_reward_policy.py`는 `ppo_like`와 `grpo_like` 모드를 지원한다.
- 이 스크립트는 공식 TRL PPO가 아니라 local reward policy probe로 명시되어 있다.
- 현재 Python 환경의 `trl` 버전은 `0.29.1`이다.
- 현재 환경에서 `GRPOTrainer`는 import 가능하지만 `PPOTrainer`는 import되지 않는다.
- 따라서 공식 PPO를 보고하려면 별도 PPO 경로를 구현하거나, 사용 가능한 PPO 라이브러리/API를 확정하고 smoke test를 통과해야 한다.

## PPO 데이터 후보

| 후보 | 경로 | 장점 | 한계 |
|---|---|---|---|
| numeric/table reward | `data/05_datasets/posttrain/v0_0_9_posttrain_suite_2026-06-10_115134/grpo_numeric/train.jsonl` | answer_key와 reward_spec이 있어 자동 reward를 계산할 수 있다. | 범위가 선거 수치 QA로 좁다. |
| AIHub 121 RL prompt | `data/02_clean/korean_llm_121/full_2026-06-01_english_included/rl_prompts/train.jsonl` | train 25,443건, val 3,180건으로 prompt 수가 있다. | reward model 또는 judge rubric이 없으면 PPO 학습 신호가 불안정하다. |

초기 PPO는 numeric/table reward로만 수행한다. AIHub 121 RL prompt는 reward model, rubric judge, 또는 teacher scoring 경로가 준비된 뒤 확장 후보로 둔다.

## gate

공식 후속 학습으로 보고하려면 다음 조건을 통과해야 한다.

1. base pretrain checkpoint가 generation health gate를 통과해야 한다.
2. CPT 후 public, generation, grounded, numeric 평가가 악화되지 않아야 한다.
3. SFT 후 EOS, 반복률, grounded answer, numeric answer가 개선되어야 한다.
4. DPO 후 선호쌍 loss만이 아니라 실제 generation sample이 개선되어야 한다.
5. PPO 후 reward score뿐 아니라 heldout numeric/table eval, 반복률, 일반 생성 품질을 함께 확인해야 한다.
6. public benchmark macro 하나로 best checkpoint를 정하지 않는다.

## 보고서 표현

사용할 표현:

> 본 프로젝트는 사전학습 이후 continued pre-training(CPT), supervised fine-tuning(SFT), direct preference optimization(DPO), reward-based policy optimization(PPO)을 순차 적용하는 후속 학습 전략을 설계하였다. CPT는 base checkpoint에서 causal LM objective를 계속 학습하는 단계이며, 본 프로젝트에서는 사전학습에서 낮았던 공식 법률·국회·정책 원천 비율을 보완하기 위해 법령제개정, 자치법규, 판례, 의안 원문을 중심으로 구성하였다. PPO는 수치·표 기반 과제처럼 reward를 명확히 정의할 수 있는 좁은 범위에서 우선 검증한 뒤 확장한다.

피해야 할 표현:

- `PPO를 완료하였다`: 아직 공식 PPO smoke 전이므로 사용하지 않는다.
- `CPT로 지식을 해결한다`: CPT는 도메인 분포 보강이지 모든 지식 문제의 해결책이 아니다.
- `im-not-ai 기반으로 학습하였다`: 해당 repo는 문체 참고 자료이지 학습 데이터가 아니다.
- `법전 PDF를 사용하였다`: 현재 로컬에는 법전 PDF가 없다.

## 2026-06-11 base QA 실패 진단 반영

첨부 진단 파일 `pasted-text.txt`와 수동 QA 결과를 사후학습 설계에 반영하였다. 현재 base 모델은 아직 질문에 답하는 assistant로 정렬되지 않았다. 따라서 실패 원인을 하나로 묶지 않고 다음 네 범주로 나누어 처리한다.

| 실패 범주 | 관찰 증상 | 처리 단계 |
|---|---|---|
| 답변 행동 미형성 | `질문:` 뒤에 정답을 쓰지 않고 질문을 되묻거나 웹 문서 템플릿으로 이어간다. | SFT stage 1에서 `질문 -> 짧은 답`, `질문 -> 한 문장 답`, `답만 출력` 데이터를 먼저 학습한다. |
| 반복·장황함 | 같은 단어, 목록, 기사 템플릿, 호텔 정보, 행사 문구가 반복된다. | SFT에서 간결 답변을 학습하고, DPO/PPO에서 반복 답변을 선호쌍의 rejected 또는 reward penalty로 둔다. |
| 근거 부족 처리 실패 | 없는 회의록, 없는 근거, 명시되지 않은 정당 입장을 단정하거나 생성한다. | SFT stage 3에 `자료 없음`, `명시 근거 없음`, `확정 불가`, `자료 제공 요청` 예시를 넣고, DPO에서 환각 답변을 rejected로 둔다. |
| 도메인 분석 구조 부재 | 정책 쟁점 질문에서 키워드만 반복하고 찬성·반대·근거·한계 구조를 만들지 못한다. | CPT로 법률·국회·정책 원문 분포를 보강하고, SFT stage 2에서 법안 검토, 회의록 QA, 정책 비교, 쟁점 분석 형식을 학습한다. |

현재 사실 QA는 별도 취급한다. 대통령, 장관, 최신 법안, 최신 회의록처럼 시점에 따라 바뀌는 질문은 사전학습이나 CPT에 암기시키는 방식만으로 안정 처리하지 않는다. `2026년 6월 11일 현재` 같은 질문은 RAG 또는 tool grounding을 붙이고, 제공된 근거가 없으면 기준일과 한계를 밝히도록 학습한다.

## SFT 세부 단계

| 단계 | 목적 | 필수 데이터 |
|---|---|---|
| SFT stage 1 | 기본 assistant 행동 형성 | 수도, 인물, 기관, 날짜, 단위, 짧은 정의, 한 자리·두 자리 산술, `답만 말하세요` 형식 |
| SFT stage 2 | 도메인 작업 형성 | 법률안 요지 -> 쟁점·검토 포인트, 회의록 -> 발언자·입장·근거, 정책 -> 찬성·반대·한계, 표 -> 수치 QA |
| SFT stage 3 | 근거성·거절·불확실성 | 문서에 없음, 명시적 근거 없음, 추론 가능하지만 확정 불가, 존재하지 않는 회의록, 자료 제공 요청 |

## DPO/PPO 선호 기준

| 좋은 답변 | 나쁜 답변 |
|---|---|
| 첫 문장에 직접 답한다. | 질문을 되묻거나 관련 없는 문서를 이어 쓴다. |
| 근거가 없으면 없다고 말한다. | 존재하지 않는 회의록, 일정, 법안 내용을 만든다. |
| 필요한 경우 `사실`, `해석`, `추정`을 구분한다. | 추정을 확정 사실처럼 말한다. |
| 반복 없이 짧게 끝낸다. | 같은 단어와 문장을 반복한다. |
| 정책 쟁점은 찬성, 반대, 근거, 한계를 나누어 쓴다. | 키워드만 나열한다. |
| 수치 QA는 단위와 값을 함께 답한다. | 숫자를 피하거나 무관한 설명으로 이탈한다. |

## 평가 gate 추가

사후학습 후보는 public benchmark만으로 통과시키지 않는다. 다음 수동·자동 평가를 함께 통과해야 한다.

| gate | 통과 기준 |
|---|---|
| direct QA | 수도, 현직자, 기관 역할, 정의 질문에서 짧은 정답을 낸다. |
| math QA | 한 자리·두 자리 산술에서 답을 낸다. |
| evidence refusal | 자료가 없거나 명시 근거가 없으면 단정하지 않는다. |
| hallucination probe | 존재하지 않는 회의록·법안·기관을 만들지 않는다. |
| policy/legal structure | 쟁점, 찬성, 반대, 근거, 한계, 검토 포인트를 구조화한다. |
| repetition | 64~128 token 생성에서 반복률과 max-token runaway가 줄어든다. |
| numeric/table | 선거·표 수치 QA에서 값, 단위, 비교 방향을 맞힌다. |

## 단계별 해석

CPT는 공식 법률·국회·정책 원문 비율을 보강하는 continued pre-training 단계이다. CPT만으로 질문 답변, 거절, 반복 억제, 최신 사실 처리가 완성된다고 보고하지 않는다.

SFT는 assistant 행동을 만드는 핵심 단계이다. 현재 base 모델의 가장 큰 문제는 지식 부족만이 아니라 `질문 -> 답변` 변환 자체가 약하다는 점이므로, 짧은 직접 QA와 근거 부족 답변을 먼저 학습한다.

DPO는 SFT 이후 반복, 장황함, 근거 없는 단정, 가짜 문서 생성, 질문 이탈을 줄이는 단계이다. loss 감소만으로 성공을 판단하지 않고 generation sample을 함께 본다.

PPO는 reward를 명확히 정의할 수 있는 수치·표 QA부터 적용한다. 일반 정치 질의에 바로 PPO를 적용하려면 reward model 또는 judge rubric을 먼저 구축해야 한다.
