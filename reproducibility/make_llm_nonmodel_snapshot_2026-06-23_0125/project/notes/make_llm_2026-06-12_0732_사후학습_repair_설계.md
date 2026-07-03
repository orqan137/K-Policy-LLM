# make_llm 2026-06-12 사후학습 repair 설계

## 목표

이번 작업의 목표는 기존 v0.0.9 사후학습 최종팩을 보존하면서, 최근 생성 평가에서 확인된 실패를 직접 겨냥하는 repair curriculum을 추가하는 것이다.

대상 실패는 다음과 같다.

| 실패 | 관찰 | 보강 방향 |
|---|---|---|
| 기초 QA 실패 | 수도, 단답, 산술 질문에서 정답을 못 하거나 반복하였다. | chat 형식과 raw `질문:/답변:` 형식 모두에 짧은 직접 답변 SFT를 추가한다. |
| EOS 및 반복 문제 | raw 형식에서는 거의 모두 max token까지 반복하였다. | 짧은 답변과 `<|end|>` 종료를 completion에 명시한다. |
| 설명형 정책·법률 답변 붕괴 | `찬성`, `반대` 같은 label-only 답변이 나왔다. | 쟁점, 찬성 근거, 반대 근거, 한계를 갖춘 답변을 SFT로 넣고 label-only 답변을 DPO rejected로 둔다. |
| 근거 부족 환각 | 없는 회의록이나 명시되지 않은 정당 입장을 단정하였다. | 근거가 없을 때 단정하지 않는 SFT/DPO pair를 추가한다. |
| DPO 실효성 부족 | loss 개선이 실제 생성 개선으로 충분히 이어지지 않았다. | 실제 실패 출력 기반 hard-negative pair를 추가한다. |

## 운영 원칙

1. 기존 최종팩은 수정하지 않는다.
2. 새 출력은 `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/` 아래 별도 디렉터리에 만든다.
3. 합성데이터는 다음 세 종류로 제한한다.
   - 정답이 변하지 않는 기초 상식과 산술
   - 가상의 정책·법률 요지를 바탕으로 한 형식 학습
   - 실제 모델 실패 출력을 rejected로 쓰는 hard-negative
4. 날짜에 따라 바뀌는 현재 사실은 소량의 날짜 고정 예시로만 쓰며, 보고서에는 RAG 또는 기준일 확인이 필요하다고 쓴다.
5. 생성 후 JSONL parse, PII, 깨짐, duplicate, tokenizer length 검증을 수행한다.

## 산출물 계획

| 산출물 | 경로 |
|---|---|
| repair builder | `projects/make_llm/scripts/build_v0_0_9_posttrain_repair_curriculum.py` |
| repair pack | `projects/make_llm/data/05_datasets/posttrain/v0_0_9_posttrain_repair_curriculum_<timestamp>` |
| 실행 로그 | `projects/make_llm/results/run_logs/v0_0_9_posttrain_repair_curriculum_<timestamp>.log` |

## 현재 실행 환경

점검 시점 기준 GPU0에서는 v0.0.8 사전학습만 실행 중이다. RTX 1-4는 비어 있다. repair pack 생성은 CPU와 디스크 작업이며 GPU를 사용하지 않는다.

## 주의

이 repair pack은 사전학습 부족을 숨기기 위한 장식이 아니다. base checkpoint가 generation health gate를 통과해야 정식 사후학습 후보로 사용할 수 있다.
