# make_llm 2026-05-27 08:30 UTC full eval 및 SFT 결과

## 요약

- `v0.0.2 DAPT checkpoint_best_public` full eval은 정상 완료됐다.
- `election_grounded_seed_v0_0_2` SFT도 정상 완료됐고 `checkpoint_final`이 저장됐다.
- 사후학습 후 public matched-50 light eval은 SFT 전보다 소폭 하락했다.
- 질적 생성은 아직 형식 붕괴, OCR 노이즈 모방, 근거 없는 발화가 남아 있어 현재 SFT checkpoint를 배포 후보로 보기는 어렵다.

## 기준 모델

- DAPT best checkpoint: `results/02_training_runs/pretrain_1p2b_v0_0_2_dapt_policy2p_earlystop_initweights_2026-05-25_104252/checkpoint_best_public`
- SFT checkpoint: `results/02_training_runs/v0_0_2_best_public_election_grounded_sft_a6000_eval8_2026-05-26_055419/checkpoint_final`
- tokenizer: `data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model`

## DAPT best full eval

MCQ full eval:

- output: `results/03_evals/public_benchmarks/make_llm_v0_0_2_dapt_policy2p_best_public/checkpoint_best_public/full_eval_retry_a6000_b16_2026-05-26_051712/summary.json`
- elapsed: 6,880.31초
- macro avg: 0.273380
- weighted avg: 0.234403
- KR avg(`click`, `kmmlu_pro`, `kobalt_700`): 0.195583

| benchmark | examples | correct | accuracy |
|---|---:|---:|---:|
| arc_challenge | 299 | 70 | 0.234114 |
| arc_easy | 570 | 160 | 0.280702 |
| boolq | 3270 | 1624 | 0.496636 |
| click | 1995 | 605 | 0.303258 |
| commonsenseqa | 1221 | 236 | 0.193284 |
| hellaswag | 10042 | 2472 | 0.246166 |
| kmmlu_pro | 2822 | 542 | 0.192062 |
| kobalt_700 | 700 | 64 | 0.091429 |
| mmlu | 14042 | 3387 | 0.241205 |
| mmlu_pro | 12032 | 1373 | 0.114112 |
| openbookqa | 500 | 129 | 0.258000 |
| truthfulqa_mc1 | 817 | 336 | 0.411261 |
| winogrande | 1267 | 623 | 0.491713 |

Generation full eval:

- output: `results/03_evals/generation_benchmarks/make_llm_v0_0_2_dapt_policy2p_best_public/checkpoint_best_public/generation_full_2026-05-26_051510/summary.json`
- GSM8K: 2/1319, accuracy 0.001516
- LAMBADA OpenAI: 56/5153, accuracy 0.010867
- MATH-500: 2/500, accuracy 0.004000

## SFT 결과

- run: `results/02_training_runs/v0_0_2_best_public_election_grounded_sft_a6000_eval8_2026-05-26_055419`
- train examples: 4,000
- val examples: 300
- steps: 4,000
- device: NVIDIA RTX A6000
- peak GPU memory: 11,601 MiB
- initial eval loss: 3.564698
- final eval loss: 1.826972
- first train loss: 3.149549
- last train loss: 1.237886

## SFT 전후 matched-50 public light eval

동일하게 benchmark당 앞 50개 샘플을 사용했다.

| benchmark | pre-SFT | post-SFT | delta |
|---|---:|---:|---:|
| arc_challenge | 0.180000 | 0.260000 | +0.080000 |
| arc_easy | 0.400000 | 0.320000 | -0.080000 |
| boolq | 0.360000 | 0.240000 | -0.120000 |
| click | 0.480000 | 0.460000 | -0.020000 |
| commonsenseqa | 0.160000 | 0.160000 | +0.000000 |
| hellaswag | 0.200000 | 0.160000 | -0.040000 |
| kmmlu_pro | 0.180000 | 0.140000 | -0.040000 |
| kobalt_700 | 0.100000 | 0.080000 | -0.020000 |
| mmlu | 0.180000 | 0.180000 | +0.000000 |
| mmlu_pro | 0.080000 | 0.100000 | +0.020000 |
| openbookqa | 0.280000 | 0.260000 | -0.020000 |
| truthfulqa_mc1 | 0.480000 | 0.580000 | +0.100000 |
| winogrande | 0.500000 | 0.540000 | +0.040000 |

| metric | pre-SFT | post-SFT | delta |
|---|---:|---:|---:|
| macro avg | 0.275385 | 0.267692 | -0.007693 |
| weighted avg | 0.275385 | 0.267692 | -0.007693 |
| KR avg | 0.253333 | 0.226667 | -0.026666 |

## 질적 테스트

General political chat:

- prompts: `configs/04_eval/political_chat_qualitative_prompts_2026-05-22.jsonl`
- output: `results/03_evals/qualitative/political_chat/make_llm_v0_0_2_election_grounded_sft_2026-05-27_samples.jsonl`
- 관찰: `<|evidence|>` 태그는 학습됐으나 문서 없는 질의에서 근거를 꾸며내거나 회의록체/OCR 노이즈를 모방한다.

Held-out grounded and numeric:

- prompts: `results/03_evals/qualitative/election_grounded/heldout_grounded_and_numeric_prompts_2026-05-27.jsonl`
- output: `results/03_evals/qualitative/election_grounded/make_llm_v0_0_2_election_grounded_sft_heldout_numeric_2026-05-27_samples.jsonl`
- 관찰: 실제 문서 근거가 들어간 held-out 프롬프트에서도 긴 정책 라벨 나열, OCR 노이즈 모방, 숫자 표 추론 실패가 발생했다.

## 원인 판단

- SFT completion 4,000개 모두 `<|evidence|>`와 `<|final|>` 태그를 포함한다.
- completion 앞부분이 OCR 원문 근거를 길게 복사하는 구조라 모델이 답변보다 원문 노이즈와 리스트 형식을 더 강하게 배운다.
- `train_tiny_reasoning_sft.py`는 completion-only loss를 사용했으므로 loss 하락 자체는 정상이다. 다만 낮아진 loss는 "좋은 답변 능력"보다 "훈련 completion 형식 모방"에 더 가깝다.
- numeric turnout/table QA는 SFT train에 포함되지 않고 eval 전용으로 남겨져 있어, 현재 checkpoint가 표 계산을 못 하는 것은 예상 가능한 결과다.

## 결정

현재 `checkpoint_final`은 연구 산출물로 보존하되 배포 후보로 승격하지 않는다. 다음 사후학습은 같은 데이터로 step만 늘리면 안 되고, SFT 데이터 자체를 고쳐야 한다.

필수 수정:

- completion에서 OCR 근거 장문 복사를 줄이고, 최종 답변 중심의 짧은 supervised target으로 재생성한다.
- 문서가 없는 질문은 "자료가 없으면 답할 수 없음"을 명시하는 refusal/uncertainty 예시를 별도로 넣는다.
- 표/투표율 numeric QA를 학습용 소량 SFT에 포함하되, held-out numeric eval은 분리 유지한다.
- `<|evidence|>` 태그를 계속 쓸지 결정한다. 쓴다면 프롬프트에 명시하고, 일반 chat eval도 같은 형식으로 맞춘다. 쓰지 않을 경우 태그 없는 답변 포맷으로 SFT를 재생성한다.
