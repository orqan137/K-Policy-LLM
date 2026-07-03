# make_llm 단답 제어 repair 실행

작성 시각: 2026-06-15 12:52 UTC

## 목표

기존 v0.0.9 SFT/DPO 이후에도 단답형 질문이 장문 법률안·위원회·옛 정당명 반복으로 이탈하는 문제가 확인되었다. 따라서 지식 추가보다 먼저 답변 제어를 고정하는 repair SFT를 실행한다.

## 데이터

- 공식 후보 pack: `data/05_datasets/posttrain/v009_answer_control_barrage_v5_2026-06-15_1312`
- builder: `scripts/build_v0_0_9_answer_control_barrage_pack.py`
- base pack: `data/05_datasets/posttrain/v009_political_entity_repair_v3_2026-06-15_1242`
- tokenizer: `data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model`
- tokenizer smoke: pass, blocking errors 0, 4096 초과 row 0

## 추가된 answer-control 데이터

| split | rows |
|---|---:|
| sft_answer_control_only/train | 5,611 |
| sft_answer_control_only/val | 470 |
| sft_answer_control_only/eval | 455 |
| dpo_answer_control_only/train | 5,800 |
| dpo_answer_control_only/val | 736 |
| target_eval_v5_disjoint | 134 |

핵심 유형은 `short_direct_answer_control`, `short_numeric_answer_control`, `political_entity_short_answer_control`, `political_person_short_answer_control`, `unsupported_claim_short_refusal`이다.

## 문체 정책

`source/im-not-ai`의 한국어 자연스러움 규칙을 사실 원천이 아니라 문체 정책으로 반영하였다.

- 단답형 질문은 한 문장 또는 1줄로 끝낸다.
- 설명형 질문이 아니면 목록을 만들지 않는다.
- 근거가 없으면 짧게 한계를 말하고 멈춘다.
- 번역투, 형식명사, 과한 접속사를 줄인다.
- 법률안·위원회·옛 정당명 조각으로 질문을 회피하지 않는다.

## 검증

- duplicate example_id: 0
- SFT completion 내 관측 실패 literal: 0
- DPO chosen == rejected: 0
- train/eval exact prompt overlap: 0
- train prompt 내 `평가용` prefix 누수: 0

## Smoke 결과

- run: `results/02_training_runs/v0_0_9_answer_control_repair_sft_smoke_2026-06-15_125010`
- base checkpoint: `results/02_training_runs/v0_0_9_stabilized_v2_cpt_sft_2026-06-15_094455/checkpoint_best_eval_step_00006240`
- GPU: RTX 4000 Ada, `CUDA_VISIBLE_DEVICES=1`
- steps: 20 optimizer steps
- initial eval loss: 4.5091
- final eval loss: 1.6361
- peak VRAM: 11.68GB
- host RAM headroom: 약 194~195GiB available
- launch decision: full repair SFT 실행 가능
- overlap assessment: GPU0의 기존 v2 DPO와 분리하여 GPU1에서 실행하므로 GPU 자원 충돌 없음

## Full repair SFT 실행 계획

- session: `make_llm_v009_answer_control_repair_sft_1252`
- log: `results/run_logs/v009_answer_control_repair_sft_2026-06-15_1252.log`
- output root: `results/02_training_runs`
- train: `sft_answer_control_only/train.jsonl`
- val: `sft_answer_control_only/val.jsonl`
- max_steps: 1400 optimizer steps, 약 2 epoch
- seq_len: 2048
- micro_batch_size: 1
- gradient_accumulation_steps: 8
- learning_rate: 1e-5
- eval_every_steps: 200
- save policy: best eval checkpoint + final checkpoint
- memory guard: `MIN_MEM_AVAILABLE_GIB=64`

## 실행 업데이트

- 2026-06-15 12:51 UTC: tmux session `make_llm_v009_answer_control_repair_sft_1252` 시작
- physical GPU: `nvidia-smi` 기준 RTX 4000 Ada 한 장 사용. GPU0 A6000의 기존 v2 DPO와 분리됨
- step 200 eval loss: 0.6146
- best checkpoint saved: `results/02_training_runs/v0_0_9_answer_control_repair_sft_2026-06-15_125142/checkpoint_best_eval_step_00000200`
- `checkpoint_best_eval` alias가 step 200 checkpoint를 가리킴

## baseline v5 hidden eval

- baseline checkpoint: `results/02_training_runs/v0_0_9_stabilized_v2_cpt_sft_2026-06-15_094455/checkpoint_best_eval_step_00006240`
- output: `results/03_evals/target_posttrain_tasks/v009_stabilized_v2_sft_final_on_answer_control_v5_2026-06-15_1253`
- overall: 0.3157
- short answer required term score: 0.0
- political short required term score: 0.0
- short numeric exact: 0.025
- 정성 확인: 수도·산술·대통령 단답에서 정책 문장, 소위원회, 연구보고서, 목록으로 이탈함. 사용자가 지적한 실패 유형과 일치한다.
