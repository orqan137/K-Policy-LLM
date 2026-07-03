# make_llm 2026-05-21 SFT/DPO 전환 계획

## 목표

- 완료된 phase1 1.2B checkpoint 위에서 SFT smoke를 실행한다.
- DPO는 데이터와 trainer가 아직 없으므로, 본 실험이 아니라 smoke/scaffold 범위로만 다룬다.

## 현재 판단

- SFT는 명세상 적절하다.
  - 단, 반드시 `pretrain_1p2b_phase1_monday_2026-05-18_092651/checkpoint_final`에서 시작해야 한다.
  - 기존 `train_tiny_reasoning_sft.py`는 새 모델을 초기화하므로, `--base-checkpoint` 지원을 추가했다.
- DPO는 아직 명세상 본 실험으로 부적절하다.
  - `data/05_datasets/dpo/README.md`에 DPO dataset이 아직 없다고 기록되어 있다.
  - `scripts/dpo.py`도 아직 계획 항목이며 실제 trainer가 없다.
  - 첫 단계는 022/023 held-out 기반 chosen/rejected pair exporter와 작은 DPO trainer smoke를 별도 라벨로 만드는 것이다.

## 호환성 확인 결과

- `phase1_1p2b_reasoning_sft_smoke_2026-05-21_072807`
- 목적: 실제 학습이 아니라 phase1 checkpoint 로딩, SFT loss, eval, save 동작 확인.
- 결과: 8 micro-step 완료, final eval loss `3.6511`, checkpoint 저장 완료.
- 이 run은 실제 SFT 결과로 계산하지 않는다.

## 실제 SFT v1 실행 예정

- project: `/DATA/castle/projects/make_llm`
- environment: `/DATA/castle/envs/make_llm/.venv`
- base checkpoint: `results/02_training_runs/pretrain_1p2b_phase1_monday_2026-05-18_092651/checkpoint_final`
- tokenizer: `data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model`
- train: `data/05_datasets/sft/reasoning_full_v1/train.jsonl`
- eval: `data/05_datasets/sft/reasoning_full_v1/val.jsonl`
- output root: `results/02_training_runs`
- run label prefix: `phase1_1p2b_reasoning_sft_v1`
- train examples: `358`
- val examples: `21`
- seq_len: `4096`
- micro_batch_size: `1`
- gradient_accumulation_steps: `16`
- max_steps: `1074` micro-steps, about 3 passes over train examples
- learning_rate: `1e-5`
- expected_host_ram_gib: `< 24`
- observed_peak_rss_gib: `pending`
- min_mem_available_gib: `197 before launch`
- launch_decision: `safe for actual SFT v1`
- overlap_assessment: `no active GPU jobs observed`

## Validation

- `python -m py_compile scripts/train_tiny_reasoning_sft.py` passed.
- GPU idle before SFT smoke.

## 실제 SFT v1 결과

- run: `results/02_training_runs/phase1_1p2b_reasoning_sft_v1_2026-05-21_073011`
- base checkpoint: `results/02_training_runs/pretrain_1p2b_phase1_monday_2026-05-18_092651/checkpoint_final`
- final checkpoint: `results/02_training_runs/phase1_1p2b_reasoning_sft_v1_2026-05-21_073011/checkpoint_final`
- train examples: `358`
- val examples: `21`
- steps: `1074`
- seq_len: `4096`
- gradient_accumulation_steps: `16`
- initial_eval_loss: `4.402285564513433`
- final_eval_loss: `3.143634478251139`
- peak_gpu_memory_mb: `11517.02880859375`
- observed_peak_rss_gib: about `1.55`
- min_mem_available_gib: about `195`
- launch_decision: `completed`
- overlap_assessment: `no overlapping GPU training jobs`

Note: the trainer previously had a hardcoded `reasoning_sft_smoke` summary label. The actual SFT v1 summary was corrected to `reasoning_sft_v1`, and the script now accepts `--run-type`.

## DPO 판단

- 현재 상태에서 DPO를 실제 학습으로 바로 시작하는 것은 부적절하다.
- 이유:
  - `data/05_datasets/dpo/README.md` 기준 DPO dataset은 아직 없다.
  - chosen/rejected pair exporter가 아직 없다.
  - DPO trainer도 아직 없다.
- 다음 실제 DPO 조건:
  - `data/05_datasets/dpo/preference_v1/train.jsonl`과 `val.jsonl` 구축.
  - pair에는 최소 `prompt`, `chosen`, `rejected`, `source_record_id`, `rubric`, `preference_source`를 남긴다.
  - preference source가 heuristic이면 `heuristic_preference_dpo_v1`로 낮춰 부르고, 사람/teacher 검증 pair와 구분한다.
  - SFT v1 checkpoint를 policy/reference 시작점으로 사용하는 DPO trainer를 만든 뒤, 별도 compatibility gate 후 실제 DPO segment를 실행한다.
