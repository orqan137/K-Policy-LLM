# make_llm 2026-05-21 DPO quick v1 실행

## 목표

- 실제 DPO 학습 과정을 빠르게 실행한다.
- 단, preference data는 사람/teacher 검증이 아니라 heuristic rejected completion으로 만든 첫 DPO process dataset이다.
- 사전학습 데이터와 phase1 checkpoint는 보존한다. 새 파일은 `data/05_datasets/dpo/heuristic_preference_v1`, `scripts/`, `results/02_training_runs/` 아래에만 생성한다.

## 추가된 스크립트

- `scripts/export_heuristic_dpo.py`
- `scripts/train_reasoning_dpo.py`
- `scripts/run_phase1_1p2b_dpo_quick_v1.sh`

## 실행 설정

- environment: `/DATA/castle/envs/make_llm/.venv`
- policy checkpoint: `results/02_training_runs/phase1_1p2b_reasoning_sft_v1_2026-05-21_073011/checkpoint_final`
- reference checkpoint: same as policy start
- tokenizer: `data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model`
- DPO dataset: `data/05_datasets/dpo/heuristic_preference_v1`
- seq_len: `2048`
- max_steps: `358`
- gradient_accumulation_steps: `8`
- learning_rate: `5e-6`
- beta: `0.1`
- run prefix: `phase1_1p2b_reasoning_dpo_quick_v1`

## Resource Gate

- `free -h` before launch: `MemAvailable` about `197 GiB`
- GPU before launch: no active GPU memory use
- expected_host_ram_gib: `< 32`
- observed_peak_rss_gib: `pending`
- min_mem_available_gib: `pending`
- launch_decision: `safe`
- overlap_assessment: `no active GPU training job`

## Validation

- `python -m py_compile scripts/export_heuristic_dpo.py scripts/train_reasoning_dpo.py` passed.
- `bash -n scripts/run_phase1_1p2b_dpo_quick_v1.sh` passed.

## 실행 결과

- run: `results/02_training_runs/phase1_1p2b_reasoning_dpo_quick_v1_2026-05-21_075342`
- final checkpoint: `results/02_training_runs/phase1_1p2b_reasoning_dpo_quick_v1_2026-05-21_075342/checkpoint_final`
- dataset: `data/05_datasets/dpo/heuristic_preference_v1`
- train examples: `358`
- val examples: `21`
- steps: `358`
- optimizer_steps: `44`
- initial_eval_loss: `0.69140625`
- final_eval_loss: `0.00328826904296875`
- first_train_loss: `0.69140625`
- last_train_loss: `0.000911712646484375`
- peak_gpu_memory_mb: `13614.73095703125`
- observed_peak_rss_gib: about `1.6`
- min_mem_available_gib: about `195`
- launch_decision: `completed`
- overlap_assessment: `no overlapping GPU training jobs`

## 해석

- DPO 학습 과정은 실제로 완료되었고 checkpoint도 저장되었다.
- 단, preference pair가 heuristic rejected completion이므로 이 결과는 `heuristic_preference_dpo_quick_v1`이다.
- 사람/teacher preference DPO 결과처럼 해석하지 않는다.
- 사전학습 checkpoint와 SFT checkpoint는 삭제/덮어쓰기 없이 보존되었다.
