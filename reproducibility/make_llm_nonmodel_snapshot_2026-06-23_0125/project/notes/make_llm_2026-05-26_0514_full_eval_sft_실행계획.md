# make_llm 2026-05-26 05:14 UTC full eval 및 사후학습 실행 계획

## 목표

`v0.0.2 corrected DAPT`의 `checkpoint_best_public`를 정식 평가하고, 이후 공약/정책 grounded SFT를 수행한 뒤 다시 테스트한다.

## 기준 checkpoint

- checkpoint: `results/02_training_runs/pretrain_1p2b_v0_0_2_dapt_policy2p_earlystop_initweights_2026-05-25_104252/checkpoint_best_public`
- source step: `checkpoint_step_00002500`
- tokenizer: `data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model`

## Full Eval

### MCQ public full

- benchmarks: 13개 normalized public MCQ 전체
- examples: 49,577개
- device: `cuda:0`
- log: `results/03_evals/logs/v0_0_2_best_public_full_mcq_2026-05-26_0514.log`
- output root: `results/03_evals/public_benchmarks`

### Generation full

- benchmarks: `gsm8k`, `lambada_openai`, `math500`
- device: `cuda:1`
- log: `results/03_evals/logs/v0_0_2_best_public_generation_full_2026-05-26_0514.log`
- output root: `results/03_evals/generation_benchmarks`

## SFT

- dataset: `data/05_datasets/sft/election_grounded_seed_v0_0_2`
- train examples: 4,000
- val examples: 300
- base checkpoint: `checkpoint_best_public`
- method: assistant-only loss SFT
- seq len: 4096
- micro batch: 1
- gradient accumulation: 16
- LR: `8e-6`
- max steps: 4,000
- device: `cuda:0`
- log: `results/02_training_runs/logs/v0_0_2_best_public_election_grounded_sft_2026-05-26_0514.log`

## 후속 테스트

SFT 후 다음을 수행한다.

- public light eval: 13개 benchmark, 50 examples each.
- qualitative/prompt smoke test: 공약 요약, 분야 분류, 근거 부족 거절.

## 메모리 판단

- launch 전 host `MemAvailable`: 약 197 GiB.
- GPU memory 사용 프로세스 없음.
- eval/SFT는 각각 단일 모델 로드이며 host RAM 64 GiB 이상 여유 기준을 만족한다.

## 2026-05-26 05:58 UTC 퇴근 전 상태

- host `MemAvailable`: 약 194 GiB, swap 없음.
- GPU 상태: A6000 1장과 RTX 4000 Ada 1장이 각각 단일 프로세스로 사용 중이며 OOM 징후 없음.
- MCQ full eval retry:
  - pid: `2142305`
  - log: `results/03_evals/logs/v0_0_2_best_public_full_mcq_retry_a6000_b16_2026-05-26_0514.log`
  - output: `results/03_evals/public_benchmarks/make_llm_v0_0_2_dapt_policy2p_best_public/checkpoint_best_public/full_eval_retry_a6000_b16_2026-05-26_051712`
- SFT A6000 retry:
  - pid: `2144972`
  - log: `results/02_training_runs/logs/v0_0_2_best_public_election_grounded_sft_a6000_eval8_2026-05-26_0514.log`
  - output: `results/02_training_runs/v0_0_2_best_public_election_grounded_sft_a6000_eval8_2026-05-26_055419`
- 프로세스 TTY가 `?`로 확인되어 사용자 터미널에 직접 묶인 foreground 작업은 아니다.
- 사용자 퇴근 대비로 watchdog을 붙인다. 현재 프로세스가 정상 완료하면 no-op, 예상 산출물 없이 죽으면 같은 설정으로 재시작한다.
- watchdog:
  - MCQ full eval watchdog pid: `2145724`, log: `results/03_evals/logs/watchdog_v0_0_2_mcq_full_2026-05-26_0558.log`
  - SFT watchdog pid: `2145725`, log: `results/02_training_runs/logs/watchdog_v0_0_2_sft_2026-05-26_0558.log`
