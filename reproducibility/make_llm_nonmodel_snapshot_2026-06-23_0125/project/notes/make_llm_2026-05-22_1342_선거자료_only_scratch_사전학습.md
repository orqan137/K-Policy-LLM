# make_llm 2026-05-22 13:42 UTC 선거자료-only scratch 사전학습

## 목표

- 새로 추가/복구한 선거 자료만으로 v0.0.2 사전학습 루프를 새로 시작한다.
- 기존 phase1 사전학습 corpus를 섞지 않는다.
- 기존 모델 checkpoint를 초기값으로 쓰지 않는다. 모델 가중치는 scratch 초기화한다.
- 운영상 tokenizer만 기존 `phase1_1p2b_64k_2026-05-18_010140/tokenizer.model`을 재사용한다.

## 데이터

- corpus builder: `scripts/build_election_only_pretrain_corpus.py`
- corpus dir: `data/02_clean/election/election_only_pretrain_2026-05-22_1325`
- packed dataset: `data/05_datasets/pretrain/election_only_full_seq4096_2026-05-22_1325`
- packed manifest: `data/05_datasets/pretrain/election_only_full_seq4096_2026-05-22_1325/manifest.json`
- docs: 6,901
- tokens: 11,300,864
- seq_len: 4,096
- blocks: 2,759
- heldout policy:
  - clean corpus `val`/`eval` split 제외
  - `제22대 국회의원선거 투표율 분석 통계 자료` XLSX archive는 numeric eval 보호용으로 제외
  - 기존 phase1 corpus 제외

## 실행 설정

- config: `configs/03_train/pretrain_1p2b_election_only_scratch_v0_0_2.yaml`
- launcher: `scripts/launch_pretrain_1p2b_election_only_scratch_v0_0_2_guarded.sh`
- runner: `scripts/run_pretrain_1p2b_election_only_scratch_v0_0_2.sh`
- env: `/DATA/castle/envs/make_llm/.venv`
- device: `CUDA_VISIBLE_DEVICES=0` (`NVIDIA RTX A6000`)
- model config: `configs/02_model/make_llm_1.2b.yaml`
- micro_batch_size: 1
- gradient_accumulation_steps: 8
- save_every_steps: 5,000
- max_steps: 200,000
- deadline: 2026-05-26 00:00:00 UTC (= 2026-05-26 09:00 KST)
- safety stop: deadline 30분 전
- memory guard: `MIN_MEM_AVAILABLE_GIB=64`, `POLL_SECONDS=30`, `BREACH_COUNT=2`

## 시작 전 상태

- host memory: `MemAvailable` 약 197 GiB, swap 없음
- GPU0 memory: 0 MiB / 49,140 MiB
- 기존 `llama-server` / 이전 `train_tiny_pretrain` 프로세스 없음

## 시작 명령

```bash
cd /DATA/castle/projects/make_llm
MIN_MEM_AVAILABLE_GIB=64 scripts/launch_pretrain_1p2b_election_only_scratch_v0_0_2_guarded.sh
```

## 실행 메타데이터

- launch time: 2026-05-22T13:39:57Z
- launcher pid: 2048511
- train pid: 2048536
- pid metadata: `results/02_training_runs/pids/pretrain_1p2b_election_only_scratch_v0_0_2_2026-05-22_133957.json`
- pid file: `results/02_training_runs/pids/pretrain_1p2b_election_only_scratch_v0_0_2_2026-05-22_133957.pid`
- launcher log: `results/02_training_runs/logs/pretrain_1p2b_election_only_scratch_v0_0_2_launcher_2026-05-22_133957.log`
- memory/training log: `results/02_training_runs/logs/pretrain_1p2b_election_only_scratch_v0_0_2_memory_guard_2026-05-22_133957.log`
- run dir: `results/02_training_runs/pretrain_1p2b_election_only_scratch_v0_0_2_2026-05-22_134033`
- progress file: `results/02_training_runs/pretrain_1p2b_election_only_scratch_v0_0_2_2026-05-22_134033/progress.jsonl`

## 초기 관측

- 2026-05-22T13:40:57Z 기준 GPU0: 약 14,305 MiB 사용, util 100%
- host memory: `MemAvailable` 약 194-195 GiB
- progress 확인:
  - step 1: loss 11.5279
  - step 39: loss 11.1085, elapsed 63.8s, tokens_seen 159,744
- 초기 속도 기준 약 1.6초/step, 2,759 step/epoch이므로 약 1.25시간/epoch이다.
- deadline safety stop까지는 대략 60-70 epoch 범위로 예상한다. 체크포인트 저장 구간에서는 일시적으로 느려질 수 있다.

## 판단

- 이번 실행은 사용자 요청대로 새 선거 자료 기반의 새 사전학습 루프이다.
- `train_tiny_pretrain.py` 명령줄에 `--resume-from`이 없으므로 기존 모델 checkpoint를 초기값으로 쓰지 않는다.
- tokenizer 재사용은 텍스트를 같은 어휘 체계로 토큰화하기 위한 운영 선택이며, 모델 가중치 재사용이 아니다.
- 현재 데이터는 목적 적합성은 v0.0.1보다 높지만, scratch pretraining 관점에서는 11.3M tokens로 매우 작다. 장시간 반복 학습은 도메인 적응/암기에는 도움이 되지만 일반 언어능력은 제한될 수 있으므로, 이후 추가 raw 자료가 있으면 election-only corpus를 더 키운 뒤 같은 scratch 루프로 재실험하는 것이 낫다.

## 2026-05-22T13:44Z 재시작

- 최초 실행은 정상 학습 중이었으나 `save_every_steps=5000`이라 정확히 매 epoch checkpoint/eval이 아니었다.
- step 132 근처에서 종료하고, 아직 1 epoch 이전이므로 손실은 작다고 판단했다.
- trainer/runner를 수정해 `save_every_steps=2759`로 고정했다. 현재 packed dataset의 `blocks=2759`이므로 1 epoch마다 checkpoint가 저장된다.
- epoch checkpoint마다 public benchmark light eval이 실행된다.
  - benchmarks: `arc_challenge`, `arc_easy`, `boolq`, `click`, `commonsenseqa`, `hellaswag`, `kmmlu_pro`, `kobalt_700`, `mmlu`, `mmlu_pro`, `openbookqa`, `truthfulqa_mc1`, `winogrande`
  - per benchmark sample: 50 examples
  - eval GPU: physical GPU1 via `EVAL_CUDA_VISIBLE_DEVICES=1`
- full public benchmark 전체 문항 평가는 epoch마다 돌리면 사전학습 시간을 크게 잠식하므로, epoch별 추적은 fixed light eval로 두고 final checkpoint에서 full eval을 별도 실행하는 것이 표준 운영 판단이다.

## 재시작 실행 메타데이터

- launch time: 2026-05-22T13:44:55Z
- launcher pid: 2049249
- train pid: 2049285
- pid metadata: `results/02_training_runs/pids/pretrain_1p2b_election_only_scratch_v0_0_2_2026-05-22_134455.json`
- memory/training log: `results/02_training_runs/logs/pretrain_1p2b_election_only_scratch_v0_0_2_memory_guard_2026-05-22_134455.log`
- run dir: `results/02_training_runs/pretrain_1p2b_election_only_scratch_v0_0_2_2026-05-22_134529`
- observed: GPU0 약 14,305 MiB, util 100%, `MemAvailable` 약 192 GiB

## 2026-05-25T10:05Z 상태 확인

- process: alive
- memory guard pid: 2049249
- train pid: 2049285
- elapsed: 약 2일 20시간
- current step: 147,787
- completed epochs: 53
- current epoch progress: 53.565 epoch
- optimizer steps: 18,473
- tokens seen: 605,335,552
- latest logged loss: 0.003388
- latest logged ppl: 1.003394
- checkpoint policy: recent 8 checkpoint dirs retained
- retained checkpoints: 8
- public light eval summaries: 53
- latest evaluated checkpoint: `checkpoint_step_00146227`
- latest eval summary: `results/03_evals/public_benchmarks/pretrain_1p2b_election_only_scratch_v0_0_2_2026-05-22_134529/checkpoint_step_00146227/light_eval_2026-05-25_092215/summary.json`
- latest light eval highlights:
  - `kmmlu_pro`: 0.16
  - `kobalt_700`: 0.06
  - `click`: 0.36
  - `mmlu`: 0.22
  - `mmlu_pro`: 0.04
  - `boolq`: 0.64
  - `winogrande`: 0.42
- hardware:
  - host `MemAvailable`: 약 194 GiB
  - GPU0: 77C, 약 282W, 14,305 MiB / 49,140 MiB, util 100%
  - GPU1-4: idle
- deadline remaining from check time: 약 13.9 hours to 2026-05-26T00:00:00Z.
- assessment: 학습/평가/체크포인트 루프는 살아 있으며, memory guard와 deadline stop 설정도 유지 중이다.

## 2026-05-25T10:31Z checkpoint 보존 정책 교정

- 문제: 최초 운영 설정에서 `--max-checkpoints-to-keep 8`을 사용해 최근 8개 epoch checkpoint만 남겼다.
- 영향: light eval 전체 평균 최고였던 `checkpoint_step_00024831`은 이미 checkpoint directory가 삭제되었고, evaluation summary만 남아 있다.
- 최고 기록:
  - 전체 평균 최고: `checkpoint_step_00024831`, avg 0.2954, summary `results/03_evals/public_benchmarks/pretrain_1p2b_election_only_scratch_v0_0_2_2026-05-22_134529/checkpoint_step_00024831/light_eval_2026-05-23_011322/summary.json`
  - 남아 있던 checkpoint 중 전체 평균 최고: `checkpoint_step_00126914`, avg 0.2677
  - 남아 있던 checkpoint 중 KR 평균 최고: `checkpoint_step_00140709`, `(kmmlu_pro+kobalt_700+click)/3 = 0.2067`
- 즉시 조치:
  - 보존 디렉터리 생성: `results/02_training_runs/pretrain_1p2b_election_only_scratch_v0_0_2_preserved_best_2026-05-25_1016`
  - hardlink로 보존:
    - `checkpoint_step_00126914`
    - `checkpoint_step_00140709`
    - `checkpoint_step_00146227`
  - 기존 run은 step 148,714 부근에서 중단했다.
  - 보존된 `checkpoint_step_00146227`에서 optimizer/scheduler state까지 resume했다.
  - 새 launcher: `scripts/launch_pretrain_1p2b_election_only_scratch_v0_0_2_resume_keepall_guarded.sh`
  - 새 runner: `scripts/run_pretrain_1p2b_election_only_scratch_v0_0_2_resume_keepall.sh`
  - 새 run dir: `results/02_training_runs/pretrain_1p2b_election_only_scratch_v0_0_2_resume_2026-05-25_103212`
  - 새 pid metadata: `results/02_training_runs/pids/pretrain_1p2b_election_only_scratch_v0_0_2_resume_keepall_2026-05-25_103150.json`
  - 새 train pid: 2126248
  - `--max-checkpoints-to-keep 1000`로 변경해 남은 기간 동안 사실상 checkpoint를 삭제하지 않도록 했다.
- 손실:
  - 마지막 보존 checkpoint가 `step 146,227`이라, 이전 run에서 `step 148,714`까지 진행된 약 2,487 step은 재실행된다.
  - 이는 약 0.90 epoch이며, checkpoint 보존 정책 교정을 위해 감수한 손실이다.
- 재시작 확인:
  - step 146,228부터 progress 기록 재개
  - GPU0 약 14.3 GiB, util 100%
  - memory guard 정상 작동
