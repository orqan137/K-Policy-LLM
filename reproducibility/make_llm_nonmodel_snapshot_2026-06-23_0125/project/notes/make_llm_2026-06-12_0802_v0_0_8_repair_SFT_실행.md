# make_llm v0.0.8 repair SFT 실행 기록

- 작성 시각: 2026-06-12 08:02 UTC
- 목적: v0.0.8 CPT 체크포인트에 보강된 사후학습 SFT curriculum을 적용하여 단답 QA, 산술 QA, 근거 부족 거절, 법률/정책 쟁점 구조화, 회의록/법률안 기반 응답 형식을 개선하였다.
- 실행 성격: 진단 및 개선용 adapted run이다. 현재 사용 가능한 v0.0.8 체크포인트는 64K 토크나이저 계열이고, 새 repair curriculum은 v0.0.9 80K 기준으로도 검증된 텍스트 pack이므로, 이번 실행은 64K 토크나이저로 재검증한 별도 runtime SFT pack을 사용하였다. 공식 v0.0.9 lineage로 보고하지 않는다.

## 입력

- base checkpoint: `/DATA/castle/projects/make_llm/results/02_training_runs/pretrain_1p2b_v0_0_8_step190464_cpt_law_policy_rtx_initweights_2026-06-12_051709/checkpoint_final`
- source repair pack: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v0_0_9_posttrain_repair_curriculum_2026-06-12_074210`
- runtime SFT pack: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v0_0_8_adapted_sft_repair_curriculum_64k_seq2048_2026-06-12_0801`
- tokenizer: `/DATA/castle/projects/make_llm/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model`
- model config: `/DATA/castle/projects/make_llm/configs/02_model/make_llm_1.2b.yaml`

## 데이터 검증

- runtime pack 크기: 318MB
- SFT train: 45,246건
- SFT val: 4,889건
- SFT eval: 3,762건
- 64K tokenizer, seq_len 2048 기준 초과 row: 0
- 빈 prompt/completion: 0
- 원본 repair train 45,248건 중 2건은 64K tokenizer 기준 2048 토큰 초과라 runtime pack에서 제외하였다. 원본 pack은 수정하지 않았다.

## 실행 설정

- canonical env: `/DATA/castle/envs/make_llm/.venv`
- device: RTX 4000 Ada GPU2만 노출, `CUDA_VISIBLE_DEVICES=2`, 학습 스크립트 내부 device는 `cuda:0`
- GPU0 A6000의 v0.0.8 pretraining은 건드리지 않는다.
- host RAM guard: `/DATA/castle/projects/workspace/scripts/memory_guard.sh wrap`
- seq_len: 2048
- micro_batch_size: 1
- gradient_accumulation_steps: 8
- learning_rate: 1e-5
- max_steps: 6000
- eval_every_steps: 500
- save_every_steps: 1000
- best checkpoint alias: `checkpoint_best_eval`
- max_checkpoints_to_keep: 4
- output root: `/DATA/castle/projects/make_llm/results/02_training_runs`
- log path: `/DATA/castle/projects/make_llm/results/run_logs/v0_0_8_step190464_cpt_sft_repair64k_adapted_2026-06-12_0802.log`

## 안전 점검

- `free -h` 기준 MemAvailable 약 190GiB였다.
- GPU0은 기존 pretraining이 사용 중이었다.
- GPU1-4는 실행 직전 0MiB 사용 상태였다.
- `/DATA/castle` 바깥 쓰기는 계획하지 않았다.

## 2026-06-12 08:12 UTC 업데이트

- 단순 `nohup ... &` 실행은 코덱스 실행 세션 정리 과정에서 래퍼가 바로 종료되어 사용하지 않기로 하였다.
- foreground debug 중 생성된 부분 run은 다음과 같다. 이 run은 timeout/정리 과정에서 중단되었으므로 최종 결과로 사용하지 않는다.
  - `/DATA/castle/projects/make_llm/results/02_training_runs/v0_0_8_step190464_cpt_sft_repair64k_adapted_2026-06-12_080754`
- 실제 진행 중인 run은 `tmux`와 memory guard로 재실행하였다.
  - tmux session: `make_llm_sft_v008_repair_0810`
  - tmux pane pid: `3427549`
  - memory guard pid: `3427553`
  - python child pid: `3427568`
  - active run dir: `/DATA/castle/projects/make_llm/results/02_training_runs/v0_0_8_step190464_cpt_sft_repair64k_adapted_2026-06-12_080927`
  - tmux log: `/DATA/castle/projects/make_llm/results/run_logs/v0_0_8_step190464_cpt_sft_repair64k_adapted_2026-06-12_0810.tmux.log`
  - memory guard 및 Python log: `/DATA/castle/projects/make_llm/results/run_logs/v0_0_8_step190464_cpt_sft_repair64k_adapted_2026-06-12_0810.memory_guard.log`
- 08:10 UTC 기준 GPU2 VRAM은 약 11.9GB, GPU2 utilization은 약 77%, MemAvailable은 약 187GiB였다.
- 08:10 UTC 기준 step 로그가 정상 출력되었고, 초기 loss는 4.42에서 2점대까지 내려가기 시작하였다.
