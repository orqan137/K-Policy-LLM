# make_llm 2026-05-29 06:59 UTC scratch 런 재점검

## 목적

- 사용자 요청:
  - from-scratch LLM을 하고 있으므로 모든 요인을 다시 점검.
  - 현재 학습이 제대로 돌아가는지 확인.

## 현재 실행 중인 학습

### v0.0.5 official 3B scratch

- process:
  - memory guard PID: `2226567`
  - child script PID: `2226583`
  - trainer PID: `2226589`
- command:
  - `scripts/train_tiny_pretrain.py`
  - config: `configs/03_train/pretrain_3b_v0_0_5_scratch_one_epoch.yaml`
  - model config: `configs/02_model/make_llm_3.00b_2560h_48l_probe.yaml`
  - dataset: `data/05_datasets/pretrain/phase1_1p2b_361m_election_full_v0_0_3_2026-05-27_103921`
  - no `--resume-from`
- environment:
  - `CUDA_VISIBLE_DEVICES=0`
  - `EVAL_CUDA_VISIBLE_DEVICES=1`
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- lineage:
  - `resume_from: null`
  - `resume_model_only: false`
  - random init scratch.
- current snapshot:
  - step: `4,368 / 88,208`
  - optimizer_steps: `546`
  - tokens_seen: `17,891,328 / 361,299,968`
  - lr: `4.97e-5`
  - recent sec/step: about `3.50`
  - first checkpoint/eval step: `8,824`
  - estimated first checkpoint time: about `2026-05-29T11:20Z`
  - estimated finish without eval overhead: about `2026-06-01T16:35Z`
- resource:
  - GPU0 A6000 memory: about `29.8GiB / 49.1GiB`
  - GPU0 util: `100%`

### v0.0.3 1.2B scratch one-pass comparison

- process:
  - memory guard PID: `2234581`
  - child script PID: `2234597`
  - trainer PID: `2234603`
- command:
  - `scripts/train_tiny_pretrain.py`
  - config: `configs/03_train/pretrain_1p2b_v0_0_3_scratch_one_epoch_compare.yaml`
  - model config: `configs/02_model/make_llm_1.2b.yaml`
  - dataset: `data/05_datasets/pretrain/phase1_1p2b_361m_election_full_v0_0_3_2026-05-27_103921`
  - no `--resume-from`
- environment:
  - `CUDA_VISIBLE_DEVICES=2`
  - `EVAL_CUDA_VISIBLE_DEVICES=3`
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- lineage:
  - `resume_from: null`
  - `resume_model_only: false`
  - random init scratch comparison run.
- current snapshot:
  - step: `1,557 / 88,208`
  - optimizer_steps: `194`
  - tokens_seen: `6,377,472 / 361,299,968`
  - lr: `3.55e-5`
  - recent sec/step: about `1.61`
  - first checkpoint/eval step: `8,824`
  - estimated first checkpoint time: about `2026-05-29T10:15Z`
  - estimated finish without eval overhead: about `2026-05-30T21:50Z`
- resource:
  - GPU2 RTX 4000 Ada memory: about `14.2GiB / 20.5GiB`
  - GPU2 util: `100%`

## Shared Data And Tokenizer

- tokenizer:
  - `data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model`
  - BPE 64K
  - byte fallback enabled
  - identity normalization
  - 20 user-defined symbols
- dataset:
  - `data/05_datasets/pretrain/phase1_1p2b_361m_election_full_v0_0_3_2026-05-27_103921`
  - blocks: `88,208`
  - tokens: `361,299,968`
  - seq_len: `4,096`
  - tensor shape: `[88208, 4096]`
  - base tokens: `349,999,104`
  - election extra tokens: `11,300,864`
  - election extra ratio: `3.13%` of final blocks
- model context:
  - both model configs have `max_position_embeddings: 4096`.
  - dataset seq_len is `4096`, so context length is aligned.

## Training Discipline

- both active pretrain runs:
  - random init scratch
  - no checkpoint resume
  - one full packed dataset pass
  - `save_every_steps=8824`
  - `eval_public_on_save`
  - `public_eval_monitor_metric=overall_avg`
  - `best_checkpoint_name=checkpoint_best_public_macro`
  - no public early stop
- corrected relative to earlier failures:
  - no `kr_avg` early stop.
  - no ambiguous `checkpoint_best_public` macro/KR naming.
  - no version-crossing checkpoint resume.
  - v0.0.3 comparison is explicitly a comparison run, not silently replacing v0.0.5.

## Resource And Conflict Check

- host memory at check:
  - `MemAvailable ~= 185GiB`
  - swap: `0B`
- disk:
  - `/DATA` available: about `7.6T`
- active GPUs:
  - GPU0: v0.0.5 training
  - GPU1: idle, reserved for v0.0.5 public eval
  - GPU2: v0.0.3 comparison training
  - GPU3: idle, reserved for v0.0.3 public eval
  - GPU4: idle
- no active `evaluate_public_benchmarks.py` process at the check time.
- first checkpoint/eval conflict assessment:
  - v0.0.3 eval uses GPU3.
  - v0.0.5 eval uses GPU1.
  - no eval GPU overlap.

## Log Health

- searched both active memory_guard/train logs for:
  - `traceback`
  - `out of memory`
  - `cuda error`
  - `runtimeerror`
  - `exception`
  - `nan`
  - `inf`
  - `error`
- result:
  - no matches.
- checkpoint directories:
  - none yet for either active run.
  - this is expected because both are before step `8,824`.

## Remaining Risks

1. Data risk:
   - current dataset includes election XLSX/turnout table tokens.
   - this follows the latest "전체 데이터" decision, but it remains a possible source of numeric memorization, leakage-like behavior, or domain over-bias.

2. Scale/data sufficiency:
   - 361M tokens is small for true from-scratch 3B.
   - This run is "correct under the assignment/user constraints", not guaranteed to produce a strong general LLM.

3. Evaluation noise:
   - light public eval uses 50 examples per benchmark.
   - first checkpoint results should be treated as a gate, not final proof.

4. Checkpoint/eval not yet proven:
   - no active run has reached first save/eval point.
   - next critical validation is checkpoint save + public light eval success at step `8,824`.

## Current Judgment

- Both active runs are currently running correctly.
- Both satisfy the from-scratch weight-lineage requirement.
- The resource layout is safe at this check.
- The main unresolved question is not process correctness; it is model quality/data suitability after checkpoint evaluation.
- Do not launch SFT, DPO, PPO, or GRPO until at least the first pretrain checkpoint/eval gate is observed.
