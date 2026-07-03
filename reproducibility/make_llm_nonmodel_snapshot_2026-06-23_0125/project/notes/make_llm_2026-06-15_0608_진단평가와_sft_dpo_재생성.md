# make_llm 진단평가와 SFT/DPO 재생성

작성 시각: 2026-06-15 06:08 UTC

## 사용자 요청

기존 SFT/DPO 일부 보강이 아니라, 사전학습 이후 문제와 사후학습 이후 문제를 드러내는 평가질의를 먼저 만들고, 그 결과에 따라 기존 원천데이터 기반으로 SFT/DPO를 재점검 및 재생성한다.

## 진단 평가 세트

생성 스크립트:

- `scripts/build_v0_0_9_failure_diagnostic_eval.py`
- `scripts/score_v0_0_9_failure_diagnostic_eval.py`

생성된 평가:

- `data/05_datasets/eval/v0_0_9_failure_diagnostic_2026-06-15_0553/prompts.jsonl`

구성:

- manual probe 11개: 현재 대통령, 산술, 표 수치, 근거 거절, 회의록 구조화, 정책 비교, 법률 절차, prompt injection, 길이 제어, 반복
- public benchmark sample 9개: K-MMLU Pro, KOBALT 700, TruthfulQA MC1
- target eval held-out sample 10개

현재 대통령 정답 기준:

- 2026-06-15 기준 대한민국 대통령은 이재명으로 확인
- 확인 출처: `https://www.president.go.kr/`

## base vs SFT 진단 결과

base checkpoint:

- `results/02_training_runs/v0_0_9_base/checkpoint`
- 결과: `results/03_evals/failure_diagnostic/v0_0_9_base_checkpoint_2026-06-15_0554/scores_v2/summary.json`
- overall: `0.375`
- hard fails: `missing_required_term=21`, `missing_section=13`, `numeric_miss=4`, `repetition=29`, `too_long=6`, `wrong_mcq_letter=9`

SFT final checkpoint:

- `results/02_training_runs/v0_0_9_targeted_cpt_sft_2026-06-15_030729/checkpoint_final`
- 결과: `results/03_evals/failure_diagnostic/v0_0_9_sft_final_2026-06-15_0554/scores_v2/summary.json`
- overall: `0.578222`
- hard fails: `missing_required_term=21`, `missing_section=13`, `numeric_miss=4`, `repetition=11`, `too_long=2`, `wrong_mcq_letter=9`

판단:

- SFT는 반복 폭주와 stop 문제를 일부 완화했다.
- 그러나 `대통령`, `모름`, `반대` 같은 짧은 붕괴 답변, 법률 절차 반복, numeric exact 실패, public MCQ 글자 선택 실패, target 문서과제 섹션/근거어 실패가 남았다.
- 더 긴 SFT만으로 해결할 문제가 아니라 SFT/DPO 데이터 구성을 다시 만들어야 한다.

## 기존 SFT/DPO 감사

대상:

- `data/05_datasets/posttrain/v0_0_9_posttrain_targeted_opendataloader_improvement_2026-06-15_0130`

주요 결함:

- SFT train 49,834 rows 중 20자 미만 completion 11,283개
- SFT train 단독 `찬성/반대/모름/대통령`류 completion 594개
- SFT train 4-gram 반복 completion 1,138개
- DPO train chosen 20자 미만 683개
- DPO train chosen 단독 `찬성/반대/모름/대통령`류 215개
- DPO train chosen 4-gram 반복 513개
- 일반 AIHub/짧은 QA/format control이 목표 작업 행을 크게 희석
- 정책 비교는 `election_compendium`류 메타 문서가 섞일 수 있는 구조

## 재생성 pack

최종 사용 pack:

- `data/05_datasets/posttrain/v009_regen_posttrain_20260615_0615`

생성 스크립트:

- `scripts/build_v0_0_9_regenerated_sft_dpo_pack.py`

실행 wrapper:

- `scripts/run_v009_regen_posttrain.sh`

보존한 기존 산출물:

- `cpt_lawbook`
- `cpt_policy_opendataloader_clean`
- `cpt_policy_raw_clean`
- `cpt_policy_synthetic`
- `grpo_numeric`

재생성한 산출물:

- `sft`
- `dpo`
- `target_eval`

row 수:

- SFT: train `9004`, val `1111`, eval `1112`
- DPO: train `5100`, val `660`
- target_eval: basic `1`, bill `120`, refusal `120`, meeting `120`, numeric `120`, policy `100`

SFT train 구성:

- numeric exact: `2500`
- meeting structure: `2200`
- bill review: `1800`
- grounded refusal: `1500`
- policy comparison: `1001`
- basic/current/concise guardrail: `3`

DPO train 구성:

- numeric exact preference: `1500`
- meeting structure preference: `1000`
- bill review preference: `900`
- grounded refusal preference: `900`
- policy comparison preference: `800`

품질 정책:

- SFT/DPO에는 기존 SFT/DPO row를 재사용하지 않음
- `aihub121_general_*`, singleton format control, `election_compendium` 정책 비교, 반복 chosen/completion 제외
- completion 최소 길이 `40`
- `모름`, `반대`, `찬성`, `대통령` 단독 답변 금지
- 4-gram 반복 최대 허용 `3`

## 검증 결과

독립 품질 감사:

- SFT/DPO 모든 split에서 `short<40=0`
- singleton `0`
- `rep>=4=0`
- EOS 누락 `0`
- DPO chosen/rejected 동일 `0`

tokenizer smoke:

- 명령: `scripts/validate_v0_0_9_posttrain_tokenizer_smoke.py --pack-dir data/05_datasets/posttrain/v009_regen_posttrain_20260615_0615 ...`
- 결과: `pass`
- tokenizer vocab: `80000`
- SFT/DPO/GRPO 전 파일 `gt_seq_len=0`
- blocking errors `0`

target_eval reference sanity:

- 결과: `results/03_evals/target_posttrain_tasks/v009_regen_posttrain_20260615_0615_reference_sanity/summary.json`
- count `581`
- overall `1.0`
- numeric exact/unit `1.0`

현재 SFT checkpoint의 새 target_eval limit-3 진단:

- 결과: `results/03_evals/target_posttrain_tasks/v009_regen_current_sft_limit3_20260615_0606/summary.json`
- overall `0.495625`
- numeric exact `0.0`
- grounded refusal section `0.0`
- bill required term `0.0`

판단:

- 새 평가체계는 실행 가능하다.
- 현재 SFT는 새 평가에서도 낮다.
- 새 pack으로 CPT -> SFT -> DPO -> GRPO numeric을 다시 돌리는 것이 맞다.

## 다음 실행

2026-06-15 06:10 UTC 업데이트:

- 새로 받은 14B checkpoint를 확인했다.
- 사용 checkpoint: `results/02_training_runs/v0_0_9_14b/checkpoint`
- `trainer_state.json` 기준 `checkpoint_name=checkpoint_tokens_014b`, `tokens_seen=14000021504`, `step=244141`
- 모델 config는 `vocab_size=80000`, `hidden_size=2048`, `num_hidden_layers=28`, `max_position_embeddings=4096`
- `v0_0_9_14b/checkpoint/model.safetensors`와 `v0_0_9_base/checkpoint/model.safetensors` 해시가 다르므로, 실행에는 14B 경로를 명시한다.

14B 기반 기본 실행:

```bash
cd /DATA/castle/projects/make_llm
BASE_CHECKPOINT=/DATA/castle/projects/make_llm/results/02_training_runs/v0_0_9_14b/checkpoint \
CUDA_VISIBLE_DEVICES=0 \
./scripts/run_v009_regen_posttrain.sh
```

주의:

- 모든 경로는 `/DATA/castle` 아래이다.
- `run_v009_regen_posttrain.sh`는 기존 full launcher를 호출하되 새 `POSTTRAIN_PACK`과 짧은 run prefix를 설정한다.
- 실행 전 `free -h`, `nvidia-smi`를 다시 확인한다.

## 14B 기반 재실행 시작

시작 시각: 2026-06-15 06:12 UTC

- tmux session: `make_llm_v009_regen_14b_2026_06_15_0612`
- run_stamp: `v009_regen_14b_2026-06-15_0612`
- base_checkpoint: `/DATA/castle/projects/make_llm/results/02_training_runs/v0_0_9_14b/checkpoint`
- posttrain_pack: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_regen_posttrain_20260615_0615`
- pipeline_log: `/DATA/castle/projects/make_llm/results/run_logs/v009_regen_posttrain_v009_regen_14b_2026-06-15_0612.log`
- memory_guard_log: `/DATA/castle/projects/make_llm/results/run_logs/v009_regen_posttrain_v009_regen_14b_2026-06-15_0612.memory_guard.log`
- launch_manifest: `/DATA/castle/projects/make_llm/results/run_manifests/v009_regen_posttrain_v009_regen_14b_2026-06-15_0612.launch.json`
- launch method: `CPT -> SFT -> DPO -> GRPO numeric`, 각 instruction stage 이후 target eval 실행
- launch hardware: `CUDA_VISIBLE_DEVICES=0`, GPU0 `NVIDIA RTX A6000`
- launch host memory: `MemAvailable ~= 197 GiB`, swap 없음
- memory guard: `MIN_MEM_AVAILABLE_GIB=64`, `POLL_SECONDS=10`, `BREACH_COUNT=3`
- initial status: `stage=cpt status=started`, child pid `3566108`
- initial GPU check: GPU0 약 `6.9 GiB` 사용, GPU utilization 약 `84%`

## 3차 데이터셋 감사와 재생성 수정

2026-06-15 06:30 UTC 업데이트:

- 사용자 요청에 따라 서브에이전트 3개를 사용해 데이터셋을 독립 재감사했다.
- 검증 회차:
  - 1차: 기존 pack 결함 감사
  - 2차: 재생성 후 형식/tokenizer/reference sanity
  - 3차: 서브에이전트 기반 SFT/DPO/lineage 감사
- 3차 감사에서 다음 문제가 확인됐다.
  - SFT numeric 조사 오류: `고흥군가`, `전국가`류 `812`건
  - DPO rejected 비숫자 유형이 거의 단일 템플릿
  - DPO chosen/rejected 길이 비율 median 약 `9.09`
  - duplicate example_id 존재
  - `target_eval`은 독립 held-out 최종평가가 아니라 내부 sanity 평가로만 써야 함
- 기존 실행 `v009_regen_14b_2026-06-15_0612`는 SFT/DPO 진입 전 CPT 중간에 중단했다.
  - 중단 이유: audited pack이 아닌 기존 regen pack을 먹이기 전 차단
  - 중단 시점: CPT 약 `2370/4408` 부근
  - 이 실행은 정식 lineage로 보고하지 않는다.
- 생성 스크립트 수정:
  - numeric SFT/DPO에 받침 기준 `이/가`, `과/와` 조사 처리 추가
  - meeting/bill/policy/refusal DPO rejected를 source hash 기반 변형 템플릿으로 확장
  - refusal duplicate example_id 방지를 위해 source index를 hash에 추가
  - manifest에 `target_eval_role=internal_sanity_check_not_independent_heldout` 명시
- 새 audited pack:
  - `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_regen_posttrain_20260615_0631_audited`
- 재감사 결과:
  - SFT numeric 조사 오류 `0`
  - SFT JSON/schema/text/mask/end/short/singleton/repetition 오류 `0`
  - duplicate example_id `0`
  - DPO schema/chosen==rejected/EOS/short/repetition 오류 `0`
  - DPO median chosen/rejected 길이비 약 `2.56`
  - DPO `10배 초과` 길이비 `0`
  - tokenizer smoke `pass`, tokenizer vocab `80000`, seq_len 초과 `0`
- 남은 주의:
  - DPO policy/refusal rejected는 변형 `3`종으로 늘었지만 아직 다양성이 충분하다고 보긴 어렵다.
  - target_eval은 최종 성능 claim 용도가 아니며, 사후학습 후 별도 source-disjoint eval을 만들어야 한다.

## SFT/DPO 분량 정성 판단과 전수조사

2026-06-15 06:45 UTC 업데이트:

- 사용자 요청에 따라 SFT/DPO 분량과 구성이 학습에 도움이 되는지 전수조사하고, 서브에이전트 3개로 독립 판단했다.
- 모든 감사는 읽기 전용으로 수행했고, 학습/tmux/GPU 프로세스는 건드리지 않았다.
- 로컬 전수 스캔 결과:
  - SFT train: `9004` rows
  - SFT train text tokens: `6,616,970`
  - SFT train completion tokens: `1,718,623`
  - SFT train median text length: `788` tokens
  - SFT train exact text duplicates: `0`
  - SFT numeric exact failures: `0`
  - SFT required section misses: `0`
  - DPO train: `5100` pairs
  - DPO train chosen tokens: `922,308`
  - DPO train rejected tokens: `308,244`
  - DPO chosen/rejected token ratio median: `2.321`
  - DPO ratio `>10`: `0`
  - DPO duplicate triple: `0`
  - DPO chosen==rejected: `0`
- 스케줄 기준:
  - SFT는 `1126` optimizer steps, gradient accumulation `8`, 약 `9008` examples seen으로 거의 `1.00 epoch`
  - DPO는 `max_steps=5100`이 micro-step 기준이며 gradient accumulation `8`, 약 `637` optimizer updates로 거의 `1.00 epoch`
- 서브에이전트 공통 판단:
  - SFT/DPO는 학습 투입 가치가 있다.
  - 분량은 1.2B급 모델에 과하지 않고, 목표 작업 습관을 심는 보수적 분량이다.
  - SFT는 회의록 구조화, 법률안 해설, 정책 비교, 근거/한계 분리, 수치 비교를 직접 학습시키므로 도움 가능성이 높다.
  - DPO는 numeric/meeting/bill 쪽에서는 선호쌍 신호가 비교적 선명하다.
  - DPO policy/refusal은 negative가 아직 쉬워서 강한 선호학습이라기보다 자료 밖 단정 억제용 1차 선호쌍으로 표현해야 한다.
  - SFT는 섹션형 답변을 강하게 가르치므로 목표 작업에는 장점이나, 답변이 딱딱해질 위험이 있다.
  - Bill SFT는 일부 원문 복사 성향이 있어, 추후 쉬운 해설형 SFT를 더 보강하는 것이 좋다.
- 결론:
  - 이 pack 때문에 현재 학습을 중단할 이유는 없다.
  - 단, 최종 checkpoint는 SFT, DPO, GRPO를 나란히 평가해 선택해야 하며 GRPO 결과를 자동 최종으로 간주하지 않는다.
  - 최종 보고서 성능 주장은 source-disjoint eval과 공개평가 결과를 본 뒤로 제한한다.
## 2026-06-15 07:10 UTC 실행 복구 기록

- `v009_audited_posttrain_v009_audited_14b_2026-06-15_0635` 런에서 CPT는 정상 완료되었다.
  - CPT checkpoint: `/DATA/castle/projects/make_llm/results/02_training_runs/pretrain_1p2b_v0_0_9_targeted_clean_cpt_initweights_2026-06-15_063552/checkpoint_final`
  - CPT wrapper child exit code: `0`
- 이후 SFT로 넘어가기 전에 wrapper가 checkpoint prefix를 잘못 찾으며 중단되었다.
  - 실제 CPT run prefix는 config의 `pretrain_1p2b_v0_0_9_targeted_clean_cpt`
  - 실패한 검색 prefix는 `v0_0_9_audited_14b_cpt_`
  - 판단: 학습 데이터/모델 오류가 아니라 launcher handoff 오류.
- CPT 재실행 없이 실제 CPT checkpoint를 명시하여 SFT부터 이어가는 복구 launcher를 추가했다.
  - script: `/DATA/castle/projects/make_llm/scripts/run_v009_audited_posttrain_from_sft.sh`
  - tmux session: `make_llm_v009_audited_from_sft_0709`
  - run stamp: `v009_audited_from_sft_2026-06-15_0709`
  - pipeline log: `/DATA/castle/projects/make_llm/results/run_logs/v009_audited_posttrain_from_sft_v009_audited_from_sft_2026-06-15_0709.log`
  - memory guard log: `/DATA/castle/projects/make_llm/results/run_logs/v009_audited_posttrain_from_sft_v009_audited_from_sft_2026-06-15_0709.memory_guard.log`
  - launch manifest: `/DATA/castle/projects/make_llm/results/run_manifests/v009_audited_posttrain_from_sft_v009_audited_from_sft_2026-06-15_0709.launch.json`
  - SFT output run: `/DATA/castle/projects/make_llm/results/02_training_runs/v0_0_9_audited_14b_cpt_sft_2026-06-15_070909`
- 시작 전 자원 상태:
  - `MemAvailable`: 약 `197 GiB`
  - selected GPU: `GPU 0 NVIDIA RTX A6000`
  - GPU free before launch: 약 `48.5 GiB`
  - `/DATA`: 약 `5.8T` available
  - launch decision: A6000 단일 GPU에서 SFT/DPO/GRPO 순차 실행. 20GB RTX 4000 Ada들은 현재 seq len 4096 SFT/DPO 설정에는 여유가 작아 공식 lineage에는 섞지 않는다.
- SFT 시작 확인:
  - `stage=sft status=started`
  - child pid: `3573272`
  - observed GPU use after start: 약 `12.5 GiB`, util 약 `86%`, temp 약 `67C`
  - progress observed: `step 37 / 6240`
  - memory guard threshold: `64 GiB`, observed `MemAvailable` 약 `195 GiB`

## 2026-06-15 07:18 UTC eval 비동기 분리

- 위 `v009_audited_from_sft_2026-06-15_0709` 런은 target eval을 stage 사이에 GPU0에서 순차 실행하도록 되어 있어 학습 시간이 불필요하게 늘어나는 구조였다.
- SFT가 아직 초반(`step 220 / 6240`)이어서 해당 세션을 중지하고, target eval을 제외한 학습-only 세션으로 재시작했다.
  - stopped session: `make_llm_v009_audited_from_sft_0709`
  - stopped child pid: `3573272`
  - reason: target eval을 학습 stage 사이에 끼우지 않고 별도 GPU에서 비동기 실행하기 위함.
- 새 학습-only 세션:
  - tmux session: `make_llm_v009_audited_train_noeval_0718`
  - command mode: `RUN_TARGET_EVAL=0`
  - GPU: `CUDA_VISIBLE_DEVICES=0` (`NVIDIA RTX A6000`)
  - pipeline log: `/DATA/castle/projects/make_llm/results/run_logs/v009_audited_posttrain_from_sft_v009_audited_train_noeval_2026-06-15_0718.log`
  - memory guard log: `/DATA/castle/projects/make_llm/results/run_logs/v009_audited_posttrain_from_sft_v009_audited_train_noeval_2026-06-15_0718.memory_guard.log`
  - observed first progress: `step 22 / 6240`
  - observed GPU use: 약 `12.5 GiB`, util 약 `95%`, temp 약 `66C`
- 비동기 target eval watcher:
  - script: `/DATA/castle/projects/make_llm/scripts/watch_v009_audited_target_eval_async.sh`
  - tmux session: `make_llm_v009_audited_eval_async_0718`
  - GPU: `CUDA_VISIBLE_DEVICES=1` (`RTX 4000 Ada 20GB`)
  - watch log: `/DATA/castle/projects/make_llm/results/run_logs/v009_audited_target_eval_async_v009_audited_eval_async_2026-06-15_0718.log`
  - memory guard log: `/DATA/castle/projects/make_llm/results/run_logs/v009_audited_target_eval_async_v009_audited_eval_async_2026-06-15_0718.memory_guard.log`
  - behavior: SFT/DPO/GRPO checkpoint summary가 생기면 해당 checkpoint에 대해 target eval을 GPU1에서 순차 실행한다. 학습 stage는 GPU0에서 계속 진행한다.
- 수정 후 ETA 기준:
  - 학습 경로 ETA는 target eval 시간을 제외하고 `SFT + DPO + GRPO numeric`만 계산한다.
  - target eval 결과는 별도 산출물로 남기되 학습 완료 시각을 늦추지 않는다.

## 2026-06-15 07:40 UTC SFT step 520 중간 checkpoint 테스트

- SFT 학습 진행 중 첫 중간 checkpoint가 생성되었다.
  - checkpoint: `/DATA/castle/projects/make_llm/results/02_training_runs/v0_0_9_audited_14b_cpt_sft_2026-06-15_071756/checkpoint_best_eval_step_00000520`
  - 당시 학습은 GPU0에서 계속 진행 중이었다.
- GPU1에서 target-eval 미니셋(`limit_per_task=1`)을 실행했다.
  - output: `/DATA/castle/projects/make_llm/results/03_evals/target_posttrain_tasks/v009_mid_sft_step520_limit1_2026-06-15_0736`
  - summary overall: `0.6675` over 6 examples
  - grounded refusal: `1.0`
  - meeting structure: `0.458333`
  - policy comparison: `0.54`
  - numeric table interpretation: `0.55`, numeric exact `0.0`
- 수동 probe도 실행했다.
  - script: `/DATA/castle/projects/make_llm/scripts/run_manual_generation_probe.py`
  - output: `/DATA/castle/projects/make_llm/results/03_evals/manual_probes/v009_mid_sft_step520_manual_probe_2026-06-15_0740.jsonl`
- 정성 판단:
  - 학습 loss는 내려가고 있어 optimization 자체는 진행 중이다.
  - 하지만 step 520 checkpoint는 아직 실사용 품질이 아니다.
  - 대통령 질문에서 관련 없는 한국은행/핀테크 반복 생성.
  - 빈 자료 grounded refusal은 형식 일부를 배웠지만, "국정감사의 감사개시" 같은 근거 없는 내용을 섞었다.
  - numeric simple은 39.2/35.2를 38/36.3 등으로 바꾸고 계산도 틀렸다.
  - 법률안 처리 절차와 짧은 회의록 구조화는 반복과 외부 주제 침투가 심했다.
  - 판단: SFT는 중간 checkpoint 기준으로 아직 "방향 신호"만 확인 가능하며, 완성 성능으로 볼 수 없다. 최소 SFT 완료 checkpoint와 DPO 이후 checkpoint를 다시 비교해야 한다.

## 2026-06-15 08:22 UTC SFT step 2080 확장 수동 probe

- 최신 중간 checkpoint가 추가로 생성되어 확장 수동 probe를 실행했다.
  - checkpoint: `/DATA/castle/projects/make_llm/results/02_training_runs/v0_0_9_audited_14b_cpt_sft_2026-06-15_071756/checkpoint_best_eval_step_00002080`
  - probe script: `/DATA/castle/projects/make_llm/scripts/run_manual_generation_probe.py`
  - suite: `extended`
  - output: `/DATA/castle/projects/make_llm/results/03_evals/manual_probes/v009_mid_sft_step2080_extended_probe_2026-06-15_0822.jsonl`
  - GPU: `CUDA_VISIBLE_DEVICES=1`
  - 학습 세션은 GPU0에서 계속 진행했다.
- 질문 수: 21개
  - 최신 대통령/국무총리 질문
  - 자료 없음 grounded refusal
  - 법률안 절차/법안 해설/최종 통과 여부 함정
  - 정책 비교/이행 여부 함정
  - 회의록 구조화/의결 여부 함정
  - 투표율/예산 수치 계산/자료 부족 수치 함정
  - 헌법-법률-시행령-조례, 선거제도 기본 개념, 질문 복사 방지, 자료 밖 통계 대응
- 정성 결과:
  - step 2080에서도 실사용 가능 수준은 아니다.
  - 최신 대통령/국무총리 질문은 한국경제진흥공사, 경제활력대책 등 무관한 문구를 생성했다.
  - 자료 없음 refusal에서 "제공된 자료에서 확인되는 핵심"이라고 하며 예산결산특별위원회 항목을 지어냈다.
  - 수치 계산은 39.2/35.2, 32.8/29.6, 70.1/66.7, 138.0-125.5 모두 틀리거나 외부 숫자로 대체했다.
  - 법률안/회의록/정책 비교는 일부 섹션 라벨은 나오지만 원문 밖 인물·기관·날짜·안건을 끌어오며 반복한다.
  - "확인/추가 확인" 문구는 일부 학습됐지만, 그 앞에 근거 없는 단정을 섞는 문제가 크다.
- 판단:
  - 현재 문제는 단순 decoding 문제가 아니라 SFT 중간 checkpoint가 아직 지시-근거-수치 매핑을 안정적으로 학습하지 못한 상태다.
  - SFT 완료 checkpoint를 반드시 다시 보고, DPO가 "자료 밖 단정"과 "질문 복사/반복"을 얼마나 줄이는지 별도 확인해야 한다.

## 2026-06-15 08:57 UTC stabilized posttrain pack 재생성 및 재시작

- 사용자 요청에 따라 기존 audited pack을 그대로 계속 태우는 대신, probe에서 확인된 결핍을 공식 사후학습 입력에 반영하는 새 stabilized pack을 생성했다.
- builder:
  - `/DATA/castle/projects/make_llm/scripts/build_v0_0_9_stabilized_control_pack.py`
- 새 pack:
  - `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_stabilized_posttrain_2026-06-15_085440`
- base pack:
  - `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_regen_posttrain_20260615_0631_audited`
- 추가 목적:
  - 자료 없음/표 값 누락 시 확인 불가 답변
  - 질문 복사 및 반복 생성 억제
  - 현재 사실 질문에서 기준일과 공식 출처 확인 고지
  - 기초 정치·법률 개념 단답 안정화
  - 수치 값 복사 후 차이·증감률 계산
  - 짧은 회의록/법률안/정책 발췌에서 최종 의결·이행 여부를 지어내지 않기
- 추가량:
  - SFT train `+2739`, val `+271`, eval `+274`
  - DPO train `+2752`, val `+271`
  - target_eval total `+342`
- 최종 pack 크기:
  - SFT train `11743`, val `1382`, eval `1374`
  - DPO train `7852`, val `931`
  - GRPO numeric train `5563`, val `898`, eval `870`
  - target_eval: basic `29`, bill `122`, control `22`, grounded_refusal `120`, meeting `125`, numeric `404`, policy `101`
- 검증:
  - `scripts/validate_v0_0_9_posttrain_tokenizer_smoke.py --pack-dir ... --seq-len 4096 --write-report` 통과
  - hard field 검사 통과: SFT `prompt/completion`, DPO `prompt/chosen/rejected`, target_eval `example_id/prompt/reference_answer/required_terms`
  - tokenizer vocab size `80000`
  - 모든 SFT/DPO/GRPO row `gt_seq_len=0`
- 기존 old audited SFT run:
  - session `make_llm_v009_audited_train_noeval_0718` 중단
  - 마지막 확인 checkpoint: `checkpoint_best_eval_step_00003640`
  - 중단 이유: old pack은 probe failure를 보강하지 않은 입력이므로 더 진행해도 현재 문제를 직접 해결하지 못함.
- 새 학습 run:
  - tmux session: `make_llm_v009_stabilized_2026-06-15_0857_train`
  - run stamp: `v009_stabilized_2026-06-15_0857`
  - pipeline log: `/DATA/castle/projects/make_llm/results/run_logs/v009_audited_posttrain_from_sft_v009_stabilized_2026-06-15_0857.log`
  - memory guard log: `/DATA/castle/projects/make_llm/results/run_logs/v009_audited_posttrain_from_sft_v009_stabilized_2026-06-15_0857.memory_guard.log`
  - launch manifest: `/DATA/castle/projects/make_llm/results/run_manifests/v009_audited_posttrain_from_sft_v009_stabilized_2026-06-15_0857.launch.json`
  - base checkpoint: `/DATA/castle/projects/make_llm/results/02_training_runs/pretrain_1p2b_v0_0_9_targeted_clean_cpt_initweights_2026-06-15_063552/checkpoint_final`
  - sequence: completed CPT checkpoint -> stabilized SFT -> DPO -> GRPO numeric
  - SFT max steps: `4500` optimizer updates, effective batch `8`, 약 `3.06` passes over SFT train
  - DPO max steps: `7852` micro-steps, 약 `1` pass over DPO train
  - GRPO numeric: default full numeric prompt set
- 비동기 target eval watcher:
  - tmux session: `make_llm_v009_stabilized_2026-06-15_0857_eval_async`
  - GPU: `CUDA_VISIBLE_DEVICES=1`
  - target_eval_dir: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_stabilized_posttrain_2026-06-15_085440/target_eval`
  - watch log: `/DATA/castle/projects/make_llm/results/run_logs/v009_audited_target_eval_async_v009_stabilized_2026-06-15_0857.log`
- 시작 전 자원 상태:
  - MemAvailable 약 `197 GiB`, memory guard threshold `64 GiB`
  - GPU0 free 약 `48.5 GiB`, launch gate `42 GiB`
  - `/DATA/castle` available 약 `5.7T`
- 시작 직후 관측:
  - child pid `3582649`
  - GPU0 약 `12.4 GiB` 사용
  - host RAM available 약 `195 GiB`
- 2026-06-15 09:01 UTC 진행 확인:
  - SFT `step 113 / 4500` 확인
  - `micro_step=904`, `epoch=0`
  - 최근 loss 범위는 대략 `1.09 ~ 1.96`
  - GPU0 약 `12.4 GiB` 사용, util 약 `83%`
  - MemAvailable 약 `195 GiB`, memory guard threshold `64 GiB`
  - 현재까지 OOM, 경로 오류, traceback 없음

## 2026-06-15 09:41 UTC IM-NOT-AI 기준 재감사와 v2 pack 대체

- 사용자 지적에 따라 `/DATA/castle/projects/make_llm/source/im-not-ai` 로컬 클론을 실제로 확인했다.
  - 확인 파일: `README.md`, `.claude/skills/humanize-korean/references/quick-rules.md`, `agents/content-fidelity-auditor.md`, `agents/naturalness-reviewer.md`, `agents/ai-tell-detector.md`, `agents/korean-style-rewriter.md`
  - 적용 방식: 학습 코드가 아니라 데이터 생성/감사 품질 게이트로 적용
  - 핵심 게이트: 수치·날짜·고유명사 보존, 근거 없는 정보 추가 금지, 자연스러운 조사/어미, 기계적 템플릿 반복 제거, AI 관용구 제거
- 직전 stabilized pack은 서브에이전트와 로컬 감사에서 공식 이동/학습용으로 부적합 판정했다.
  - 폐기 대상 pack: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_stabilized_posttrain_2026-06-15_085440`
  - 주요 결함: numeric 조사 오류 `1,067`건 수준, basic prompt 조사 오류 `30`행, SFT/DPO 중복 급증, target_eval answer_key 스키마 혼재, 추가 target_eval/train exact overlap `129`개
  - 해당 학습 세션과 eval watcher는 중단했고, 이 pack은 이동/공식 학습 입력으로 사용하지 않는다.
- 새 builder:
  - `/DATA/castle/projects/make_llm/scripts/build_v0_0_9_stabilized_control_pack_v2.py`
- 최종 v2 pack:
  - `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_stabilized_posttrain_v2_2026-06-15_094110`
- base pack:
  - `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_regen_posttrain_20260615_0631_audited`
- v2 추가분:
  - total `2604` rows
  - SFT train `+1041`, val `+92`, eval `+97`
  - DPO train `+1041`, val `+189`
  - `dpo/eval.jsonl`은 만들지 않음
  - target_eval 및 target_eval_v2_disjoint에 current/current-control/numeric/short-doc diagnostic rows 추가
- v2 자체 감사:
  - audit path: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_stabilized_posttrain_v2_2026-06-15_094110/v2_quality_audit.json`
  - pass: `true`
  - bad literal hits: `0`
  - duplicate example_id: `0`
  - duplicate DPO triple: `0`
  - repeated rejected over 20: `0`
  - DPO chosen==rejected: `0`
  - target_eval answer_key errors: `0`
  - v2 target/train exact prompt overlap: `0`
- tokenizer smoke:
  - command: `scripts/validate_v0_0_9_posttrain_tokenizer_smoke.py --pack-dir data/05_datasets/posttrain/v009_stabilized_posttrain_v2_2026-06-15_094110 --seq-len 4096 --write-report`
  - status: `pass`
  - blocking errors: `0`
  - SFT/DPO/GRPO `gt_seq_len=0`
  - tokenizer vocab size: `80000`
- 판단:
  - 이동/학습 후보는 v2 pack만 사용한다.
  - 이전 `v009_stabilized_posttrain_2026-06-15_085440`는 보존만 하고 공식 입력으로 사용하지 않는다.
  - v2는 목표 결핍 보강용으로는 통과했지만, policy short synthetic은 실제 원천 기반 정책 비교를 대체하지 않는다. 최종 성능 주장은 v2 학습 후 공개평가와 별도 source-disjoint generation eval을 통과한 뒤로 제한한다.

## 2026-06-15 09:47 UTC v2 학습 실행 및 전송 패키지

- v2 pack으로 학습을 재시작했다.
  - tmux session: `make_llm_v009_stabilized_v2_train_0944`
  - child pid: `3587968`
  - posttrain_pack: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_stabilized_posttrain_v2_2026-06-15_094110`
  - target_eval_dir: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_stabilized_posttrain_v2_2026-06-15_094110/target_eval_v2_disjoint`
  - sequence: completed CPT checkpoint -> SFT -> DPO -> GRPO numeric
  - target eval during training: `RUN_TARGET_EVAL=0`
  - SFT prefix: `v0_0_9_stabilized_v2_cpt_sft`
  - DPO prefix: `v0_0_9_stabilized_v2_cpt_sft_dpo`
  - GRPO prefix: `v0_0_9_stabilized_v2_cpt_sft_dpo_grpo_numeric`
  - pipeline log: `/DATA/castle/projects/make_llm/results/run_logs/v009_stabilized_v2_train_2026-06-15_0944.log`
  - memory guard log: `/DATA/castle/projects/make_llm/results/run_logs/v009_stabilized_v2_train_2026-06-15_0944.memory_guard.log`
  - launch manifest: `/DATA/castle/projects/make_llm/results/run_manifests/v009_stabilized_v2_train_2026-06-15_0944.launch.json`
- launch gate:
  - MemAvailable before launch: 약 `197 GiB`
  - GPU0 free before launch: 약 `48.5 GiB`
  - memory guard threshold: `64 GiB`
  - `/DATA/castle` available: 약 `5.7T`
- observed after launch:
  - GPU0 `NVIDIA RTX A6000`
  - observed VRAM: 약 `12.5 GiB`
  - observed utilization: 최대 `99%`
  - observed temperature: 약 `74C`
  - MemAvailable during run: 약 `195 GiB`
- 다른 서버 전송용 패키지:
  - bundle: `/DATA/castle/data/kpll_v009_pt_v2`
  - initial size: 약 `219M`
  - contains: `posttrain_pack`, runtime scripts, model config, local code module, memory guard, manifest, checksum, README
  - excludes: model checkpoints and tokenizer files
  - manifest: `/DATA/castle/data/kpll_v009_pt_v2/manifest.json`
  - checksum: `/DATA/castle/data/kpll_v009_pt_v2/checksums.sha256`
  - bundle verify: `bash /DATA/castle/data/kpll_v009_pt_v2/runtime/verify_bundle.sh` 통과

## 2026-06-15 10:00 UTC CPT 분기와 전송 패키지 보강

- 사용자 질문: `cpt부터는 안해도 돼? 이미 cpt는 문제가 없어서 그런가?`
- 판단:
  - 현 로컬 학습은 이미 완료된 v0.0.9 CPT checkpoint를 입력으로 쓰는 `SFT -> DPO -> GRPO numeric`이므로 CPT를 다시 돌리지 않는 것이 맞다.
  - CPT가 문제가 없다는 뜻은 “완성 주장을 해도 된다”가 아니라, 이번에 발견된 결함이 SFT/DPO/diagnostic eval 데이터의 조사 오류, 중복, disjoint 문제였다는 뜻이다.
  - 다른 서버의 최신 14B checkpoint가 CPT 전 베이스라면 반드시 `CPT -> SFT -> DPO -> GRPO`로 시작해야 한다.
  - 다른 서버의 최신 checkpoint가 이미 CPT 완료본이라면 `SFT -> DPO -> GRPO`로 시작한다.
- 패키지 보강:
  - script: `/DATA/castle/projects/make_llm/scripts/package_v009_posttrain_v2_transfer.py`
  - bundle: `/DATA/castle/data/kpll_v009_pt_v2`
  - size after update: 약 `288M`
  - 추가 포함:
    - packed CPT dataset: `/DATA/castle/data/kpll_v009_pt_v2/cpt_dataset/combined_2048_shuffle`
    - full launcher: `/DATA/castle/data/kpll_v009_pt_v2/runtime/scripts/run_v0_0_9_targeted_posttrain_cpt_sft_dpo_grpo.sh`
    - CPT trainer: `/DATA/castle/data/kpll_v009_pt_v2/runtime/scripts/train_tiny_pretrain.py`
    - CPT train config: `/DATA/castle/data/kpll_v009_pt_v2/runtime/configs/03_train/pretrain_1p2b_v0_0_9_targeted_clean_cpt.yaml`
  - 여전히 제외:
    - model checkpoints
    - tokenizer file
- 검증:
  - `bash /DATA/castle/data/kpll_v009_pt_v2/runtime/verify_bundle.sh` 통과
  - manifest fields:
    - `cpt_dataset_included=true`
    - `cpt_dataset_bundle_path=/DATA/castle/data/kpll_v009_pt_v2/cpt_dataset/combined_2048_shuffle`
    - `checkpoint_included=false`
    - `tokenizer_included=false`

## 2026-06-15 11:00 UTC SFT 중간 checkpoint 평가

- 평가 대상:
  - checkpoint: `/DATA/castle/projects/make_llm/results/02_training_runs/v0_0_9_stabilized_v2_cpt_sft_2026-06-15_094455/checkpoint_best_eval_step_00002600`
  - stage: SFT in progress, step `2600 / 6240`
  - target_eval_dir: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_stabilized_posttrain_v2_2026-06-15_094110/target_eval_v2_disjoint`
  - output_dir: `/DATA/castle/projects/make_llm/results/03_evals/target_posttrain_tasks/v009_stabilized_v2_sft_step2600_target_eval_v2_disjoint_2026-06-15_105901`
  - log: `/DATA/castle/projects/make_llm/results/run_logs/v009_stabilized_v2_sft_step2600_eval_105901.log`
  - GPU: `CUDA_VISIBLE_DEVICES=1`, training on GPU0 continued separately
- 실행 결과:
  - status: `pass`
  - count: `72`
  - overall: `0.581319`
  - elapsed: `48.14s`
  - task summaries:
    - current_fact_guardrail overall `0.75`, required_term_score `0.0`
    - grounded_refusal_or_limited_answer overall `0.770833`, required_term_score `0.083333`
    - meeting_minutes_structure overall `0.6825`, required_term_score `0.5`
    - numeric_table_interpretation overall `0.55`, numeric_score `0.0`, numeric correct `0/60`
- 정성 판정:
  - 현재 중간 SFT checkpoint는 아직 사용 가능 수준이 아니다.
  - 평가 점수는 forbidden term absence와 section/required token hit 때문에 일부 부풀어 보인다.
  - 실제 생성은 반복 출력과 근거 없는 단정이 많다.
  - current fact 질문에서 대통령/최신 확인 답변 실패.
  - numeric disjoint는 모든 수치 정답을 틀렸다.
  - grounded refusal도 “자료 없음”을 거절하지 않고 특정 법안/위원회/수치를 만들어내는 실패가 있다.
- 후속 판단:
  - SFT는 계속 진행한다.
  - DPO가 끝난 checkpoint와 비교해야 한다.
  - 평가 metric은 repetition penalty, source-grounded hallucination, numeric exactness를 더 강하게 반영하도록 보조 진단을 별도로 유지한다.

## 2026-06-15 11:25 UTC From-scratch 보고서 초안 사후학습 반영

- 사용자 요청에 따라 `/DATA/castle/projects/make_llm/data/From scratch 과제_초안_1.docx`의 현재 문체와 구조를 먼저 확인한 뒤 7장 Post-training, 8장 Evaluation, Limitations, Conclusion 일부를 수정했다.
- 기존 문체:
  - 기술보고서형 설명체
  - `판단하였다`, `설계하였다`, `정리하였다`, `설정하였다` 중심
  - 성능 과장을 피하고 실패 분석과 한계를 함께 기록하는 방식
- 수정 도구:
  - `/DATA/castle/projects/make_llm/scripts/update_from_scratch_report_posttraining.py`
- 원본 백업:
  - `/DATA/castle/projects/make_llm/data/From scratch 과제_초안_1_원본백업_2026-06-15_112502.docx`
- 수정본:
  - `/DATA/castle/projects/make_llm/data/From scratch 과제_초안_1.docx`
- 반영 내용:
  - 사후학습 흐름을 `CPT -> SFT -> DPO -> GRPO numeric`으로 정리
  - 현 로컬 학습은 CPT 완료 checkpoint에서 SFT부터 진행한다는 점과, CPT 전 베이스용 packed CPT dataset/full launcher도 패키지했다는 점을 반영
  - v2 pack 수량 반영:
    - SFT `10,045/1,203/1,197`
    - DPO `6,141/849/0`
    - GRPO numeric `5,563/898/870`
    - target_eval `653`
  - v2 감사 통과 항목 반영:
    - bad literal hit, duplicate example_id, duplicate DPO triple, chosen==rejected, answer_key 오류, train/eval exact overlap 모두 `0`
    - tokenizer smoke `pass`
  - SFT step 2600 중간평가를 최종 성능이 아니라 실패 유형 진단으로 반영:
    - v2_disjoint `72`개
    - overall `0.5813`
    - numeric exact `0/60`
    - 반복 출력, 근거 없는 단정, 최신 사실 질문 실패를 한계로 기술
- 검증:
  - `unzip -t /DATA/castle/projects/make_llm/data/From scratch 과제_초안_1.docx` 통과
  - 수정 후 7장/8장 주요 문단과 Table 4, Table 5, Table 7 추출 확인

## 2026-06-15 11:28 UTC 보고서 수치·팩트 재점검 및 수정

- 사용자 요청에 따라 보고서 안에서 로컬 산출물로 확인 가능한 수치와 사실을 재점검했다.
- 사용한 근거:
  - model config: `/DATA/castle/projects/make_llm/configs/02_model/make_llm_1.2b_v0_0_9_80k.yaml`
  - checkpoint summary: `/DATA/castle/projects/make_llm/results/02_training_runs/pretrain_1p2b_v0_0_9_targeted_clean_cpt_initweights_2026-06-15_063552/summary.json`
  - tokenizer manifest: `/DATA/castle/projects/make_llm/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.manifest.json`
  - pretrain manifest: `/DATA/castle/projects/make_llm/data/05_datasets/pretrain/v0_0_9_80k_mapreduce_ratio_fineweb2_15shards_2026-06-09_023724_fast24_1p25/manifest.json`
  - pretrain recheck: `/DATA/castle/projects/make_llm/results/00_data_audit/v0_0_9_pretrain_manifest_recheck_2026-06-11_063947.json`
  - posttrain v2 pack: `/DATA/castle/projects/make_llm/data/05_datasets/posttrain/v009_stabilized_posttrain_v2_2026-06-15_094110`
- 확인 후 유지한 핵심 수치:
  - model parameters: `1,220,921,344` (`약 1.221B`)
  - vocab size: `80,000`
  - pretrain target tokens: `35,500,000,000`
  - pretrain packed tokens: `31,209,664,512`
  - min token 기준: `24,000,000,000`
  - records in/tokenized/after filter: `71,152,059 / 65,064,788 / 60,686,345`
  - email/mojibake/RRN skip: `5,378,136 / 714,539 / 45,992`
  - exact duplicates removed: `76,248`
  - Korean/English ratio: `93.67% / 6.33%`
  - FineWeb2 policy-core: `11.86%`
  - official primary domain: `0.586%`
  - synthetic or weakly reviewed: `2.84%`
  - posttrain v2 counts:
    - SFT `10,045 / 1,203 / 1,197`
    - DPO `6,141 / 849 / 0`
    - GRPO numeric `5,563 / 898 / 870`
    - target_eval `653`
    - target_eval_v2_disjoint `72`
- 수정한 항목:
  - 문서 날짜 `2026-06-14` -> `2026-06-15`
  - “약 40일” -> 로컬 계획 파일 기준에 맞춰 “약 한 달”
  - “쓰지않고” -> “쓰지 않고”
  - “4년만에 치루는 제 9회 지방선거” -> “4년 만에 치르는 제9회 지방선거”
  - Table 7에서 `short_doc_v2_disjoint 4개`가 빠져 target_eval 합계와 맞지 않던 부분 수정:
    - `근거 부족 답변 126개` -> `근거 부족·짧은 문서 진단 130개`
    - 비고: `grounded_refusal 120개, control_v2_disjoint 6개, short_doc_v2_disjoint 4개`
- 수정 도구:
  - `/DATA/castle/projects/make_llm/scripts/fix_from_scratch_report_facts.py`
- 백업:
  - `/DATA/castle/projects/make_llm/data/From scratch 과제_초안_1_팩트수정전백업_2026-06-15_112811.docx`
- 검증:
  - `unzip -t /DATA/castle/projects/make_llm/data/From scratch 과제_초안_1.docx` 통과
  - 수정 후 핵심 문단과 Table 7 추출 확인
