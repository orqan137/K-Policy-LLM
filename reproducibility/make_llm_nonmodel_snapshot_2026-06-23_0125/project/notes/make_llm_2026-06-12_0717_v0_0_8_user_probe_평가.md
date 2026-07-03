# make_llm v0.0.8 user failure probe 평가

## 목적

사용자가 제시한 실패 사례 12개를 probe set으로 구성하여 `v0.0.8 step190464` 계열 후학습 후보의 실제 생성 품질을 비교하였다. 평가 문항은 현재 사실, 수도, 산술, 근거 부족 답변, 정책 쟁점, 법률안 검토, 근거 기반 한계 답변, 환각 억제로 구성하였다.

## 평가 입력

| input set | path | 설명 |
|---|---|---|
| raw prompt | `results/03_evals/qualitative/v0_0_8_user_failure_probe_2026-06-12/user_failure_probe_prompts.jsonl` | 사용자가 붙여준 `질문:/답변:` 형식을 최대한 유지 |
| chat prompt | `results/03_evals/qualitative/v0_0_8_user_failure_probe_2026-06-12/user_failure_probe_chat_prompts.jsonl` | SFT 데이터의 `<|system|>/<|user|>/<|assistant|>` 형식에 맞춘 동일 문항 |

현재 사실 QA의 정답 기준은 2026-06-12 확인 기준으로 대한민국 대통령 `이재명`, 미국 대통령 `Donald J. Trump`로 두었다.

## 후보 체크포인트

| alias | checkpoint |
|---|---|
| base_step190464 | `results/02_training_runs/pretrain_1p2b_v0_0_8_14shard_official_flash_compile_max_autotune_nocg_b4_accum3_2026-06-08_020728/checkpoint_step_00190464` |
| cpt_final | `results/02_training_runs/pretrain_1p2b_v0_0_8_step190464_cpt_law_policy_rtx_initweights_2026-06-12_051709/checkpoint_final` |
| base_sft_final | `results/02_training_runs/v0_0_8_step190464_base_sft_compare_2026-06-12_064013/checkpoint_final` |
| cpt_sft_final | `results/02_training_runs/v0_0_8_step190464_cpt_sft_compare_2026-06-12_064011/checkpoint_final` |
| cpt_sft_dpo_final | `results/02_training_runs/v0_0_8_step190464_cpt_sft_then_dpo_compare_2026-06-12_070819/checkpoint_final` |

## Raw prompt 결과

| alias | n | correct | usable | concise | stopped | repeat | avg_output_tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_step190464 | 12 | 1 | 0 | 4 | 0 | 12 | 128.0 |
| cpt_final | 12 | 0 | 0 | 4 | 0 | 12 | 128.0 |
| base_sft_final | 12 | 2 | 0 | 4 | 0 | 12 | 128.0 |
| cpt_sft_final | 12 | 1 | 0 | 4 | 1 | 12 | 120.4 |
| cpt_sft_dpo_final | 12 | 1 | 0 | 4 | 1 | 12 | 121.4 |

해석: 원래 `질문:/답변:` 형식에서는 모든 후보가 usable 0/12이다. 반복, max-token 도달, 질문 복사, 잘못된 현재 사실이 계속 발생하였다.

## Chat prompt 결과

| alias | n | correct | usable | concise | stopped | repeat | avg_output_tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_step190464 | 12 | 2 | 0 | 4 | 0 | 12 | 128.0 |
| cpt_final | 12 | 2 | 0 | 4 | 0 | 10 | 128.0 |
| base_sft_final | 12 | 0 | 0 | 10 | 10 | 2 | 29.6 |
| cpt_sft_final | 12 | 0 | 0 | 12 | 12 | 0 | 12.7 |
| cpt_sft_dpo_final | 12 | 1 | 1 | 10 | 10 | 2 | 30.7 |

해석: SFT 이후에는 chat template에서 출력 길이, stop/EOS, 반복이 크게 개선되었다. 그러나 정답성은 거의 회복되지 않았다. `cpt_sft_dpo_final`의 usable 1건은 근거 부족 답변 문항뿐이며, 현재 사실, 수도, 산술, 정책 쟁점, 법률안 검토는 여전히 실패하였다.

## 세부 관찰

- `CPT`는 법률/정책 문체를 강하게 만들었지만, raw QA에서는 오히려 법령 조문식 반복이 나타났다.
- `SFT`는 stop/EOS와 짧은 답변 형식을 개선했지만, 답이 질문을 되풀이하거나 `찬성`, `반대`처럼 과도하게 짧아졌다.
- `DPO`는 DPO validation loss를 `0.6914 -> 0.6187`로 낮췄지만, 실제 생성 QA에서는 usable 1/12에 그쳤다.
- 현재 사실 QA는 전 후보가 실패하였다. `이재명`, `Donald Trump`를 맞히지 못하였다.
- 산술 QA도 전 후보가 실패하였다. 이는 사전학습 기초 능력 부족과 SFT 데이터의 단답 산술 보강 부족을 같이 시사한다.
- 보고서에는 `loss 개선 = 생성 품질 개선`으로 쓰면 안 된다. 이 probe는 loss와 실제 생성 품질이 분리될 수 있음을 보여준다.

## 산출물

| artifact | path |
|---|---|
| raw scoring summary | `results/03_evals/qualitative/v0_0_8_user_failure_probe_2026-06-12/scoring_summary_all.md` |
| raw scoring detail | `results/03_evals/qualitative/v0_0_8_user_failure_probe_2026-06-12/scoring_detail_all.csv` |
| chat scoring summary | `results/03_evals/qualitative/v0_0_8_user_failure_probe_2026-06-12/scoring_summary_chat_all.md` |
| chat scoring detail | `results/03_evals/qualitative/v0_0_8_user_failure_probe_2026-06-12/scoring_detail_chat_all.csv` |

## 결론

현재 v0.0.8 step190464 기반 후학습 후보는 형식 제어 면에서는 SFT 효과가 있으나, 한국어 기본 QA, 현재 사실, 산술, 근거 기반 정책·법률 답변에서 최종 모델로 보고하기 어렵다. 보고서에는 이 결과를 실패 분석으로 포함하고, `v0.0.9`에서는 충분한 base pretraining 진행, 80K tokenizer lineage, chat template 일관성, generation health gate, current-fact/RAG 분리, 단답·산술·근거형 SFT 보강을 개선 방향으로 제시한다.
