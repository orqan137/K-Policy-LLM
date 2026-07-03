# make_llm v0.0.7 flash/compile 속도검증

작성 시각: 2026-06-06 14:00 UTC

## 목표

현재 GPU0 장기 실행 중인 `v0.0.7` batch3 pretrain을 건드리지 않고, 남는 GPU에서 `torch.compile` 및 FlashAttention2 적용 가능성을 검증한다.

## 현재 상태

- target project: `/DATA/castle/projects/make_llm`
- canonical env: `/DATA/castle/envs/make_llm/.venv`
- active pretrain: GPU0, PID `2628113`
- idle probe candidate: GPU4 우선 사용, 필요 시 GPU1
- host memory before probe: 약 `187 GiB MemAvailable`
- GPU state before probe:
  - GPU0 A6000: v0.0.7 pretrain, 약 `47 GiB` VRAM 사용
  - GPU1: idle
  - GPU2/GPU3: SFT 작업 사용 중
  - GPU4: idle

## 검증 계획

1. `torch.compile` CUDAGraph overwrite 완화 패치:
   - training loop의 각 micro-step 시작 시 `torch.compiler.cudagraph_mark_step_begin()` 호출 옵션을 추가한다.
   - `reduce-overhead` 외에 `default`/`max-autotune-no-cudagraphs` 계열도 짧게 비교한다.
2. FlashAttention2 설치 가능성 확인:
   - 현재 env에는 `flash_attn`이 없다.
   - 우선 wheel/설치 가능성을 확인하고, 설치가 빌드로 넘어가면 CPU/RAM/시간 부하를 보며 중단 여부를 판단한다.
3. GPU4에서 no-save resume smoke:
   - 저장 없이 `--skip-save`
   - 짧은 `--max-steps`
   - A6000 장기학습과 별도 CUDA_VISIBLE_DEVICES로 격리

## 안전 기준

- GPU0 장기 pretrain 중단 금지.
- GPU2/GPU3 작업과 충돌 금지.
- 장시간 build/install이 서버 CPU/RAM을 과도하게 쓰면 중단한다.
- 성공해도 장기 run 전환은 다음 checkpoint 이후 별도 판단한다.

## 2026-06-06 14:06 UTC 경과

- `flash-attn` 2.8.3 설치 성공:
  - source build 없이 공식 release wheel 사용.
  - wheel: `flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl`
  - import 확인 완료.
- `scripts/train_tiny_pretrain.py` 수정:
  - 학습 forward에서 `use_cache=False`를 항상 명시.
  - `torch_compile_mark_step_begin` 옵션 추가.
  - `torch_compile_disable_cudagraphs` 및 `torch_compile_options` 옵션 추가.
- 주의 사항:
  - 첫 baseline probe에서 `CUDA_DEVICE_ORDER=PCI_BUS_ID`를 누락하여 `CUDA_VISIBLE_DEVICES=4`가 물리 GPU4가 아니라 A6000으로 매핑되었다.
  - 이로 인해 기존 b3 장기 run이 A6000 OOM으로 종료되었다.
  - 마지막 저장 checkpoint는 `checkpoint_step_00221130`이고, 이후 약 44.8M tokens는 저장되지 않았다.
  - `checkpoint_step_00221130`에는 `data_iterator`가 저장되어 있음이 확인되었다.
- 복구:
  - 2026-06-06 14:06 UTC에 `checkpoint_step_00221130`에서 b3 장기 run을 재시작했다.
  - 새 train PID: `2749883`
  - run meta: `results/02_training_runs/pids/pretrain_1b_v0_0_7_fast_resume_2026-06-06_140655.json`
  - GPU0 VRAM 약 `47.0 GiB`, util `100%`로 정상 재개 확인.
- 이후 모든 probe에는 반드시 `CUDA_DEVICE_ORDER=PCI_BUS_ID`를 명시한다.

## 2026-06-06 14:30 UTC 결론

상세 결론은 `notes/make_llm_2026-06-06_1430_v0_0_8_고속학습_결론.md`에 기록했다.

핵심 판단:

- FlashAttention2는 v0.0.8 기본값으로 채택한다.
- 1.0B RTX4000 probe에서 FlashAttention2는 SDPA 대비 steady throughput을 약 `3.05K tok/s`에서 `4.39K tok/s`로 올렸고 peak VRAM도 낮췄다.
- 1.0B Flash+compile no-CUDAGraph는 `5.02K tok/s`까지 올라갔지만, 1.2B RTX4000 probe에서는 summary 없이 종료되어 기본값으로 두지 않는다.
- v0.0.8 1.2B Flash 단독은 RTX4000 b1 64-step을 완주했고 steady `약 3.98K tok/s`, peak VRAM `약 17.8GB`였다.
- v0.0.8 A6000 첫 후보는 `flash_attention=true`, `gradient_checkpointing=false`, `optimizer_fused=true`, `allow_tf32=true`, `loss_chunk_tokens=256`, `torch_compile=false`, `micro_batch_size=3`, `gradient_accumulation_steps=3`이다.
- A6000 b4 또는 compile은 현재 v0.0.7 장기 run이 끝나거나 checkpoint window가 생긴 뒤 `--skip-save` smoke로만 확인한다.
- 데이터 token 반복 재활용은 v0.0.8 validator가 fail 처리하는 경로이며, tokens/sec 개선책이 아니라 품질 리스크라서 쓰지 않는다.
