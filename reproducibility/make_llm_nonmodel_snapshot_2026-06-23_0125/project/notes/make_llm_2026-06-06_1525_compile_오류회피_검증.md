# make_llm 2026-06-06 15:25 UTC compile 오류회피 검증

## 목표

v0.0.8 사전학습에서 `torch.compile` 사용 시 발생했던 CUDAGraph overwrite 오류를 피하면서 실제 속도 이득이 있는 경로를 찾는다.

## 사전 조건

| 항목 | 값 |
|---|---|
| canonical env | `/DATA/castle/envs/make_llm/.venv` |
| torch | `2.7.1+cu128` |
| flash_attn | `2.8.3` |
| 테스트 GPU | physical GPU4 RTX 4000 Ada |
| GPU pinning | `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4` |
| allocator | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| A6000 상태 | v0.0.7 b3 pretrain 계속 실행 중, 테스트에서 제외 |
| host memory | `MemAvailable` 약 189-191GiB |

## 원인 가설

기존 학습 루프는 다음 iteration의 `outputs = model(...)` 호출 시 이전 iteration의 `outputs` 참조가 아직 살아있을 수 있었다. Python 대입은 오른쪽 호출을 먼저 실행한 뒤 왼쪽 변수에 새 값을 넣기 때문에, CUDA Graph 입장에서는 이전 호출 출력이 live인 상태에서 다음 호출이 해당 버퍼를 덮어쓰는 상황으로 보일 수 있다.

PyTorch CUDAGraph Trees 문서도 이전 호출 출력이 다음 호출로 덮일 수 있으며, 회피책으로 step begin 표시 또는 compile 밖에서 clone을 제시한다. 큰 logits clone은 VRAM/속도 비용이 커서 부적합하므로, 이번에는 backward 이후 더 이상 쓰지 않는 텐서 참조를 명시적으로 끊는 방식과 no-CUDAGraph compile을 검증했다.

## 적용한 코드 변경

`scripts/train_tiny_pretrain.py` 학습 루프에서 progress 기록 후 다음 텐서들을 명시적으로 삭제한다.

```python
del outputs, raw_loss, loss, batch
```

이는 학습 수식이나 optimizer 동작을 바꾸지 않고, 다음 model invocation 전에 이전 compiled graph output 참조가 남지 않게 하기 위한 변경이다.

## 추가한 probe config

| config | 목적 |
|---|---|
| `configs/03_train/pretrain_1p2b_v0_0_8_speed_probe_flash_compile_reduce_b1.yaml` | Flash2 + compile `reduce-overhead`, CUDAGraph 경로 재검증 |
| `configs/03_train/pretrain_1p2b_v0_0_8_speed_probe_flash_compile_reduce_mark_b1.yaml` | Flash2 + compile `reduce-overhead` + `cudagraph_mark_step_begin` |
| `configs/03_train/pretrain_1p2b_v0_0_8_speed_probe_flash_compile_max_autotune_nocg_b1.yaml` | Flash2 + 공식 `max-autotune-no-cudagraphs` 모드 |
| `configs/03_train/pretrain_1p2b_v0_0_8_a6000_flash_compile_max_autotune_nocg_b3_smoke.yaml` | A6000 b3용 공식 no-CUDAGraph max-autotune smoke 후보 |

## RTX4000 1.2B probe 결과

steady tok/s는 마지막 16개 progress row 기준이다.

| 후보 | steps | steady tok/s | total tok/s | peak VRAM | 오류/경고 | 판단 |
|---|---:|---:|---:|---:|---|---|
| Flash2 only | 64 | 3,962 | 3,960 | 17.8GB | 없음 | 안정 기준선 |
| Flash2 + compile no-CG (`default` + `triton.cudagraphs=false`) | 64 | 4,630 | 4,243 | 15.1GB | 없음 | 가장 실용적인 오류회피 후보 |
| Flash2 + compile `reduce-overhead` | 32 | 4,610 | 1,077 | 15.1GB | overwrite 없음, empty CUDA Graph 경고 다수 | 오류는 회피됐지만 warmup/경고 때문에 기본 부적합 |
| Flash2 + compile `max-autotune-no-cudagraphs` | 16 | 4,812 | 922 | 15.1GB | RTX4000에서 max_autotune_gemm SM 부족 경고 | 첫 실행 warmup 큼 |
| Flash2 + compile `max-autotune-no-cudagraphs` | 64 | 4,773 | 3,987 | 15.1GB | 오류 없음 | A6000에서 재검증할 고속 후보 |

## 결론

1. CUDAGraph overwrite 오류를 가장 확실하게 피하는 방법은 CUDAGraph를 끄고 compile만 쓰는 것이다.
   - 설정: `torch_compile: true`, `torch_compile_disable_cudagraphs: true`
   - 내부 옵션: `{"triton.cudagraphs": false}`
2. backward 이후 `outputs/raw_loss/loss/batch` 참조를 삭제하니 `reduce-overhead` CUDAGraph 경로도 32 step에서 overwrite 없이 완료했다.
3. 다만 `reduce-overhead`는 empty CUDA Graph 경고와 긴 capture/warmup이 있어 v0.0.8 공식 장기학습 기본값으로는 부적합하다.
4. RTX4000에서는 `max-autotune-no-cudagraphs`가 steady 기준 가장 빨랐지만, 첫 실행 warmup이 크고 RTX4000에서 일부 autotune 경고가 있었다. A6000에서는 SM 수가 많아 다르게 나올 수 있으므로 A6000 smoke 후보로 유지한다.
5. v0.0.8 공식 장기학습 후보 순서는 다음이 안전하다.
   - 1순위 안정 기준: Flash2 b3 no-compile
   - 2순위 실용 고속: Flash2 b3 compile no-CG
   - 3순위 최고속 후보: Flash2 b3 `max-autotune-no-cudagraphs`
   - 제외: Flash2 b3 `reduce-overhead` CUDAGraph 기본값

## 관련 로그

| run | log |
|---|---|
| compile no-CG 64 | `results/08_speed_tests/logs/v0_0_8_flash_compile_nocg_b1_64_after_cleanup_2026-06-06.log` |
| reduce-overhead 32 | `results/08_speed_tests/logs/v0_0_8_flash_compile_reduce_b1_32_after_cleanup_2026-06-06.log` |
| max-autotune-no-CG 16 | `results/08_speed_tests/logs/v0_0_8_flash_compile_max_autotune_nocg_b1_16_2026-06-06.log` |
| max-autotune-no-CG 64 | `results/08_speed_tests/logs/v0_0_8_flash_compile_max_autotune_nocg_b1_64_2026-06-06.log` |
