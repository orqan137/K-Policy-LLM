# make_llm 2026-05-22 02:15 llama.cpp 서버 배포

## 사용자 요청

- llama.cpp로 배포해서 실제 테스트 가능하게 한다.
- 포트는 `8622`.

## 서버 상태

- status: running
- endpoint:
  - `http://127.0.0.1:8622`
  - `http://0.0.0.0:8622`
- health check:
  - `curl http://127.0.0.1:8622/health`
  - returned `{"status":"ok"}`
- PID file:
  - `results/run_logs/llama_cpp/make_llm_llama_server_8622_2026-05-22.pid`
- log:
  - `results/run_logs/llama_cpp/make_llm_llama_server_8622_2026-05-22.log`
- launch script:
  - `scripts/launch_llama_cpp_server_8622.sh`
- stop script:
  - `scripts/stop_llama_cpp_server_8622.sh`

## llama.cpp

- source:
  - `source/llama.cpp`
- commit:
  - `4f0e43d`
- build:
  - CUDA enabled
  - binaries in `source/llama.cpp/build/bin`
- server binary:
  - `source/llama.cpp/build/bin/llama-server`
- quantize binary:
  - `source/llama.cpp/build/bin/llama-quantize`

## GGUF artifacts

- output directory:
  - `results/04_exports/llama_cpp/make_llm_1p2b_heuristic_dpo_quick_v1_final_2026-05-22`
- F16 GGUF:
  - `make_llm-1p2b-heuristic-dpo-f16.gguf`
  - size: about `2.4G`
- Q4_K_M GGUF:
  - `make_llm-1p2b-heuristic-dpo-q4_k_m.gguf`
  - size: `742142752` bytes

## Server command

```bash
/DATA/castle/projects/make_llm/source/llama.cpp/build/bin/llama-server \
  --model /DATA/castle/projects/make_llm/results/04_exports/llama_cpp/make_llm_1p2b_heuristic_dpo_quick_v1_final_2026-05-22/make_llm-1p2b-heuristic-dpo-q4_k_m.gguf \
  --host 0.0.0.0 \
  --port 8622 \
  --ctx-size 4096 \
  --gpu-layers all \
  --device CUDA4 \
  --threads 16 \
  --batch-size 512 \
  --ubatch-size 128 \
  --flash-attn auto
```

## Test commands

### Health

```bash
curl -s http://127.0.0.1:8622/health
```

### Completion API

```bash
curl -s http://127.0.0.1:8622/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"<|system|>\n너는 한국 정치·법률 자료를 근거로 답하는 정책 분석 보조자다.\n<|end|>\n<|user|>\n국회 회의록 기반 질의응답 모델인지 한 문장으로 답하라.\n<|end|>\n<|assistant|>\n","n_predict":64,"temperature":0.7,"top_p":0.9,"repeat_penalty":1.15,"stop":["<|end|>"]}'
```

### OpenAI-compatible completions

```bash
curl -s http://127.0.0.1:8622/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"<|system|>\n너는 한국 정치 자료를 설명하는 보조자다.\n<|end|>\n<|user|>\n선거공약 분석에서 주의할 점 한 가지를 말하라.\n<|end|>\n<|assistant|>\n","max_tokens":48,"temperature":0.7,"top_p":0.9,"stop":["<|end|>"]}'
```

## Test observations

- 서버 로드와 HTTP inference는 정상 동작한다.
- 모델 응답 품질은 이전 평가와 동일하게 아직 낮다.
- `/completion` 테스트 응답 예:
  - `※ 자세한 내용은 첨부파일을 참고하여주시기 바랍니다.`
- `/v1/completions` 테스트 응답 예:
  - `☞ 머니투데이 ...`
- 따라서 llama.cpp 배포 경로는 성공했지만, 모델 자체는 아직 실사용 챗봇 품질이 아니다.

## Environment note

- llama.cpp conversion requirements를 실수로 canonical make_llm env에 설치하면서 `torch`/`transformers`가 일시적으로 바뀌었다.
- 복구 완료:
  - `torch 2.7.1+cu128`
  - `transformers 4.57.6`
  - `numpy 2.2.6`
  - `huggingface_hub 0.36.2`
- 확인 command:

```bash
/DATA/castle/envs/make_llm/.venv/bin/python - <<'PY'
import torch, transformers, numpy, huggingface_hub
print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)
print(transformers.__version__)
print(numpy.__version__)
print(huggingface_hub.__version__)
PY
```
