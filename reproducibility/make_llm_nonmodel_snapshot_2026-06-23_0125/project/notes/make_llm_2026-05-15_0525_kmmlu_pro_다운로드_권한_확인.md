# make_llm KMMLU-Pro 다운로드 권한 확인

Date: 2026-05-15 0525 UTC
Project: `/DATA/castle/projects/make_llm`

## 수행 내용

- `/DATA/castle/.env`에서 `HF_TOKEN` 존재를 확인했다.
- 토큰 값은 출력하지 않았고, Hugging Face `whoami`만 확인했다.
- 확인된 계정명: `orqan137`
- `LGAI-EXAONE/KMMLU-Pro` 파일 목록 조회는 가능했다.
- 실제 파일 다운로드는 실패했다.

## 실패 원인

Hugging Face Hub 응답:

```text
403 Forbidden: Please enable access to public gated repositories in your fine-grained token settings to view this repository.
```

즉, 데이터셋 페이지 승인은 되었지만 현재 `.env`의 fine-grained token에 public gated repository 접근 권한이 켜져 있지 않다.

## 현재 상태

- `KMMLU-Pro` local dir: `/DATA/castle/common/datasets/eval_benchmarks/kmmlu_pro`
- 현재 받은 파일: `README.md` 및 cache metadata only
- 실제 benchmark file `data/kmmlu_pro.jsonl`은 아직 없음
- manifest status: `download_failed`

## 재시도 명령

토큰 권한에서 public gated repository 접근을 켠 뒤:

```bash
cd /DATA/castle/projects/make_llm
set -a; . /DATA/castle/.env; set +a
/DATA/castle/envs/make_llm/.venv/bin/python scripts/prepare_public_benchmarks.py --include-gated --benchmark kmmlu_pro
```

다운로드 성공 후:

```bash
/DATA/castle/envs/make_llm/.venv/bin/python scripts/normalize_public_benchmarks.py
```
