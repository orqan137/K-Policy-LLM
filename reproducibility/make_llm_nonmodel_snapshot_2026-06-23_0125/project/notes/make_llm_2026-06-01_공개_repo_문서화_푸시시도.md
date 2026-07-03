# make_llm 공개 repo 문서화 및 push 시도

## 목표

- `orqan137/K-Policy-LLM` public repo에 지금까지의 make_llm 실험 과정을 공개 가능한 형태로 정리해 push한다.
- 서버 전역 git 설정이나 credential 설정은 변경하지 않는다.
- raw data, checkpoints, logs, tokens, 절대 서버 경로 등 공개 부적합 항목은 제외한다.

## 산출물

- local export repo:
  - `/DATA/castle/projects/make_llm/results/public_repo_export_2026-06-01`
- files:
  - `README.md`
  - `.gitignore`
  - `docs/data_pipeline.md`
  - `docs/version_history.md`
  - `docs/post_training_and_eval.md`
  - `docs/v0_0_7_data_plan.md`
  - `docs/security_publication_review.md`

## 보안 점검

- 포함하지 않은 항목:
  - raw dataset
  - processed JSONL/CSV/XLSX
  - packed tensors
  - tokenizer binary
  - model checkpoints
  - full logs
  - credentials
- scan:
  - actual local absolute path patterns: none in committed files
  - secret-like token/key patterns: no real secret found
  - false positives:
    - `task-specific` matched a generic `sk-...` pattern.

## Local commit

- repo path:
  - `/DATA/castle/projects/make_llm/results/public_repo_export_2026-06-01`
- branch:
  - `main`
- commit:
  - `9899ba8 Document K-Policy-LLM experiment history and data plan`
- author command used one-time only:
  - `git -c user.name='orqan137' -c user.email='233456033+orqan137@users.noreply.github.com' commit ...`
- global git config was not modified.

## Remote push status

- GitHub connector auth:
  - login: `orqan137`
  - repo permission query reported admin/push.
- However contents write failed:
  - `GitHub API error 403: Resource not accessible by integration`
  - both contents API and blob API failed.
- SSH push path:
  - `git@github.com:orqan137/K-Policy-LLM.git`
  - failed with `Permission denied (publickey)`.
- HTTPS push path:
  - remote URL has no embedded token.
  - `GIT_TERMINAL_PROMPT=0 git push origin main` failed because no username/credential was available.

## Current blocker

Push is blocked by missing one-time write credential or GitHub App contents-write permission.

Safe next options:

1. Grant the active GitHub connector contents write permission for `orqan137/K-Policy-LLM`, then retry API file creation.
2. Use a one-time local credential flow that does not persist credentials on the shared server.
3. Manually push the prepared local commit from a trusted personal machine.

Do not store a PAT in global git config, `.git-credentials`, shell history, notes, or repo files.
