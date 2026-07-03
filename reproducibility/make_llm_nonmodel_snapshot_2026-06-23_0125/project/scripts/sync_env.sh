#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UV_BIN="/DATA/castle/envs/.tools/uv-bin/uv"
VENV_PATH="/DATA/castle/envs/make_llm/.venv"

if [ ! -x "$UV_BIN" ]; then
  printf 'missing uv binary: %s\n' "$UV_BIN" >&2
  exit 1
fi

export UV_CACHE_DIR="/DATA/castle/envs/.uv-cache"
export UV_PROJECT_ENVIRONMENT="$VENV_PATH"
export UV_NO_MANAGED_PYTHON=1
export UV_TORCH_BACKEND="${UV_TORCH_BACKEND:-auto}"

"$UV_BIN" sync --project "$PROJECT_ROOT" "$@"
"$UV_BIN" pip install --python "$VENV_PATH/bin/python" --torch-backend "$UV_TORCH_BACKEND" "torch>=2.5,<2.8"
