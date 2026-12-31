# Local evaluation

The root project covers the public evaluation, tokenizer and export scripts. The files in `reproducibility/` are historical training records, including an old dependency graph with known advisories. Keep them for provenance. Use the root environment for new work.

From the repository root, use Python 3.11 or newer and uv. Choose the runtime appropriate for your hardware. The default locked PyPI build can require substantial disk space on Linux.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests
```

For a smaller CPU-only environment use the official PyTorch CPU index via uv. This resolves the root dependency constraints with CPU wheels separately from the default lock.

```sh
uv venv .venv --python 3.12
uv pip install --torch-backend cpu -r pyproject.toml
uv pip check
.venv/bin/python -m unittest discover -s tests
```

The model loading paths expect a local checkpoint directory. Use weights from a trusted source. Weights are not included in this repository. The strict scorer also supports existing completions without installing the model runtime. Historical scores and the original snapshot checksums are unchanged.
