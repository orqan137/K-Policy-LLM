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

## Review numerical claims against retrieved passages

Use the standard library to join saved generations to a six-column TREC run by topic ID, then to local source paragraphs by document ID. Keep the same topic and document identifiers across all three files. Store one paragraph per document ID. Only use source material you may process.

```sh
python scripts/evaluation/review_policy_numbers.py \
  --generations answers.jsonl --runfile run.tsv --passages passages.jsonl
```

An example input set follows. The first line belongs in `answers.jsonl`, the second in `run.tsv`, and the last in `passages.jsonl`.

```text
{"id":"q1","completion":"2026: KRW 10,000."}
q1 Q0 p1 1 1.0 demo
{"docid":"p1","text":"2025: KRW 10,000. 2026: KRW 8,000."}
```

The checker emits JSONL to stdout and flags this answer for review. The year and amount occur in separate source sentences. Matching values must co-occur in one sentence of a retrieved paragraph. The output uses one-based sentence positions and preserves topic IDs. No external API is called.

Supported forms include explicit years, percentages, percentage points, USD and KRW amounts, common Korean won scales, and several count units. Ambiguous years, bare numbers, absent documents and answers with no quantities are queued for review. Sentence splitting is heuristic. A numeric overlap says nothing about the subject, negation, effective date of the law, or accuracy of the underlying source. This tool neither changes scores nor determines factual correctness.
