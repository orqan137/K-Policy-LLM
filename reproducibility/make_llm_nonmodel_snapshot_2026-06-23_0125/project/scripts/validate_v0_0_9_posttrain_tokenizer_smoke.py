#!/usr/bin/env python3
"""Validate post-training JSONL against the v0.0.9 tokenizer and context limit."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sentencepiece as spm


PROJECT = Path("/DATA/castle/projects/make_llm")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, start=1):
            if line.strip():
                yield line_no, json.loads(line)


def percentile(sorted_values: list[int], q: float) -> int:
    if not sorted_values:
        return 0
    idx = int((len(sorted_values) - 1) * q)
    return sorted_values[idx]


def encode_len(sp: spm.SentencePieceProcessor, text: str) -> int:
    return len(sp.encode(text, out_type=int))


def audit_file(
    sp: spm.SentencePieceProcessor,
    path: Path,
    rel_name: str,
    *,
    seq_len: int,
    require_schema_label: str | None,
) -> dict[str, Any]:
    lengths: list[int] = []
    source_groups = Counter()
    task_types = Counter()
    errors: list[str] = []
    over_limit: list[dict[str, Any]] = []
    for line_no, row in iter_jsonl(path):
        schema = str(row.get("schema_version") or "")
        if require_schema_label and require_schema_label not in schema:
            errors.append(f"line {line_no}: schema_label_mismatch:{schema}")
        source_groups[str(row.get("source_group") or "")] += 1
        task_types[str(row.get("task_type") or "")] += 1
        if rel_name.startswith("sft/"):
            text = row.get("text") or f"{row.get('prompt', '')}{row.get('completion', '')}"
            if not isinstance(text, str) or not text.strip():
                errors.append(f"line {line_no}: empty sft text")
                continue
            n_tokens = encode_len(sp, text)
        elif rel_name.startswith("dpo/"):
            prompt = row.get("prompt")
            chosen = row.get("chosen")
            rejected = row.get("rejected")
            if not all(isinstance(value, str) and value.strip() for value in [prompt, chosen, rejected]):
                errors.append(f"line {line_no}: empty dpo prompt/chosen/rejected")
                continue
            n_tokens = max(encode_len(sp, prompt + chosen), encode_len(sp, prompt + rejected))
        elif rel_name.startswith("grpo_numeric/"):
            prompt = row.get("prompt")
            answer = row.get("answer")
            if not all(isinstance(value, str) and value.strip() for value in [prompt, answer]):
                errors.append(f"line {line_no}: empty grpo prompt/answer")
                continue
            n_tokens = encode_len(sp, prompt + answer)
        else:
            errors.append(f"unsupported file group: {rel_name}")
            continue
        lengths.append(n_tokens)
        if n_tokens > seq_len and len(over_limit) < 20:
            over_limit.append(
                {
                    "line": line_no,
                    "example_id": row.get("example_id"),
                    "source_group": row.get("source_group"),
                    "task_type": row.get("task_type"),
                    "tokens": n_tokens,
                }
            )
    lengths.sort()
    return {
        "path": rel(path),
        "count": len(lengths),
        "source_groups": dict(source_groups),
        "task_types": dict(task_types),
        "token_length": {
            "max": max(lengths) if lengths else 0,
            "p50": percentile(lengths, 0.50),
            "p90": percentile(lengths, 0.90),
            "p95": percentile(lengths, 0.95),
            "p99": percentile(lengths, 0.99),
            "gt_seq_len": sum(1 for value in lengths if value > seq_len),
        },
        "over_limit_sample": over_limit,
        "errors": errors[:50],
        "error_count": len(errors),
    }


def build_summary(report: dict[str, Any]) -> str:
    lines = [
        f"# {report['pack_id']} tokenizer smoke",
        "",
        f"- created_at: `{report['created_at']}`",
        f"- status: `{report['status']}`",
        f"- tokenizer_vocab_size: `{report['tokenizer_vocab_size']}`",
        f"- seq_len: `{report['seq_len']}`",
        f"- blocking_errors: `{len(report['blocking_errors'])}`",
        "",
        "| file | count | max | p50 | p90 | p95 | p99 | >seq | errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, audit in report["files"].items():
        length = audit["token_length"]
        lines.append(
            f"| {name} | {audit['count']} | {length['max']} | {length['p50']} | "
            f"{length['p90']} | {length['p95']} | {length['p99']} | "
            f"{length['gt_seq_len']} | {audit['error_count']} |"
        )
    lines.extend(["", "## Blocking Errors", ""])
    if report["blocking_errors"]:
        lines.extend(f"- {item}" for item in report["blocking_errors"])
    else:
        lines.append("- 없음")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--require-tokenizer-vocab-size", type=int, default=80000)
    parser.add_argument("--require-schema-label", default="v0_0_9")
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()

    pack_dir = args.pack_dir.resolve()
    tokenizer = args.tokenizer.resolve()
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    files = [
        "sft/train.jsonl",
        "sft/val.jsonl",
        "sft/eval.jsonl",
        "dpo/train.jsonl",
        "dpo/val.jsonl",
        "grpo_numeric/train.jsonl",
        "grpo_numeric/val.jsonl",
        "grpo_numeric/eval.jsonl",
    ]
    blocking_errors: list[str] = []
    if sp.get_piece_size() != args.require_tokenizer_vocab_size:
        blocking_errors.append(
            f"tokenizer_vocab_size_mismatch:{sp.get_piece_size()} != {args.require_tokenizer_vocab_size}"
        )
    file_reports = {}
    for name in files:
        path = pack_dir / name
        if not path.exists():
            blocking_errors.append(f"missing file:{name}")
            continue
        audit = audit_file(
            sp,
            path,
            name,
            seq_len=args.seq_len,
            require_schema_label=args.require_schema_label,
        )
        file_reports[name] = audit
        if audit["error_count"]:
            blocking_errors.append(f"{name}:errors:{audit['error_count']}")
        if audit["token_length"]["gt_seq_len"]:
            blocking_errors.append(f"{name}:gt_seq_len:{audit['token_length']['gt_seq_len']}")
    report = {
        "created_at": utc_now_iso(),
        "pack_id": pack_dir.name,
        "pack_dir": rel(pack_dir),
        "status": "pass" if not blocking_errors else "fail",
        "seq_len": args.seq_len,
        "tokenizer": rel(tokenizer),
        "tokenizer_sha256": sha256_file(tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "files": file_reports,
        "blocking_errors": blocking_errors,
    }
    if args.write_report:
        (pack_dir / "tokenizer_smoke_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        (pack_dir / "tokenizer_smoke_summary.md").write_text(build_summary(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not blocking_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
