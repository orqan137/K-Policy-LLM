#!/usr/bin/env python3
"""Export tokenizer text and pretrain JSONL from split clean records."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_INPUT = PROJECT / "data/02_clean/clean_records/test_v1/records.split.jsonl"
DEFAULT_TOKENIZER_DIR = PROJECT / "data/02_clean/tokenizer/test_v1"
DEFAULT_PRETRAIN_DIR = PROJECT / "data/02_clean/pretrain_text/test_v1"


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def chunks(text: str, max_chars: int):
    text = text.strip()
    while text:
        if len(text) <= max_chars:
            yield text
            return
        cut = text.rfind("\n", 0, max_chars)
        if cut < max_chars // 2:
            cut = text.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        yield text[:cut].strip()
        text = text[cut:].strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compact_pretrain_record(record: dict[str, Any]) -> dict[str, Any]:
    text = pretrain_text(record)
    return {
        "record_id": record["record_id"],
        "doc_id": record["doc_id"],
        "source_dataset": record["source_dataset"],
        "source_type": record["source_type"],
        "unit_type": record["unit_type"],
        "split_group_id": record["routing"]["split_group_id"],
        "assigned_split": record["routing"]["assigned_split"],
        "text_sha256": sha256_text(text),
        "source_record_text_sha256": record["text_sha256"],
        "text": text,
    }


def pretrain_text(record: dict[str, Any]) -> str:
    parts = [
        part["text"]
        for part in record.get("text_parts", [])
        if part.get("include_in_pretrain") and part.get("text")
    ]
    if parts:
        return "\n\n".join(parts).strip()
    return (record.get("text") or "").strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    parser.add_argument("--pretrain-dir", type=Path, default=DEFAULT_PRETRAIN_DIR)
    parser.add_argument("--max-tokenizer-line-chars", type=int, default=12000)
    args = parser.parse_args()

    args.tokenizer_dir.mkdir(parents=True, exist_ok=True)
    args.pretrain_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = args.tokenizer_dir / "train.txt"
    pretrain_paths = {
        "train": args.pretrain_dir / "train.jsonl",
        "val": args.pretrain_dir / "val.jsonl",
        "eval": args.pretrain_dir / "eval.jsonl",
    }
    counts: dict[str, Any] = {
        "tokenizer_lines": 0,
        "pretrain": defaultdict(int),
        "source_type": defaultdict(int),
        "tokenizer_source_dataset_chars": defaultdict(int),
        "tokenizer_source_type_chars": defaultdict(int),
        "tokenizer_leakage_violations": 0,
    }

    with args.input.open(encoding="utf-8") as src, tokenizer_path.open("w", encoding="utf-8") as tok_fp:
        pretrain_fps = {split: path.open("w", encoding="utf-8") for split, path in pretrain_paths.items()}
        try:
            for line in src:
                record = json.loads(line)
                routing = record["routing"]
                decision = routing["decision"]
                split = routing["assigned_split"]
                if decision != "approve":
                    continue
                text = pretrain_text(record)
                if not text:
                    continue
                if routing.get("eligible_tokenizer"):
                    if not (routing.get("assigned_split") == "train" and routing.get("decision") == "approve" and not routing.get("eligible_eval")):
                        counts["tokenizer_leakage_violations"] += 1
                        continue
                    for chunk in chunks(text.replace("\n", " "), args.max_tokenizer_line_chars):
                        tok_fp.write(chunk + "\n")
                        counts["tokenizer_lines"] += 1
                    counts["tokenizer_source_dataset_chars"][record["source_dataset"]] += len(text)
                    counts["tokenizer_source_type_chars"][record["source_type"]] += len(text)
                if split in pretrain_fps and (routing.get("eligible_pretrain") or split in {"val", "eval"}):
                    pretrain_fps[split].write(json.dumps(compact_pretrain_record(record), ensure_ascii=False) + "\n")
                    counts["pretrain"][split] += 1
                    counts["source_type"][record["source_type"]] += 1
        finally:
            for fp in pretrain_fps.values():
                fp.close()

    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": rel(Path(__file__)),
        "input": rel(args.input),
        "tokenizer_train": rel(tokenizer_path),
        "pretrain_jsonl": {split: rel(path) for split, path in pretrain_paths.items()},
        "counts": {
            "tokenizer_lines": counts["tokenizer_lines"],
            "pretrain": dict(counts["pretrain"]),
            "source_type": dict(counts["source_type"]),
            "tokenizer_source_dataset_chars": dict(counts["tokenizer_source_dataset_chars"]),
            "tokenizer_source_type_chars": dict(counts["tokenizer_source_type_chars"]),
            "tokenizer_leakage_violations": counts["tokenizer_leakage_violations"],
        },
    }
    if counts["tokenizer_leakage_violations"]:
        raise SystemExit(f"tokenizer leakage violations: {counts['tokenizer_leakage_violations']}")
    (args.pretrain_dir / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
