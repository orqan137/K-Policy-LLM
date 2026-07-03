#!/usr/bin/env python3
"""Build normalized text JSONL for tokenizer and pretraining stages."""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path
from typing import Any, Iterable


PROJECT = Path("/DATA/castle/projects/make_llm")
EXTRACTED_ROOT = PROJECT / "data/01_extracted"
CLEAN_ROOT = PROJECT / "data/02_clean"

SPACE_RE = re.compile(r"[ \t\r\f\v]+")
NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = SPACE_RE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            text = normalize_text(row.get("text") or "")
            if not text:
                continue
            row = dict(row)
            row["text"] = text
            row["chars"] = len(text)
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def iter_022(split: str):
    split_dir = "train" if split == "train" else "val"
    for path in sorted((EXTRACTED_ROOT / "022" / split_dir / "source").rglob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        yield {
            "dataset": "022",
            "split": split,
            "source_type": "bill_review",
            "task_hint": "summarization_source",
            "source_path": str(path),
            "doc_id": path.stem,
            "text": text,
        }


def iter_023(split: str):
    split_dir = "train" if split == "train" else "val"
    for path in sorted((EXTRACTED_ROOT / "023" / split_dir / "label").rglob("*.json")):
        record = load_json(path)
        question = record.get("question") or {}
        answer = record.get("answer") or {}
        summary = record.get("context_summary") or {}
        parts = [
            record.get("context") or "",
            question.get("comment") if isinstance(question, dict) else "",
            answer.get("comment") if isinstance(answer, dict) else "",
            summary.get("summary_q") if isinstance(summary, dict) else "",
            summary.get("summary_a") if isinstance(summary, dict) else "",
        ]
        yield {
            "dataset": "023",
            "split": split,
            "source_type": "assembly_qa",
            "task_hint": "qa_context_answer",
            "source_path": str(path),
            "doc_id": f"{record.get('id', '')}_{record.get('question_number', '')}",
            "text": "\n\n".join(p for p in parts if p),
        }


def iter_030(split: str):
    split_dir = "train" if split == "train" else "val"
    for path in sorted((EXTRACTED_ROOT / "030" / split_dir / "source").rglob("*.json")):
        record = load_json(path)
        sjml = record.get("SJML") or {}
        header = sjml.get("header") or {}
        chunks = []
        for item in sjml.get("text") or []:
            if not isinstance(item, dict):
                continue
            for key in ("title", "subtitle", "content"):
                value = item.get(key)
                if value:
                    chunks.append(str(value))
        yield {
            "dataset": "030",
            "split": split,
            "source_type": "web_text",
            "task_hint": "pretrain",
            "source_path": str(path),
            "doc_id": str(header.get("source_file") or path.stem),
            "text": "\n\n".join(chunks),
        }


def limited(rows: Iterable[dict[str, Any]], max_docs: int | None):
    for idx, row in enumerate(rows):
        if max_docs is not None and idx >= max_docs:
            break
        yield row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["022", "023", "030"], choices=["022", "023", "030"])
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"])
    parser.add_argument("--max-docs-per-dataset-split", type=int, default=None)
    parser.add_argument("--tokenizer-text", action="store_true", help="Also write train text for tokenizer input.")
    args = parser.parse_args()

    iterators = {"022": iter_022, "023": iter_023, "030": iter_030}
    total = {}
    for split in args.splits:
        rows = itertools.chain.from_iterable(
            limited(iterators[dataset](split), args.max_docs_per_dataset_split)
            for dataset in args.datasets
        )
        out_path = CLEAN_ROOT / "pretrain_text" / f"{split}.jsonl"
        total[str(out_path)] = write_jsonl(out_path, rows)

    if args.tokenizer_text and "train" in args.splits:
        jsonl_path = CLEAN_ROOT / "pretrain_text" / "train.jsonl"
        text_path = CLEAN_ROOT / "tokenizer" / "train.txt"
        text_path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with jsonl_path.open(encoding="utf-8") as src, text_path.open("w", encoding="utf-8") as dst:
            for line in src:
                record = json.loads(line)
                dst.write(record["text"].replace("\n", " ") + "\n")
                count += 1
        total[str(text_path)] = count

    print(json.dumps(total, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
