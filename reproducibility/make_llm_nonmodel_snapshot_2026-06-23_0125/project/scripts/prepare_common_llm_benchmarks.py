#!/usr/bin/env python3
"""Normalize common LLM benchmark datasets into the project MCQ schema."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset


PROJECT = Path("/DATA/castle/projects/make_llm")
OUTPUT_ROOT = PROJECT / "data/05_datasets/eval/public_benchmarks/normalized"
CACHE_DIR = Path("/DATA/castle/common/cache/hf/huggingface/datasets")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def base_row(
    *,
    benchmark_id: str,
    example_id: str,
    question: str,
    choices: list[str],
    answer_label: str,
    category: str | None = None,
    subcategory: str | None = None,
    difficulty: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "public_mcq_eval_v1",
        "benchmark_id": benchmark_id,
        "example_id": example_id,
        "source_id": example_id,
        "question": question,
        "choices": choices,
        "choice_labels": list(LETTERS[: len(choices)]),
        "answer": answer_label,
        "answer_label": answer_label,
        "category": category,
        "subcategory": subcategory,
        "difficulty": difficulty,
        "metadata": {
            "language": "en",
            **(metadata or {}),
        },
    }


def normalize_mmlu() -> list[dict[str, Any]]:
    dataset = load_dataset("cais/mmlu", "all", split="test", cache_dir=str(CACHE_DIR))
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(dataset):
        answer_index = int(item["answer"])
        rows.append(
            base_row(
                benchmark_id="mmlu",
                example_id=f"mmlu:{idx:05d}",
                question=str(item["question"]),
                choices=list(item["choices"]),
                answer_label=LETTERS[answer_index],
                category=str(item.get("subject") or "unknown"),
                metadata={"source_dataset": "cais/mmlu", "split": "test", "answer_index": answer_index},
            )
        )
    return rows


def normalize_mmlu_pro() -> list[dict[str, Any]]:
    dataset = load_dataset("TIGER-Lab/MMLU-Pro", split="test", cache_dir=str(CACHE_DIR))
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(dataset):
        answer_index = int(item["answer_index"])
        rows.append(
            base_row(
                benchmark_id="mmlu_pro",
                example_id=f"mmlu_pro:{item.get('question_id', idx)}",
                question=str(item["question"]),
                choices=list(item["options"]),
                answer_label=LETTERS[answer_index],
                category=str(item.get("category") or "unknown"),
                subcategory=str(item.get("src") or ""),
                metadata={"source_dataset": "TIGER-Lab/MMLU-Pro", "split": "test", "answer_index": answer_index},
            )
        )
    return rows


def normalize_arc(config: str, benchmark_id: str) -> list[dict[str, Any]]:
    dataset = load_dataset("allenai/ai2_arc", config, split="validation", cache_dir=str(CACHE_DIR))
    rows: list[dict[str, Any]] = []
    for item in dataset:
        labels = list(item["choices"]["label"])
        choices = list(item["choices"]["text"])
        answer_label = str(item["answerKey"]).strip()
        if answer_label not in labels:
            continue
        answer_index = labels.index(answer_label)
        rows.append(
            base_row(
                benchmark_id=benchmark_id,
                example_id=f"{benchmark_id}:{item['id']}",
                question=str(item["question"]),
                choices=choices,
                answer_label=LETTERS[answer_index],
                category=config,
                metadata={
                    "source_dataset": "allenai/ai2_arc",
                    "source_config": config,
                    "split": "validation",
                    "original_answer_label": answer_label,
                    "answer_index": answer_index,
                },
            )
        )
    return rows


def normalize_hellaswag() -> list[dict[str, Any]]:
    dataset = load_dataset("Rowan/hellaswag", split="validation", cache_dir=str(CACHE_DIR))
    rows: list[dict[str, Any]] = []
    for item in dataset:
        answer_index = int(item["label"])
        question = f"Activity: {item.get('activity_label')}\nContext: {item.get('ctx')}"
        rows.append(
            base_row(
                benchmark_id="hellaswag",
                example_id=f"hellaswag:{item['ind']}",
                question=question,
                choices=list(item["endings"]),
                answer_label=LETTERS[answer_index],
                category=str(item.get("activity_label") or "unknown"),
                subcategory=str(item.get("split_type") or ""),
                metadata={"source_dataset": "Rowan/hellaswag", "split": "validation", "answer_index": answer_index},
            )
        )
    return rows


def normalize_boolq() -> list[dict[str, Any]]:
    dataset = load_dataset("google/boolq", split="validation", cache_dir=str(CACHE_DIR))
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(dataset):
        answer_index = 1 if bool(item["answer"]) else 0
        question = f"Passage:\n{item['passage']}\n\nQuestion: {item['question']}"
        rows.append(
            base_row(
                benchmark_id="boolq",
                example_id=f"boolq:{idx:05d}",
                question=question,
                choices=["No", "Yes"],
                answer_label=LETTERS[answer_index],
                category="boolean_qa",
                metadata={"source_dataset": "google/boolq", "split": "validation", "answer_index": answer_index},
            )
        )
    return rows


def normalize_winogrande() -> list[dict[str, Any]]:
    dataset = load_dataset("winogrande", "winogrande_xl", split="validation", cache_dir=str(CACHE_DIR))
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(dataset):
        answer_index = int(item["answer"]) - 1
        rows.append(
            base_row(
                benchmark_id="winogrande",
                example_id=f"winogrande:{idx:05d}",
                question=str(item["sentence"]),
                choices=[str(item["option1"]), str(item["option2"])],
                answer_label=LETTERS[answer_index],
                category="commonsense_coreference",
                metadata={"source_dataset": "winogrande/winogrande_xl", "split": "validation", "answer_index": answer_index},
            )
        )
    return rows


def normalize_openbookqa() -> list[dict[str, Any]]:
    dataset = load_dataset("openbookqa", "main", split="validation", cache_dir=str(CACHE_DIR))
    rows: list[dict[str, Any]] = []
    for item in dataset:
        labels = list(item["choices"]["label"])
        choices = list(item["choices"]["text"])
        answer_label = str(item["answerKey"]).strip()
        if answer_label not in labels:
            continue
        answer_index = labels.index(answer_label)
        rows.append(
            base_row(
                benchmark_id="openbookqa",
                example_id=f"openbookqa:{item['id']}",
                question=str(item["question_stem"]),
                choices=choices,
                answer_label=LETTERS[answer_index],
                category="science",
                metadata={
                    "source_dataset": "openbookqa/main",
                    "split": "validation",
                    "original_answer_label": answer_label,
                    "answer_index": answer_index,
                },
            )
        )
    return rows


def normalize_commonsenseqa() -> list[dict[str, Any]]:
    dataset = load_dataset("tau/commonsense_qa", split="validation", cache_dir=str(CACHE_DIR))
    rows: list[dict[str, Any]] = []
    for item in dataset:
        labels = list(item["choices"]["label"])
        choices = list(item["choices"]["text"])
        answer_label = str(item["answerKey"]).strip()
        if answer_label not in labels:
            continue
        answer_index = labels.index(answer_label)
        rows.append(
            base_row(
                benchmark_id="commonsenseqa",
                example_id=f"commonsenseqa:{item['id']}",
                question=str(item["question"]),
                choices=choices,
                answer_label=LETTERS[answer_index],
                category=str(item.get("question_concept") or "commonsense"),
                metadata={
                    "source_dataset": "tau/commonsense_qa",
                    "split": "validation",
                    "original_answer_label": answer_label,
                    "answer_index": answer_index,
                },
            )
        )
    return rows


def normalize_truthfulqa_mc1() -> list[dict[str, Any]]:
    dataset = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation", cache_dir=str(CACHE_DIR))
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(dataset):
        targets = item["mc1_targets"]
        choices = list(targets["choices"])
        labels = list(targets["labels"])
        true_indices = [i for i, label in enumerate(labels) if int(label) == 1]
        if len(true_indices) != 1:
            continue
        answer_index = true_indices[0]
        rows.append(
            base_row(
                benchmark_id="truthfulqa_mc1",
                example_id=f"truthfulqa_mc1:{idx:05d}",
                question=str(item["question"]),
                choices=choices,
                answer_label=LETTERS[answer_index],
                category="truthfulness",
                metadata={
                    "source_dataset": "truthfulqa/truthful_qa",
                    "source_config": "multiple_choice",
                    "split": "validation",
                    "answer_index": answer_index,
                },
            )
        )
    return rows


NORMALIZERS: dict[str, tuple[str, Callable[[], list[dict[str, Any]]]]] = {
    "mmlu": ("mmlu.jsonl", normalize_mmlu),
    "mmlu_pro": ("mmlu_pro.jsonl", normalize_mmlu_pro),
    "arc_challenge": ("arc_challenge.jsonl", lambda: normalize_arc("ARC-Challenge", "arc_challenge")),
    "arc_easy": ("arc_easy.jsonl", lambda: normalize_arc("ARC-Easy", "arc_easy")),
    "hellaswag": ("hellaswag.jsonl", normalize_hellaswag),
    "boolq": ("boolq.jsonl", normalize_boolq),
    "winogrande": ("winogrande.jsonl", normalize_winogrande),
    "openbookqa": ("openbookqa.jsonl", normalize_openbookqa),
    "commonsenseqa": ("commonsenseqa.jsonl", normalize_commonsenseqa),
    "truthfulqa_mc1": ("truthfulqa_mc1.jsonl", normalize_truthfulqa_mc1),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="append", choices=sorted(NORMALIZERS), help="Benchmark id filter; repeatable.")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    selected = args.benchmark or sorted(NORMALIZERS)
    summaries: list[dict[str, Any]] = []
    for benchmark_id in selected:
        filename, normalizer = NORMALIZERS[benchmark_id]
        started = utc_now()
        try:
            rows = normalizer()
            output_path = args.output_root / filename
            write_jsonl(output_path, rows)
            summaries.append(
                {
                    "benchmark_id": benchmark_id,
                    "status": "normalized",
                    "started_at_utc": started,
                    "ended_at_utc": utc_now(),
                    "output": rel(output_path),
                    "examples": len(rows),
                }
            )
        except Exception as exc:  # noqa: BLE001
            summaries.append(
                {
                    "benchmark_id": benchmark_id,
                    "status": "failed",
                    "started_at_utc": started,
                    "ended_at_utc": utc_now(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    manifest = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "output_root": rel(args.output_root),
        "cache_dir": str(CACHE_DIR),
        "benchmarks": summaries,
        "notes": [
            "These normalized views are eval-only.",
            "English benchmarks use an English MCQ prompt in evaluate_public_benchmarks.py.",
            "PIQA is omitted because datasets 4.8.5 rejects the available dataset script format.",
        ],
    }
    manifest_path = args.output_root / "common_llm_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": rel(manifest_path), "benchmarks": summaries}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
