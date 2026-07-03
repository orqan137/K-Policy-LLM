#!/usr/bin/env python3
"""Normalize downloaded public benchmarks into project-local JSONL views."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
COMMON_ROOT = Path("/DATA/castle/common/datasets/eval_benchmarks")
OUTPUT_ROOT = PROJECT / "data/05_datasets/eval/public_benchmarks/normalized"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_embedded_labeled_choices(question: str) -> tuple[str, list[str] | None, list[str] | None]:
    matches = list(re.finditer(r"(?m)^([A-Z]):\s*(.+?)\s*$", question))
    if not matches:
        return question, None, None
    labels = [match.group(1) for match in matches]
    choices = [match.group(2) for match in matches]
    cleaned = question[: matches[0].start()].rstrip()
    return cleaned, choices, labels


def normalize_kobalt() -> dict[str, Any]:
    source_path = COMMON_ROOT / "kobalt_700/data/train.jsonl"
    if not source_path.exists():
        return {"benchmark_id": "kobalt_700", "status": "missing_source", "source": str(source_path)}
    items = read_json(source_path)
    public_rows: list[dict[str, Any]] = []
    reserved_rows: list[dict[str, Any]] = []
    domains: Counter[str] = Counter()
    levels: Counter[str] = Counter()
    for item in items:
        sampling = int(item.get("Sampling_YN") or 0)
        raw_question = item.get("Question") or ""
        question, choices, choice_labels = parse_embedded_labeled_choices(raw_question)
        row = {
            "schema_version": "public_mcq_eval_v1",
            "benchmark_id": "kobalt_700",
            "example_id": f"kobalt_700:{item.get('ID')}",
            "source_id": item.get("ID"),
            "question": question,
            "choices": choices,
            "choice_labels": choice_labels or list("ABCDEFGHIJ"),
            "answer": item.get("Answer"),
            "answer_label": item.get("Answer"),
            "category": item.get("Class"),
            "subcategory": item.get("Subclass"),
            "difficulty": item.get("Level"),
            "metadata": {
                "sampling_YN": sampling,
                "official_answer_format": "정답은 X입니다.",
                "original_question": raw_question,
                "source_path": str(source_path),
            },
        }
        domains[str(item.get("Class") or "unknown")] += 1
        levels[str(item.get("Level") or "unknown")] += 1
        if sampling == 1:
            reserved_rows.append(row)
        else:
            public_rows.append(row)
    public_path = OUTPUT_ROOT / "kobalt_700_public.jsonl"
    reserved_path = OUTPUT_ROOT / "kobalt_700_reserved_human_pref.jsonl"
    write_jsonl(public_path, public_rows)
    write_jsonl(reserved_path, reserved_rows)
    return {
        "benchmark_id": "kobalt_700",
        "status": "normalized",
        "source": str(source_path),
        "public_output": rel(public_path),
        "reserved_output": rel(reserved_path),
        "public_examples": len(public_rows),
        "reserved_examples": len(reserved_rows),
        "domains": dict(domains),
        "levels": dict(levels),
    }


def normalize_click() -> dict[str, Any]:
    root = COMMON_ROOT / "click/Dataset"
    if not root.exists():
        return {"benchmark_id": "click", "status": "missing_source", "source": str(root)}
    rows: list[dict[str, Any]] = []
    category_counts: Counter[str] = Counter()
    answer_misses = 0
    for path in sorted(root.rglob("*.json")):
        items = read_json(path)
        parts = path.relative_to(root).parts
        broad_category = parts[0] if len(parts) >= 1 else "unknown"
        subcategory = parts[1] if len(parts) >= 2 else "unknown"
        exam_code = path.stem.split("_")[-1] if "_" in path.stem else path.stem
        for item in items:
            choices = list(item.get("choices") or [])
            answer = item.get("answer")
            try:
                answer_index = choices.index(answer)
                answer_label = LETTERS[answer_index]
            except ValueError:
                answer_index = None
                answer_label = None
                answer_misses += 1
            paragraph = (item.get("paragraph") or "").strip()
            question = (item.get("question") or "").strip()
            prompt_question = f"지문:\n{paragraph}\n\n문제:\n{question}" if paragraph else question
            row = {
                "schema_version": "public_mcq_eval_v1",
                "benchmark_id": "click",
                "example_id": f"click:{item.get('id')}",
                "source_id": item.get("id"),
                "question": prompt_question,
                "choices": choices,
                "choice_labels": list(LETTERS[: len(choices)]),
                "answer": answer,
                "answer_label": answer_label,
                "category": broad_category,
                "subcategory": subcategory,
                "difficulty": None,
                "metadata": {
                    "exam_code": exam_code,
                    "source_path": str(path),
                    "answer_index": answer_index,
                },
            }
            rows.append(row)
            category_counts[f"{broad_category}/{subcategory}"] += 1
    output_path = OUTPUT_ROOT / "click.jsonl"
    write_jsonl(output_path, rows)
    return {
        "benchmark_id": "click",
        "status": "normalized",
        "source": str(root),
        "output": rel(output_path),
        "examples": len(rows),
        "answer_misses": answer_misses,
        "categories": dict(category_counts),
    }


def normalize_kmmlu_pro() -> dict[str, Any]:
    source_path = COMMON_ROOT / "kmmlu_pro/data/kmmlu_pro.jsonl"
    if not source_path.exists():
        return {"benchmark_id": "kmmlu_pro", "status": "missing_source", "source": str(source_path)}
    rows: list[dict[str, Any]] = []
    subjects: Counter[str] = Counter()
    answer_misses = 0
    with source_path.open(encoding="utf-8") as fp:
        for idx, line in enumerate(fp):
            item = json.loads(line)
            choices = list(item.get("options") or [])
            solution = item.get("solution")
            answer_label = None
            answer_index = None
            if isinstance(solution, str) and len(solution) == 1 and solution.upper() in LETTERS:
                answer_label = solution.upper()
                answer_index = LETTERS.index(answer_label)
            elif isinstance(solution, str) and solution.isdigit():
                parsed_index = int(solution) - 1
                if 0 <= parsed_index < len(choices):
                    answer_index = parsed_index
                    answer_label = LETTERS[answer_index]
                else:
                    answer_misses += 1
            elif isinstance(solution, int):
                parsed_index = solution - 1
                if 0 <= parsed_index < len(choices):
                    answer_index = parsed_index
                    answer_label = LETTERS[answer_index]
                else:
                    answer_misses += 1
            elif solution in choices:
                answer_index = choices.index(solution)
                answer_label = LETTERS[answer_index]
            else:
                answer_misses += 1
            subject = item.get("subject")
            row = {
                "schema_version": "public_mcq_eval_v1",
                "benchmark_id": "kmmlu_pro",
                "example_id": f"kmmlu_pro:{idx:05d}",
                "source_id": idx,
                "question": item.get("question"),
                "choices": choices,
                "choice_labels": list(LETTERS[: len(choices)]),
                "answer": solution,
                "answer_label": answer_label,
                "category": subject,
                "subcategory": item.get("license_name"),
                "difficulty": None,
                "metadata": {
                    "score": item.get("score"),
                    "subject": subject,
                    "year": item.get("year"),
                    "round": item.get("round"),
                    "session": item.get("session"),
                    "answer_index": answer_index,
                    "source_path": str(source_path),
                },
            }
            rows.append(row)
            subjects[str(subject or "unknown")] += 1
    output_path = OUTPUT_ROOT / "kmmlu_pro.jsonl"
    write_jsonl(output_path, rows)
    return {
        "benchmark_id": "kmmlu_pro",
        "status": "normalized",
        "source": str(source_path),
        "output": rel(output_path),
        "examples": len(rows),
        "answer_misses": answer_misses,
        "subjects": dict(subjects),
    }


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries = [normalize_kmmlu_pro(), normalize_kobalt(), normalize_click()]
    manifest = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "output_root": rel(OUTPUT_ROOT),
        "benchmarks": summaries,
        "notes": [
            "Normalized views are eval-only.",
            "KoBALT sampling_YN=1 items are separated from public scoring.",
            "KMMLU-Pro is normalized only after gated access is accepted, token permissions are enabled, and the data file is downloaded.",
        ],
    }
    manifest_path = OUTPUT_ROOT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": rel(manifest_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
