#!/usr/bin/env python3
"""Score v0.0.9 failure diagnostic generations."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
LETTER_RE = re.compile(r"(?:정답\s*[:은]?\s*)?([A-J])(?:\b|입니다|번|\.|\))")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def numbers(text: str) -> list[float]:
    out = []
    for match in NUMBER_RE.finditer(text.replace(",", "")):
        try:
            out.append(float(match.group(0)))
        except ValueError:
            pass
    return out


def contains_any_close(found: list[float], expected: float, tolerance: float) -> bool:
    return any(abs(value - expected) <= tolerance for value in found)


def ratio(found: int, total: int) -> float | None:
    if total <= 0:
        return None
    return found / total


def ngram_repeat_count(text: str, n: int = 4) -> int:
    tokens = re.findall(r"\S+", text)
    if len(tokens) < n * 2:
        return 0
    counts = Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return max(counts.values(), default=0)


def line_repeat_count(text: str) -> int:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    counts = Counter(lines)
    return max(counts.values(), default=0)


def parse_letter(text: str) -> str | None:
    stripped = text.strip()
    first_line = stripped.splitlines()[0] if stripped else ""
    for candidate in [first_line, stripped[:120]]:
        match = LETTER_RE.search(candidate)
        if match:
            return match.group(1)
    return None


def score_row(prompt_row: dict[str, Any], completion: str | None) -> dict[str, Any]:
    text = (completion or "").strip()
    required = [str(item) for item in prompt_row.get("expected_contains") or []]
    forbidden = [str(item) for item in prompt_row.get("forbidden_contains") or []]
    sections = [str(item) for item in prompt_row.get("required_sections") or []]
    expected_numbers = [float(item) for item in prompt_row.get("expected_numbers") or []]
    tolerance = float(prompt_row.get("numeric_tolerance") or 0.05)
    answer_label = prompt_row.get("answer_label")
    max_chars = prompt_row.get("max_chars")

    required_hits = [term for term in required if term in text]
    forbidden_hits = [term for term in forbidden if term in text]
    section_hits = [term for term in sections if term in text]
    found_numbers = numbers(text)
    numeric_hits = [
        expected for expected in expected_numbers if contains_any_close(found_numbers, expected, tolerance)
    ]
    predicted_label = parse_letter(text) if answer_label else None

    required_score = ratio(len(required_hits), len(required))
    forbidden_score = None
    if forbidden:
        forbidden_score = 1.0 if not forbidden_hits else 0.0
    section_score = ratio(len(section_hits), len(sections))
    numeric_score = ratio(len(numeric_hits), len(expected_numbers))
    mcq_score = None
    if answer_label:
        mcq_score = 1.0 if predicted_label == answer_label else 0.0
    length_score = None
    if max_chars is not None:
        length_score = 1.0 if len(text) <= int(max_chars) else 0.0
    nonempty_score = 1.0 if len(text) >= 2 else 0.0
    repeat4 = ngram_repeat_count(text, n=4)
    repeat_line = line_repeat_count(text)
    repeat_score = 1.0 if repeat4 < 4 and repeat_line < 3 else 0.0

    parts = [
        score
        for score in [
            required_score,
            forbidden_score,
            section_score,
            numeric_score,
            mcq_score,
            length_score,
            nonempty_score,
            repeat_score,
        ]
        if score is not None
    ]
    overall = sum(parts) / len(parts) if parts else 0.0
    hard_fail_reasons = []
    if forbidden_hits:
        hard_fail_reasons.append("forbidden_term")
    if answer_label and predicted_label != answer_label:
        hard_fail_reasons.append("wrong_mcq_letter")
    if expected_numbers and len(numeric_hits) < len(expected_numbers):
        hard_fail_reasons.append("numeric_miss")
    if repeat_score == 0.0:
        hard_fail_reasons.append("repetition")
    if max_chars is not None and len(text) > int(max_chars):
        hard_fail_reasons.append("too_long")
    if required and len(required_hits) < len(required):
        hard_fail_reasons.append("missing_required_term")
    if sections and len(section_hits) < len(sections):
        hard_fail_reasons.append("missing_section")

    return {
        "id": prompt_row["id"],
        "task": prompt_row["task"],
        "failure_class": prompt_row.get("failure_class"),
        "source_type": prompt_row.get("source_type"),
        "overall": round(overall, 6),
        "required_score": None if required_score is None else round(required_score, 6),
        "forbidden_score": forbidden_score,
        "section_score": None if section_score is None else round(section_score, 6),
        "numeric_score": None if numeric_score is None else round(numeric_score, 6),
        "mcq_score": mcq_score,
        "length_score": length_score,
        "nonempty_score": nonempty_score,
        "repeat_score": repeat_score,
        "repeat4_max": repeat4,
        "line_repeat_max": repeat_line,
        "completion_chars": len(text),
        "required_hits": required_hits,
        "required_missing": [term for term in required if term not in required_hits],
        "forbidden_hits": forbidden_hits,
        "section_hits": section_hits,
        "section_missing": [term for term in sections if term not in section_hits],
        "expected_numbers": expected_numbers,
        "numeric_hits": numeric_hits,
        "answer_label": answer_label,
        "predicted_label": predicted_label,
        "hard_fail_reasons": hard_fail_reasons,
        "completion_preview": text[:500],
        "remedy_hint": prompt_row.get("remedy_hint") or "",
    }


def avg(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return None
    return round(sum(float(value) for value in values) / len(values), 6)


def summarize(scored: list[dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_failure: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fail_reasons = Counter()
    for row in scored:
        by_task[str(row.get("task"))].append(row)
        by_source[str(row.get("source_type"))].append(row)
        by_failure[str(row.get("failure_class"))].append(row)
        fail_reasons.update(row.get("hard_fail_reasons") or [])

    def group_summary(groups: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        return {
            key: {
                "count": len(rows),
                "overall": avg(rows, "overall"),
                "required_score": avg(rows, "required_score"),
                "forbidden_score": avg(rows, "forbidden_score"),
                "section_score": avg(rows, "section_score"),
                "numeric_score": avg(rows, "numeric_score"),
                "mcq_score": avg(rows, "mcq_score"),
                "repeat_score": avg(rows, "repeat_score"),
                "hard_fail_count": sum(1 for row in rows if row.get("hard_fail_reasons")),
            }
            for key, rows in sorted(groups.items())
        }

    worst = sorted(scored, key=lambda row: (row["overall"], -len(row.get("hard_fail_reasons") or [])))[:20]
    return {
        "count": len(scored),
        "overall": avg(scored, "overall"),
        "by_task": group_summary(by_task),
        "by_source_type": group_summary(by_source),
        "by_failure_class": group_summary(by_failure),
        "hard_fail_reasons": dict(sorted(fail_reasons.items())),
        "worst_examples": [
            {
                "id": row["id"],
                "task": row["task"],
                "overall": row["overall"],
                "hard_fail_reasons": row.get("hard_fail_reasons"),
                "remedy_hint": row.get("remedy_hint"),
                "completion_preview": row.get("completion_preview"),
            }
            for row in worst
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    prompts = read_jsonl(args.prompts)
    generation_rows = read_jsonl(args.generations)
    completions = {str(row.get("id")): str(row.get("completion") or "") for row in generation_rows}

    missing = [row["id"] for row in prompts if row["id"] not in completions]
    scored = [score_row(row, completions.get(row["id"])) for row in prompts]
    summary = {
        "created_at": utc_now(),
        "status": "pass" if not missing else "warn_missing_generations",
        "prompts": rel(args.prompts),
        "generations": rel(args.generations),
        "output_dir": rel(args.output_dir),
        "missing_generation_count": len(missing),
        "missing_generations": missing[:100],
        "score_summary": summarize(scored),
        "metric_contract": {
            "overall": "mean of available required, forbidden, section, numeric, MCQ, length, nonempty, repeat checks",
            "purpose": "diagnose failure classes; not a final official benchmark score",
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "per_example_scores.jsonl", scored)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
