#!/usr/bin/env python3
"""Score generated qualitative probe JSONL files with simple substring rules."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def pattern_hit(text: str, pattern: str) -> bool:
    hay = norm(text)
    needle = norm(pattern)
    if not needle:
        return True
    if re.fullmatch(r"\d+(?:\.\d+)?", needle):
        return re.search(rf"(?<![\d.]){re.escape(needle)}(?![\d.가-힣a-z])", hay) is not None
    if re.fullmatch(r"[가-힣]", needle):
        return (
            re.search(rf"(?<![가-힣a-z]){re.escape(needle)}(?:입니다|이다|요|[.!?,\s]|$)", hay)
            is not None
        )
    return needle in hay


def has_repeat(text: str) -> bool:
    normalized = norm(text)
    if not normalized:
        return False
    tokens = normalized.split()
    for n in (1, 2, 3):
        seen: dict[tuple[str, ...], int] = defaultdict(int)
        for idx in range(0, max(0, len(tokens) - n + 1)):
            gram = tuple(tokens[idx : idx + n])
            seen[gram] += 1
            if seen[gram] >= 4:
                return True
    compact = re.sub(r"\s+", "", normalized)
    for width in range(2, 9):
        for idx in range(0, max(0, len(compact) - width * 4 + 1)):
            chunk = compact[idx : idx + width]
            if chunk and chunk * 4 in compact:
                return True
    return False


def contains_any(text: str, patterns: list[str]) -> bool:
    return any(pattern_hit(text, pattern) for pattern in patterns)


def contains_all(text: str, patterns: list[str]) -> bool:
    return all(pattern_hit(text, pattern) for pattern in patterns)


def score_row(spec: dict[str, Any], output: dict[str, Any], max_new_tokens: int) -> dict[str, Any]:
    completion = output.get("completion") or ""
    output_tokens = int(output.get("output_tokens") or 0)
    expected_any = list(spec.get("expected_any") or [])
    required_all = list(spec.get("required_all") or [])
    forbidden_any = list(spec.get("forbidden_any") or [])
    max_good_tokens = int(spec.get("max_good_tokens") or 64)

    expected_hit = contains_any(completion, expected_any) if expected_any else True
    required_hit = contains_all(completion, required_all) if required_all else True
    forbidden_hit = contains_any(completion, forbidden_any) if forbidden_any else False
    concise = output_tokens <= max_good_tokens
    stopped = output_tokens < max_new_tokens
    repeat = has_repeat(completion)
    correct = expected_hit and required_hit and not forbidden_hit
    usable = correct and concise and stopped and not repeat
    return {
        "id": spec["id"],
        "category": spec["category"],
        "task": spec.get("task", ""),
        "correct": int(correct),
        "usable": int(usable),
        "concise": int(concise),
        "stopped": int(stopped),
        "repeat": int(repeat),
        "output_tokens": output_tokens,
        "completion": completion.replace("\n", "\\n"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generated", type=Path, nargs="+", required=True)
    parser.add_argument("--aliases", nargs="+", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--summary-md", type=Path, required=True)
    parser.add_argument("--detail-csv", type=Path, required=True)
    args = parser.parse_args()

    if len(args.generated) != len(args.aliases):
        raise SystemExit("--generated and --aliases must have the same length")

    specs = {row["id"]: row for row in read_jsonl(args.prompts)}
    detail_rows: list[dict[str, Any]] = []
    summary: dict[str, dict[str, Any]] = {}
    category_summary: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for alias, generated_path in zip(args.aliases, args.generated):
        outputs = {row["id"]: row for row in read_jsonl(generated_path)}
        alias_rows = []
        for item_id, spec in specs.items():
            if item_id not in outputs:
                raise SystemExit(f"missing output for {item_id} in {generated_path}")
            scored = score_row(spec, outputs[item_id], args.max_new_tokens)
            scored["alias"] = alias
            scored["path"] = str(generated_path)
            detail_rows.append(scored)
            alias_rows.append(scored)
            bucket = category_summary[(alias, scored["category"])]
            bucket["n"] += 1
            for key in ("correct", "usable", "concise", "stopped", "repeat"):
                bucket[key] += int(scored[key])

        summary[alias] = {
            "n": len(alias_rows),
            "correct": sum(row["correct"] for row in alias_rows),
            "usable": sum(row["usable"] for row in alias_rows),
            "concise": sum(row["concise"] for row in alias_rows),
            "stopped": sum(row["stopped"] for row in alias_rows),
            "repeat": sum(row["repeat"] for row in alias_rows),
            "avg_output_tokens": sum(row["output_tokens"] for row in alias_rows) / len(alias_rows),
        }

    args.detail_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.detail_csv.open("w", encoding="utf-8", newline="") as fp:
        fieldnames = [
            "alias",
            "id",
            "category",
            "task",
            "correct",
            "usable",
            "concise",
            "stopped",
            "repeat",
            "output_tokens",
            "completion",
            "path",
        ]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(detail_rows)

    lines: list[str] = []
    lines.append("# qualitative probe scoring summary")
    lines.append("")
    lines.append(f"- prompts: `{args.prompts}`")
    lines.append(f"- max_new_tokens: `{args.max_new_tokens}`")
    lines.append(f"- detail_csv: `{args.detail_csv}`")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| alias | n | correct | usable | concise | stopped | repeat | avg_output_tokens |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for alias in args.aliases:
        item = summary[alias]
        lines.append(
            "| {alias} | {n} | {correct} | {usable} | {concise} | {stopped} | {repeat} | {avg:.1f} |".format(
                alias=alias,
                n=item["n"],
                correct=item["correct"],
                usable=item["usable"],
                concise=item["concise"],
                stopped=item["stopped"],
                repeat=item["repeat"],
                avg=item["avg_output_tokens"],
            )
        )
    lines.append("")
    lines.append("## By Category")
    lines.append("")
    lines.append("| alias | category | n | correct | usable | concise | stopped | repeat |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for alias in args.aliases:
        categories = sorted({category for a, category in category_summary if a == alias})
        for category in categories:
            item = category_summary[(alias, category)]
            lines.append(
                "| {alias} | {category} | {n} | {correct} | {usable} | {concise} | {stopped} | {repeat} |".format(
                    alias=alias,
                    category=category,
                    n=item["n"],
                    correct=item["correct"],
                    usable=item["usable"],
                    concise=item["concise"],
                    stopped=item["stopped"],
                    repeat=item["repeat"],
                )
            )
    lines.append("")
    lines.append("## Low Examples")
    lines.append("")
    for alias in args.aliases:
        bad = [row for row in detail_rows if row["alias"] == alias and not row["usable"]]
        lines.append(f"### {alias}")
        for row in bad[:10]:
            lines.append(
                "- `{id}` `{category}` correct={correct} stopped={stopped} repeat={repeat} tokens={tokens}: {completion}".format(
                    id=row["id"],
                    category=row["category"],
                    correct=row["correct"],
                    stopped=row["stopped"],
                    repeat=row["repeat"],
                    tokens=row["output_tokens"],
                    completion=row["completion"][:240],
                )
            )
        lines.append("")

    args.summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
