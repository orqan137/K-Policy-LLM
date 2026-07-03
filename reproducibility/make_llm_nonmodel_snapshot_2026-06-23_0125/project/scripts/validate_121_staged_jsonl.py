#!/usr/bin/env python3
"""Validate staged AI Hub 121 JSONL files before dataset promotion."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìíîïðñòóôõöøùúûüýþÿ]"
)

FILE_SPECS = {
    "pretrain/train.jsonl": {
        "kind": "pretrain",
        "required": ["schema_version", "source_dataset", "assigned_split", "text", "metadata"],
        "text_fields": ["text"],
    },
    "pretrain/val.jsonl": {
        "kind": "pretrain",
        "required": ["schema_version", "source_dataset", "assigned_split", "text", "metadata"],
        "text_fields": ["text"],
    },
    "pretrain_external/train.jsonl": {
        "kind": "pretrain_external",
        "required": ["schema_version", "source_dataset", "assigned_split", "text", "metadata"],
        "text_fields": ["text"],
    },
    "pretrain_external/val.jsonl": {
        "kind": "pretrain_external",
        "required": ["schema_version", "source_dataset", "assigned_split", "text", "metadata"],
        "text_fields": ["text"],
    },
    "sft/train.jsonl": {
        "kind": "sft",
        "required": ["schema_version", "example_id", "prompt", "completion", "text", "metadata"],
        "text_fields": ["prompt", "completion"],
    },
    "sft/val.jsonl": {
        "kind": "sft",
        "required": ["schema_version", "example_id", "prompt", "completion", "text", "metadata"],
        "text_fields": ["prompt", "completion"],
    },
    "preference/train.jsonl": {
        "kind": "preference",
        "required": ["schema_version", "example_id", "prompt", "chosen", "rejected", "metadata"],
        "text_fields": ["prompt", "chosen", "rejected"],
    },
    "preference/val.jsonl": {
        "kind": "preference",
        "required": ["schema_version", "example_id", "prompt", "chosen", "rejected", "metadata"],
        "text_fields": ["prompt", "chosen", "rejected"],
    },
    "rl_prompts/train.jsonl": {
        "kind": "rl_prompt",
        "required": ["schema_version", "example_id", "prompt", "metadata"],
        "text_fields": ["prompt"],
    },
    "rl_prompts/val.jsonl": {
        "kind": "rl_prompt",
        "required": ["schema_version", "example_id", "prompt", "metadata"],
        "text_fields": ["prompt"],
    },
}


def text_stats(text: str) -> dict[str, int]:
    nonspace = sum(1 for char in text if not char.isspace())
    return {
        "chars": len(text),
        "nonspace": nonspace,
        "hangul": len(HANGUL_RE.findall(text)),
        "replacement": text.count("\ufffd"),
        "control": len(CONTROL_RE.findall(text)),
        "mojibake": len(MOJIBAKE_RE.findall(text)),
    }


def validate_file(path: Path, spec: dict[str, Any], seen_ids: Counter) -> dict[str, Any]:
    counts: Counter = Counter()
    examples: dict[str, list[dict[str, Any]]] = {
        "json_errors": [],
        "missing_required": [],
        "suspect_text": [],
        "duplicate_example_id": [],
    }
    total_chars = 0
    total_nonspace = 0
    total_hangul = 0
    min_chars: int | None = None
    max_chars = 0

    if not path.exists():
        return {"path": str(path), "exists": False, "counts": {"missing_file": 1}}

    with path.open("r", encoding="utf-8") as fp:
        for line_number, line in enumerate(fp, start=1):
            line = line.rstrip("\n")
            if not line:
                counts["blank_lines"] += 1
                continue
            try:
                obj = json.loads(line)
            except Exception as exc:
                counts["json_errors"] += 1
                if len(examples["json_errors"]) < 5:
                    examples["json_errors"].append({"line": line_number, "error": str(exc)})
                continue

            counts["records"] += 1
            missing = [field for field in spec["required"] if field not in obj]
            if missing:
                counts["missing_required"] += 1
                if len(examples["missing_required"]) < 5:
                    examples["missing_required"].append({"line": line_number, "missing": missing})

            example_id = obj.get("example_id")
            if example_id:
                seen_ids[example_id] += 1
                if seen_ids[example_id] == 2:
                    counts["duplicate_example_id"] += 1
                    if len(examples["duplicate_example_id"]) < 5:
                        examples["duplicate_example_id"].append({"line": line_number, "example_id": example_id})

            combined = "\n".join(str(obj.get(field, "")) for field in spec["text_fields"])
            stats = text_stats(combined)
            total_chars += stats["chars"]
            total_nonspace += stats["nonspace"]
            total_hangul += stats["hangul"]
            min_chars = stats["chars"] if min_chars is None else min(min_chars, stats["chars"])
            max_chars = max(max_chars, stats["chars"])

            if stats["replacement"]:
                counts["records_with_replacement"] += 1
            if stats["control"]:
                counts["records_with_control"] += 1
            if stats["mojibake"]:
                counts["records_with_mojibake_suspect"] += 1
            if stats["replacement"] or stats["control"] or stats["mojibake"]:
                if len(examples["suspect_text"]) < 10:
                    examples["suspect_text"].append(
                        {
                            "line": line_number,
                            "replacement": stats["replacement"],
                            "control": stats["control"],
                            "mojibake": stats["mojibake"],
                            "preview": combined[:160],
                        }
                    )

    records = counts["records"]
    return {
        "path": str(path),
        "exists": True,
        "kind": spec["kind"],
        "counts": dict(counts),
        "char_stats": {
            "min_chars": min_chars or 0,
            "max_chars": max_chars,
            "mean_chars": round(total_chars / records, 2) if records else 0.0,
            "hangul_ratio_nonspace": round(total_hangul / total_nonspace, 6) if total_nonspace else 0.0,
        },
        "examples": {key: value for key, value in examples.items() if value},
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# AI Hub 121 staged JSONL validation",
        "",
        f"- created_at_utc: `{report['created_at_utc']}`",
        f"- staged_dir: `{report['staged_dir']}`",
        f"- status: `{report['status']}`",
        "",
        "## Files",
        "",
        "| file | records | json_errors | replacement | mojibake_suspect | hangul_ratio | mean_chars |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for file_report in report["files"]:
        counts = file_report.get("counts", {})
        char_stats = file_report.get("char_stats", {})
        lines.append(
            "| {file} | {records} | {json_errors} | {replacement} | {mojibake} | {hangul_ratio} | {mean_chars} |".format(
                file=Path(file_report["path"]).relative_to(report["staged_dir"]),
                records=counts.get("records", 0),
                json_errors=counts.get("json_errors", 0),
                replacement=counts.get("records_with_replacement", 0),
                mojibake=counts.get("records_with_mojibake_suspect", 0),
                hangul_ratio=char_stats.get("hangul_ratio_nonspace", 0.0),
                mean_chars=char_stats.get("mean_chars", 0.0),
            )
        )
    lines.extend(["", "## Blocking Issues", ""])
    if report["blocking_issues"]:
        lines.extend(f"- {issue}" for issue in report["blocking_issues"])
    else:
        lines.append("- none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("staged_dir", type=Path)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()

    seen_ids: Counter = Counter()
    file_reports = [
        validate_file(args.staged_dir / rel_path, spec, seen_ids) for rel_path, spec in FILE_SPECS.items()
    ]
    blocking_issues: list[str] = []
    for file_report in file_reports:
        rel_path = str(Path(file_report["path"]).relative_to(args.staged_dir))
        counts = file_report.get("counts", {})
        if not file_report.get("exists"):
            blocking_issues.append(f"{rel_path}: missing file")
        elif counts.get("records", 0) == 0:
            blocking_issues.append(f"{rel_path}: zero_records")
        for key in ["json_errors", "missing_required", "records_with_replacement", "records_with_control"]:
            if counts.get(key, 0):
                blocking_issues.append(f"{rel_path}: {key}={counts[key]}")
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/validate_121_staged_jsonl.py",
        "staged_dir": str(args.staged_dir),
        "status": "pass" if not blocking_issues else "fail",
        "blocking_issues": blocking_issues,
        "files": file_reports,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.write_report:
        (args.staged_dir / "validation_summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_markdown(report, args.staged_dir / "validation_summary.md")


if __name__ == "__main__":
    main()
