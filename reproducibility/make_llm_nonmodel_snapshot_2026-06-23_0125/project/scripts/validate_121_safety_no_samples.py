#!/usr/bin/env python3
"""Run JSON-aware safety checks for staged AI Hub 121 data without text samples."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


FILE_SPECS = {
    "pretrain/train.jsonl": ["text"],
    "pretrain/val.jsonl": ["text"],
    "pretrain_external/train.jsonl": ["text"],
    "pretrain_external/val.jsonl": ["text"],
    "sft/train.jsonl": ["prompt", "completion"],
    "sft/val.jsonl": ["prompt", "completion"],
    "preference/train.jsonl": ["prompt", "chosen", "rejected"],
    "preference/val.jsonl": ["prompt", "chosen", "rejected"],
    "rl_prompts/train.jsonl": ["prompt"],
    "rl_prompts/val.jsonl": ["prompt"],
}

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìíîïðñòóôõöøùûüýþÿ]"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\d)(?:01[016789]|02|0[3-6][1-5]|070|080|050[0-9])[- .]?\d{3,4}[- .]?\d{4}(?!\d)"
)
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def combined_text(row: dict[str, Any], fields: list[str]) -> str:
    return "\n".join(str(row.get(field) or "") for field in fields)


def pii_flags_from_metadata(row: dict[str, Any]) -> int:
    metadata = row.get("metadata") or {}
    flags = metadata.get("pii_flags")
    if isinstance(flags, list):
        return len(flags)
    if isinstance(flags, dict):
        return len([key for key, value in flags.items() if value])
    return 0


def validate_file(path: Path, fields: list[str]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    if not path.exists():
        return {"path": str(path), "exists": False, "counts": {"missing_file": 1}}

    with path.open("r", encoding="utf-8") as fp:
        for line_number, line in enumerate(fp, start=1):
            if not line.strip():
                counts["blank_lines"] += 1
                continue
            try:
                row = json.loads(line)
            except Exception:
                counts["json_errors"] += 1
                continue

            counts["records"] += 1
            text = combined_text(row, fields)
            if "\ufffd" in text:
                counts["records_with_replacement"] += 1
            if CONTROL_RE.search(text):
                counts["records_with_control"] += 1
            if MOJIBAKE_RE.search(text):
                counts["records_with_mojibake_suspect"] += 1
            if EMAIL_RE.search(text):
                counts["records_with_email_pattern"] += 1
            if PHONE_RE.search(text):
                counts["records_with_phone_pattern"] += 1
            if RRN_RE.search(text):
                counts["records_with_rrn_pattern"] += 1
            if pii_flags_from_metadata(row):
                counts["records_with_metadata_pii_flags"] += 1

    return {"path": str(path), "exists": True, "counts": dict(counts)}


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# AI Hub 121 Safety Validation",
        "",
        f"- created_at_utc: `{report['created_at_utc']}`",
        f"- staged_dir: `{report['staged_dir']}`",
        f"- status: `{report['status']}`",
        f"- blocking_issues: `{report['blocking_issues']}`",
        "",
        "Raw text samples were not written to this report.",
        "",
        "| file | records | email | phone | rrn | metadata_pii | replacement | control | mojibake |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["files"]:
        counts = item.get("counts", {})
        try:
            rel_path = str(Path(item["path"]).relative_to(report["staged_dir"]))
        except ValueError:
            rel_path = item["path"]
        lines.append(
            "| {file} | {records} | {email} | {phone} | {rrn} | {metadata_pii} | {replacement} | {control} | {mojibake} |".format(
                file=rel_path,
                records=counts.get("records", 0),
                email=counts.get("records_with_email_pattern", 0),
                phone=counts.get("records_with_phone_pattern", 0),
                rrn=counts.get("records_with_rrn_pattern", 0),
                metadata_pii=counts.get("records_with_metadata_pii_flags", 0),
                replacement=counts.get("records_with_replacement", 0),
                control=counts.get("records_with_control", 0),
                mojibake=counts.get("records_with_mojibake_suspect", 0),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staged-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()

    reports = [validate_file(args.staged_dir / rel_path, fields) for rel_path, fields in FILE_SPECS.items()]
    blocking_issues: list[str] = []
    for item in reports:
        try:
            rel_path = str(Path(item["path"]).relative_to(args.staged_dir))
        except ValueError:
            rel_path = item["path"]
        counts = item.get("counts", {})
        if not item.get("exists"):
            blocking_issues.append(f"{rel_path}: missing_file")
            continue
        for key in [
            "json_errors",
            "records_with_email_pattern",
            "records_with_rrn_pattern",
            "records_with_metadata_pii_flags",
            "records_with_replacement",
            "records_with_control",
        ]:
            if counts.get(key, 0):
                blocking_issues.append(f"{rel_path}: {key}={counts[key]}")

    report = {
        "created_at_utc": utc_now(),
        "script": "scripts/validate_121_safety_no_samples.py",
        "command": " ".join(str(part) for part in [Path(__file__).name, "--staged-dir", args.staged_dir, "--report-dir", args.report_dir]),
        "staged_dir": str(args.staged_dir),
        "status": "pass" if not blocking_issues else "fail",
        "blocking_issues": blocking_issues,
        "phone_policy": "recorded_for_review_not_blocking_by_default_due_public_number_false_positive_risk",
        "files": reports,
        "notes": [
            "This report intentionally does not include raw text samples.",
            "Phone-like patterns can include public office numbers or numeric false positives; email/RRN/metadata PII are blocking.",
        ],
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "validation_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(report, args.report_dir / "validation_summary.md")
    print(json.dumps({"status": report["status"], "blocking_issues": len(blocking_issues)}, ensure_ascii=False))
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
