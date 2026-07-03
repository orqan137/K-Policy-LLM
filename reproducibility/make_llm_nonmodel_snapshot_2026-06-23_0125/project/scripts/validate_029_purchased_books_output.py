#!/usr/bin/env python3
"""Validate staged AIHub 029 purchased-books JSONL outputs without printing text."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_OUTPUT_DIR = PROJECT / "data/02_clean/purchased_books_029/full_2026-06-05_0549_pretrain_only"
DEFAULT_REPORT_DIR = PROJECT / "results/01_data_preprocessing"

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?82[- ]?)?0\d{1,2}[- ]?\d{3,4}[- ]?\d{4}")
RRN_RE = re.compile(r"\b\d{6}[- ]?[1-4]\d{6}\b")
MOJIBAKE_RE = re.compile(r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞß]{2,}|ì[„…]|ë[‹Œ]")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def normalized_hash(text: str) -> str:
    compact = re.sub(r"\s+", "", text)
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def quality_counts(text: str) -> Counter:
    counts: Counter = Counter()
    if "\ufffd" in text:
        counts["replacement_char"] += 1
    if CONTROL_RE.search(text):
        counts["control_char"] += 1
    if MOJIBAKE_RE.search(text):
        counts["mojibake_pattern"] += 1
    if EMAIL_RE.search(text):
        counts["email"] += 1
    if PHONE_RE.search(text):
        counts["phone"] += 1
    if RRN_RE.search(text):
        counts["resident_registration_number_pattern"] += 1
    if len(text) < 80:
        counts["too_short_under_80"] += 1
    if len(text) >= 200 and len(set(text)) / max(1, len(text)) < 0.015:
        counts["low_character_diversity"] += 1
    return counts


def length_bucket(char_len: int) -> str:
    if char_len < 80:
        return "<80"
    if char_len < 200:
        return "80-199"
    if char_len < 500:
        return "200-499"
    if char_len < 1000:
        return "500-999"
    if char_len < 2000:
        return "1000-1999"
    if char_len < 4000:
        return "2000-3999"
    return ">=4000"


def validate_file(
    path: Path,
    *,
    expected_split: str,
    expected_schema: str,
    global_hashes: dict[str, str] | None,
    max_lines: int | None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "path": rel(path),
        "exists": path.exists(),
        "expected_split": expected_split,
        "expected_schema": expected_schema,
        "records": 0,
        "json_errors": 0,
        "schema_mismatch": 0,
        "split_mismatch": 0,
        "missing_text": 0,
        "duplicate_within_file": 0,
        "duplicate_cross_split": 0,
        "quality_flags": {},
        "length_buckets": {},
        "metadata_missing": 0,
        "metadata_pii_flags_nonempty": 0,
        "noise_ratio_records": 0,
        "noise_ratio_sum": 0.0,
        "source_zip_counts": {},
        "truncated_at_max_lines": False,
    }
    if not path.exists():
        return summary

    quality_total: Counter = Counter()
    length_total: Counter = Counter()
    source_zip_counts: Counter = Counter()
    local_hashes: set[str] = set()

    with path.open(encoding="utf-8") as fp:
        for line_number, line in enumerate(fp, start=1):
            if max_lines is not None and summary["records"] >= max_lines:
                summary["truncated_at_max_lines"] = True
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                summary["json_errors"] += 1
                continue
            summary["records"] += 1
            if row.get("schema_version") != expected_schema:
                summary["schema_mismatch"] += 1
            if row.get("assigned_split") != expected_split:
                summary["split_mismatch"] += 1
            text = row.get("text")
            if not isinstance(text, str) or not text:
                summary["missing_text"] += 1
                continue

            text_hash = normalized_hash(text)
            if text_hash in local_hashes:
                summary["duplicate_within_file"] += 1
            local_hashes.add(text_hash)
            if global_hashes is not None:
                other_split = global_hashes.get(text_hash)
                if other_split is not None and other_split != expected_split:
                    summary["duplicate_cross_split"] += 1
                global_hashes.setdefault(text_hash, expected_split)

            quality_total.update(quality_counts(text))
            length_total[length_bucket(len(text))] += 1

            metadata = row.get("metadata")
            if not isinstance(metadata, dict):
                summary["metadata_missing"] += 1
                continue
            pii_flags = metadata.get("pii_flags")
            if isinstance(pii_flags, list) and pii_flags:
                summary["metadata_pii_flags_nonempty"] += 1
            source_zip = metadata.get("source_zip")
            if isinstance(source_zip, str):
                source_zip_counts[source_zip] += 1
            stats = metadata.get("statistics")
            if isinstance(stats, dict) and isinstance(stats.get("avg_noise_ratio"), (int, float)):
                summary["noise_ratio_records"] += 1
                summary["noise_ratio_sum"] += float(stats["avg_noise_ratio"])

    summary["quality_flags"] = dict(quality_total)
    summary["length_buckets"] = dict(length_total)
    summary["source_zip_counts"] = dict(source_zip_counts)
    if summary["noise_ratio_records"]:
        summary["avg_noise_ratio_mean"] = summary["noise_ratio_sum"] / summary["noise_ratio_records"]
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--no-track-hashes", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report_dir = args.report_dir or DEFAULT_REPORT_DIR / f"purchased_books_029_validate_{datetime.now(timezone.utc).strftime('%Y-%m-%d_%H%M%S')}"
    report_dir.mkdir(parents=True, exist_ok=False)

    global_hashes: dict[str, str] | None = None if args.no_track_hashes else {}
    files = {
        "pretrain_train": ("train", "purchased_books_029_pretrain_v1", output_dir / "pretrain/train.jsonl"),
        "pretrain_val": ("val", "purchased_books_029_pretrain_v1", output_dir / "pretrain/val.jsonl"),
    }
    summaries = {
        name: validate_file(
            path,
            expected_split=split,
            expected_schema=schema,
            global_hashes=global_hashes,
            max_lines=args.max_lines,
        )
        for name, (split, schema, path) in files.items()
    }

    counts = manifest.get("counts") if isinstance(manifest.get("counts"), dict) else {}
    count_checks = {}
    for key in files:
        expected = counts.get(key)
        actual = summaries[key]["records"]
        count_checks[key] = {
            "expected_manifest_count": expected,
            "actual_records": actual,
            "matches": expected == actual if expected is not None and args.max_lines is None else None,
        }

    blocking_issues: list[str] = []
    for key, summary in summaries.items():
        for field in ["json_errors", "schema_mismatch", "split_mismatch", "missing_text"]:
            if summary.get(field):
                blocking_issues.append(f"{key}:{field}:{summary[field]}")
        for field in [
            "replacement_char",
            "control_char",
            "mojibake_pattern",
            "email",
            "phone",
            "resident_registration_number_pattern",
        ]:
            value = summary.get("quality_flags", {}).get(field, 0)
            if value:
                blocking_issues.append(f"{key}:{field}:{value}")
    if args.max_lines is None:
        for key, check in count_checks.items():
            if check["matches"] is False:
                blocking_issues.append(f"{key}:manifest_count_mismatch")

    result = {
        "created_at_utc": utc_now(),
        "script": "scripts/validate_029_purchased_books_output.py",
        "command": " ".join(sys.argv),
        "output_dir": rel(output_dir),
        "manifest": rel(manifest_path),
        "max_lines": args.max_lines,
        "track_hashes": global_hashes is not None,
        "count_checks": count_checks,
        "summaries": summaries,
        "blocking_issues": blocking_issues,
        "validation_status": "pass" if not blocking_issues else "review_required",
        "notes": [
            "This report intentionally does not include raw text samples.",
            "Raw JSONL files must not be exported to public repositories.",
        ],
    }
    (report_dir / "validation_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (report_dir / "validation_summary.md").write_text(
        "\n".join(
            [
                "# 029 Purchased Books Validation",
                "",
                f"- output_dir: `{rel(output_dir)}`",
                f"- status: `{result['validation_status']}`",
                f"- blocking_issues: `{blocking_issues}`",
                f"- pretrain_train records: `{summaries['pretrain_train']['records']}`",
                f"- pretrain_val records: `{summaries['pretrain_val']['records']}`",
                f"- manifest count checks: `{count_checks}`",
                "",
                "Raw text samples were not written to this report.",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({"report_dir": str(report_dir), "validation_status": result["validation_status"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
