#!/usr/bin/env python3
"""Validate a v0.0.8 post-training pack."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)01[016789][-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìîïðñòóôõöøùûüýþÿ]"
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def fmt_number(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.1f}".rstrip("0").rstrip(".")


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, start=1):
            if line.strip():
                try:
                    yield line_no, json.loads(line)
                except json.JSONDecodeError as exc:
                    yield line_no, {"__json_error__": str(exc)}


def audit_jsonl(path: Path, required: set[str]) -> dict[str, Any]:
    count = 0
    errors: list[str] = []
    source_groups = Counter()
    task_types = Counter()
    ids = Counter()
    replacement_rows = 0
    pii_or_mojibake_rows = Counter()
    long_rows = 0
    content_hashes = Counter()
    for line_no, row in iter_jsonl(path):
        count += 1
        if "__json_error__" in row:
            errors.append(f"line {line_no}: json_error {row['__json_error__']}")
            continue
        missing = sorted(key for key in required if key not in row)
        if missing:
            errors.append(f"line {line_no}: missing keys {missing}")
        example_id = str(row.get("example_id") or "")
        if example_id:
            ids[example_id] += 1
        else:
            errors.append(f"line {line_no}: empty example_id")
        source_groups[str(row.get("source_group") or "")] += 1
        task_types[str(row.get("task_type") or "")] += 1
        encoded = json.dumps(row, ensure_ascii=False, sort_keys=True)
        if "\ufffd" in encoded:
            replacement_rows += 1
        visible_text = "\n".join(
            str(row.get(key) or "")
            for key in ["prompt", "completion", "text", "chosen", "rejected", "answer"]
        )
        if EMAIL_RE.search(visible_text):
            pii_or_mojibake_rows["email_pattern"] += 1
        if RRN_RE.search(visible_text):
            pii_or_mojibake_rows["rrn_pattern"] += 1
        if PHONE_RE.search(visible_text):
            pii_or_mojibake_rows["phone_pattern"] += 1
        if MOJIBAKE_RE.search(visible_text):
            pii_or_mojibake_rows["mojibake_suspect"] += 1
        if len(encoded) > 20000:
            long_rows += 1
        if "prompt" in row:
            if "completion" in row:
                content_hashes[stable_hash(str(row.get("prompt")) + "\0" + str(row.get("completion")))] += 1
            elif "chosen" in row and "rejected" in row:
                content_hashes[stable_hash(str(row.get("prompt")) + "\0" + str(row.get("chosen")) + "\0" + str(row.get("rejected")))] += 1
            elif "answer" in row:
                content_hashes[stable_hash(str(row.get("prompt")) + "\0" + str(row.get("answer")))] += 1
    duplicate_ids = [key for key, value in ids.items() if value > 1][:20]
    duplicate_content = sum(1 for value in content_hashes.values() if value > 1)
    return {
        "path": rel(path),
        "count": count,
        "source_groups": dict(source_groups),
        "task_types": dict(task_types),
        "duplicate_example_ids_sample": duplicate_ids,
        "duplicate_content_hash_count": duplicate_content,
        "replacement_char_rows": replacement_rows,
        "pii_or_mojibake_rows": dict(pii_or_mojibake_rows),
        "rows_gt_20000_chars": long_rows,
        "errors": errors[:50],
        "error_count": len(errors),
    }


def collect_ids(path: Path) -> set[str]:
    ids = set()
    for _, row in iter_jsonl(path):
        if row.get("example_id"):
            ids.add(str(row["example_id"]))
    return ids


def collect_prompt_hashes(path: Path) -> set[str]:
    prompts = set()
    for _, row in iter_jsonl(path):
        if "prompt" in row:
            prompts.add(stable_hash(" ".join(str(row.get("prompt") or "").split())))
    return prompts


def collect_numeric_table_families(path: Path) -> set[str]:
    families = set()
    for _, row in iter_jsonl(path):
        metadata = row.get("metadata") or {}
        family = metadata.get("source_table_id")
        if family:
            families.add(str(family))
    return families


def audit_numeric_prompts(path: Path) -> dict[str, Any]:
    errors: list[str] = []
    checked = 0
    for line_no, row in iter_jsonl(path):
        if row.get("source_group") != "domain_numeric_turnout" and not row.get("example_id", "").startswith("grpo_numeric:"):
            continue
        checked += 1
        metadata = row.get("metadata") or {}
        answer_key = row.get("answer_key") or metadata.get("answer_key") or {}
        prompt = str(row.get("prompt") or "")
        for key in ["left", "right", "left_value", "right_value", "value", "unit"]:
            if key not in answer_key:
                errors.append(f"line {line_no}: missing answer_key.{key}")
        for key in ["left", "right"]:
            value = str(answer_key.get(key) or "")
            if value and value not in prompt:
                errors.append(f"line {line_no}: prompt missing {key}={value}")
        for key in ["left_value", "right_value"]:
            value = answer_key.get(key)
            if value is not None and f"{fmt_number(value)}%" not in prompt:
                errors.append(f"line {line_no}: prompt missing {key}={fmt_number(value)}%")
    return {"checked": checked, "error_count": len(errors), "errors": errors[:50]}


def build_summary(report: dict[str, Any]) -> str:
    lines = [
        f"# {report['pack_id']} validation summary",
        "",
        f"- created_at: `{report['created_at']}`",
        f"- pack_dir: `{report['pack_dir']}`",
        f"- status: `{report['status']}`",
        f"- blocking_errors: `{len(report['blocking_errors'])}`",
        "",
        "## Counts",
        "",
        "| split | count | replacement_rows | duplicate_ids | duplicate_content | errors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, audit in report["files"].items():
        lines.append(
            f"| {name} | {audit['count']} | {audit['replacement_char_rows']} | "
            f"{len(audit['duplicate_example_ids_sample'])} | {audit['duplicate_content_hash_count']} | {audit['error_count']} |"
        )
    lines.extend(
        [
            "",
            "## Numeric Family Overlap",
            "",
            json.dumps(report["numeric_family_overlap"], ensure_ascii=False, indent=2),
            "",
            "## Numeric Prompt Audit",
            "",
            json.dumps(report["numeric_prompt_audit"], ensure_ascii=False, indent=2),
            "",
            "## Blocking Errors",
            "",
        ]
    )
    if report["blocking_errors"]:
        lines.extend(f"- {item}" for item in report["blocking_errors"])
    else:
        lines.append("- 없음")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--allow-maywell-preference", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()

    pack_dir = args.pack_dir.resolve()
    manifest_path = pack_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    files = {
        "sft/train": (pack_dir / "sft/train.jsonl", {"example_id", "source_group", "prompt", "completion", "text"}),
        "sft/val": (pack_dir / "sft/val.jsonl", {"example_id", "source_group", "prompt", "completion", "text"}),
        "sft/eval": (pack_dir / "sft/eval.jsonl", {"example_id", "source_group", "prompt", "completion", "text"}),
        "dpo/train": (pack_dir / "dpo/train.jsonl", {"example_id", "source_group", "prompt", "chosen", "rejected"}),
        "dpo/val": (pack_dir / "dpo/val.jsonl", {"example_id", "source_group", "prompt", "chosen", "rejected"}),
        "grpo_numeric/train": (pack_dir / "grpo_numeric/train.jsonl", {"example_id", "source_group", "prompt", "answer", "answer_key", "reward_spec"}),
        "grpo_numeric/val": (pack_dir / "grpo_numeric/val.jsonl", {"example_id", "source_group", "prompt", "answer", "answer_key", "reward_spec"}),
        "grpo_numeric/eval": (pack_dir / "grpo_numeric/eval.jsonl", {"example_id", "source_group", "prompt", "answer", "answer_key", "reward_spec"}),
    }
    blocking_errors: list[str] = []
    file_audits = {}
    for name, (path, required) in files.items():
        if not path.exists():
            blocking_errors.append(f"missing file: {rel(path)}")
            continue
        audit = audit_jsonl(path, required)
        file_audits[name] = audit
        if audit["error_count"]:
            blocking_errors.append(f"{name}: schema/json errors {audit['error_count']}")
        if audit["replacement_char_rows"]:
            blocking_errors.append(f"{name}: replacement char rows {audit['replacement_char_rows']}")
        if audit["pii_or_mojibake_rows"]:
            blocking_errors.append(f"{name}: PII/mojibake pattern rows {audit['pii_or_mojibake_rows']}")
        if audit["duplicate_example_ids_sample"]:
            blocking_errors.append(f"{name}: duplicate example ids")
        if name.startswith("grpo_numeric/") and audit["duplicate_content_hash_count"]:
            blocking_errors.append(f"{name}: duplicate prompt+answer content {audit['duplicate_content_hash_count']}")

    for family in ["sft", "grpo_numeric"]:
        split_ids = {}
        for split in ["train", "val", "eval"]:
            path = pack_dir / family / f"{split}.jsonl"
            if path.exists():
                split_ids[split] = collect_ids(path)
        for left, right in [("train", "val"), ("train", "eval"), ("val", "eval")]:
            overlap = split_ids.get(left, set()) & split_ids.get(right, set())
            if overlap:
                blocking_errors.append(f"{family} {left}/{right} example_id overlap: {len(overlap)}")

    dpo_train = pack_dir / "dpo/train.jsonl"
    maywell_dpo = 0
    if dpo_train.exists():
        for _, row in iter_jsonl(dpo_train):
            if str(row.get("source_group", "")).startswith("maywell"):
                maywell_dpo += 1
    if maywell_dpo and not args.allow_maywell_preference:
        blocking_errors.append(f"Maywell preference rows present without allow flag: {maywell_dpo}")

    trainable_files = manifest.get("trainable_files") or {}
    required_trainable = {
        "sft/train.jsonl": True,
        "sft/val.jsonl": False,
        "sft/eval.jsonl": False,
        "dpo/train.jsonl": True,
        "dpo/val.jsonl": False,
        "grpo_numeric/train.jsonl": True,
        "grpo_numeric/val.jsonl": False,
        "grpo_numeric/eval.jsonl": False,
    }
    for path, expected in required_trainable.items():
        if trainable_files.get(path) is not expected:
            blocking_errors.append(f"trainable_files mismatch for {path}: {trainable_files.get(path)} != {expected}")
    if not manifest.get("base_gate_required"):
        blocking_errors.append("base_gate_required is not true")
    if "recursive globs" not in str(manifest.get("training_glob_policy") or "").lower():
        blocking_errors.append("training_glob_policy does not forbid recursive globs")

    sft_prompt_hashes = set()
    for split in ["train", "val", "eval"]:
        path = pack_dir / "sft" / f"{split}.jsonl"
        if path.exists():
            sft_prompt_hashes |= collect_prompt_hashes(path)
    dpo_val_path = pack_dir / "dpo/val.jsonl"
    if dpo_val_path.exists():
        dpo_val_overlap = len(sft_prompt_hashes & collect_prompt_hashes(dpo_val_path))
        if dpo_val_overlap:
            blocking_errors.append(f"dpo val prompt overlap with sft prompts: {dpo_val_overlap}")

    numeric_families = {
        split: collect_numeric_table_families(pack_dir / "grpo_numeric" / f"{split}.jsonl")
        for split in ["train", "val", "eval"]
    }
    numeric_overlap = {
        "train_val": len(numeric_families["train"] & numeric_families["val"]),
        "train_eval": len(numeric_families["train"] & numeric_families["eval"]),
        "val_eval": len(numeric_families["val"] & numeric_families["eval"]),
    }
    if any(numeric_overlap.values()):
        blocking_errors.append(f"numeric source_table_id overlap: {numeric_overlap}")

    numeric_prompt_audit = {
        "sft_train": audit_numeric_prompts(pack_dir / "sft/train.jsonl"),
        "sft_val": audit_numeric_prompts(pack_dir / "sft/val.jsonl"),
        "sft_eval": audit_numeric_prompts(pack_dir / "sft/eval.jsonl"),
        "grpo_train": audit_numeric_prompts(pack_dir / "grpo_numeric/train.jsonl"),
        "grpo_val": audit_numeric_prompts(pack_dir / "grpo_numeric/val.jsonl"),
        "grpo_eval": audit_numeric_prompts(pack_dir / "grpo_numeric/eval.jsonl"),
    }
    for name, audit in numeric_prompt_audit.items():
        if audit["error_count"]:
            blocking_errors.append(f"{name}: numeric prompt errors {audit['error_count']}")

    report = {
        "pack_id": manifest.get("dataset_id", pack_dir.name),
        "created_at": utc_now_iso(),
        "pack_dir": rel(pack_dir),
        "status": "pass" if not blocking_errors else "fail",
        "manifest_counts": manifest.get("counts", {}),
        "files": file_audits,
        "numeric_family_overlap": numeric_overlap,
        "numeric_prompt_audit": numeric_prompt_audit,
        "blocking_errors": blocking_errors,
    }
    if args.write_report:
        (pack_dir / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        (pack_dir / "validation_summary.md").write_text(build_summary(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not blocking_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
