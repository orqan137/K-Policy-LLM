#!/usr/bin/env python3
"""Filter staged Maywell Korean outputs for safer training candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_INPUT_DIR = PROJECT / "data/02_clean/maywell_korean/full_2026-06-05_0518"
DEFAULT_OUTPUT_ROOT = PROJECT / "data/02_clean/maywell_korean"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def text_key(row: dict[str, Any], kind: str) -> str:
    if kind == "pretrain":
        value = row.get("text") or ""
    elif kind == "sft":
        value = (row.get("prompt") or "") + "\n" + (row.get("completion") or "")
    elif kind == "preference":
        value = "\n".join([row.get("prompt") or "", row.get("chosen") or "", row.get("rejected") or ""])
    else:
        value = json.dumps(row, ensure_ascii=False, sort_keys=True)
    compact = re.sub(r"\s+", "", str(value))
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def row_drop_reasons(row: dict[str, Any], kind: str, args: argparse.Namespace) -> list[str]:
    reasons: list[str] = []
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    pii_flags = metadata.get("pii_flags")
    if args.drop_pii and isinstance(pii_flags, list) and pii_flags:
        reasons.append("pii_flag")
    if args.drop_license_review and metadata.get("license_status") == "license_review_required":
        reasons.append("license_review_required")
    source_config = row.get("source_config")
    if isinstance(source_config, str) and source_config.startswith("mmlu_"):
        reasons.append("mmlu_config")
    if kind == "preference" and args.drop_hh_prompt_mismatch and metadata.get("prompt_mismatch") is True:
        reasons.append("hh_prompt_mismatch")
    if kind == "preference":
        if not row.get("prompt") or not row.get("chosen") or not row.get("rejected"):
            reasons.append("missing_preference_field")
    if kind == "sft":
        if not row.get("prompt") or not row.get("completion"):
            reasons.append("missing_sft_field")
    if kind == "pretrain" and not row.get("text"):
        reasons.append("missing_text")
    return reasons


def filter_file(
    *,
    input_path: Path,
    output_path: Path,
    kind: str,
    split: str,
    seen: set[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    counters: Counter = Counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(encoding="utf-8") as in_fp, output_path.open("w", encoding="utf-8") as out_fp:
        for line_number, line in enumerate(in_fp, start=1):
            counters["records_in"] += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                counters["drop:json_error"] += 1
                continue
            if row.get("assigned_split") != split:
                counters["drop:split_mismatch"] += 1
                continue
            reasons = row_drop_reasons(row, kind, args)
            if reasons:
                for reason in reasons:
                    counters[f"drop:{reason}"] += 1
                continue
            digest = text_key(row, kind)
            if digest in seen:
                counters["drop:exact_duplicate"] += 1
                continue
            seen.add(digest)
            out_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            counters["records_out"] += 1
    return {"input": rel(input_path), "output": rel(output_path), "kind": kind, "split": split, "counts": dict(counters)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--drop-pii", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--drop-hh-prompt-mismatch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--drop-license-review", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    input_dir = args.input_dir
    if not (input_dir / "manifest.json").exists():
        raise SystemExit(f"missing input manifest: {input_dir / 'manifest.json'}")
    output_dir = args.output_dir or DEFAULT_OUTPUT_ROOT / f"filtered_2026-06-05_{datetime.now(timezone.utc).strftime('%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=False)

    file_specs = [
        ("pretrain", "train", input_dir / "pretrain/train.jsonl", output_dir / "pretrain/train.jsonl"),
        ("pretrain", "val", input_dir / "pretrain/val.jsonl", output_dir / "pretrain/val.jsonl"),
        ("sft", "train", input_dir / "sft/train.jsonl", output_dir / "sft/train.jsonl"),
        ("sft", "val", input_dir / "sft/val.jsonl", output_dir / "sft/val.jsonl"),
        ("preference", "train", input_dir / "preference/train.jsonl", output_dir / "preference/train.jsonl"),
        ("preference", "val", input_dir / "preference/val.jsonl", output_dir / "preference/val.jsonl"),
    ]
    seen_by_kind = {"pretrain": set(), "sft": set(), "preference": set()}
    summaries = []
    totals: Counter = Counter()
    for kind, split, input_path, output_path in file_specs:
        summary = filter_file(
            input_path=input_path,
            output_path=output_path,
            kind=kind,
            split=split,
            seen=seen_by_kind[kind],
            args=args,
        )
        summaries.append(summary)
        for key, value in summary["counts"].items():
            totals[f"{kind}:{split}:{key}"] += value
            totals[f"{kind}:{key}"] += value

    input_manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "created_at_utc": utc_now(),
        "script": "scripts/filter_maywell_korean_staged.py",
        "command": " ".join(sys.argv),
        "input_dir": rel(input_dir),
        "output_dir": rel(output_dir),
        "input_manifest": rel(input_dir / "manifest.json"),
        "input_created_at_utc": input_manifest.get("created_at_utc"),
        "filters": {
            "drop_pii": args.drop_pii,
            "drop_hh_prompt_mismatch": args.drop_hh_prompt_mismatch,
            "drop_license_review": args.drop_license_review,
            "drop_mmlu_config": True,
            "deduplicate_exact_by_kind": True,
        },
        "summaries": summaries,
        "counts": dict(totals),
        "notes": [
            "This is a derived filtered candidate. The original staged Maywell output is preserved.",
            "Raw text samples are not included in the manifest.",
            "Rows with license_review_required are kept unless --drop-license-review is used.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "counts": dict(totals)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
