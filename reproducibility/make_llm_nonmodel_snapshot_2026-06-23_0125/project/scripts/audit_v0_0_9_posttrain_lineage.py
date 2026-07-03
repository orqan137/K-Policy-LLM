#!/usr/bin/env python3
"""Audit v0.0.9 pretrain/posttrain lineage separation.

This script checks path-level leakage and trainable-file policy. It does not
claim raw text content overlap is zero, because the accepted pretrain token pack
does not retain raw text.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
FORBIDDEN_PRETRAIN_PARTS = ["/posttrain/", "/sft/", "/dpo/", "/eval/", "/public_benchmarks/"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def flatten_source_input_paths(source_input_paths: dict[str, Any]) -> set[str]:
    paths: set[str] = set()
    for value in source_input_paths.values():
        if isinstance(value, list):
            paths.update(str(item) for item in value)
        elif value:
            paths.add(str(value))
    return paths


def normalize_path_text(path: str) -> str:
    return path.replace("\\", "/")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-manifest", type=Path, required=True)
    parser.add_argument("--posttrain-pack-dir", type=Path, required=True)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()

    pretrain_manifest = json.loads(args.pretrain_manifest.read_text(encoding="utf-8"))
    posttrain_manifest_path = args.posttrain_pack_dir / "manifest.json"
    posttrain_manifest = json.loads(posttrain_manifest_path.read_text(encoding="utf-8"))

    pretrain_paths = flatten_source_input_paths(pretrain_manifest.get("source_input_paths") or {})
    posttrain_input_paths = {
        str(item.get("path"))
        for item in (posttrain_manifest.get("input_fingerprints") or {}).values()
        if item.get("path")
    }
    forbidden_pretrain_hits = sorted(
        path
        for path in pretrain_paths
        if any(part in f"/{normalize_path_text(path).lower()}" for part in FORBIDDEN_PRETRAIN_PARTS)
    )
    exact_input_path_overlap = sorted(pretrain_paths & posttrain_input_paths)
    trainable_files = posttrain_manifest.get("trainable_files") or {}
    expected_trainable = {
        "sft/train.jsonl": True,
        "sft/val.jsonl": False,
        "sft/eval.jsonl": False,
        "dpo/train.jsonl": True,
        "dpo/val.jsonl": False,
        "grpo_numeric/train.jsonl": True,
        "grpo_numeric/val.jsonl": False,
        "grpo_numeric/eval.jsonl": False,
    }
    trainable_mismatches = {
        key: {"expected": expected, "actual": trainable_files.get(key)}
        for key, expected in expected_trainable.items()
        if trainable_files.get(key) is not expected
    }
    blocking_errors: list[str] = []
    if forbidden_pretrain_hits:
        blocking_errors.append(f"forbidden_pretrain_input_paths:{len(forbidden_pretrain_hits)}")
    if exact_input_path_overlap:
        blocking_errors.append(f"exact_pretrain_posttrain_input_path_overlap:{len(exact_input_path_overlap)}")
    if trainable_mismatches:
        blocking_errors.append(f"trainable_file_policy_mismatch:{len(trainable_mismatches)}")
    if not posttrain_manifest.get("base_gate_required"):
        blocking_errors.append("posttrain_base_gate_required_false")

    report = {
        "created_at": utc_now_iso(),
        "status": "pass" if not blocking_errors else "fail",
        "pretrain_manifest": rel(args.pretrain_manifest.resolve()),
        "posttrain_pack_dir": rel(args.posttrain_pack_dir.resolve()),
        "pretrain_dataset_id": pretrain_manifest.get("version"),
        "posttrain_dataset_id": posttrain_manifest.get("dataset_id"),
        "pretrain_source_path_count": len(pretrain_paths),
        "posttrain_input_path_count": len(posttrain_input_paths),
        "forbidden_pretrain_hits_count": len(forbidden_pretrain_hits),
        "forbidden_pretrain_hits_sample": forbidden_pretrain_hits[:20],
        "exact_input_path_overlap_count": len(exact_input_path_overlap),
        "exact_input_path_overlap_sample": exact_input_path_overlap[:20],
        "trainable_mismatches": trainable_mismatches,
        "content_overlap_checked": False,
        "content_overlap_note": (
            "The pretrain pack is tokenized and does not retain raw text. This audit verifies path-level "
            "leakage and split/trainable policy. Source-family reuse for domain SFT is allowed when eval "
            "splits remain held out and is documented in the posttrain manifest."
        ),
        "blocking_errors": blocking_errors,
    }
    if args.write_report:
        (args.posttrain_pack_dir / "lineage_audit_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not blocking_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
