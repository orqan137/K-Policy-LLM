#!/usr/bin/env python3
"""Assign deterministic group splits to clean_record_v1 JSONL."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from split_policy import SPLIT_VERSION, assign_groups, split_hash

PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_INPUT = PROJECT / "data/02_clean/clean_records/test_v1/records.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT / "data/02_clean/clean_records/test_v1"


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def assign(groups: dict[str, dict[str, Any]]) -> dict[str, str]:
    return assign_groups(groups)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    groups: dict[str, dict[str, Any]] = {}
    with args.input.open(encoding="utf-8") as fp:
        for line in fp:
            record = json.loads(line)
            records.append(record)
            group_id = record["routing"]["split_group_id"]
            groups.setdefault(
                group_id,
                {
                    "source_dataset": record["source_dataset"],
                    "source_type": record["source_type"],
                    "source_paths": [],
                    "record_count": 0,
                    "quality_decisions": defaultdict(int),
                },
            )
            groups[group_id]["source_paths"].append(record["source_path"])
            groups[group_id]["record_count"] += 1
            groups[group_id]["quality_decisions"][record["routing"]["decision"]] += 1

    assignments = assign(groups)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "records.split.jsonl"
    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    with output_path.open("w", encoding="utf-8") as fp:
        for record in records:
            split = assignments[record["routing"]["split_group_id"]]
            decision = record["routing"]["decision"]
            record["routing"]["assigned_split"] = split
            record["routing"]["eligible_tokenizer"] = decision == "approve" and split == "train"
            record["routing"]["eligible_pretrain"] = decision == "approve" and split == "train"
            record["routing"]["eligible_eval"] = decision == "approve" and split == "eval"
            record["routing"]["eligible_dpo"] = False
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
            split_counts[record["source_dataset"]][split] += 1

    group_manifest_path = args.output_dir / "split_group_manifest_v1.jsonl"
    with group_manifest_path.open("w", encoding="utf-8") as fp:
        for group_id, meta in sorted(groups.items(), key=lambda item: item[0]):
            fp.write(
                json.dumps(
                    {
                        "split_version": SPLIT_VERSION,
                        "split_group_id": group_id,
                        "source_dataset": meta["source_dataset"],
                        "source_type": meta["source_type"],
                        "assigned_split": assignments[group_id],
                        "split_hash": split_hash(group_id),
                        "record_count": meta["record_count"],
                        "quality_decisions": dict(meta["quality_decisions"]),
                        "source_paths": sorted(set(meta["source_paths"])),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": rel(Path(__file__)),
        "input": rel(args.input),
        "output": rel(output_path),
        "group_manifest": rel(group_manifest_path),
        "records": len(records),
        "groups": len(groups),
        "split_counts": {dataset: dict(counts) for dataset, counts in split_counts.items()},
    }
    (args.output_dir / "split_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
