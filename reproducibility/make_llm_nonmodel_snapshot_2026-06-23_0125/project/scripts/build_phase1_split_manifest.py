#!/usr/bin/env python3
"""Materialize the phase-1 split-group manifest once for downstream builders."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT = Path("/DATA/castle/projects/make_llm")
sys.path.insert(0, str(PROJECT / "scripts"))

from build_clean_records import iter_records  # noqa: E402
from split_policy import SPLIT_VERSION, assign_groups, split_hash  # noqa: E402


DEFAULT_MIX = {
    "nikl_newspaper": 0.38,
    "030": 0.20,
    "nikl_kparlty_2021": 0.20,
    "022": 0.08,
    "023": 0.07,
    "nikl_assembly_summary": 0.06,
    "korea_policy_rss": 0.01,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def parse_mix(items: list[str] | None) -> dict[str, float]:
    if not items:
        return dict(DEFAULT_MIX)
    out: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"invalid --mix item, expected dataset=weight: {item}")
        key, value = item.split("=", 1)
        out[key] = float(value)
    total = sum(out.values())
    if total <= 0:
        raise SystemExit("mix weights must be positive")
    return {key: value / total for key, value in out.items()}


def build_groups(
    datasets: list[str],
    *,
    seed: int,
    min_chars: int,
    selection_mode: str,
    max_records_per_dataset: int | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    record_counts: dict[str, int] = defaultdict(int)
    group_counts: dict[str, int] = defaultdict(int)
    for dataset in datasets:
        for record in iter_records(
            datasets=[dataset],
            splits=["train"],
            max_records=max_records_per_dataset,
            min_chars=min_chars,
            seed=seed,
            selection_mode=selection_mode,
        ):
            group_id = record["routing"]["split_group_id"]
            if group_id not in groups:
                groups[group_id] = {
                    "source_dataset": record["source_dataset"],
                    "source_type": record["source_type"],
                    "first_source_path": record["source_path"],
                }
                group_counts[record["source_dataset"]] += 1
            record_counts[record["source_dataset"]] += 1
    summary = {
        "records_seen_for_group_assignment": dict(record_counts),
        "unique_groups_by_first_source_dataset": dict(group_counts),
    }
    return groups, summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mix", action="append", help="dataset=weight. Repeatable.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--selection-mode", choices=["path", "hash"], default="hash")
    parser.add_argument("--max-records-per-dataset", type=int, default=None)
    args = parser.parse_args()

    mix = parse_mix(args.mix)
    groups, scan_summary = build_groups(
        list(mix),
        seed=args.seed,
        min_chars=args.min_chars,
        selection_mode=args.selection_mode,
        max_records_per_dataset=args.max_records_per_dataset,
    )
    assignments = assign_groups(groups)
    assignment_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for group_id, split in assignments.items():
        assignment_counts[groups[group_id]["source_dataset"]][split] += 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    group_manifest_path = args.output_dir / "split_group_manifest.jsonl"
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
                        "first_source_path": meta["first_source_path"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    manifest = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "command": " ".join(sys.argv),
        "split_version": SPLIT_VERSION,
        "split_policy": "global_split_group_id_sorted_sha256_counts",
        "mix": mix,
        "seed": args.seed,
        "min_chars": args.min_chars,
        "selection_mode": args.selection_mode,
        "max_records_per_dataset": args.max_records_per_dataset,
        "groups": len(groups),
        "assigned_groups_by_first_source_dataset": {
            dataset: dict(counts) for dataset, counts in assignment_counts.items()
        },
        **scan_summary,
        "group_manifest": rel(group_manifest_path),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"group_manifest": rel(group_manifest_path), "groups": len(groups)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
