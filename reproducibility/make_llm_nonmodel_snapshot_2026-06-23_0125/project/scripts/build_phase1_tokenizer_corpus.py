#!/usr/bin/env python3
"""Build a train-only tokenizer corpus for phase-1 pretraining."""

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
from export_training_corpus import chunks, pretrain_text  # noqa: E402
from split_policy import SPLIT_VERSION, STREAMING_SPLIT_VERSION, assign_groups, assign_split_streaming, split_hash  # noqa: E402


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
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        out[key] = float(value)
    total = sum(out.values())
    if total <= 0:
        raise SystemExit("mix weights must be positive")
    return {key: value / total for key, value in out.items()}


def build_group_assignments(
    datasets: list[str],
    *,
    seed: int,
    min_chars: int,
    selection_mode: str,
) -> tuple[dict[str, str], dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    dataset_group_counts: dict[str, int] = defaultdict(int)
    record_counts: dict[str, int] = defaultdict(int)
    for dataset in datasets:
        for record in iter_records(
            datasets=[dataset],
            splits=["train"],
            max_records=None,
            min_chars=min_chars,
            seed=seed,
            selection_mode=selection_mode,
        ):
            group_id = record["routing"]["split_group_id"]
            if group_id not in groups:
                groups[group_id] = {
                    "source_dataset": record["source_dataset"],
                    "source_type": record["source_type"],
                }
                dataset_group_counts[record["source_dataset"]] += 1
            record_counts[record["source_dataset"]] += 1
    assignments = assign_groups(groups)
    assignment_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for group_id, split in assignments.items():
        assignment_counts[groups[group_id]["source_dataset"]][split] += 1
    manifest = {
        "split_version": SPLIT_VERSION,
        "split_policy": "global_split_group_id_sorted_sha256_counts",
        "groups": len(groups),
        "records_seen_for_group_assignment": dict(record_counts),
        "unique_groups_by_first_source_dataset": dict(dataset_group_counts),
        "assigned_groups_by_first_source_dataset": {
            dataset: dict(counts) for dataset, counts in assignment_counts.items()
        },
        "hash_example": split_hash(next(iter(groups))) if groups else None,
    }
    return assignments, manifest


def load_group_assignments(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    assignments: dict[str, str] = {}
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            row = json.loads(line)
            assignments[row["split_group_id"]] = row["assigned_split"]
            counts[row["source_dataset"]][row["assigned_split"]] += 1
    manifest = {
        "split_version": SPLIT_VERSION,
        "split_policy": "loaded_split_group_manifest",
        "split_group_manifest": rel(path),
        "groups": len(assignments),
        "assigned_groups_by_first_source_dataset": {dataset: dict(value) for dataset, value in counts.items()},
    }
    return assignments, manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-lines", type=int, default=300_000)
    parser.add_argument("--mix", action="append", help="dataset=weight. Repeatable.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--max-line-chars", type=int, default=8000)
    parser.add_argument("--selection-mode", choices=["path", "hash"], default="hash")
    parser.add_argument("--max-cycles-per-source", type=int, default=20)
    parser.add_argument("--split-group-manifest", type=Path, default=None)
    parser.add_argument("--split-assignment-mode", choices=["streaming", "manifest_scan"], default="streaming")
    parser.add_argument("--allow-missing-split-groups", action="store_true")
    args = parser.parse_args()

    mix = parse_mix(args.mix)
    if args.split_group_manifest:
        split_assignments, split_manifest = load_group_assignments(args.split_group_manifest)
    elif args.split_assignment_mode == "streaming":
        split_assignments = None
        split_manifest = {
            "split_version": STREAMING_SPLIT_VERSION,
            "split_policy": "streaming_hash_threshold",
            "reserved_eval_policy": "streaming group hash; assembly_date groups share one split across sources",
        }
    else:
        split_assignments, split_manifest = build_group_assignments(
            list(mix),
            seed=args.seed,
            min_chars=args.min_chars,
            selection_mode=args.selection_mode,
        )
    line_targets = {source: max(1, int(args.target_lines * weight)) for source, weight in mix.items()}
    line_targets[next(iter(line_targets))] += args.target_lines - sum(line_targets.values())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train.txt"
    source_stats = {}
    split_counts = defaultdict(lambda: defaultdict(int))

    with train_path.open("w", encoding="utf-8") as fp:
        for source_dataset, target_lines in line_targets.items():
            written = 0
            docs_seen = 0
            cycles = 0
            while written < target_lines and cycles < args.max_cycles_per_source:
                produced = 0
                for record in iter_records(
                    datasets=[source_dataset],
                    splits=["train"],
                    max_records=None,
                    min_chars=args.min_chars,
                    seed=args.seed + cycles,
                    selection_mode=args.selection_mode,
                ):
                    group_id = record["routing"]["split_group_id"]
                    if split_assignments is None:
                        split = assign_split_streaming(source_dataset, group_id)
                    else:
                        split = split_assignments.get(group_id)
                        if split is None:
                            if not args.allow_missing_split_groups:
                                raise SystemExit(f"split group is missing from manifest: {group_id}")
                            split = "missing"
                    split_counts[source_dataset][split] += 1
                    if split != "train" or record["routing"]["decision"] != "approve":
                        continue
                    text = pretrain_text(record)
                    if not text:
                        continue
                    docs_seen += 1
                    for chunk in chunks(text.replace("\n", " "), args.max_line_chars):
                        fp.write(chunk + "\n")
                        written += 1
                        produced += 1
                        if written >= target_lines:
                            break
                    if written >= target_lines:
                        break
                cycles += 1
                if produced == 0:
                    break
            source_stats[source_dataset] = {
                "target_lines": target_lines,
                "written_lines": written,
                "docs_seen": docs_seen,
                "cycles": cycles,
                "split_counts_seen": dict(split_counts[source_dataset]),
            }

    manifest = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "command": " ".join(sys.argv),
        "split_version": SPLIT_VERSION,
        "output_dir": rel(args.output_dir),
        "train_txt": rel(train_path),
        "target_lines": args.target_lines,
        "actual_lines": sum(item["written_lines"] for item in source_stats.values()),
        "max_line_chars": args.max_line_chars,
        "mix": mix,
        "source_stats": source_stats,
        "split_manifest": split_manifest,
        "reserved_eval_policy": "records with assigned_split != train are excluded from tokenizer corpus",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"train_txt": rel(train_path), "lines": manifest["actual_lines"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
