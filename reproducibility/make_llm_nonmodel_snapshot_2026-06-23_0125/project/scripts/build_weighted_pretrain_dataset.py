#!/usr/bin/env python3
"""Build a weighted fixed-length pretraining tensor from clean-record iterators.

This is for phase-style runs where we train on a controlled token budget rather
than trying to materialize the full multi-billion-token corpus in one artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

PROJECT = Path("/DATA/castle/projects/make_llm")
sys.path.insert(0, str(PROJECT / "scripts"))

from build_clean_records import iter_records  # noqa: E402
from export_training_corpus import pretrain_text  # noqa: E402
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_mix(items: list[str] | None) -> dict[str, float]:
    if not items:
        return dict(DEFAULT_MIX)
    mix: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"invalid --mix item, expected dataset=weight: {item}")
        key, value = item.split("=", 1)
        mix[key] = float(value)
    total = sum(mix.values())
    if total <= 0:
        raise SystemExit("mix weights must sum to a positive value")
    return {key: value / total for key, value in mix.items()}


def dataset_records(dataset: str, seed: int, min_chars: int, selection_mode: str):
    yield from iter_records(
        datasets=[dataset],
        splits=["train"],
        max_records=None,
        min_chars=min_chars,
        seed=seed,
        selection_mode=selection_mode,
    )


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
        for record in dataset_records(dataset, seed, min_chars, selection_mode):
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
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-tokens", type=int, default=350_000_000)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--mix", action="append", help="dataset=weight. Repeatable. Defaults to phase1 mix.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--selection-mode", choices=["path", "hash"], default="hash")
    parser.add_argument("--max-cycles-per-source", type=int, default=50)
    parser.add_argument("--shuffle-blocks", action="store_true")
    parser.add_argument("--split-group-manifest", type=Path, default=None)
    parser.add_argument("--split-assignment-mode", choices=["streaming", "manifest_scan"], default="streaming")
    parser.add_argument("--allow-missing-split-groups", action="store_true")
    args = parser.parse_args()

    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise SystemExit("sentencepiece is not installed. Run scripts/sync_env.sh first.") from exc

    if not args.tokenizer.exists():
        raise SystemExit(f"missing tokenizer: {args.tokenizer}")
    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    bos_id = sp.bos_id()
    eos_id = sp.eos_id()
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
    target_by_source = {source: int(args.target_tokens * weight) for source, weight in mix.items()}
    shortfall = args.target_tokens - sum(target_by_source.values())
    if shortfall:
        first = next(iter(target_by_source))
        target_by_source[first] += shortfall

    token_ids: list[int] = []
    source_stats: dict[str, dict[str, Any]] = {}
    skipped = defaultdict(int)
    split_counts = defaultdict(lambda: defaultdict(int))

    for source_dataset, source_target in target_by_source.items():
        source_tokens = 0
        source_docs = 0
        source_cycles = 0
        while source_tokens < source_target and source_cycles < args.max_cycles_per_source:
            produced_this_cycle = 0
            for record in dataset_records(source_dataset, args.seed + source_cycles, args.min_chars, args.selection_mode):
                routing = record["routing"]
                group_id = routing["split_group_id"]
                if split_assignments is None:
                    split = assign_split_streaming(source_dataset, group_id)
                else:
                    split = split_assignments.get(group_id)
                    if split is None:
                        if not args.allow_missing_split_groups:
                            raise SystemExit(f"split group is missing from manifest: {group_id}")
                        split = "missing"
                split_counts[source_dataset][split] += 1
                if split != "train":
                    continue
                if routing["decision"] != "approve":
                    skipped[source_dataset] += 1
                    continue
                text = pretrain_text(record)
                if not text:
                    skipped[source_dataset] += 1
                    continue
                ids = sp.encode(text, out_type=int)
                if not ids:
                    skipped[source_dataset] += 1
                    continue
                if bos_id >= 0:
                    token_ids.append(bos_id)
                    source_tokens += 1
                remaining = source_target - source_tokens - int(eos_id >= 0)
                if remaining <= 0:
                    break
                if len(ids) > remaining:
                    ids = ids[:remaining]
                token_ids.extend(ids)
                source_tokens += len(ids)
                if eos_id >= 0 and source_tokens < source_target:
                    token_ids.append(eos_id)
                    source_tokens += 1
                source_docs += 1
                produced_this_cycle += 1
                if source_tokens >= source_target:
                    break
            source_cycles += 1
            if produced_this_cycle == 0:
                break
        source_stats[source_dataset] = {
            "target_tokens": source_target,
            "actual_tokens": source_tokens,
            "docs_used": source_docs,
            "cycles": source_cycles,
            "skipped": skipped[source_dataset],
            "split_counts_seen": dict(split_counts[source_dataset]),
        }

    usable = (len(token_ids) // args.seq_len) * args.seq_len
    if usable == 0:
        raise SystemExit("not enough tokens to create one packed block")
    dropped_tail_tokens = len(token_ids) - usable
    blocks = torch.tensor(token_ids[:usable], dtype=torch.long).view(-1, args.seq_len)
    if args.shuffle_blocks:
        generator = torch.Generator()
        generator.manual_seed(args.seed)
        blocks = blocks[torch.randperm(blocks.shape[0], generator=generator)]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_ids_path = args.output_dir / "input_ids.pt"
    torch.save({"input_ids": blocks, "seq_len": args.seq_len, "tokens": usable, "blocks": int(blocks.shape[0])}, input_ids_path)
    manifest = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "command": " ".join(sys.argv),
        "split_version": SPLIT_VERSION,
        "tokenizer": rel(args.tokenizer),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "target_tokens": args.target_tokens,
        "usable_tokens": usable,
        "raw_tokens_before_drop": len(token_ids),
        "dropped_tail_tokens": dropped_tail_tokens,
        "dropped_tail_ratio": dropped_tail_tokens / len(token_ids) if token_ids else 0.0,
        "seq_len": args.seq_len,
        "blocks": int(blocks.shape[0]),
        "tensor_shape": list(blocks.shape),
        "tensor_dtype": str(blocks.dtype),
        "mix": mix,
        "split_manifest": split_manifest,
        "source_stats": source_stats,
        "reserved_eval_policy": "records with assigned_split != train are excluded before tokenization",
        "output": rel(args.output_dir),
        "input_ids_pt": rel(input_ids_path),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": rel(args.output_dir), "tokens": usable, "blocks": int(blocks.shape[0])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
