#!/usr/bin/env python3
"""Build a train-only tokenizer corpus for the v0.0.9 official data mix."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path("/DATA/castle/projects/make_llm")
sys.path.insert(0, str(PROJECT / "scripts"))

import build_v0_0_7_streaming_pretrain_pack as pack  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def chunk_text(text: str, max_chars: int) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    out: list[str] = []
    while len(text) > max_chars:
        cut = text.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        out.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        out.append(text)
    return out


def build_source_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        split="train",
        seed=args.seed,
        min_chars=args.min_chars,
        selection_mode=args.selection_mode,
        include_phase1=True,
        include_election_policy=True,
        include_121=True,
        include_121_external=True,
        include_nemotron=True,
        include_029=True,
        include_maywell_pretrain=True,
        include_added_korean=True,
        include_fineweb2_kor_hang=True,
        fineweb2_root=args.fineweb2_root,
        fineweb2_max_files=args.fineweb2_max_files,
        fineweb2_row_group_step=args.fineweb2_row_group_step,
        fineweb2_min_language_score=args.fineweb2_min_language_score,
        fineweb2_min_hangul_ratio=args.fineweb2_min_hangul_ratio,
        fineweb2_max_minhash_cluster_size=args.fineweb2_max_minhash_cluster_size,
        fineweb2_min_chars=args.fineweb2_min_chars,
        fineweb2_max_chars=args.fineweb2_max_chars,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-chars", type=int, default=3_000_000_000)
    parser.add_argument("--max-line-chars", type=int, default=8192)
    parser.add_argument("--sample-per-group", type=int, default=32)
    parser.add_argument("--seed", type=int, default=909)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--selection-mode", choices=["path", "hash"], default="hash")
    parser.add_argument(
        "--fineweb2-root",
        type=Path,
        default=PROJECT / "data/00_raw_external/huggingface/fineweb2_kor_hang_subset",
    )
    parser.add_argument("--fineweb2-max-files", type=int, default=15)
    parser.add_argument("--fineweb2-row-group-step", type=int, default=1)
    parser.add_argument("--fineweb2-min-language-score", type=float, default=0.90)
    parser.add_argument("--fineweb2-min-hangul-ratio", type=float, default=0.30)
    parser.add_argument("--fineweb2-max-minhash-cluster-size", type=int, default=200)
    parser.add_argument("--fineweb2-min-chars", type=int, default=200)
    parser.add_argument("--fineweb2-max-chars", type=int, default=100_000)
    parser.add_argument("--drop-safety-patterns", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--drop-mojibake-suspect", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--progress-every-records", type=int, default=50_000)
    args = parser.parse_args()

    weights = dict(pack.OFFICIAL_WEIGHTS)
    total_weight = sum(weights.values())
    char_targets = {
        group: max(1, int(args.target_chars * weight / total_weight))
        for group, weight in weights.items()
    }
    first_group = next(iter(char_targets))
    char_targets[first_group] += args.target_chars - sum(char_targets.values())

    args.output_dir.mkdir(parents=True, exist_ok=False)
    train_path = args.output_dir / "train.txt"
    sample_path = args.output_dir / "audit_samples.jsonl"
    progress_path = args.output_dir / "progress.jsonl"

    source_args = build_source_args(args)
    seen_hashes: set[str] = set()
    counts: Counter = Counter()
    group_chars: dict[str, int] = defaultdict(int)
    group_records: dict[str, int] = defaultdict(int)
    source_records: dict[str, int] = defaultdict(int)
    group_samples: dict[str, int] = defaultdict(int)
    started = time.time()

    def stream_groups_done(possible_groups: set[str]) -> bool:
        relevant_groups = [group for group in possible_groups if group in char_targets]
        return bool(relevant_groups) and all(group_chars[group] >= char_targets[group] for group in relevant_groups)

    with train_path.open("w", encoding="utf-8") as out_fp, sample_path.open("w", encoding="utf-8") as sample_fp:
        for stream_name, possible_groups, records in pack.iter_source_streams(source_args):
            if stream_groups_done(possible_groups):
                counts[f"stream_skipped_cap:{stream_name}"] += 1
                continue
            for record in records:
                if stream_groups_done(possible_groups):
                    counts[f"stream_stopped_cap:{stream_name}"] += 1
                    break
                counts["records_in"] += 1
                if record.group not in char_targets:
                    counts["records_skipped_group_not_in_weights"] += 1
                    continue
                if group_chars[record.group] >= char_targets[record.group]:
                    counts["records_skipped_group_cap"] += 1
                    continue
                if args.drop_safety_patterns:
                    flags = pack.safety_flags(record.text, drop_mojibake=args.drop_mojibake_suspect)
                    if flags:
                        counts["records_skipped_safety_pattern"] += 1
                        for flag in flags:
                            counts[f"records_skipped_safety_pattern:{flag}"] += 1
                        continue
                digest = pack.normalized_text_hash(record.text)
                if digest in seen_hashes:
                    counts["exact_duplicates_removed"] += 1
                    continue
                seen_hashes.add(digest)

                written_chars = 0
                for chunk in chunk_text(record.text, args.max_line_chars):
                    remaining = char_targets[record.group] - group_chars[record.group]
                    if remaining <= 0:
                        break
                    if len(chunk) > remaining:
                        chunk = chunk[:remaining]
                    if len(chunk) < args.min_chars:
                        continue
                    out_fp.write(chunk + "\n")
                    written_chars += len(chunk)
                    group_chars[record.group] += len(chunk)
                    counts["lines_written"] += 1
                    counts["chars_written"] += len(chunk)
                if written_chars <= 0:
                    counts["records_skipped_empty_after_chunk"] += 1
                    continue

                counts["records_after_filter"] += 1
                group_records[record.group] += 1
                source_records[record.source_name] += 1
                if group_samples[record.group] < args.sample_per_group:
                    sample_fp.write(
                        json.dumps(
                            {
                                "group": record.group,
                                "source_name": record.source_name,
                                "record_id": record.record_id,
                                "chars": written_chars,
                                "text": record.text[:2000],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    group_samples[record.group] += 1

                if counts["records_in"] % args.progress_every_records == 0:
                    with progress_path.open("a", encoding="utf-8") as fp:
                        fp.write(
                            json.dumps(
                                {
                                    "created_at_utc": utc_now(),
                                    "records_in": counts["records_in"],
                                    "records_after_filter": counts["records_after_filter"],
                                    "chars_written": counts["chars_written"],
                                    "elapsed_seconds": round(time.time() - started, 3),
                                    "group_chars": dict(group_chars),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

    manifest = {
        "version": "v0.0.9",
        "purpose": "train-only tokenizer corpus for v0.0.9 official 80K tokenizer",
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "command": " ".join(sys.argv),
        "output_dir": rel(args.output_dir),
        "train_txt": rel(train_path),
        "audit_samples_jsonl": rel(sample_path),
        "progress_jsonl": rel(progress_path) if progress_path.exists() else None,
        "target_chars": args.target_chars,
        "actual_chars": int(counts["chars_written"]),
        "max_line_chars": args.max_line_chars,
        "weights": weights,
        "char_targets": char_targets,
        "group_chars": dict(group_chars),
        "actual_char_mix_ratio": {
            group: chars / counts["chars_written"] if counts["chars_written"] else 0.0
            for group, chars in group_chars.items()
        },
        "group_records": dict(group_records),
        "source_records": dict(source_records),
        "counts": dict(counts),
        "fineweb2_max_files": args.fineweb2_max_files,
        "fineweb2_root": str(args.fineweb2_root),
        "safety_filter_policy": {
            "drop_safety_patterns": args.drop_safety_patterns,
            "drop_mojibake_suspect": args.drop_mojibake_suspect,
        },
        "exact_dedup_policy": "sha256(remove_all_whitespace(text)) across tokenizer corpus inputs",
        "eval_leakage_policy": "train split only; eval/posttrain/public benchmark paths are not read",
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"train_txt": rel(train_path), "chars": counts["chars_written"], "lines": counts["lines_written"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
