#!/usr/bin/env python3
"""Build v0.0.9 pretraining shards with parallel SentencePiece tokenization.

The main process keeps source order, exact dedup, group token caps, shard
writing, and manifest generation. Workers only run SentencePiece encode.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

PROJECT = Path("/DATA/castle/projects/make_llm")
sys.path.insert(0, str(PROJECT / "scripts"))

import build_v0_0_7_streaming_pretrain_pack as base  # noqa: E402


_SP: Any = None
_BOS_ID: int = -1
_EOS_ID: int = -1
_MAX_CHARS_PER_CHUNK: int = 20_000
_THREAD_LOCAL = threading.local()


@dataclass(frozen=True)
class PendingRecord:
    record: base.TextRecord
    digest: str


def worker_init(tokenizer_path: str, max_chars_per_chunk: int) -> None:
    global _SP, _BOS_ID, _EOS_ID, _MAX_CHARS_PER_CHUNK
    import sentencepiece as spm

    _SP = spm.SentencePieceProcessor(model_file=tokenizer_path)
    _BOS_ID = int(_SP.bos_id())
    _EOS_ID = int(_SP.eos_id())
    _MAX_CHARS_PER_CHUNK = int(max_chars_per_chunk)


def tokenize_batch_with_processor(
    sp: Any,
    bos_id: int,
    eos_id: int,
    max_chars_per_chunk: int,
    batch: list[tuple[int, str]],
) -> list[tuple[int, list[int], str | None]]:
    out: list[tuple[int, list[int], str | None]] = []
    for item_index, text in batch:
        try:
            ids: list[int] = []
            if bos_id >= 0:
                ids.append(bos_id)
            for chunk in base.chunk_text(text, max_chars_per_chunk):
                if chunk:
                    ids.extend(sp.encode(chunk, out_type=int))
            if eos_id >= 0:
                ids.append(eos_id)
            out.append((item_index, ids, None))
        except Exception as exc:  # noqa: BLE001 - recorded in manifest counts.
            out.append((item_index, [], f"{type(exc).__name__}:{exc}"))
    return out


def tokenize_batch(batch: list[tuple[int, str]]) -> list[tuple[int, list[int], str | None]]:
    if _SP is None:
        raise RuntimeError("worker tokenizer is not initialized")
    return tokenize_batch_with_processor(_SP, _BOS_ID, _EOS_ID, _MAX_CHARS_PER_CHUNK, batch)


def tokenize_batch_thread(
    tokenizer_path: str,
    max_chars_per_chunk: int,
    batch: list[tuple[int, str]],
) -> list[tuple[int, list[int], str | None]]:
    state = getattr(_THREAD_LOCAL, "state", None)
    if state is None or state["tokenizer_path"] != tokenizer_path:
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
        state = {
            "tokenizer_path": tokenizer_path,
            "sp": sp,
            "bos_id": int(sp.bos_id()),
            "eos_id": int(sp.eos_id()),
        }
        _THREAD_LOCAL.state = state
    return tokenize_batch_with_processor(
        state["sp"],
        state["bos_id"],
        state["eos_id"],
        max_chars_per_chunk,
        batch,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["official_korean_focused", "full_unique", "all_sources_full_english"],
        default="official_korean_focused",
    )
    parser.add_argument("--manifest-version", default="v0.0.9")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--target-tokens", type=int, default=35_500_000_000)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--shard-tokens", type=int, default=8_388_608)
    parser.add_argument("--weight", action="append")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--max-chars-per-tokenize-chunk", type=int, default=20_000)
    parser.add_argument("--sample-decodes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--selection-mode", choices=["path", "hash"], default="hash")
    parser.add_argument("--include-phase1", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-election-policy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-121", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-121-external", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-nemotron", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-029", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-maywell-pretrain", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-added-korean", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-fineweb2-kor-hang", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--fineweb2-root",
        type=Path,
        default=PROJECT / "data/00_raw_external/huggingface/fineweb2_kor_hang_subset",
    )
    parser.add_argument("--fineweb2-max-files", type=int, default=None)
    parser.add_argument("--fineweb2-row-group-step", type=int, default=1)
    parser.add_argument("--fineweb2-min-language-score", type=float, default=0.90)
    parser.add_argument("--fineweb2-min-hangul-ratio", type=float, default=0.30)
    parser.add_argument("--fineweb2-max-minhash-cluster-size", type=int, default=200)
    parser.add_argument("--fineweb2-min-chars", type=int, default=200)
    parser.add_argument("--fineweb2-max-chars", type=int, default=100_000)
    parser.add_argument("--drop-safety-patterns", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--drop-mojibake-suspect", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tokenizer-workers", type=int, default=12)
    parser.add_argument("--tokenize-batch-size", type=int, default=256)
    parser.add_argument("--tokenizer-executor", choices=["process", "thread"], default="process")
    parser.add_argument("--max-inflight-batches", type=int, default=None)
    return parser.parse_args()


def require_under_castle(label: str, path: Path) -> None:
    resolved = path.resolve(strict=False)
    castle = Path("/DATA/castle")
    if resolved != castle and castle not in resolved.parents:
        raise SystemExit(f"{label} must stay under /DATA/castle: {path} -> {resolved}")


def consume_source_counts(queue: deque[tuple[int, str]], count: int) -> Counter:
    return base.consume_source_counts(queue, count)


def main() -> int:
    args = parse_args()
    for label, path in [
        ("project", PROJECT),
        ("output_dir", args.output_dir),
        ("tokenizer", args.tokenizer),
        ("fineweb2_root", args.fineweb2_root),
    ]:
        require_under_castle(label, path)

    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise SystemExit("sentencepiece is not installed. Run scripts/sync_env.sh first.") from exc

    if args.tokenizer_workers < 1:
        raise SystemExit("--tokenizer-workers must be >= 1")
    if args.tokenize_batch_size < 1:
        raise SystemExit("--tokenize-batch-size must be >= 1")
    if args.max_inflight_batches is None:
        args.max_inflight_batches = max(2, args.tokenizer_workers * 2)
    if args.shard_tokens % args.seq_len:
        raise SystemExit("--shard-tokens must be divisible by --seq-len")
    if not args.tokenizer.exists():
        raise SystemExit(f"missing tokenizer: {args.tokenizer}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"refusing to reuse non-empty output dir: {args.output_dir}")

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    bos_id = sp.bos_id()
    eos_id = sp.eos_id()
    mode_default = base.OFFICIAL_WEIGHTS if args.mode == "official_korean_focused" else base.FULL_UNIQUE_WEIGHTS
    weights = base.parse_weights(args.weight, mode_default)
    target_tokens = args.target_tokens if args.target_tokens and args.target_tokens > 0 else None
    if target_tokens is None and args.mode == "official_korean_focused":
        raise SystemExit("official_korean_focused requires a positive --target-tokens")
    group_targets = base.target_by_group(target_tokens, weights)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = args.output_dir / f"{args.split}_sample_decodes.jsonl"
    log_path = args.output_dir / f"{args.split}_pack_progress.jsonl"
    if sample_path.exists():
        sample_path.unlink()
    if log_path.exists():
        log_path.unlink()

    seen_hashes: set[str] = set()
    ids_buffer: list[int] = []
    source_queue: deque[tuple[int, str]] = deque()
    shard_reports: list[dict[str, Any]] = []
    sample_text_ids: list[list[int]] = []
    counts: Counter = Counter()
    group_counts: dict[str, Counter] = defaultdict(Counter)
    source_counts: dict[str, Counter] = defaultdict(Counter)
    group_tokens = defaultdict(int)
    source_tokens = defaultdict(int)
    group_records = defaultdict(int)
    source_records = defaultdict(int)
    source_input_paths: dict[str, set[str]] = defaultdict(set)
    worker_error_examples: list[dict[str, Any]] = []

    started_at = time.time()
    shard_index = 0
    item_index = 0
    pending: deque[tuple[cf.Future[list[tuple[int, list[int], str | None]]], list[PendingRecord]]] = deque()
    current_batch: list[tuple[int, str]] = []
    current_records: list[PendingRecord] = []
    stop_all = False

    def maybe_flush(final: bool = False) -> None:
        nonlocal shard_index
        if args.estimate_only:
            return
        while len(ids_buffer) >= args.shard_tokens or (final and len(ids_buffer) >= args.seq_len):
            if len(ids_buffer) >= args.shard_tokens:
                usable = args.shard_tokens
            else:
                usable = (len(ids_buffer) // args.seq_len) * args.seq_len
            if usable <= 0:
                return
            shard_ids = ids_buffer[:usable]
            del ids_buffer[:usable]
            report = base.write_shard(
                shard_index=shard_index,
                output_dir=args.output_dir,
                ids=shard_ids,
                source_queue=source_queue,
                seq_len=args.seq_len,
                split=args.split,
                compat_blocks=None,
            )
            shard_reports.append(report)
            shard_index += 1

    def log_progress() -> None:
        with log_path.open("a", encoding="utf-8") as fp:
            fp.write(
                json.dumps(
                    {
                        "created_at_utc": base.utc_now(),
                        "records_in": counts["records_in"],
                        "records_after_filter": counts["records_after_filter"],
                        "raw_tokens_after_dedup": counts["raw_tokens_after_dedup"],
                        "elapsed_seconds": round(time.time() - started_at, 3),
                        "group_tokens": dict(group_tokens),
                        "worker_count": args.tokenizer_workers,
                        "tokenize_batch_size": args.tokenize_batch_size,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    def accept_tokenized(record: base.TextRecord, digest: str, doc_ids: list[int], error: str | None) -> None:
        nonlocal stop_all
        if error:
            counts["records_skipped_tokenize_error"] += 1
            if len(worker_error_examples) < 20:
                worker_error_examples.append(
                    {
                        "group": record.group,
                        "source_name": record.source_name,
                        "record_id": record.record_id,
                        "error": error,
                    }
                )
            return
        if not doc_ids:
            counts["records_skipped_empty_after_tokenize"] += 1
            return
        if record.group not in group_targets:
            counts["records_skipped_group_not_in_weights"] += 1
            return
        group_target = group_targets[record.group]
        if group_target is not None and group_tokens[record.group] >= group_target:
            group_counts[record.group]["records_skipped_group_cap"] += 1
            return
        if digest in seen_hashes:
            counts["exact_duplicates_removed"] += 1
            group_counts[record.group]["exact_duplicates_removed"] += 1
            source_counts[record.source_name]["exact_duplicates_removed"] += 1
            return
        seen_hashes.add(digest)

        if group_target is not None:
            remaining_group = group_target - group_tokens[record.group]
            if remaining_group <= 0:
                return
            if len(doc_ids) > remaining_group:
                doc_ids = doc_ids[:remaining_group]

        remaining_total = None if target_tokens is None else target_tokens - counts["raw_tokens_after_dedup"]
        if remaining_total is not None:
            if remaining_total <= 0:
                stop_all = True
                return
            if len(doc_ids) > remaining_total:
                doc_ids = doc_ids[:remaining_total]
                stop_all = True

        token_count = len(doc_ids)
        if token_count <= 0:
            return
        counts["records_after_filter"] += 1
        counts["raw_tokens_after_dedup"] += token_count
        group_tokens[record.group] += token_count
        source_tokens[record.source_name] += token_count
        group_records[record.group] += 1
        source_records[record.source_name] += 1
        group_counts[record.group]["records_after_filter"] += 1
        source_counts[record.source_name]["records_after_filter"] += 1
        group_counts[record.group]["tokens_after_dedup"] += token_count
        source_counts[record.source_name]["tokens_after_dedup"] += token_count

        if len(sample_text_ids) < args.sample_decodes:
            sample_text_ids.append(doc_ids[: min(len(doc_ids), 256)])
            with sample_path.open("a", encoding="utf-8") as fp:
                fp.write(
                    json.dumps(
                        {
                            "group": record.group,
                            "source_name": record.source_name,
                            "record_id": record.record_id,
                            "tokens": token_count,
                            "decoded_preview": sp.decode(doc_ids[: min(len(doc_ids), 128)]),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        if not args.estimate_only:
            ids_buffer.extend(doc_ids)
            source_queue.append((token_count, record.group))
            maybe_flush(final=False)

        if counts["records_after_filter"] % 10_000 == 0:
            log_progress()

    def drain_one(wait: bool = True) -> None:
        if not pending:
            return
        future, records = pending[0]
        if not wait and not future.done():
            return
        pending.popleft()
        result = future.result()
        if len(result) != len(records):
            raise RuntimeError(f"worker result size mismatch: {len(result)} != {len(records)}")
        for (_, ids, error), pending_record in zip(result, records, strict=True):
            accept_tokenized(pending_record.record, pending_record.digest, ids, error)

    def submit_batch(executor: cf.Executor) -> None:
        nonlocal current_batch, current_records
        if not current_batch:
            return
        if args.tokenizer_executor == "thread":
            future = executor.submit(
                tokenize_batch_thread,
                str(args.tokenizer),
                args.max_chars_per_tokenize_chunk,
                current_batch,
            )
        else:
            future = executor.submit(tokenize_batch, current_batch)
        pending.append((future, current_records))
        current_batch = []
        current_records = []

    executor_kwargs: dict[str, Any] = {"max_workers": args.tokenizer_workers}
    executor_class: type[cf.Executor]
    if args.tokenizer_executor == "thread":
        executor_class = cf.ThreadPoolExecutor
    else:
        executor_class = cf.ProcessPoolExecutor
        executor_kwargs["initializer"] = worker_init
        executor_kwargs["initargs"] = (str(args.tokenizer), args.max_chars_per_tokenize_chunk)

    with executor_class(**executor_kwargs) as executor:
        for stream_name, possible_groups, records in base.iter_source_streams(args):
            while len(pending) >= args.max_inflight_batches:
                drain_one(wait=True)
            if base.all_possible_groups_done(possible_groups, group_targets, group_tokens):
                counts[f"stream_skipped_cap:{stream_name}"] += 1
                continue
            for record in records:
                while len(pending) >= args.max_inflight_batches:
                    drain_one(wait=True)
                if stop_all:
                    break
                if args.max_records is not None and counts["records_in"] >= args.max_records:
                    stop_all = True
                    break
                if base.all_possible_groups_done(possible_groups, group_targets, group_tokens):
                    counts[f"stream_stopped_cap:{stream_name}"] += 1
                    break

                counts["records_in"] += 1
                group_counts[record.group]["records_in"] += 1
                source_counts[record.source_name]["records_in"] += 1
                source_input_paths[record.source_name].add(record.input_path)

                if record.group not in group_targets:
                    counts["records_skipped_group_not_in_weights"] += 1
                    continue
                group_target = group_targets[record.group]
                if group_target is not None and group_tokens[record.group] >= group_target:
                    group_counts[record.group]["records_skipped_group_cap"] += 1
                    continue
                if not record.text.strip():
                    counts["records_skipped_empty"] += 1
                    continue
                if args.drop_safety_patterns:
                    flags = base.safety_flags(record.text, drop_mojibake=args.drop_mojibake_suspect)
                    if flags:
                        counts["records_skipped_safety_pattern"] += 1
                        group_counts[record.group]["records_skipped_safety_pattern"] += 1
                        source_counts[record.source_name]["records_skipped_safety_pattern"] += 1
                        for flag in flags:
                            counts[f"records_skipped_safety_pattern:{flag}"] += 1
                            group_counts[record.group][f"records_skipped_safety_pattern:{flag}"] += 1
                            source_counts[record.source_name][f"records_skipped_safety_pattern:{flag}"] += 1
                        continue

                digest = base.normalized_text_hash(record.text)
                current_batch.append((item_index, record.text))
                current_records.append(PendingRecord(record=record, digest=digest))
                item_index += 1
                if len(current_batch) >= args.tokenize_batch_size:
                    submit_batch(executor)
            if stop_all:
                break
        submit_batch(executor)
        while pending:
            drain_one(wait=True)

    dropped_tail_tokens = 0
    if not args.estimate_only:
        maybe_flush(final=True)
        dropped_tail_tokens = len(ids_buffer)
        if dropped_tail_tokens:
            consume_source_counts(source_queue, dropped_tail_tokens)
        ids_buffer.clear()

    emitted_tokens = sum(item["tokens"] for item in shard_reports)
    fineweb2_policy_tokens = int(group_tokens.get("ko_fineweb2_policy_core", 0))
    official_primary_domain_groups = [
        "ko_legacy_law",
        "ko_legacy_assembly",
        "ko_legacy_parliament_minutes",
        "ko_legacy_assembly_summary",
        "ko_policy_rss",
        "ko_election_policy",
        "ko_added_expert",
        "ko_added_topic_dialog",
        "ko_added_civil",
        "ko_added_xlsx_dialog",
    ]
    official_primary_domain_tokens = sum(int(group_tokens.get(group, 0)) for group in official_primary_domain_groups)
    domain_total_tokens = fineweb2_policy_tokens + official_primary_domain_tokens
    denominator = counts["raw_tokens_after_dedup"] or 1
    manifest = {
        "version": args.manifest_version,
        "mode": args.mode,
        "split": args.split,
        "created_at_utc": base.utc_now(),
        "script": base.rel(Path(__file__)),
        "command": " ".join(sys.argv),
        "env_path": str(PROJECT.parent.parent / "envs/make_llm/.venv"),
        "tokenizer_path": base.rel(args.tokenizer),
        "tokenizer_sha256": base.sha256_file(args.tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "special_ids": {"pad": sp.pad_id(), "unk": sp.unk_id(), "bos": bos_id, "eos": eos_id},
        "seq_len": args.seq_len,
        "target_tokens": target_tokens,
        "target_mix_ratio": weights,
        "source_caps": group_targets,
        "parallel_tokenization": {
            "enabled": True,
            "executor": args.tokenizer_executor,
            "workers": args.tokenizer_workers,
            "tokenize_batch_size": args.tokenize_batch_size,
            "max_inflight_batches": args.max_inflight_batches,
            "invariant": "Workers tokenize only. Main process preserves stream order, exact dedup, group caps, total cap, shard order, and manifest accounting.",
        },
        "near_duplicate_policy": "audit_only_no_near_duplicate_deletion",
        "fineweb2_near_duplicate_policy": {
            "max_minhash_cluster_size": args.fineweb2_max_minhash_cluster_size,
            "note": "FineWeb2 rows above this source-provided minhash cluster size are dropped when FineWeb2 is included.",
        },
        "exact_dedup_policy": "sha256(remove_all_whitespace(text)) across all included pretrain sources in this pack run; main process only",
        "pii_policy": "Drop email and Korean resident-registration-number patterns during pack build when --drop-safety-patterns is enabled; upstream 029 and Maywell staging also drop source-specific PII flags.",
        "license_status": "mixed; each source group retains its license field. Groups marked license_review_required must be disclosed before public reporting.",
        "eval_leakage_policy": "Pretraining reads train split only for staged sources. Public benchmark/eval/posttrain paths are blocked by validator and not read as pretraining input.",
        "domain_strategy": {
            "base_pretrain": "Korean-heavy general base. Official parliamentary/legal/policy source volume is limited, so domain specialization is completed through domain continued pretraining and post-training, not by repeating scarce source text inside the base pack.",
            "fineweb2_policy_core": "Keyword-filtered web policy/legal/politics auxiliary text; useful for coverage but not equivalent to official National Assembly/legal source data.",
        },
        "safety_filter_policy": {
            "drop_safety_patterns": args.drop_safety_patterns,
            "drop_mojibake_suspect": args.drop_mojibake_suspect,
            "dropped_patterns": ["replacement_char", "control_char", "email_pattern", "rrn_pattern"]
            + (["mojibake_suspect"] if args.drop_mojibake_suspect else []),
        },
        "repeated_tokens": 0,
        "repeated_token_ratio": 0.0,
        "counts": dict(counts),
        "worker_error_examples": worker_error_examples,
        "group_records": dict(group_records),
        "source_records": dict(source_records),
        "tokens_by_source_group": dict(group_tokens),
        "domain_token_breakdown": {
            "domain_total_tokens": domain_total_tokens,
            "domain_total_ratio": domain_total_tokens / denominator,
            "fineweb2_policy_core_tokens": fineweb2_policy_tokens,
            "fineweb2_policy_core_ratio": fineweb2_policy_tokens / denominator,
            "official_primary_domain_tokens": official_primary_domain_tokens,
            "official_primary_domain_ratio": official_primary_domain_tokens / denominator,
            "official_primary_domain_groups": official_primary_domain_groups,
            "note": "FineWeb2 policy core is auxiliary keyword-filtered web text. Official primary domain ratio is reported separately to avoid overstating primary legal/parliament/election coverage.",
        },
        "tokens_by_source_name": dict(source_tokens),
        "tokens_by_language": {
            language: sum(tokens for group, tokens in group_tokens.items() if base.GROUPS[group]["language"] == language)
            for language in sorted({base.GROUPS[group]["language"] for group in group_tokens})
        },
        "actual_mix_ratio": {
            group: (tokens / counts["raw_tokens_after_dedup"] if counts["raw_tokens_after_dedup"] else 0.0)
            for group, tokens in group_tokens.items()
        },
        "groups": base.GROUPS,
        "source_input_paths": {key: sorted(value) for key, value in source_input_paths.items()},
        "group_counts": {key: dict(value) for key, value in group_counts.items()},
        "source_counts": {key: dict(value) for key, value in source_counts.items()},
        "estimate_only": args.estimate_only,
        "raw_tokens_after_dedup": counts["raw_tokens_after_dedup"],
        "packed_tokens": emitted_tokens,
        "dropped_tail_tokens": dropped_tail_tokens,
        "num_shards": len(shard_reports),
        "shards": shard_reports,
        "compat_single_pt": None,
        "compat_single_pt_sha256": None,
        "sample_decode_path": base.rel(sample_path) if sample_path.exists() else None,
        "progress_log_path": base.rel(log_path) if log_path.exists() else None,
        "elapsed_seconds": round(time.time() - started_at, 3),
        "expected_host_ram_gib": 8 + args.tokenizer_workers,
        "observed_peak_rss_gib": None,
        "disk_usage_gib": None,
        "validation_status": "created_not_yet_validated",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output_dir": base.rel(args.output_dir),
                "tokens": emitted_tokens,
                "raw_tokens_after_dedup": counts["raw_tokens_after_dedup"],
                "shards": len(shard_reports),
                "elapsed_seconds": manifest["elapsed_seconds"],
                "workers": args.tokenizer_workers,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
