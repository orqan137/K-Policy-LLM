#!/usr/bin/env python3
"""Build v0.0.9 pretraining shards with map-reduce tokenization.

Map workers read independent sources/files, apply source filters and tokenize
documents into temporary token streams. The reduce phase runs deterministically
in source order and owns global exact dedup, group caps, total cap, shard order,
and the final manifest.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import torch


PROJECT = Path("/DATA/castle/projects/make_llm")
sys.path.insert(0, str(PROJECT / "scripts"))

import build_v0_0_7_streaming_pretrain_pack as base  # noqa: E402


@dataclass(frozen=True)
class TaskSpec:
    task_index: int
    stream_name: str
    kind: str
    possible_groups: tuple[str, ...]
    path: str | None = None
    source_name: str | None = None
    dataset: str | None = None
    fineweb2_file_count: int | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def require_under_castle(label: str, path: Path) -> None:
    resolved = path.resolve(strict=False)
    castle = Path("/DATA/castle")
    if resolved != castle and castle not in resolved.parents:
        raise SystemExit(f"{label} must stay under /DATA/castle: {path} -> {resolved}")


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
    parser.add_argument("--map-workers", type=int, default=12)
    parser.add_argument("--map-chunk-tokens", type=int, default=16_777_216)
    parser.add_argument("--map-cap-oversample", type=float, default=2.0)
    parser.add_argument("--fineweb2-map-cap-oversample", type=float, default=2.0)
    parser.add_argument("--keep-map-tmp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--estimate-only", action="store_true")
    return parser.parse_args()


def task_to_json(task: TaskSpec) -> dict[str, Any]:
    return {
        "task_index": task.task_index,
        "stream_name": task.stream_name,
        "kind": task.kind,
        "possible_groups": list(task.possible_groups),
        "path": task.path,
        "source_name": task.source_name,
        "dataset": task.dataset,
        "fineweb2_file_count": task.fineweb2_file_count,
    }


def task_from_json(payload: dict[str, Any]) -> TaskSpec:
    return TaskSpec(
        task_index=int(payload["task_index"]),
        stream_name=str(payload["stream_name"]),
        kind=str(payload["kind"]),
        possible_groups=tuple(payload["possible_groups"]),
        path=payload.get("path"),
        source_name=payload.get("source_name"),
        dataset=payload.get("dataset"),
        fineweb2_file_count=payload.get("fineweb2_file_count"),
    )


def build_tasks(args: argparse.Namespace) -> list[TaskSpec]:
    split = args.split
    root_121 = PROJECT / "data/02_clean/korean_llm_121/full_2026-06-01_english_included"
    root_nemotron = PROJECT / "data/02_clean/nemotron_personas_korea/full_2026-06-01"
    root_029 = PROJECT / "data/02_clean/purchased_books_029/full_2026-06-05_0549_pretrain_only"
    root_maywell = PROJECT / "data/02_clean/maywell_korean/filtered_2026-06-05_0637"
    root_added_korean = PROJECT / "data/02_clean/added_korean_v0_0_8/latest"
    election_policy = PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed/pretrain_train.jsonl"

    tasks: list[TaskSpec] = []

    def add(**kwargs: Any) -> None:
        tasks.append(TaskSpec(task_index=len(tasks), **kwargs))

    if args.include_phase1:
        for dataset, group in base.PHASE1_DATASET_GROUPS.items():
            add(
                stream_name=f"phase1:{dataset}",
                kind="phase1",
                possible_groups=(group,),
                dataset=dataset,
            )
    if args.include_election_policy and split == "train":
        add(
            stream_name="election_policy",
            kind="jsonl",
            possible_groups=("ko_election_policy",),
            path=str(election_policy),
            source_name="election_policy",
        )
    if args.include_121:
        add(
            stream_name="aihub_121_pretrain",
            kind="jsonl",
            possible_groups=("ko_121", "ko_rag"),
            path=str(root_121 / f"pretrain/{split}.jsonl"),
            source_name="aihub_121",
        )
    if args.include_121_external:
        add(
            stream_name="aihub_121_external",
            kind="jsonl",
            possible_groups=("en_external",),
            path=str(root_121 / f"pretrain_external/{split}.jsonl"),
            source_name="aihub_121",
        )
    if args.include_nemotron:
        nemotron_name = "pretrain_train.jsonl" if split == "train" else "pretrain_val.jsonl"
        add(
            stream_name="nemotron_personas_korea",
            kind="jsonl",
            possible_groups=("ko_synthetic",),
            path=str(root_nemotron / nemotron_name),
            source_name="nemotron_personas_korea",
        )
    if args.include_029:
        add(
            stream_name="purchased_books_029",
            kind="jsonl",
            possible_groups=("ko_029_books",),
            path=str(root_029 / f"pretrain/{split}.jsonl"),
            source_name="purchased_books_029",
        )
    if args.include_maywell_pretrain:
        add(
            stream_name="maywell_pretrain",
            kind="jsonl",
            possible_groups=("ko_maywell_pretrain",),
            path=str(root_maywell / f"pretrain/{split}.jsonl"),
            source_name="maywell_pretrain",
        )
    if args.include_added_korean:
        add(
            stream_name="added_korean_v0_0_8",
            kind="jsonl",
            possible_groups=("ko_added_expert", "ko_added_topic_dialog", "ko_added_civil", "ko_added_xlsx_dialog"),
            path=str(root_added_korean / f"pretrain/{split}.jsonl"),
            source_name="added_korean_v0_0_8",
        )
    if args.include_fineweb2_kor_hang and split == "train":
        root = args.fineweb2_root / "data/kor_Hang/train"
        files = sorted(root.glob("*.parquet"))
        if args.fineweb2_max_files:
            files = files[: args.fineweb2_max_files]
        for parquet_path in files:
            add(
                stream_name=f"fineweb2_kor_hang:{parquet_path.name}",
                kind="fineweb2_file",
                possible_groups=("ko_fineweb2_general", "ko_fineweb2_policy_core"),
                path=str(parquet_path),
                source_name="fineweb2_kor_hang",
                fineweb2_file_count=len(files),
            )
    return tasks


def iter_fineweb2_file_records(args: argparse.Namespace, task: TaskSpec) -> Iterator[base.TextRecord]:
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit("pyarrow is required for --include-fineweb2-kor-hang") from exc

    parquet_path = Path(task.path or "")
    if not parquet_path.exists():
        return
    columns = [
        "text",
        "id",
        "url",
        "language",
        "language_score",
        "language_script",
        "minhash_cluster_size",
    ]
    parquet_file = pq.ParquetFile(parquet_path)
    for row_group_index in range(0, parquet_file.num_row_groups, args.fineweb2_row_group_step):
        table = parquet_file.read_row_group(row_group_index, columns=columns)
        for row_number, row in enumerate(table.to_pylist()):
            if base.fineweb2_skip_reason(
                row,
                min_language_score=args.fineweb2_min_language_score,
                min_hangul_ratio=args.fineweb2_min_hangul_ratio,
                max_minhash_cluster_size=args.fineweb2_max_minhash_cluster_size,
                min_chars=args.fineweb2_min_chars,
                max_chars=args.fineweb2_max_chars,
            ):
                continue
            text = str(row.get("text") or "").strip()
            group = base.fineweb2_group(text)
            info = base.GROUPS[group]
            record_id = str(row.get("id") or f"{parquet_path.name}:{row_group_index}:{row_number}")
            yield base.TextRecord(
                text=text,
                group=group,
                source_name="fineweb2_kor_hang",
                source_type=info["source_type"],
                language=info["language"],
                license=info["license"],
                input_path=base.rel(parquet_path),
                record_id=record_id,
                assigned_split="train",
            )


def iter_task_records(args: argparse.Namespace, task: TaskSpec) -> Iterator[base.TextRecord]:
    if task.kind == "phase1":
        if not task.dataset:
            raise RuntimeError("phase1 task missing dataset")
        yield from base.iter_phase1_dataset(
            task.dataset,
            args.split,
            seed=args.seed,
            min_chars=args.min_chars,
            selection_mode=args.selection_mode,
        )
        return
    if task.kind == "jsonl":
        if not task.path or not task.source_name:
            raise RuntimeError("jsonl task missing path/source_name")
        yield from base.iter_jsonl_source(Path(task.path), split=args.split, source_name=task.source_name)
        return
    if task.kind == "fineweb2_file":
        yield from iter_fineweb2_file_records(args, task)
        return
    raise RuntimeError(f"unknown task kind: {task.kind}")


def task_map_caps(task: TaskSpec, group_targets: dict[str, int | None], args: argparse.Namespace) -> dict[str, int | None]:
    caps: dict[str, int | None] = {}
    for group in task.possible_groups:
        target = group_targets.get(group)
        if target is None:
            caps[group] = None
            continue
        if task.kind == "fineweb2_file":
            divisor = max(1, int(task.fineweb2_file_count or 1))
            cap = math.ceil(target * args.fineweb2_map_cap_oversample / divisor)
        else:
            cap = math.ceil(target * args.map_cap_oversample)
        caps[group] = max(cap, args.map_chunk_tokens)
    return caps


def counters_to_dict(value: Counter | dict[str, Counter]) -> Any:
    if isinstance(value, Counter):
        return dict(value)
    return {key: dict(counter) for key, counter in value.items()}


def process_task(payload: dict[str, Any]) -> dict[str, Any]:
    task = task_from_json(payload["task"])
    args = argparse.Namespace(**payload["args"])
    weights = dict(payload["weights"])
    group_targets = dict(payload["group_targets"])
    map_tmp = Path(payload["map_tmp"])
    tokenizer_path = str(payload["tokenizer"])

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)

    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
    bos_id = int(sp.bos_id())
    eos_id = int(sp.eos_id())
    map_caps = task_map_caps(task, group_targets, args)

    counts: Counter = Counter()
    group_counts: dict[str, Counter] = defaultdict(Counter)
    source_counts: dict[str, Counter] = defaultdict(Counter)
    group_tokenized_tokens: Counter = Counter()
    source_input_paths: dict[str, set[str]] = defaultdict(set)
    chunk_paths: list[str] = []
    chunk_index = 0
    chunk_tokens: list[int] = []
    lengths: list[int] = []
    digests: list[str] = []
    groups: list[str] = []
    source_names: list[str] = []
    source_types: list[str] = []
    languages: list[str] = []
    licenses: list[str] = []
    input_paths: list[str] = []
    record_ids: list[str] = []
    started_at = time.time()
    progress_path = map_tmp / f"task_{task.task_index:05d}_progress.jsonl"

    def all_task_caps_reached() -> bool:
        relevant = [group for group in task.possible_groups if group in weights]
        if not relevant:
            return True
        for group in relevant:
            cap = map_caps.get(group)
            if cap is None:
                return False
            if group_tokenized_tokens[group] < cap:
                return False
        return True

    def flush_chunk() -> None:
        nonlocal chunk_index, chunk_tokens, lengths, digests, groups, source_names, source_types, languages, licenses, input_paths, record_ids
        if not lengths:
            return
        chunk_path = map_tmp / f"task_{task.task_index:05d}_chunk_{chunk_index:05d}.pt"
        torch.save(
            {
                "task_index": task.task_index,
                "chunk_index": chunk_index,
                "stream_name": task.stream_name,
                "tokens": torch.tensor(chunk_tokens, dtype=torch.int32),
                "lengths": torch.tensor(lengths, dtype=torch.int32),
                "digests": digests,
                "groups": groups,
                "source_names": source_names,
                "source_types": source_types,
                "languages": languages,
                "licenses": licenses,
                "input_paths": input_paths,
                "record_ids": record_ids,
            },
            chunk_path,
        )
        chunk_paths.append(str(chunk_path))
        chunk_index += 1
        chunk_tokens = []
        lengths = []
        digests = []
        groups = []
        source_names = []
        source_types = []
        languages = []
        licenses = []
        input_paths = []
        record_ids = []

    def log_progress() -> None:
        with progress_path.open("a", encoding="utf-8") as fp:
            fp.write(
                json.dumps(
                    {
                        "created_at_utc": utc_now(),
                        "task_index": task.task_index,
                        "stream_name": task.stream_name,
                        "counts": dict(counts),
                        "group_tokenized_tokens": dict(group_tokenized_tokens),
                        "elapsed_seconds": round(time.time() - started_at, 3),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    for record in iter_task_records(args, task):
        if args.max_records is not None and counts["records_in"] >= args.max_records:
            break
        if all_task_caps_reached():
            counts["task_stopped_map_caps"] += 1
            break
        counts["records_in"] += 1
        group_counts[record.group]["records_in"] += 1
        source_counts[record.source_name]["records_in"] += 1
        source_input_paths[record.source_name].add(record.input_path)

        if record.group not in weights:
            counts["records_skipped_group_not_in_weights"] += 1
            continue
        cap = map_caps.get(record.group)
        if cap is not None and group_tokenized_tokens[record.group] >= cap:
            counts["records_skipped_map_task_cap"] += 1
            group_counts[record.group]["records_skipped_map_task_cap"] += 1
            source_counts[record.source_name]["records_skipped_map_task_cap"] += 1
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

        doc_ids: list[int] = []
        if bos_id >= 0:
            doc_ids.append(bos_id)
        for chunk in base.chunk_text(record.text, args.max_chars_per_tokenize_chunk):
            if chunk:
                doc_ids.extend(sp.encode(chunk, out_type=int))
        if eos_id >= 0:
            doc_ids.append(eos_id)
        if not doc_ids:
            counts["records_skipped_empty_after_tokenize"] += 1
            continue

        digest = base.normalized_text_hash(record.text)
        token_count = len(doc_ids)
        chunk_tokens.extend(doc_ids)
        lengths.append(token_count)
        digests.append(digest)
        groups.append(record.group)
        source_names.append(record.source_name)
        source_types.append(record.source_type)
        languages.append(record.language)
        licenses.append(record.license)
        input_paths.append(record.input_path)
        record_ids.append(record.record_id or "")

        counts["records_tokenized"] += 1
        counts["tokens_tokenized"] += token_count
        group_counts[record.group]["records_tokenized"] += 1
        source_counts[record.source_name]["records_tokenized"] += 1
        group_counts[record.group]["tokens_tokenized"] += token_count
        source_counts[record.source_name]["tokens_tokenized"] += token_count
        group_tokenized_tokens[record.group] += token_count
        if len(chunk_tokens) >= args.map_chunk_tokens:
            flush_chunk()
        if counts["records_tokenized"] % 10_000 == 0:
            log_progress()

    flush_chunk()
    log_progress()
    return {
        "task": task_to_json(task),
        "created_at_utc": utc_now(),
        "elapsed_seconds": round(time.time() - started_at, 3),
        "map_caps": map_caps,
        "counts": dict(counts),
        "group_counts": counters_to_dict(group_counts),
        "source_counts": counters_to_dict(source_counts),
        "group_tokenized_tokens": dict(group_tokenized_tokens),
        "source_input_paths": {key: sorted(value) for key, value in source_input_paths.items()},
        "chunk_paths": chunk_paths,
    }


def merge_counter_dict(target: dict[str, Counter], source: dict[str, Any]) -> None:
    for key, values in source.items():
        target[key].update(values)


def hardlink_or_copytree(src: Path, dst: Path) -> None:
    import shutil

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=os.link)


def main() -> int:
    args = parse_args()
    for label, path in [
        ("project", PROJECT),
        ("output_dir", args.output_dir),
        ("tokenizer", args.tokenizer),
        ("fineweb2_root", args.fineweb2_root),
    ]:
        require_under_castle(label, path)
    if args.map_workers < 1:
        raise SystemExit("--map-workers must be >= 1")
    if args.map_chunk_tokens < args.seq_len:
        raise SystemExit("--map-chunk-tokens must be >= --seq-len")
    if args.shard_tokens % args.seq_len:
        raise SystemExit("--shard-tokens must be divisible by --seq-len")
    if not args.tokenizer.exists():
        raise SystemExit(f"missing tokenizer: {args.tokenizer}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"refusing to reuse non-empty output dir: {args.output_dir}")

    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    mode_default = base.OFFICIAL_WEIGHTS if args.mode == "official_korean_focused" else base.FULL_UNIQUE_WEIGHTS
    weights = base.parse_weights(args.weight, mode_default)
    target_tokens = args.target_tokens if args.target_tokens and args.target_tokens > 0 else None
    if target_tokens is None and args.mode == "official_korean_focused":
        raise SystemExit("official_korean_focused requires a positive --target-tokens")
    group_targets = base.target_by_group(target_tokens, weights)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    map_tmp = args.output_dir / "map_tmp"
    map_tmp.mkdir(parents=True, exist_ok=True)
    sample_path = args.output_dir / f"{args.split}_sample_decodes.jsonl"
    reduce_log_path = args.output_dir / f"{args.split}_pack_progress.jsonl"
    map_summary_path = args.output_dir / "map_summaries.jsonl"
    if sample_path.exists():
        sample_path.unlink()
    if reduce_log_path.exists():
        reduce_log_path.unlink()
    if map_summary_path.exists():
        map_summary_path.unlink()

    tasks = build_tasks(args)
    if not tasks:
        raise SystemExit("no map tasks were selected")

    args_payload = vars(args).copy()
    args_payload["output_dir"] = str(args.output_dir)
    args_payload["tokenizer"] = str(args.tokenizer)
    args_payload["fineweb2_root"] = str(args.fineweb2_root)

    started_at = time.time()
    map_started_at = time.time()
    task_summaries: list[dict[str, Any]] = []
    worker_payloads = [
        {
            "task": task_to_json(task),
            "args": args_payload,
            "weights": weights,
            "group_targets": group_targets,
            "map_tmp": str(map_tmp),
            "tokenizer": str(args.tokenizer),
        }
        for task in tasks
    ]

    print(
        json.dumps(
            {
                "event": "map_start",
                "created_at_utc": utc_now(),
                "tasks": len(tasks),
                "workers": args.map_workers,
                "output_dir": base.rel(args.output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    with cf.ProcessPoolExecutor(max_workers=args.map_workers) as executor:
        future_to_task = {executor.submit(process_task, payload): payload["task"] for payload in worker_payloads}
        for future in cf.as_completed(future_to_task):
            summary = future.result()
            task_summaries.append(summary)
            with map_summary_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(summary, ensure_ascii=False) + "\n")
            print(
                json.dumps(
                    {
                        "event": "map_task_done",
                        "created_at_utc": utc_now(),
                        "task_index": summary["task"]["task_index"],
                        "stream_name": summary["task"]["stream_name"],
                        "tokens_tokenized": summary["counts"].get("tokens_tokenized", 0),
                        "elapsed_seconds": summary["elapsed_seconds"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    map_elapsed = time.time() - map_started_at
    task_summaries.sort(key=lambda item: int(item["task"]["task_index"]))

    counts: Counter = Counter()
    group_counts: dict[str, Counter] = defaultdict(Counter)
    source_counts: dict[str, Counter] = defaultdict(Counter)
    source_input_paths: dict[str, set[str]] = defaultdict(set)
    for summary in task_summaries:
        map_counts = summary.get("counts") or {}
        for key in [
            "records_in",
            "records_skipped_group_not_in_weights",
            "records_skipped_empty",
            "records_skipped_safety_pattern",
            "records_skipped_empty_after_tokenize",
            "records_skipped_map_task_cap",
            "task_stopped_map_caps",
            "records_tokenized",
            "tokens_tokenized",
        ]:
            if key in map_counts:
                counts[key] += int(map_counts[key])
        merge_counter_dict(group_counts, summary.get("group_counts") or {})
        merge_counter_dict(source_counts, summary.get("source_counts") or {})
        for source_name, paths in (summary.get("source_input_paths") or {}).items():
            source_input_paths[source_name].update(paths)

    ids_buffer: list[int] = []
    source_queue: deque[tuple[int, str]] = deque()
    shard_reports: list[dict[str, Any]] = []
    sample_text_ids: list[list[int]] = []
    seen_hashes: set[str] = set()
    group_tokens = defaultdict(int)
    source_tokens = defaultdict(int)
    group_records = defaultdict(int)
    source_records = defaultdict(int)
    shard_index = 0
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

    def log_reduce_progress() -> None:
        with reduce_log_path.open("a", encoding="utf-8") as fp:
            fp.write(
                json.dumps(
                    {
                        "created_at_utc": utc_now(),
                        "records_in": counts["records_in"],
                        "records_tokenized": counts["records_tokenized"],
                        "records_after_filter": counts["records_after_filter"],
                        "raw_tokens_after_dedup": counts["raw_tokens_after_dedup"],
                        "elapsed_seconds": round(time.time() - started_at, 3),
                        "map_elapsed_seconds": round(map_elapsed, 3),
                        "group_tokens": dict(group_tokens),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    reduce_started_at = time.time()
    print(json.dumps({"event": "reduce_start", "created_at_utc": utc_now()}, ensure_ascii=False), flush=True)
    for summary in task_summaries:
        chunk_paths = sorted(summary["chunk_paths"])
        for chunk_path_text in chunk_paths:
            if stop_all:
                break
            chunk_path = Path(chunk_path_text)
            require_under_castle("map_chunk", chunk_path)
            chunk = torch.load(chunk_path, map_location="cpu", weights_only=False)
            tokens = chunk["tokens"]
            lengths = chunk["lengths"].tolist()
            offset = 0
            for item_index, token_count in enumerate(lengths):
                group = str(chunk["groups"][item_index])
                source_name = str(chunk["source_names"][item_index])
                digest = str(chunk["digests"][item_index])
                doc_tokens_tensor = tokens[offset : offset + token_count]
                offset += token_count

                group_target = group_targets.get(group)
                if group not in group_targets:
                    counts["records_skipped_group_not_in_weights"] += 1
                    continue
                if group_target is not None and group_tokens[group] >= group_target:
                    group_counts[group]["records_skipped_group_cap"] += 1
                    continue
                if digest in seen_hashes:
                    counts["exact_duplicates_removed"] += 1
                    group_counts[group]["exact_duplicates_removed"] += 1
                    source_counts[source_name]["exact_duplicates_removed"] += 1
                    continue
                seen_hashes.add(digest)

                doc_ids = doc_tokens_tensor.tolist()
                if group_target is not None:
                    remaining_group = group_target - group_tokens[group]
                    if remaining_group <= 0:
                        continue
                    if len(doc_ids) > remaining_group:
                        doc_ids = doc_ids[:remaining_group]

                remaining_total = None if target_tokens is None else target_tokens - counts["raw_tokens_after_dedup"]
                if remaining_total is not None:
                    if remaining_total <= 0:
                        stop_all = True
                        break
                    if len(doc_ids) > remaining_total:
                        doc_ids = doc_ids[:remaining_total]
                        stop_all = True

                final_token_count = len(doc_ids)
                if final_token_count <= 0:
                    continue
                counts["records_after_filter"] += 1
                counts["raw_tokens_after_dedup"] += final_token_count
                group_tokens[group] += final_token_count
                source_tokens[source_name] += final_token_count
                group_records[group] += 1
                source_records[source_name] += 1
                group_counts[group]["records_after_filter"] += 1
                source_counts[source_name]["records_after_filter"] += 1
                group_counts[group]["tokens_after_dedup"] += final_token_count
                source_counts[source_name]["tokens_after_dedup"] += final_token_count

                if len(sample_text_ids) < args.sample_decodes:
                    sample_text_ids.append(doc_ids[: min(len(doc_ids), 256)])
                    with sample_path.open("a", encoding="utf-8") as fp:
                        fp.write(
                            json.dumps(
                                {
                                    "group": group,
                                    "source_name": source_name,
                                    "record_id": str(chunk["record_ids"][item_index]),
                                    "tokens": final_token_count,
                                    "decoded_preview": sp.decode(doc_ids[: min(len(doc_ids), 128)]),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                if not args.estimate_only:
                    ids_buffer.extend(doc_ids)
                    source_queue.append((final_token_count, group))
                    maybe_flush(final=False)
                if counts["records_after_filter"] % 10_000 == 0:
                    log_reduce_progress()
                if stop_all:
                    break
            del chunk, tokens
        if stop_all:
            break

    dropped_tail_tokens = 0
    if not args.estimate_only:
        maybe_flush(final=True)
        dropped_tail_tokens = len(ids_buffer)
        if dropped_tail_tokens:
            base.consume_source_counts(source_queue, dropped_tail_tokens)
        ids_buffer.clear()

    reduce_elapsed = time.time() - reduce_started_at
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

    if not args.keep_map_tmp:
        import shutil

        shutil.rmtree(map_tmp, ignore_errors=True)

    manifest = {
        "version": args.manifest_version,
        "mode": args.mode,
        "split": args.split,
        "created_at_utc": utc_now(),
        "script": base.rel(Path(__file__)),
        "command": " ".join(sys.argv),
        "env_path": str(PROJECT.parent.parent / "envs/make_llm/.venv"),
        "tokenizer_path": base.rel(args.tokenizer),
        "tokenizer_sha256": base.sha256_file(args.tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "special_ids": {"pad": sp.pad_id(), "unk": sp.unk_id(), "bos": sp.bos_id(), "eos": sp.eos_id()},
        "seq_len": args.seq_len,
        "target_tokens": target_tokens,
        "target_mix_ratio": weights,
        "source_caps": group_targets,
        "parallel_strategy": {
            "type": "map_reduce",
            "map_workers": args.map_workers,
            "map_chunk_tokens": args.map_chunk_tokens,
            "map_cap_oversample": args.map_cap_oversample,
            "fineweb2_map_cap_oversample": args.fineweb2_map_cap_oversample,
            "reduce_order": "task_index_then_chunk_index_then_record_order",
            "invariant": "Map tokenizes only after source-local filtering. Reduce owns global exact dedup, group caps, total cap, shard order, and final accounting.",
        },
        "near_duplicate_policy": "audit_only_no_near_duplicate_deletion",
        "fineweb2_near_duplicate_policy": {
            "max_minhash_cluster_size": args.fineweb2_max_minhash_cluster_size,
            "note": "FineWeb2 rows above this source-provided minhash cluster size are dropped when FineWeb2 is included.",
        },
        "exact_dedup_policy": "sha256(remove_all_whitespace(text)) across all included pretrain sources in reduce phase",
        "pii_policy": "Drop email and Korean resident-registration-number patterns during map build when --drop-safety-patterns is enabled; upstream 029 and Maywell staging also drop source-specific PII flags.",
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
        "progress_log_path": base.rel(reduce_log_path) if reduce_log_path.exists() else None,
        "map_summary_path": base.rel(map_summary_path),
        "map_tmp_retained": bool(args.keep_map_tmp),
        "map_tmp_path": base.rel(map_tmp) if args.keep_map_tmp else None,
        "map_task_count": len(tasks),
        "map_elapsed_seconds": round(map_elapsed, 3),
        "reduce_elapsed_seconds": round(reduce_elapsed, 3),
        "elapsed_seconds": round(time.time() - started_at, 3),
        "expected_host_ram_gib": 24,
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
                "map_elapsed_seconds": round(map_elapsed, 3),
                "reduce_elapsed_seconds": round(reduce_elapsed, 3),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
