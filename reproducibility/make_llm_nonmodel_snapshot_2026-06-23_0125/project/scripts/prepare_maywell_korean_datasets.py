#!/usr/bin/env python3
"""Prepare Maywell Korean collection datasets into purpose-specific JSONL files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_SNAPSHOT_ROOT = PROJECT / "data/00_raw_external/huggingface/maywell_korean_collection"
DEFAULT_OUTPUT_ROOT = PROJECT / "data/02_clean/maywell_korean"
DEFAULT_CACHE_DIR = PROJECT / "data/cache/huggingface"

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
SPACE_RE = re.compile(r"[ \t]+")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?82[- ]?)?0\d{1,2}[- ]?\d{3,4}[- ]?\d{4}")
RRN_RE = re.compile(r"\b\d{6}[- ]?[1-4]\d{6}\b")
MOJIBAKE_RE = re.compile(r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞß]{2,}|ì[„…]|ë[‹Œ]")

SYSTEM_PROMPT = "너는 한국어로 정확하고 도움이 되는 답변을 제공하는 AI 보조자다."

DATASETS: dict[str, dict[str, Any]] = {
    "maywell/ko_youtube_transcription_sample": {
        "license": "license_review_required",
        "primary_use": "pretrain",
        "format": "parquet",
        "official_use": "candidate_after_license_review",
    },
    "maywell/koVast": {
        "license": "mit",
        "primary_use": "sft",
        "format": "parquet",
        "official_use": "sft_candidate",
    },
    "maywell/korean_textbooks": {
        "license": "apache-2.0",
        "primary_use": "pretrain",
        "format": "parquet",
        "official_use": "pretrain_candidate_with_eval_leakage_filter",
        "default_configs": [
            "claude_evol",
            "code-alpaca",
            "helpsteer",
            "ko_wikidata",
            "normal_instructions",
            "tiny-textbooks",
        ],
    },
    "maywell/ko_hh-rlhf-20k_filtered": {
        "license": "license_review_required",
        "primary_use": "preference",
        "format": "parquet",
        "official_use": "dpo_candidate_after_license_review",
    },
    "maywell/ko_wikidata_QA": {
        "license": "license_review_required",
        "primary_use": "sft",
        "format": "csv",
        "official_use": "sft_candidate_after_license_review",
    },
    "maywell/ko_Ultrafeedback_binarized": {
        "license": "license_review_required",
        "primary_use": "preference",
        "format": "parquet",
        "official_use": "dpo_candidate_after_license_review",
    },
    "maywell/gpt4_evol_1.3k": {
        "license": "license_review_required",
        "primary_use": "sft",
        "format": "parquet",
        "official_use": "sft_candidate_after_license_review",
    },
    "maywell/ko-gpt3_14k": {
        "license": "license_review_required",
        "primary_use": "sft",
        "format": "json",
        "official_use": "sft_candidate_after_license_review",
    },
}


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_repo_id(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_RE.sub(" ", text)
    text = "\n".join(SPACE_RE.sub(" ", line).strip() for line in text.split("\n"))
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def quality_flags(text: str, *, min_chars: int) -> list[str]:
    flags: list[str] = []
    if not text:
        flags.append("empty")
    if len(text) < min_chars:
        flags.append("too_short")
    if "\ufffd" in text:
        flags.append("replacement_char")
    if MOJIBAKE_RE.search(text):
        flags.append("mojibake_pattern")
    if len(text) >= 200:
        unique_ratio = len(set(text)) / max(1, len(text))
        if unique_ratio < 0.015:
            flags.append("low_character_diversity")
    return flags


def pii_flags(text: str) -> list[str]:
    flags: list[str] = []
    if EMAIL_RE.search(text):
        flags.append("email")
    if PHONE_RE.search(text):
        flags.append("phone")
    if RRN_RE.search(text):
        flags.append("resident_registration_number_pattern")
    return flags


def stable_split(value: str, *, val_ratio: float) -> str:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).hexdigest()
    bucket = int(digest, 16) % 10_000
    return "val" if bucket < int(val_ratio * 10_000) else "train"


def stable_id(*parts: Any) -> str:
    joined = "\n".join(clean_text(part) for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def make_prompt(question: str) -> str:
    return (
        "<|system|>\n"
        f"{SYSTEM_PROMPT}\n"
        "<|end|>\n"
        "<|user|>\n"
        f"{question.strip()}\n"
        "<|end|>\n"
        "<|assistant|>\n"
    )


def write_jsonl(fp: Any, obj: dict[str, Any]) -> None:
    fp.write(json.dumps(obj, ensure_ascii=False) + "\n")


def dataset_configs(repo_id: str, args: argparse.Namespace) -> list[str | None]:
    if repo_id == "maywell/korean_textbooks":
        if args.include_mmlu_risk:
            from datasets import get_dataset_config_names

            return get_dataset_config_names(repo_id)
        return list(DATASETS[repo_id]["default_configs"])
    return [None]


def download_snapshots(snapshot_root: Path) -> dict[str, str]:
    sys.path.insert(0, str(Path("/DATA/castle/common/datasets")))
    from hf_snapshot_download import workspace_snapshot_download

    paths: dict[str, str] = {}
    for repo_id in DATASETS:
        local_dir = snapshot_root / safe_repo_id(repo_id) / "raw_snapshot"
        kwargs: dict[str, Any] = {}
        if repo_id == "maywell/korean_textbooks":
            allowed_configs = DATASETS[repo_id]["default_configs"]
            kwargs["allow_patterns"] = [
                ".gitattributes",
                "README.md",
                *[f"{config}/*" for config in allowed_configs],
            ]
        paths[repo_id] = workspace_snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision="main",
            local_dir=local_dir,
            max_workers=1,
            **kwargs,
        )
    return paths


def load_remote_rows(repo_id: str, config: str | None, args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    kwargs = {
        "split": "train",
        "streaming": True,
        "cache_dir": str(args.cache_dir),
    }
    if config is None:
        return load_dataset(repo_id, **kwargs)
    return load_dataset(repo_id, config, **kwargs)


def local_data_files(snapshot_root: Path, repo_id: str, config: str | None, fmt: str) -> list[str]:
    root = snapshot_root / safe_repo_id(repo_id) / "raw_snapshot"
    if repo_id == "maywell/korean_textbooks" and config:
        root = root / config
    patterns = {
        "parquet": "*.parquet",
        "csv": "*.csv",
        "json": "*.jsonl",
    }
    if fmt == "json" and repo_id == "maywell/ko-gpt3_14k":
        files = sorted((snapshot_root / safe_repo_id(repo_id) / "raw_snapshot").glob("*.jsonl"))
    else:
        files = sorted(root.rglob(patterns[fmt]))
    return [str(path) for path in files]


def load_snapshot_rows(repo_id: str, config: str | None, args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    fmt = DATASETS[repo_id]["format"]
    data_files = local_data_files(args.snapshot_root, repo_id, config, fmt)
    if not data_files:
        raise SystemExit(f"no local files for {repo_id} config={config} under {args.snapshot_root}")
    loader_name = {"parquet": "parquet", "csv": "csv", "json": "json"}[fmt]
    return load_dataset(
        loader_name,
        data_files=data_files,
        split="train",
        streaming=True,
        cache_dir=str(args.cache_dir),
    )


def iter_rows(repo_id: str, config: str | None, args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    if args.use_snapshots:
        return load_snapshot_rows(repo_id, config, args)
    return load_remote_rows(repo_id, config, args)


def row_index_limit_reached(counters: Counter, repo_id: str, args: argparse.Namespace) -> bool:
    if args.max_examples_per_dataset is None:
        return False
    return counters[f"seen:{repo_id}"] >= args.max_examples_per_dataset


def output_pretrain(
    *,
    row: dict[str, Any],
    repo_id: str,
    config: str | None,
    index: int,
    fps: dict[str, Any],
    counters: Counter,
    args: argparse.Namespace,
) -> None:
    if repo_id == "maywell/ko_youtube_transcription_sample":
        text = clean_text(row.get("augmented")) or clean_text(row.get("transcription"))
        source_type = "youtube_transcription_augmented"
        data_id = clean_text(row.get("id")) or stable_id(repo_id, index, text)
        title = clean_text(row.get("videoName"))
        if title and title not in text[:300]:
            text = f"{title}\n\n{text}"
        metadata = {
            "videoName": row.get("videoName"),
            "videoChannelName": row.get("videoChannelName"),
            "videoId": row.get("videoId"),
            "modelName": row.get("modelName"),
            "status": row.get("status"),
        }
    elif repo_id == "maywell/korean_textbooks":
        text = clean_text(row.get("text"))
        source_type = f"korean_textbook:{config or 'default'}"
        data_id = stable_id(repo_id, config, index, text[:500])
        metadata = {"config": config}
    else:
        raise SystemExit(f"not a pretrain dataset: {repo_id}")

    flags = quality_flags(text, min_chars=args.min_pretrain_chars)
    if flags:
        counters.update(f"drop_pretrain:{repo_id}:{flag}" for flag in flags)
        return
    split = stable_split(data_id, val_ratio=args.val_ratio)
    item = {
        "schema_version": "maywell_pretrain_v1",
        "source_dataset": repo_id,
        "source_config": config,
        "source_type": source_type,
        "assigned_split": split,
        "data_id": data_id,
        "text": text,
        "metadata": {
            **metadata,
            "license_status": DATASETS[repo_id]["license"],
            "official_use": DATASETS[repo_id]["official_use"],
            "pii_flags": pii_flags(text),
        },
    }
    write_jsonl(fps[f"pretrain_{split}"], item)
    counters[f"pretrain_{split}"] += 1
    counters[f"pretrain:{repo_id}"] += 1


def output_sft_example(
    *,
    repo_id: str,
    config: str | None,
    data_id: str,
    question: str,
    answer: str,
    task_type: str,
    fps: dict[str, Any],
    counters: Counter,
    args: argparse.Namespace,
    metadata: dict[str, Any] | None = None,
) -> None:
    question = clean_text(question)
    answer = clean_text(answer)
    flags = quality_flags(question, min_chars=args.min_prompt_chars) + quality_flags(answer, min_chars=args.min_completion_chars)
    if flags:
        counters.update(f"drop_sft:{repo_id}:{flag}" for flag in flags)
        return
    split = stable_split(data_id, val_ratio=args.val_ratio)
    prompt = make_prompt(question)
    completion = answer + "\n<|end|>"
    item = {
        "schema_version": "maywell_sft_v1",
        "example_id": f"maywell_sft:{split}:{data_id}",
        "source_dataset": repo_id,
        "source_config": config,
        "assigned_split": split,
        "task_type": task_type,
        "prompt": prompt,
        "completion": completion,
        "text": prompt + completion,
        "loss_mask_policy": "assistant_completion_only",
        "metadata": {
            **(metadata or {}),
            "license_status": DATASETS[repo_id]["license"],
            "official_use": DATASETS[repo_id]["official_use"],
            "pii_flags": pii_flags(question + "\n" + answer),
        },
    }
    write_jsonl(fps[f"sft_{split}"], item)
    counters[f"sft_{split}"] += 1
    counters[f"sft:{repo_id}"] += 1


def conversation_prompt(turns: list[dict[str, Any]], assistant_index: int) -> str:
    parts = ["<|system|>", SYSTEM_PROMPT, "<|end|>"]
    for item in turns[:assistant_index]:
        speaker = clean_text(item.get("from"))
        value = clean_text(item.get("value"))
        if not value:
            continue
        if speaker == "user":
            parts.extend(["<|user|>", value, "<|end|>"])
        elif speaker in {"gpt", "assistant"}:
            parts.extend(["<|assistant|>", value, "<|end|>"])
    parts.append("<|assistant|>")
    return "\n".join(parts) + "\n"


def output_kovast(
    *,
    row: dict[str, Any],
    repo_id: str,
    config: str | None,
    index: int,
    fps: dict[str, Any],
    counters: Counter,
    args: argparse.Namespace,
) -> None:
    turns = row.get("conversations") or []
    if not isinstance(turns, list):
        counters["drop_sft:koVast:not_list"] += 1
        return
    for turn_index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        if clean_text(turn.get("from")) not in {"gpt", "assistant"}:
            continue
        answer = clean_text(turn.get("value"))
        prompt = conversation_prompt(turns, turn_index)
        flags = quality_flags(prompt, min_chars=args.min_prompt_chars) + quality_flags(answer, min_chars=args.min_completion_chars)
        if flags:
            counters.update(f"drop_sft:{repo_id}:{flag}" for flag in flags)
            continue
        data_id = stable_id(repo_id, index, turn_index, prompt, answer)
        split = stable_split(data_id, val_ratio=args.val_ratio)
        completion = answer + "\n<|end|>"
        item = {
            "schema_version": "maywell_sft_v1",
            "example_id": f"maywell_sft:{split}:{data_id}",
            "source_dataset": repo_id,
            "source_config": config,
            "assigned_split": split,
            "task_type": "multi_turn_chat",
            "prompt": prompt,
            "completion": completion,
            "text": prompt + completion,
            "loss_mask_policy": "assistant_completion_only",
            "metadata": {
                "turn_index": turn_index,
                "license_status": DATASETS[repo_id]["license"],
                "official_use": DATASETS[repo_id]["official_use"],
                "pii_flags": pii_flags(prompt + "\n" + answer),
            },
        }
        write_jsonl(fps[f"sft_{split}"], item)
        counters[f"sft_{split}"] += 1
        counters[f"sft:{repo_id}"] += 1


def output_sft_row(
    *,
    row: dict[str, Any],
    repo_id: str,
    config: str | None,
    index: int,
    fps: dict[str, Any],
    counters: Counter,
    args: argparse.Namespace,
) -> None:
    if repo_id == "maywell/koVast":
        output_kovast(row=row, repo_id=repo_id, config=config, index=index, fps=fps, counters=counters, args=args)
        return
    if repo_id == "maywell/ko_wikidata_QA":
        question = row.get("instruction")
        answer = row.get("output")
        task_type = "wikidata_qa"
    elif repo_id in {"maywell/gpt4_evol_1.3k", "maywell/ko-gpt3_14k"}:
        question = row.get("question")
        answer = row.get("answer")
        task_type = "general_instruction"
    else:
        raise SystemExit(f"not an sft dataset: {repo_id}")
    data_id = stable_id(repo_id, config, index, question, answer)
    output_sft_example(
        repo_id=repo_id,
        config=config,
        data_id=data_id,
        question=question,
        answer=answer,
        task_type=task_type,
        fps=fps,
        counters=counters,
        args=args,
        metadata={"row_index": index},
    )


def split_last_assistant_hh(text: str) -> tuple[str, str]:
    text = clean_text(text)
    parts = re.split(r"(Human:|Assistant:)", text)
    turns: list[tuple[str, str]] = []
    for idx in range(1, len(parts), 2):
        speaker = parts[idx]
        value = clean_text(parts[idx + 1] if idx + 1 < len(parts) else "")
        if value:
            turns.append((speaker, value))
    if not turns:
        return "", text
    last_assistant = None
    for idx in range(len(turns) - 1, -1, -1):
        if turns[idx][0] == "Assistant:":
            last_assistant = idx
            break
    if last_assistant is None:
        return "", text
    response = turns[last_assistant][1]
    prompt_parts = ["<|system|>", SYSTEM_PROMPT, "<|end|>"]
    for speaker, value in turns[:last_assistant]:
        if speaker == "Human:":
            prompt_parts.extend(["<|user|>", value, "<|end|>"])
        elif speaker == "Assistant:":
            prompt_parts.extend(["<|assistant|>", value, "<|end|>"])
    prompt_parts.append("<|assistant|>")
    prompt = "\n".join(prompt_parts) + "\n"
    return prompt, response


def output_preference(
    *,
    row: dict[str, Any],
    repo_id: str,
    config: str | None,
    index: int,
    fps: dict[str, Any],
    counters: Counter,
    args: argparse.Namespace,
) -> None:
    metadata: dict[str, Any] = {"row_index": index}
    if repo_id == "maywell/ko_hh-rlhf-20k_filtered":
        chosen_prompt, chosen = split_last_assistant_hh(row.get("chosen", ""))
        rejected_prompt, rejected = split_last_assistant_hh(row.get("rejected", ""))
        prompt = chosen_prompt or rejected_prompt
        metadata["prompt_mismatch"] = bool(chosen_prompt and rejected_prompt and chosen_prompt != rejected_prompt)
        preference_source = "ko_hh_rlhf_filtered"
    elif repo_id == "maywell/ko_Ultrafeedback_binarized":
        prompt = make_prompt(clean_text(row.get("prompt")))
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        preference_source = "ko_ultrafeedback_binarized"
    else:
        raise SystemExit(f"not a preference dataset: {repo_id}")

    prompt = clean_text(prompt)
    chosen = clean_text(chosen)
    rejected = clean_text(rejected)
    flags = (
        quality_flags(prompt, min_chars=args.min_prompt_chars)
        + quality_flags(chosen, min_chars=args.min_completion_chars)
        + quality_flags(rejected, min_chars=args.min_completion_chars)
    )
    if flags:
        counters.update(f"drop_preference:{repo_id}:{flag}" for flag in flags)
        return
    data_id = stable_id(repo_id, config, index, prompt, chosen, rejected)
    split = stable_split(data_id, val_ratio=args.val_ratio)
    item = {
        "schema_version": "maywell_preference_v1",
        "example_id": f"maywell_pref:{split}:{data_id}",
        "source_dataset": repo_id,
        "source_config": config,
        "assigned_split": split,
        "prompt": prompt,
        "chosen": chosen + "\n<|end|>",
        "rejected": rejected + "\n<|end|>",
        "preference_source": preference_source,
        "metadata": {
            **metadata,
            "license_status": DATASETS[repo_id]["license"],
            "official_use": DATASETS[repo_id]["official_use"],
            "pii_flags": pii_flags(prompt + "\n" + chosen + "\n" + rejected),
        },
    }
    write_jsonl(fps[f"preference_{split}"], item)
    counters[f"preference_{split}"] += 1
    counters[f"preference:{repo_id}"] += 1


def write_excluded_config(
    *,
    fp: Any,
    repo_id: str,
    config: str,
    reason: str,
    counters: Counter,
) -> None:
    write_jsonl(
        fp,
        {
            "source_dataset": repo_id,
            "source_config": config,
            "reason": reason,
            "created_at_utc": utc_now_iso(),
        },
    )
    counters[f"excluded_config:{reason}"] += 1


def available_textbook_configs(repo_id: str) -> list[str]:
    from datasets import get_dataset_config_names

    return get_dataset_config_names(repo_id)


def process_dataset(repo_id: str, args: argparse.Namespace, fps: dict[str, Any], counters: Counter) -> None:
    configs = dataset_configs(repo_id, args)
    if repo_id == "maywell/korean_textbooks" and not args.include_mmlu_risk:
        for config in available_textbook_configs(repo_id):
            if config.startswith("mmlu_"):
                write_excluded_config(
                    fp=fps["excluded"],
                    repo_id=repo_id,
                    config=config,
                    reason="public_eval_leakage_risk_mmlu_config",
                    counters=counters,
                )
    for config in configs:
        rows = iter_rows(repo_id, config, args)
        for index, row in enumerate(rows):
            if row_index_limit_reached(counters, repo_id, args):
                counters[f"stopped_after_max_examples:{repo_id}"] += 1
                break
            counters[f"seen:{repo_id}"] += 1
            counters["seen_total"] += 1
            primary_use = DATASETS[repo_id]["primary_use"]
            if primary_use == "pretrain":
                output_pretrain(row=row, repo_id=repo_id, config=config, index=index, fps=fps, counters=counters, args=args)
            elif primary_use == "sft":
                output_sft_row(row=row, repo_id=repo_id, config=config, index=index, fps=fps, counters=counters, args=args)
            elif primary_use == "preference":
                output_preference(row=row, repo_id=repo_id, config=config, index=index, fps=fps, counters=counters, args=args)
            else:
                raise SystemExit(f"unknown primary_use for {repo_id}: {primary_use}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--snapshot-root", type=Path, default=DEFAULT_SNAPSHOT_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--download-snapshots", action="store_true")
    parser.add_argument("--use-snapshots", action="store_true")
    parser.add_argument("--include-mmlu-risk", action="store_true")
    parser.add_argument("--max-examples-per-dataset", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument("--min-pretrain-chars", type=int, default=80)
    parser.add_argument("--min-prompt-chars", type=int, default=2)
    parser.add_argument("--min-completion-chars", type=int, default=10)
    args = parser.parse_args()

    output_dir = args.output_dir or DEFAULT_OUTPUT_ROOT / f"full_{utc_stamp()}"
    output_dir.mkdir(parents=True, exist_ok=False)
    for subdir in ["pretrain", "sft", "preference", "excluded"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    snapshot_paths: dict[str, str] = {}
    if args.download_snapshots:
        snapshot_paths = download_snapshots(args.snapshot_root)
        args.use_snapshots = True

    output_paths = {
        "pretrain_train": output_dir / "pretrain/train.jsonl",
        "pretrain_val": output_dir / "pretrain/val.jsonl",
        "sft_train": output_dir / "sft/train.jsonl",
        "sft_val": output_dir / "sft/val.jsonl",
        "preference_train": output_dir / "preference/train.jsonl",
        "preference_val": output_dir / "preference/val.jsonl",
        "excluded": output_dir / "excluded/configs.jsonl",
    }

    counters: Counter = Counter()
    started_at = datetime.now(timezone.utc)
    fps = {key: path.open("w", encoding="utf-8") for key, path in output_paths.items()}
    try:
        for repo_id in DATASETS:
            process_dataset(repo_id, args, fps, counters)
    finally:
        for fp in fps.values():
            fp.close()

    manifest = {
        "created_at_utc": utc_now_iso(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": (datetime.now(timezone.utc) - started_at).total_seconds(),
        "script": "scripts/prepare_maywell_korean_datasets.py",
        "command": " ".join(sys.argv),
        "env_path": str(PROJECT.parent.parent / "envs/make_llm/.venv"),
        "output_dir": str(output_dir),
        "snapshot_root": str(args.snapshot_root),
        "cache_dir": str(args.cache_dir),
        "download_snapshots": args.download_snapshots,
        "use_snapshots": args.use_snapshots,
        "snapshot_paths": snapshot_paths,
        "include_mmlu_risk": args.include_mmlu_risk,
        "max_examples_per_dataset": args.max_examples_per_dataset,
        "val_ratio": args.val_ratio,
        "limits": {
            "min_pretrain_chars": args.min_pretrain_chars,
            "min_prompt_chars": args.min_prompt_chars,
            "min_completion_chars": args.min_completion_chars,
        },
        "datasets": DATASETS,
        "outputs": {key: str(path.relative_to(output_dir)) for key, path in output_paths.items()},
        "counts": dict(counters),
        "notes": [
            "Maywell collection was staged by intended use: pretrain, sft, preference.",
            "MMLU configs in maywell/korean_textbooks are excluded by default to reduce public-eval leakage risk.",
            "Datasets without explicit license metadata are retained as candidates with license_review_required metadata.",
            "This step does not mutate existing v0.0.7 packs or checkpoints.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "counts": dict(counters)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
