#!/usr/bin/env python3
"""Prepare AIHub 029 purchased-books corpus into pretrain and SFT candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_ROOT = PROJECT / "data/029.대규모 구매도서 기반 한국어 말뭉치 데이터"
DEFAULT_OUTPUT_ROOT = PROJECT / "data/02_clean/purchased_books_029"

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
SPACE_RE = re.compile(r"[ \t]+")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?82[- ]?)?0\d{1,2}[- ]?\d{3,4}[- ]?\d{4}")
RRN_RE = re.compile(r"\b\d{6}[- ]?[1-4]\d{6}\b")
MOJIBAKE_RE = re.compile(r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞß]{2,}|ì[„…]|ë[‹Œ]")

SYSTEM_PROMPT = "너는 한국어 문장을 원문 의미를 유지하면서 자연스럽고 오류 없이 정제하는 AI 보조자다."


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_RE.sub(" ", text)
    text = "\n".join(SPACE_RE.sub(" ", line).strip() for line in text.split("\n"))
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def normalized_hash(text: str) -> str:
    compact = re.sub(r"\s+", "", text)
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def stable_id(*parts: Any) -> str:
    joined = "\n".join(clean_text(part) for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def pii_flags(text: str) -> list[str]:
    flags: list[str] = []
    if EMAIL_RE.search(text):
        flags.append("email")
    if PHONE_RE.search(text):
        flags.append("phone")
    if RRN_RE.search(text):
        flags.append("resident_registration_number_pattern")
    return flags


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


def classify_zip(path: Path, root: Path) -> tuple[str, str]:
    rel_parts = path.relative_to(root).parts
    split = "unknown"
    kind = "unknown"
    if any("1.Training" in part for part in rel_parts):
        split = "train"
    elif any("2.Validation" in part for part in rel_parts):
        split = "val"
    if "원천데이터" in rel_parts:
        kind = "source"
    elif "라벨링데이터" in rel_parts:
        kind = "label"
    return split, kind


def write_jsonl(fp: Any, row: dict[str, Any]) -> None:
    fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_normalization_prompt(original_text: str) -> str:
    return (
        "<|system|>\n"
        f"{SYSTEM_PROMPT}\n"
        "<|end|>\n"
        "<|user|>\n"
        "다음 문장을 의미는 유지하면서 자연스럽고 오류 없는 한국어 문장으로 정제하라.\n\n"
        f"{original_text}\n"
        "<|end|>\n"
        "<|assistant|>\n"
    )


def iter_label_zips(root: Path) -> list[Path]:
    zips = []
    for path in sorted(root.rglob("*.zip")):
        split, kind = classify_zip(path, root)
        if split in {"train", "val"} and kind == "label":
            zips.append(path)
    return zips


def read_json_member(zf: zipfile.ZipFile, name: str) -> Any:
    return json.loads(zf.read(name).decode("utf-8-sig", errors="replace"))


def paragraph_texts(paragraph: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    sentences = paragraph.get("sentences") or []
    clean_sentences: list[str] = []
    original_sentences: list[str] = []
    char_count = 0
    word_count = 0
    noise_values: list[float] = []
    for sent in sentences:
        if not isinstance(sent, dict):
            continue
        text = clean_text(sent.get("text"))
        original = clean_text(sent.get("original_text"))
        if text:
            clean_sentences.append(text)
        if original:
            original_sentences.append(original)
        if isinstance(sent.get("char_count"), int):
            char_count += int(sent["char_count"])
        if isinstance(sent.get("word_count"), int):
            word_count += int(sent["word_count"])
        if isinstance(sent.get("noise_ratio"), (int, float)):
            noise_values.append(float(sent["noise_ratio"]))
    text = " ".join(clean_sentences)
    original_text = " ".join(original_sentences)
    stats = {
        "sentence_count": len(clean_sentences),
        "char_count": char_count,
        "word_count": word_count,
        "avg_noise_ratio": sum(noise_values) / len(noise_values) if noise_values else None,
    }
    return text, original_text, stats


def process_zip(
    *,
    zpath: Path,
    root: Path,
    fps: dict[str, Any],
    counters: Counter,
    seen_hashes: set[str],
    args: argparse.Namespace,
) -> None:
    split, kind = classify_zip(zpath, root)
    if kind != "label" or split not in {"train", "val"}:
        return
    counters[f"zip:{split}:{kind}"] += 1
    with zipfile.ZipFile(zpath) as zf:
        names = sorted(name for name in zf.namelist() if name.endswith(".json"))
        info_by_corpus: dict[str, dict[str, Any]] = {}
        for name in names:
            if name.endswith("_INFO.json"):
                info = read_json_member(zf, name)
                corpus_id = clean_text(info.get("id")) if isinstance(info, dict) else ""
                info_by_corpus[corpus_id] = info if isinstance(info, dict) else {}

        text_members = [name for name in names if "_TEXT_" in name]
        for member_index, name in enumerate(text_members):
            if args.max_text_members is not None and counters["text_members_seen"] >= args.max_text_members:
                counters["stopped_after_max_text_members"] += 1
                return
            obj = read_json_member(zf, name)
            counters["text_members_seen"] += 1
            paragraphs = obj.get("paragraphs") if isinstance(obj, dict) else None
            if not isinstance(paragraphs, list):
                counters["drop_member:no_paragraphs"] += 1
                continue
            corpus_id = "_".join(Path(name).stem.split("_")[:3])
            info = info_by_corpus.get(corpus_id) or {}
            corpus_info = info.get("info") if isinstance(info, dict) else {}
            for paragraph_index, paragraph in enumerate(paragraphs):
                if args.max_paragraphs is not None and counters["paragraphs_seen"] >= args.max_paragraphs:
                    counters["stopped_after_max_paragraphs"] += 1
                    return
                counters["paragraphs_seen"] += 1
                if not isinstance(paragraph, dict):
                    counters["drop_paragraph:not_dict"] += 1
                    continue
                text, original_text, stats = paragraph_texts(paragraph)
                flags = quality_flags(text, min_chars=args.min_pretrain_chars)
                flags.extend(pii_flags(text))
                if flags:
                    counters.update(f"drop_pretrain:{flag}" for flag in flags)
                    continue
                text_hash = normalized_hash(text)
                if text_hash in seen_hashes:
                    counters["drop_pretrain:exact_duplicate"] += 1
                    continue
                seen_hashes.add(text_hash)
                paragraph_id = clean_text(paragraph.get("id")) or stable_id(zpath, name, paragraph_index, text[:200])
                metadata = {
                    "source_zip": str(zpath.relative_to(root)),
                    "source_member": name,
                    "corpus_id": corpus_id,
                    "paragraph_id": paragraph_id,
                    "chunk_number": obj.get("chunk_number") if isinstance(obj, dict) else None,
                    "paragraph_info": paragraph.get("info") if isinstance(paragraph.get("info"), dict) else {},
                    "corpus_info": corpus_info if isinstance(corpus_info, dict) else {},
                    "statistics": stats,
                    "license_status": "license_review_required",
                    "official_use": "general_korean_pretrain_candidate_after_license_review",
                    "pii_flags": pii_flags(text),
                }
                write_jsonl(
                    fps[f"pretrain_{split}"],
                    {
                        "schema_version": "purchased_books_029_pretrain_v1",
                        "source_dataset": "aihub_029_purchased_books_korean_corpus",
                        "assigned_split": split,
                        "data_id": f"book029:{paragraph_id}",
                        "text": text,
                        "metadata": metadata,
                    },
                )
                counters[f"pretrain_{split}"] += 1
                if args.write_sft_normalization and original_text and original_text != text:
                    sft_flags = quality_flags(original_text, min_chars=args.min_prompt_chars) + quality_flags(
                        text, min_chars=args.min_completion_chars
                    )
                    if sft_flags:
                        counters.update(f"drop_sft:{flag}" for flag in sft_flags)
                        continue
                    prompt = make_normalization_prompt(original_text)
                    completion = text + "\n<|end|>"
                    write_jsonl(
                        fps[f"sft_{split}"],
                        {
                            "schema_version": "purchased_books_029_sft_text_normalization_v1",
                            "example_id": f"book029_norm:{paragraph_id}",
                            "source_dataset": "aihub_029_purchased_books_korean_corpus",
                            "assigned_split": split,
                            "task_type": "text_normalization",
                            "prompt": prompt,
                            "completion": completion,
                            "text": prompt + completion,
                            "loss_mask_policy": "assistant_completion_only",
                            "metadata": metadata,
                        },
                    )
                    counters[f"sft_{split}"] += 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--min-pretrain-chars", type=int, default=80)
    parser.add_argument("--min-prompt-chars", type=int, default=5)
    parser.add_argument("--min-completion-chars", type=int, default=5)
    parser.add_argument("--write-sft-normalization", action="store_true")
    parser.add_argument("--max-text-members", type=int, default=None)
    parser.add_argument("--max-paragraphs", type=int, default=None)
    args = parser.parse_args()

    if not args.root.exists():
        raise SystemExit(f"missing 029 root: {args.root}")
    output_dir = args.output_dir or DEFAULT_OUTPUT_ROOT / f"full_{datetime.now(timezone.utc).strftime('%Y-%m-%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=False)
    for subdir in ["pretrain", "sft_text_normalization"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    output_paths = {
        "pretrain_train": output_dir / "pretrain/train.jsonl",
        "pretrain_val": output_dir / "pretrain/val.jsonl",
        "sft_train": output_dir / "sft_text_normalization/train.jsonl",
        "sft_val": output_dir / "sft_text_normalization/val.jsonl",
    }
    counters: Counter = Counter()
    seen_hashes: set[str] = set()
    started_at = datetime.now(timezone.utc)
    fps = {key: path.open("w", encoding="utf-8") for key, path in output_paths.items()}
    try:
        for zpath in iter_label_zips(args.root):
            process_zip(zpath=zpath, root=args.root, fps=fps, counters=counters, seen_hashes=seen_hashes, args=args)
            if args.max_text_members is not None and counters["text_members_seen"] >= args.max_text_members:
                break
            if args.max_paragraphs is not None and counters["paragraphs_seen"] >= args.max_paragraphs:
                break
    finally:
        for fp in fps.values():
            fp.close()

    manifest = {
        "created_at_utc": started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at_utc": utc_now(),
        "elapsed_seconds": (datetime.now(timezone.utc) - started_at).total_seconds(),
        "script": "scripts/prepare_029_purchased_books.py",
        "command": " ".join(sys.argv),
        "env_path": str(PROJECT.parent.parent / "envs/make_llm/.venv"),
        "root": str(args.root),
        "output_dir": str(output_dir),
        "write_sft_normalization": args.write_sft_normalization,
        "limits": {
            "min_pretrain_chars": args.min_pretrain_chars,
            "min_prompt_chars": args.min_prompt_chars,
            "min_completion_chars": args.min_completion_chars,
            "max_text_members": args.max_text_members,
            "max_paragraphs": args.max_paragraphs,
        },
        "counts": dict(counters),
        "outputs": {key: str(path.relative_to(output_dir)) for key, path in output_paths.items()},
        "notes": [
            "Label JSON files are the primary source for cleaned pretraining text.",
            "Raw TSV files are retained for provenance/audit and are not duplicated into pretrain output.",
            "SFT text-normalization candidates are separated from pretrain outputs.",
            "Public export must not include raw text or raw JSONL outputs.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "counts": dict(counters)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
