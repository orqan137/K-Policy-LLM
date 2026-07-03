#!/usr/bin/env python3
"""Stage NVIDIA Nemotron-Personas-Korea as capped pretraining JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_RAW_ROOT = Path("/DATA/castle/common/datasets/nvidia_nemotron_personas_korea/raw_snapshot")
DEFAULT_OUTPUT_ROOT = PROJECT / "data/02_clean/nemotron_personas_korea"

TEXT_FIELDS = [
    "professional_persona",
    "sports_persona",
    "arts_persona",
    "travel_persona",
    "culinary_persona",
    "family_persona",
    "persona",
    "cultural_background",
    "skills_and_expertise",
    "hobbies_and_interests",
    "career_goals_and_ambitions",
]

METADATA_FIELDS = [
    "uuid",
    "sex",
    "age",
    "marital_status",
    "military_status",
    "family_type",
    "housing_type",
    "education_level",
    "bachelors_field",
    "occupation",
    "district",
    "province",
    "country",
]

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
SPACE_RE = re.compile(r"[ \t]+")


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_RE.sub(" ", text)
    text = "\n".join(SPACE_RE.sub(" ", line).strip() for line in text.split("\n"))
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def stable_split(value: str, *, val_ratio: float) -> str:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).hexdigest()
    bucket = int(digest, 16) % 10_000
    return "val" if bucket < int(val_ratio * 10_000) else "train"


def quality_flags(text: str) -> list[str]:
    flags: list[str] = []
    if len(text) < 80:
        flags.append("too_short")
    if "\ufffd" in text:
        flags.append("replacement_char")
    return flags


def write_jsonl(fp, obj: dict[str, Any]) -> None:
    fp.write(json.dumps(obj, ensure_ascii=False) + "\n")


def row_text(row: dict[str, Any], fields: list[str]) -> str:
    parts = [clean_text(row.get(field)) for field in fields]
    parts = [part for part in parts if part]
    return clean_text("\n\n".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument("--max-records", type=int, default=None)
    args = parser.parse_args()

    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit("pyarrow is required in the make_llm environment") from exc

    output_dir = args.output_dir or DEFAULT_OUTPUT_ROOT / datetime.now(timezone.utc).strftime(
        "nemotron_personas_korea_%Y-%m-%d_%H%M%S"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    train_path = output_dir / "pretrain_train.jsonl"
    val_path = output_dir / "pretrain_val.jsonl"

    counters: Counter = Counter()
    parquet_files = sorted((args.raw_root / "data").glob("*.parquet"))
    if not parquet_files:
        raise SystemExit(f"no parquet files found under {args.raw_root / 'data'}")

    with train_path.open("w", encoding="utf-8") as train_fp, val_path.open("w", encoding="utf-8") as val_fp:
        for parquet_file in parquet_files:
            table = pq.read_table(parquet_file)
            for row in table.to_pylist():
                if args.max_records is not None and counters["records_seen"] >= args.max_records:
                    break
                counters["records_seen"] += 1
                uuid = clean_text(row.get("uuid")) or f"{parquet_file.name}:{counters['records_seen']}"
                text = row_text(row, TEXT_FIELDS)
                flags = quality_flags(text)
                if flags:
                    counters.update(f"drop:{flag}" for flag in flags)
                    continue
                split = stable_split(uuid, val_ratio=args.val_ratio)
                item = {
                    "schema_version": "nemotron_personas_korea_pretrain_v1",
                    "source_dataset": "nvidia_nemotron_personas_korea",
                    "source_type": "synthetic_persona_prose",
                    "assigned_split": split,
                    "data_id": uuid,
                    "text": text,
                    "metadata": {
                        field: row.get(field)
                        for field in METADATA_FIELDS
                        if field in row
                    },
                }
                if split == "val":
                    write_jsonl(val_fp, item)
                else:
                    write_jsonl(train_fp, item)
                counters[f"pretrain_{split}"] += 1
            if args.max_records is not None and counters["records_seen"] >= args.max_records:
                break

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/prepare_nemotron_personas_korea.py",
        "raw_root": str(args.raw_root),
        "output_dir": str(output_dir),
        "parquet_files": [str(path) for path in parquet_files],
        "text_fields": TEXT_FIELDS,
        "metadata_fields": METADATA_FIELDS,
        "val_ratio": args.val_ratio,
        "max_records": args.max_records,
        "counts": dict(counters),
        "outputs": {
            "pretrain_train": str(train_path.relative_to(output_dir)),
            "pretrain_val": str(val_path.relative_to(output_dir)),
        },
        "license_and_attribution": {
            "dataset": "nvidia/Nemotron-Personas-Korea",
            "provider": "NVIDIA Corporation",
            "license": "CC BY 4.0",
            "local_use": "pretraining augmentation only; raw personas are not direct SFT/RL data",
        },
        "notes": [
            "Only prose persona fields are included in model text.",
            "Demographic fields are metadata for audit/balancing, not model text.",
            "Use capped ratios in v0.0.7 to avoid synthetic persona overfitting.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output_dir)


if __name__ == "__main__":
    main()
