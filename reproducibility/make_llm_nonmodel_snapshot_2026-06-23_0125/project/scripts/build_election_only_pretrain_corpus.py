#!/usr/bin/env python3
"""Build a pretraining corpus using only newly added election materials."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_CLEAN_DIR = PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed"
DEFAULT_XLSX_JSONL = PROJECT / "data/01_extracted/external/election_raw_pdf_2026-05-22_1250_ocr_fixed/xlsx_sheets.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT / "data/02_clean/election/election_only_pretrain_2026-05-22_1325"
SPACE_RE = re.compile(r"\s+")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def compact(text: str | None) -> str:
    return SPACE_RE.sub(" ", (text or "").strip())


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN_DIR)
    parser.add_argument("--xlsx-jsonl", type=Path, default=DEFAULT_XLSX_JSONL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--include-xlsx", action="store_true")
    parser.add_argument("--min-chars", type=int, default=160)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    source_chars: Counter[str] = Counter()
    material_counts: Counter[str] = Counter()

    for row in iter_jsonl(args.clean_dir / "rag_chunks.jsonl"):
        if row.get("split") != "train":
            continue
        text = compact(row.get("text"))
        if len(text) < args.min_chars:
            continue
        flags = (row.get("quality") or {}).get("flags") or []
        if "garbled" in flags or "toc_like" in flags:
            continue
        record = {
            "record_id": f"election_pdf_pretrain:{row.get('chunk_id')}",
            "source_dataset": "election_raw_pdf",
            "source_type": row.get("material_type") or "election_document",
            "unit_type": "pdf_chunk",
            "split_group_id": row.get("doc_id"),
            "assigned_split": "train",
            "text": text,
            "metadata": {
                key: row.get(key)
                for key in [
                    "doc_id",
                    "chunk_id",
                    "source_file_name",
                    "source_path",
                    "page_start",
                    "page_end",
                    "election_round",
                    "election_type",
                    "material_type",
                    "chunk_kind",
                ]
                if row.get(key) is not None
            },
            "quality": row.get("quality") or {},
        }
        rows.append(record)
        source_counts["pdf_chunks"] += 1
        source_chars["pdf_chunks"] += len(text)
        material_counts[record["source_type"]] += 1

    if args.include_xlsx:
        heldout_archive = "[DATA]_제22대_국회의원선거_투표율_분석_통계_자료.zip"
        for idx, sheet in enumerate(iter_jsonl(args.xlsx_jsonl)):
            if sheet.get("archive_file_name") == heldout_archive:
                continue
            text = compact(sheet.get("text"))
            if len(text) < args.min_chars:
                continue
            record = {
                "record_id": f"election_xlsx_pretrain:{idx:06d}",
                "source_dataset": "election_raw_xlsx",
                "source_type": "turnout_table",
                "unit_type": "xlsx_sheet",
                "split_group_id": sheet.get("archive_id"),
                "assigned_split": "train",
                "text": text,
                "metadata": {
                    "archive_file_name": sheet.get("archive_file_name"),
                    "zip_member_name": sheet.get("zip_member_name"),
                    "sheet_name": sheet.get("sheet_name"),
                    "row_count": sheet.get("row_count"),
                    "max_columns": sheet.get("max_columns"),
                    "election_round": sheet.get("election_round"),
                    "election_type": sheet.get("election_type"),
                    "material_type": sheet.get("material_type"),
                },
                "quality": sheet.get("quality") or {},
            }
            rows.append(record)
            source_counts["xlsx_sheets"] += 1
            source_chars["xlsx_sheets"] += len(text)
            material_counts["turnout_table"] += 1

    output_jsonl = args.output_dir / "train.jsonl"
    count = write_jsonl(output_jsonl, rows)
    manifest = {
        "schema_version": "election_only_pretrain_manifest_v1",
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "clean_dir": rel(args.clean_dir),
        "xlsx_jsonl": rel(args.xlsx_jsonl),
        "output_dir": rel(args.output_dir),
        "include_xlsx": args.include_xlsx,
        "min_chars": args.min_chars,
        "records": count,
        "source_counts": dict(source_counts),
        "source_chars": dict(source_chars),
        "material_counts": dict(material_counts),
        "paths": {"train_jsonl": rel(output_jsonl)},
        "heldout_policy": [
            "clean corpus split=val/eval is excluded",
            "제22대 국회의원선거 turnout xlsx archive is excluded for numeric eval",
            "existing phase1 corpus is not included",
        ],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
