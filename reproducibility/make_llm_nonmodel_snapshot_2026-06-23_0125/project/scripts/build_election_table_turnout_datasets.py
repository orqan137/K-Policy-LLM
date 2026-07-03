#!/usr/bin/env python3
"""Build structured election table and turnout datasets from extracted sheets/chunks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_XLSX = PROJECT / "data/01_extracted/external/election_raw_pdf_2026-05-22_1250_ocr_fixed/xlsx_sheets.jsonl"
DEFAULT_RAG = PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed/rag_chunks.jsonl"
DEFAULT_NUMERIC_EVAL = PROJECT / "data/05_datasets/eval/election_grounded_v0_0_2/numeric_eval.jsonl"
DEFAULT_OUT = PROJECT / "data/03_reviewed/election_tables_turnout_2026-05-25_1100"

NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
SPACE_RE = re.compile(r"\s+")
METRIC_WORDS = [
    "투표율",
    "선거인수",
    "투표자수",
    "인구수",
    "구성비",
    "인구대비 선거인비율",
    "비고",
    "차이",
]
NON_TURNOUT_METRIC_WORDS = [
    "선거인수",
    "투표자수",
    "인구수",
    "세대수",
    "구성비",
    "인구대비 선거인비율",
]
REGION_HINTS = [
    "전국",
    "서울특별시",
    "부산광역시",
    "대구광역시",
    "인천광역시",
    "광주광역시",
    "대전광역시",
    "울산광역시",
    "세종특별자치시",
    "경기도",
    "강원도",
    "충청북도",
    "충청남도",
    "전라북도",
    "전라남도",
    "경상북도",
    "경상남도",
    "제주특별자치도",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def compact(value: str | None) -> str:
    return SPACE_RE.sub(" ", (value or "").strip())


def stable_id(*parts: str) -> str:
    payload = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def is_number(value: str) -> bool:
    value = value.strip().replace(",", "")
    return bool(NUMBER_RE.match(value))


def to_number(value: str) -> float | int | None:
    cleaned = value.strip().replace(",", "")
    if not NUMBER_RE.match(cleaned):
        return None
    number = float(cleaned)
    return int(number) if number.is_integer() else number


def split_rows(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        rows.append([cell.strip() for cell in line.rstrip("\n").split("\t")])
    return rows


def pad_rows(rows: list[list[str]]) -> list[list[str]]:
    width = max((len(row) for row in rows), default=0)
    return [row + [""] * (width - len(row)) for row in rows]


def horizontally_fill(row: list[str]) -> list[str]:
    out = []
    last = ""
    for cell in row:
        if cell:
            last = cell
        out.append(last)
    return out


def numeric_count(row: list[str]) -> int:
    return sum(1 for cell in row if is_number(cell))


def first_numeric_index(row: list[str]) -> int | None:
    for idx, cell in enumerate(row):
        if is_number(cell):
            return idx
    return None


def first_data_index(rows: list[list[str]]) -> int:
    for idx, row in enumerate(rows):
        first_num = first_numeric_index(row)
        if first_num is not None and numeric_count(row) >= 2:
            return idx
    return len(rows)


def column_path(header_rows: list[list[str]], col_idx: int) -> list[str]:
    values: list[str] = []
    for header in header_rows:
        if col_idx >= len(header):
            continue
        cell = compact(header[col_idx])
        if cell and cell not in values:
            values.append(cell)
    return values


def infer_metric(row_labels: list[str], col_path: list[str]) -> str:
    for label in reversed(row_labels[1:]):
        if any(word in label for word in METRIC_WORDS):
            return label
    for label in reversed(col_path):
        if any(word in label for word in METRIC_WORDS):
            return label
    return col_path[-1] if col_path else "값"


def infer_unit(metric: str, col_path: list[str]) -> str | None:
    joined = " / ".join([*col_path, metric])
    if "비고" in joined or "차이" in joined or "B-A" in joined:
        return "%p"
    if "투표율" in joined or "구성비" in joined or "비율" in joined:
        return "%"
    if "선거인수" in joined or "투표자수" in joined or "인구수" in joined:
        return "명"
    return None


def is_rate_like(value: float | int) -> bool:
    return -100 <= float(value) <= 100


def is_non_turnout_metric(text: str) -> bool:
    return "투표율" not in text and any(word in text for word in NON_TURNOUT_METRIC_WORDS)


def is_turnout_sheet(row: dict[str, Any]) -> bool:
    text = row.get("text") or ""
    fields = " ".join(
        str(row.get(key) or "")
        for key in ["archive_file_name", "zip_member_name", "sheet_name", "material_type"]
    )
    return "투표율" in text or "투표율" in fields or row.get("material_type") == "turnout_analysis"


def split_for_row(row: dict[str, Any], heldout_archives: set[str]) -> str:
    archive_id = str(row.get("archive_id") or "")
    if archive_id in heldout_archives:
        return "holdout_existing_numeric_eval"
    digest = int(hashlib.sha256(archive_id.encode("utf-8")).hexdigest()[:8], 16) if archive_id else 0
    bucket = digest % 100
    if bucket < 80:
        return "train_candidate"
    if bucket < 90:
        return "val_candidate"
    return "eval_candidate"


def source_meta(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "archive_id": row.get("archive_id"),
        "sheet_id": row.get("sheet_id"),
        "archive_file_name": row.get("archive_file_name"),
        "zip_member_name": row.get("zip_member_name"),
        "sheet_name": row.get("sheet_name"),
        "archive_sha256": row.get("archive_sha256"),
        "election_round": row.get("election_round"),
        "election_rounds": row.get("election_rounds"),
        "election_type": row.get("election_type"),
        "material_type": row.get("material_type"),
    }


def parse_sheet(row: dict[str, Any], heldout_archives: set[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw_rows = pad_rows(split_rows(row.get("text") or ""))
    data_start = first_data_index(raw_rows)
    header_rows = [horizontally_fill(header) for header in raw_rows[:data_start]]
    data_rows = raw_rows[data_start:]
    split = split_for_row(row, heldout_archives)
    table_id = f"turnout_table:{row.get('sheet_id') or stable_id(row.get('text') or '')}"
    created_at = utc_now()
    table_family = "turnout" if is_turnout_sheet(row) else "generic_xlsx_table"
    table = {
        "schema_version": "election_table_v1",
        "table_id": table_id,
        "created_at_utc": created_at,
        "source_dataset": "election_raw_xlsx",
        "table_family": table_family,
        "split": split,
        "row_count_raw": row.get("row_count"),
        "max_columns_raw": row.get("max_columns"),
        "parsed_rows": len(data_rows),
        "header_rows": header_rows,
        "source": source_meta(row),
        "text": row.get("text"),
        "quality": row.get("quality"),
    }
    cells: list[dict[str, Any]] = []
    if table_family != "turnout":
        return table, cells

    sheet_context = " ".join(
        compact(str(row.get(key) or ""))
        for key in ["archive_file_name", "zip_member_name", "sheet_name", "material_type"]
    )
    ffill_labels: list[str] = []
    for row_idx, data_row in enumerate(data_rows):
        first_num = first_numeric_index(data_row)
        if first_num is None:
            continue
        row_has_large_number = any(
            (number := to_number(cell)) is not None and abs(float(number)) > 100
            for cell in data_row[first_num:]
        )
        label_cells = [compact(cell) for cell in data_row[:first_num]]
        if len(ffill_labels) < len(label_cells):
            ffill_labels.extend([""] * (len(label_cells) - len(ffill_labels)))
        labels: list[str] = []
        for idx, cell in enumerate(label_cells):
            if cell:
                ffill_labels[idx] = cell
            labels.append(ffill_labels[idx])
        labels = [label for label in labels if label]
        for col_idx, cell in enumerate(data_row[first_num:], start=first_num):
            value = to_number(cell)
            if value is None:
                continue
            col_path = column_path(header_rows, col_idx)
            metric = infer_metric(labels, col_path)
            unit = infer_unit(metric, col_path)
            header_metric_text = " / ".join([*col_path, metric])
            explicit_turnout = (
                "투표율" in header_metric_text
                or "B-A" in header_metric_text
                or "비고" in header_metric_text
            )
            if unit == "명" or is_non_turnout_metric(metric) or is_non_turnout_metric(header_metric_text):
                continue
            if not explicit_turnout and (row_has_large_number or not is_rate_like(value)):
                continue
            if not explicit_turnout and not ("투표율" in sheet_context and is_rate_like(value)):
                continue
            if unit is None and is_rate_like(value):
                unit = "%"
            region = labels[0] if labels else None
            cell_id = f"turnout_cell:{stable_id(str(row.get('sheet_id')), str(row_idx), str(col_idx), str(value))}"
            cells.append(
                {
                    "schema_version": "election_table_cell_v1",
                    "cell_id": cell_id,
                    "table_id": table_id,
                    "created_at_utc": created_at,
                    "source_dataset": "election_raw_xlsx",
                    "table_family": table["table_family"],
                    "split": split,
                    "row_index": row_idx,
                    "column_index": col_idx,
                    "row_labels": labels,
                    "region": region,
                    "column_path": col_path,
                    "metric": metric,
                    "value": value,
                    "unit": unit,
                    "source": source_meta(row),
                }
            )
    return table, cells


def make_rag_chunks(tables: list[dict[str, Any]], pdf_tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for table in tables:
        source = table["source"]
        title = " / ".join(
            compact(str(source.get(key) or ""))
            for key in ["archive_file_name", "zip_member_name", "sheet_name"]
            if source.get(key)
        )
        text = compact(table.get("text"),)
        chunks.append(
            {
                "schema_version": "election_table_rag_chunk_v1",
                "chunk_id": f"rag:{table['table_id']}",
                "source_dataset": "election_table_turnout_structured",
                "chunk_kind": "structured_xlsx_table",
                "table_family": table["table_family"],
                "split": table["split"],
                "title": title,
                "text": f"{title}\n{text}",
                "source": source,
            }
        )
    for row in pdf_tables:
        source_name = row.get("source_file_name")
        page_start = row.get("page_start")
        page_end = row.get("page_end")
        page = f"{page_start}-{page_end}" if page_start and page_end and page_start != page_end else str(page_start or "")
        title = compact(f"{source_name} {page}쪽")
        chunks.append(
            {
                "schema_version": "election_table_rag_chunk_v1",
                "chunk_id": f"rag:pdf_table:{row.get('chunk_id')}",
                "source_dataset": "election_raw_pdf",
                "chunk_kind": "pdf_table_text",
                "table_family": "turnout" if row.get("material_type") == "turnout_analysis" else "generic_pdf_table",
                "split": row.get("split"),
                "title": title,
                "text": f"{title}\n{row.get('text') or ''}",
                "source": {
                    "doc_id": row.get("doc_id"),
                    "chunk_id": row.get("chunk_id"),
                    "source_file_name": source_name,
                    "source_path": row.get("source_path"),
                    "page_start": page_start,
                    "page_end": page_end,
                    "election_round": row.get("election_round"),
                    "election_type": row.get("election_type"),
                    "material_type": row.get("material_type"),
                },
                "quality": row.get("quality"),
            }
        )
    return chunks


def make_numeric_qa(
    cells: list[dict[str, Any]],
    *,
    max_pairs_per_table: int = 80,
    max_regions_per_metric: int = 32,
    include_holdout: bool = False,
) -> list[dict[str, Any]]:
    by_table: dict[str, list[dict[str, Any]]] = {}
    for cell in cells:
        if not include_holdout and cell.get("split") == "holdout_existing_numeric_eval":
            continue
        metric = str(cell.get("metric") or "")
        if "투표율" not in metric:
            continue
        if cell.get("unit") not in {"%", "%p"}:
            continue
        region = cell.get("region")
        if not region or region.startswith("소계"):
            continue
        by_table.setdefault(str(cell["table_id"]), []).append(cell)
    examples: list[dict[str, Any]] = []
    for table_id, table_cells in sorted(by_table.items()):
        unique: dict[tuple[str, tuple[str, ...], str], dict[str, Any]] = {}
        for cell in table_cells:
            key = (
                str(cell.get("region")),
                tuple(str(part) for part in (cell.get("column_path") or [])),
                str(cell.get("metric")),
            )
            unique.setdefault(key, cell)
        by_metric: dict[tuple[tuple[str, ...], str], list[dict[str, Any]]] = {}
        for cell in unique.values():
            metric_key = (
                tuple(str(part) for part in (cell.get("column_path") or [])),
                str(cell.get("metric")),
            )
            by_metric.setdefault(metric_key, []).append(cell)
        pair_count = 0
        for metric_key in sorted(by_metric):
            cells_for_metric = sorted(
                by_metric[metric_key],
                key=lambda cell: (str(cell.get("region") or ""), str(cell.get("cell_id") or "")),
            )[:max_regions_per_metric]
            for left_idx, left in enumerate(cells_for_metric):
                for right in cells_for_metric[left_idx + 1 :]:
                    lv = float(left["value"])
                    rv = float(right["value"])
                    diff = round(lv - rv, 4)
                    if abs(diff) < 0.05:
                        continue
                    qa_id = f"turnout_numeric_qa:{stable_id(table_id, str(left.get('cell_id')), str(right.get('cell_id')))}"
                    higher = left["region"] if diff > 0 else right["region"]
                    examples.append(
                        {
                            "schema_version": "election_turnout_numeric_qa_v1",
                            "qa_id": qa_id,
                            "task_type": "turnout_numeric_difference",
                            "split": left.get("split"),
                            "source_cell_ids": [left["cell_id"], right["cell_id"]],
                            "source_table_id": table_id,
                            "prompt": (
                                f"{left['source'].get('archive_file_name')} / {left['source'].get('sheet_name')} 표에서 "
                                f"{left['region']}와 {right['region']}의 {left['metric']} 값을 비교하고 차이를 계산하라."
                            ),
                            "answer": (
                                f"{left['region']}의 {left['metric']}은 {left['value']}%, "
                                f"{right['region']}의 {right['metric']}은 {right['value']}%이다. "
                                f"차이는 {abs(diff):g}%p이며, {higher}가 더 높다."
                            ),
                            "answer_key": {
                                "left": left["region"],
                                "right": right["region"],
                                "left_value": left["value"],
                                "right_value": right["value"],
                                "signed_value": diff,
                                "value": abs(diff),
                                "unit": "%p",
                                "tolerance": 0.05,
                            },
                            "metadata": {
                                "source": left.get("source"),
                                "metric": left.get("metric"),
                                "column_path": left.get("column_path"),
                            },
                        }
                    )
                    pair_count += 1
                    if pair_count >= max_pairs_per_table:
                        break
                if pair_count >= max_pairs_per_table:
                    break
            if pair_count >= max_pairs_per_table:
                break
    return examples


def load_heldout_archives(numeric_eval_path: Path) -> set[str]:
    archives: set[str] = set()
    if not numeric_eval_path.exists():
        return archives
    for row in iter_jsonl(numeric_eval_path):
        for source_id in row.get("source_ids") or []:
            archives.add(str(source_id).split(":")[0])
    return archives


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx-jsonl", type=Path, default=DEFAULT_XLSX)
    parser.add_argument("--rag-jsonl", type=Path, default=DEFAULT_RAG)
    parser.add_argument("--numeric-eval-jsonl", type=Path, default=DEFAULT_NUMERIC_EVAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    heldout_archives = load_heldout_archives(args.numeric_eval_jsonl)

    tables: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    for sheet in iter_jsonl(args.xlsx_jsonl):
        table, table_cells = parse_sheet(sheet, heldout_archives)
        tables.append(table)
        cells.extend(table_cells)

    pdf_tables = [
        row
        for row in iter_jsonl(args.rag_jsonl)
        if row.get("chunk_kind") == "table_pdf_text" or "table_heavy" in ((row.get("quality") or {}).get("flags") or [])
    ]
    rag_chunks = make_rag_chunks(tables, pdf_tables)
    numeric_qa = make_numeric_qa(cells)
    numeric_qa_review = make_numeric_qa(cells, include_holdout=True)

    write_jsonl(output_dir / "tables.jsonl", tables)
    write_jsonl(output_dir / "turnout_cells.jsonl", cells)
    write_jsonl(output_dir / "table_rag_chunks.jsonl", rag_chunks)
    write_jsonl(output_dir / "turnout_numeric_qa_candidates.jsonl", numeric_qa)
    write_jsonl(output_dir / "turnout_numeric_qa_review.jsonl", numeric_qa_review)

    csv_path = output_dir / "turnout_cells.csv"
    csv_fields = [
        "cell_id",
        "table_id",
        "split",
        "region",
        "row_labels",
        "column_path",
        "metric",
        "value",
        "unit",
        "archive_file_name",
        "zip_member_name",
        "sheet_name",
        "election_round",
        "election_type",
        "material_type",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=csv_fields)
        writer.writeheader()
        for cell in cells:
            source = cell.get("source") or {}
            writer.writerow(
                {
                    "cell_id": cell.get("cell_id"),
                    "table_id": cell.get("table_id"),
                    "split": cell.get("split"),
                    "region": cell.get("region"),
                    "row_labels": " > ".join(cell.get("row_labels") or []),
                    "column_path": " > ".join(cell.get("column_path") or []),
                    "metric": cell.get("metric"),
                    "value": cell.get("value"),
                    "unit": cell.get("unit"),
                    "archive_file_name": source.get("archive_file_name"),
                    "zip_member_name": source.get("zip_member_name"),
                    "sheet_name": source.get("sheet_name"),
                    "election_round": source.get("election_round"),
                    "election_type": source.get("election_type"),
                    "material_type": source.get("material_type"),
                }
            )

    manifest = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "xlsx_jsonl": rel(args.xlsx_jsonl),
        "rag_jsonl": rel(args.rag_jsonl),
        "numeric_eval_jsonl": rel(args.numeric_eval_jsonl),
        "output_dir": rel(output_dir),
        "heldout_archives_from_existing_numeric_eval": sorted(heldout_archives),
        "tables": len(tables),
        "turnout_tables": sum(1 for table in tables if table.get("table_family") == "turnout"),
        "cells": len(cells),
        "turnout_cells": sum(1 for cell in cells if cell.get("table_family") == "turnout"),
        "pdf_table_chunks": len(pdf_tables),
        "rag_chunks": len(rag_chunks),
        "numeric_qa_candidates": len(numeric_qa),
        "numeric_qa_review": len(numeric_qa_review),
        "table_split_counts": dict(Counter(table.get("split") for table in tables)),
        "cell_split_counts": dict(Counter(cell.get("split") for cell in cells)),
        "qa_split_counts": dict(Counter(row.get("split") for row in numeric_qa)),
        "qa_review_split_counts": dict(Counter(row.get("split") for row in numeric_qa_review)),
        "cell_metric_counts": dict(Counter(cell.get("metric") for cell in cells).most_common(50)),
        "outputs": {
            "tables_jsonl": rel(output_dir / "tables.jsonl"),
            "turnout_cells_jsonl": rel(output_dir / "turnout_cells.jsonl"),
            "turnout_cells_csv": rel(csv_path),
            "table_rag_chunks_jsonl": rel(output_dir / "table_rag_chunks.jsonl"),
            "turnout_numeric_qa_candidates_jsonl": rel(output_dir / "turnout_numeric_qa_candidates.jsonl"),
            "turnout_numeric_qa_review_jsonl": rel(output_dir / "turnout_numeric_qa_review.jsonl"),
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
