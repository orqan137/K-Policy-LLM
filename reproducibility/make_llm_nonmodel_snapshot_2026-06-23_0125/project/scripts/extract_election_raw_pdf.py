#!/usr/bin/env python3
"""Extract election pledge/turnout PDFs and companion XLSX ZIPs into JSONL."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import fitz
from openpyxl import load_workbook


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_INPUT_DIR = PROJECT / "data/00_raw_external/raw_pdf"
DEFAULT_OUTPUT_ROOT = PROJECT / "data/01_extracted/external"

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
SPACE_RE = re.compile(r"[ \t\r\f\v]+")
NEWLINE_RE = re.compile(r"\n{3,}")
ROUND_RE = re.compile(r"(?:제\s*)?(\d+)\s*(?:대|회)")
ROUND_RANGE_RE = re.compile(r"(?:제\s*)?(\d+)\s*(?:대|회)\s*[~\-–]\s*제?\s*(\d+)\s*(?:대|회)")
HANGUL_RE = re.compile(r"[가-힣]")
HEX_RE = re.compile(r"^[0-9A-Fa-f]{8,}$")
PRIVATE_USE_RE = re.compile(r"[\ue000-\uf8ff]")
COMPAT_JAMO_RE = re.compile(r"[\u3130-\u318f]")
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
WEIRD_SYMBOL_RE = re.compile(r"[\u1400-\u18ff\u1a00-\u1bff\u2e80-\u2fff\u3200-\u33ff]")
MOJIBAKE_LEADER_RE = re.compile(r"(?:&[A-Za-z]{4,}|o{12,})")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")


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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short_hash(value: str, length: int = 12) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def normalize_text(text: str) -> str:
    text = CONTROL_RE.sub(" ", text or "")
    text = text.replace("\ufeff", " ")
    text = text.replace("\u00a0", " ")
    text = SPACE_RE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def compact_for_dedup(text: str) -> str:
    return re.sub(r"\s+", "", text)


def decode_zip_name(name: str) -> str:
    try:
        return name.encode("cp437").decode("cp949")
    except UnicodeError:
        return name


def decode_pdf_metadata_value(value: str | None) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    candidate = text.strip("<>")
    if HEX_RE.fullmatch(candidate) and len(candidate) % 2 == 0:
        data = bytes.fromhex(candidate)
        for encoding in ("cp949", "utf-16-be", "utf-16-le", "utf-8"):
            try:
                return data.decode(encoding).strip()
            except UnicodeDecodeError:
                continue
    return text


def infer_metadata(file_name: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "language": "ko",
        "country": "KR",
        "source_family": "election_public_documents",
    }
    range_match = ROUND_RANGE_RE.search(file_name)
    if range_match:
        start = int(range_match.group(1))
        end = int(range_match.group(2))
        if start <= end:
            metadata["election_round_start"] = start
            metadata["election_round_end"] = end
            metadata["election_rounds"] = list(range(start, end + 1))
        else:
            metadata["election_round_start"] = start
            metadata["election_round_end"] = end
            metadata["election_rounds"] = [start, end]
    else:
        match = ROUND_RE.search(file_name)
        if match:
            round_value = int(match.group(1))
            metadata["election_round"] = round_value
            metadata["election_round_start"] = round_value
            metadata["election_round_end"] = round_value
            metadata["election_rounds"] = [round_value]

    if "지방선거" in file_name or "지선" in file_name or "전국동시지방선거" in file_name:
        metadata["election_type"] = "local_election"
    elif "대통령" in file_name or "대선" in file_name:
        metadata["election_type"] = "presidential_election"
    elif "국회의원" in file_name or "국회" in file_name:
        metadata["election_type"] = "national_assembly_election"
    else:
        metadata["election_type"] = "unknown"

    if ("당선인" in file_name or "당선자" in file_name) and "공약" in file_name:
        metadata["material_type"] = "winner_pledge_collection"
    elif "개표" in file_name:
        metadata["material_type"] = "vote_count_data"
    elif "정당정책" in file_name or ("정당" in file_name and "공약" in file_name and "후보자" not in file_name):
        metadata["material_type"] = "party_policy_collection"
    elif "정책공약" in file_name or "공약집" in file_name or "공약모음집" in file_name:
        metadata["material_type"] = "candidate_or_party_pledge_collection"
    elif "투표율" in file_name:
        metadata["material_type"] = "turnout_analysis"
    elif "여론조사" in file_name:
        metadata["material_type"] = "election_survey_report"
    elif "총람" in file_name:
        metadata["material_type"] = "election_compendium"
    else:
        metadata["material_type"] = "election_document"
    return metadata


def flat_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "language": metadata.get("language"),
        "country": metadata.get("country"),
        "source_family": metadata.get("source_family"),
        "election_round": metadata.get("election_round"),
        "election_round_start": metadata.get("election_round_start"),
        "election_round_end": metadata.get("election_round_end"),
        "election_rounds": metadata.get("election_rounds"),
        "election_type": metadata.get("election_type"),
        "material_type": metadata.get("material_type"),
    }


def quality_for_text(text: str) -> dict[str, Any]:
    chars = len(text)
    hangul = len(HANGUL_RE.findall(text))
    private_use = len(PRIVATE_USE_RE.findall(text))
    compat_jamo = len(COMPAT_JAMO_RE.findall(text))
    cjk = len(CJK_RE.findall(text))
    weird_symbols = len(WEIRD_SYMBOL_RE.findall(text))
    replacement = text.count("\ufffd")
    return {
        "chars": chars,
        "hangul_ratio": round(hangul / chars, 4) if chars else 0.0,
        "private_use_ratio": round(private_use / chars, 4) if chars else 0.0,
        "compat_jamo_ratio": round(compat_jamo / chars, 4) if chars else 0.0,
        "cjk_ratio": round(cjk / chars, 4) if chars else 0.0,
        "weird_symbol_ratio": round(weird_symbols / chars, 4) if chars else 0.0,
        "replacement_ratio": round(replacement / chars, 4) if chars else 0.0,
        "dedup_key": sha256_text(compact_for_dedup(text)),
        "empty": not bool(text.strip()),
    }


def is_garbled_text(text: str) -> bool:
    quality = quality_for_text(text)
    if quality["chars"] < 20:
        return False
    weird_ratio = (
        quality["private_use_ratio"]
        + quality["compat_jamo_ratio"]
        + quality["cjk_ratio"]
        + quality["weird_symbol_ratio"]
        + quality["replacement_ratio"]
    )
    if weird_ratio > 0.12 and quality["hangul_ratio"] < 0.25:
        return True
    return (
        quality["chars"] >= 50
        and quality["hangul_ratio"] < 0.05
        and weird_ratio > 0.02
        and bool(MOJIBAKE_LEADER_RE.search(text))
    )


class LazyEasyOCR:
    def __init__(self, model_dir: Path, *, gpu: bool, verbose: bool) -> None:
        self.model_dir = model_dir
        self.gpu = gpu
        self.verbose = verbose
        self.reader = None

    def _reader(self):
        if self.reader is None:
            import easyocr

            self.model_dir.mkdir(parents=True, exist_ok=True)
            self.reader = easyocr.Reader(
                ["ko", "en"],
                gpu=self.gpu,
                model_storage_directory=str(self.model_dir),
                user_network_directory=str(self.model_dir / "user_network"),
                verbose=self.verbose,
            )
        return self.reader

    def page_text(self, page: fitz.Page, *, scale: float) -> str:
        reader = self._reader()
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        with tempfile.NamedTemporaryFile(suffix=".png") as fp:
            pix.save(fp.name)
            rows = reader.readtext(fp.name, detail=0, paragraph=True, decoder="greedy")
        return normalize_text("\n".join(str(row) for row in rows if str(row).strip()))


def split_units(text: str) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if len(paragraphs) <= 1:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        paragraphs = []
        current: list[str] = []
        for line in lines:
            current.append(line)
            if len(" ".join(current)) >= 400:
                paragraphs.append(" ".join(current))
                current = []
        if current:
            paragraphs.append(" ".join(current))
    return paragraphs


def chunk_pages(page_rows: list[dict[str, Any]], *, max_chars: int, min_chars: int) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    current: list[str] = []
    start_page: int | None = None
    end_page: int | None = None

    def flush() -> None:
        nonlocal current, start_page, end_page
        text = normalize_text("\n\n".join(current))
        if len(text) >= min_chars:
            chunks.append(
                {
                    "page_start": start_page,
                    "page_end": end_page,
                    "text": text,
                    "chars": len(text),
                    "text_sha256": sha256_text(text),
                }
            )
        current = []
        start_page = None
        end_page = None

    for page in page_rows:
        page_number = int(page["page_number"])
        for unit in split_units(page.get("text") or ""):
            if not unit:
                continue
            if start_page is None:
                start_page = page_number
            if current and len("\n\n".join(current)) + len(unit) + 2 > max_chars:
                flush()
                start_page = page_number
            current.append(unit)
            end_page = page_number
            while current and len(current[-1]) > max_chars:
                oversized = current.pop()
                if current:
                    flush()
                for offset in range(0, len(oversized), max_chars):
                    piece = oversized[offset : offset + max_chars].strip()
                    if len(piece) >= min_chars:
                        chunks.append(
                            {
                                "page_start": page_number,
                                "page_end": page_number,
                                "text": piece,
                                "chars": len(piece),
                                "text_sha256": sha256_text(piece),
                            }
                        )
                start_page = None
                end_page = None
    if current:
        flush()
    return chunks


def write_jsonl(path: Path, rows: list[dict[str, Any]] | Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def process_pdfs(
    *,
    input_dir: Path,
    output_dir: Path,
    max_pdfs: int | None,
    max_pages_per_pdf: int | None,
    chunk_max_chars: int,
    chunk_min_chars: int,
    pdf_glob: str,
    ocr_garbled: bool,
    ocr_model_dir: Path,
    ocr_gpu: bool,
    ocr_scale: float,
    ocr_verbose: bool,
) -> dict[str, Any]:
    documents: list[dict[str, Any]] = []
    pages_out: list[dict[str, Any]] = []
    chunks_out: list[dict[str, Any]] = []
    doc_stats: list[dict[str, Any]] = []
    text_dir = output_dir / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    ocr = LazyEasyOCR(ocr_model_dir, gpu=ocr_gpu, verbose=ocr_verbose) if ocr_garbled else None

    def append_pdf(
        *,
        doc: fitz.Document,
        doc_id: str,
        source_type: str,
        source_path: str,
        source_file_name: str,
        source_sha: str,
        metadata: dict[str, Any],
        extra_fields: dict[str, Any] | None = None,
    ) -> None:
        extra_fields = extra_fields or {}
        page_limit = len(doc) if max_pages_per_pdf is None else min(len(doc), max_pages_per_pdf)
        page_rows: list[dict[str, Any]] = []
        full_text_parts: list[str] = []
        empty_pages = 0
        ocr_pages = 0
        garbled_pages = 0

        for page_index in range(page_limit):
            page = doc[page_index]
            text = normalize_text(page.get_text("text") or "")
            extraction_method = "pymupdf_text"
            garbled = is_garbled_text(text)
            if garbled:
                garbled_pages += 1
            if garbled and ocr is not None:
                ocr_text = ocr.page_text(page, scale=ocr_scale)
                if ocr_text:
                    text = ocr_text
                    extraction_method = "easyocr_fallback"
                    ocr_pages += 1
            if not text:
                empty_pages += 1
            full_text_parts.append(text)
            page_record = {
                "schema_version": "raw_pdf_page_v1",
                "created_at_utc": utc_now(),
                "doc_id": doc_id,
                "page_id": f"{doc_id}:p{page_index + 1:04d}",
                "source_dataset": "election_raw_pdf",
                "source_type": source_type,
                "source_path": source_path,
                "source_file_name": source_file_name,
                "source_sha256": source_sha,
                "page_index": page_index,
                "page_number": page_index + 1,
                "page_count": len(doc),
                "text_extraction_method": extraction_method,
                "text": text,
                "quality": quality_for_text(text),
                **flat_metadata(metadata),
                **extra_fields,
                "metadata": metadata,
            }
            page_rows.append(page_record)
            pages_out.append(page_record)

        full_text = normalize_text("\n\n".join(part for part in full_text_parts if part))
        text_path = text_dir / f"{doc_id}.txt"
        text_path.write_text(full_text + "\n", encoding="utf-8")
        document_record = {
            "schema_version": "raw_pdf_document_v1",
            "created_at_utc": utc_now(),
            "doc_id": doc_id,
            "source_dataset": "election_raw_pdf",
            "source_type": source_type,
            "source_path": source_path,
            "source_file_name": source_file_name,
            "source_sha256": source_sha,
            "page_count": len(doc),
            "pages_extracted": page_limit,
            "empty_pages": empty_pages,
            "garbled_pages_detected": garbled_pages,
            "ocr_pages": ocr_pages,
            "text_path": rel(text_path),
            "text": full_text,
            "quality": quality_for_text(full_text),
            **flat_metadata(metadata),
            **extra_fields,
            "metadata": metadata,
        }
        documents.append(document_record)

        for chunk_index, chunk in enumerate(chunk_pages(page_rows, max_chars=chunk_max_chars, min_chars=chunk_min_chars)):
            chunks_out.append(
                {
                    "schema_version": "raw_pdf_chunk_v1",
                    "created_at_utc": utc_now(),
                    "chunk_id": f"{doc_id}:c{chunk_index:05d}",
                    "doc_id": doc_id,
                    "source_dataset": "election_raw_pdf",
                    "source_type": source_type,
                    "source_path": source_path,
                    "source_file_name": source_file_name,
                    "source_sha256": source_sha,
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "text": chunk["text"],
                    "chars": chunk["chars"],
                    "text_sha256": chunk["text_sha256"],
                    "quality": quality_for_text(chunk["text"]),
                    **flat_metadata(metadata),
                    **extra_fields,
                    "metadata": metadata,
                }
            )

        doc_stats.append(
            {
                "doc_id": doc_id,
                "source_type": source_type,
                "source_path": source_path,
                "source_file_name": source_file_name,
                "page_count": len(doc),
                "pages_extracted": page_limit,
                "empty_pages": empty_pages,
                "garbled_pages_detected": garbled_pages,
                "ocr_pages": ocr_pages,
                "chars": len(full_text),
                "chunks": sum(1 for row in chunks_out if row["doc_id"] == doc_id),
                **flat_metadata(metadata),
                **extra_fields,
                "metadata": metadata,
            }
        )

    pdf_paths = sorted(input_dir.glob(pdf_glob))
    if max_pdfs is not None:
        pdf_paths = pdf_paths[:max_pdfs]

    for pdf_path in pdf_paths:
        source_sha = sha256_file(pdf_path)
        doc_id = f"election_pdf_{short_hash(source_sha)}"
        doc = fitz.open(pdf_path)
        metadata_title = decode_pdf_metadata_value(doc.metadata.get("title") if doc.metadata else "")
        metadata = infer_metadata(f"{pdf_path.name} {metadata_title}")
        append_pdf(
            doc=doc,
            doc_id=doc_id,
            source_type="pdf",
            source_path=rel(pdf_path),
            source_file_name=pdf_path.name,
            source_sha=source_sha,
            metadata=metadata,
        )
        doc.close()

    zip_pdf_count = 0
    if max_pdfs is None:
        for zip_path in sorted(input_dir.glob("*.zip")):
            archive_sha = sha256_file(zip_path)
            with zipfile.ZipFile(zip_path) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    decoded_name = decode_zip_name(info.filename)
                    if not decoded_name.lower().endswith(".pdf"):
                        continue
                    data = zf.read(info)
                    source_sha = sha256_bytes(data)
                    doc_id = f"election_pdf_{short_hash(source_sha)}"
                    doc = fitz.open(stream=data, filetype="pdf")
                    metadata_title = decode_pdf_metadata_value(doc.metadata.get("title") if doc.metadata else "")
                    metadata = infer_metadata(f"{zip_path.name} {decoded_name} {metadata_title}")
                    append_pdf(
                        doc=doc,
                        doc_id=doc_id,
                        source_type="zip_pdf",
                        source_path=rel(zip_path),
                        source_file_name=Path(decoded_name).name,
                        source_sha=source_sha,
                        metadata=metadata,
                        extra_fields={
                            "archive_path": rel(zip_path),
                            "archive_file_name": zip_path.name,
                            "archive_sha256": archive_sha,
                            "zip_member_name": decoded_name,
                        },
                    )
                    doc.close()
                    zip_pdf_count += 1

    document_count = write_jsonl(output_dir / "pdf_documents.jsonl", documents)
    page_count = write_jsonl(output_dir / "pdf_pages.jsonl", pages_out)
    chunk_count = write_jsonl(output_dir / "pdf_chunks.jsonl", chunks_out)
    return {
        "pdf_files": len(pdf_paths) + zip_pdf_count,
        "root_pdf_files": len(pdf_paths),
        "zip_pdf_files": zip_pdf_count,
        "ocr_enabled": ocr_garbled,
        "ocr_pages": sum(row.get("ocr_pages", 0) for row in doc_stats),
        "garbled_pages_detected": sum(row.get("garbled_pages_detected", 0) for row in doc_stats),
        "pdf_documents_jsonl": rel(output_dir / "pdf_documents.jsonl"),
        "pdf_pages_jsonl": rel(output_dir / "pdf_pages.jsonl"),
        "pdf_chunks_jsonl": rel(output_dir / "pdf_chunks.jsonl"),
        "document_records": document_count,
        "page_records": page_count,
        "chunk_records": chunk_count,
        "document_stats": doc_stats,
    }


def cell_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:g}"
    return str(value).strip()


def rows_to_tsv(rows: list[list[str]]) -> str:
    return "\n".join("\t".join(cell.replace("\n", " ") for cell in row) for row in rows)


def process_zip_xlsx(
    *,
    input_dir: Path,
    output_dir: Path,
    max_zip_files: int | None,
    max_xlsx_per_zip: int | None,
) -> dict[str, Any]:
    zip_paths = sorted(input_dir.glob("*.zip"))
    if max_zip_files is not None:
        zip_paths = zip_paths[:max_zip_files]
    sheet_records: list[dict[str, Any]] = []
    archive_stats: list[dict[str, Any]] = []

    for zip_path in zip_paths:
        source_sha = sha256_file(zip_path)
        archive_id = f"election_zip_{short_hash(source_sha)}"
        metadata = infer_metadata(zip_path.name)
        xlsx_count = 0
        sheet_count = 0
        error_count = 0
        extension_counts: Counter[str] = Counter()
        with zipfile.ZipFile(zip_path) as zf:
            members = [info for info in zf.infolist() if not info.is_dir()]
            for info in members:
                decoded_name = decode_zip_name(info.filename)
                extension_counts[Path(decoded_name).suffix.lower() or "<none>"] += 1
            xlsx_members = [
                info
                for info in members
                if decode_zip_name(info.filename).lower().endswith(".xlsx")
                and not Path(decode_zip_name(info.filename)).name.startswith("~$")
            ]
            if max_xlsx_per_zip is not None:
                xlsx_members = xlsx_members[:max_xlsx_per_zip]
            for info in xlsx_members:
                xlsx_count += 1
                decoded_name = decode_zip_name(info.filename)
                try:
                    data = zf.read(info)
                    workbook = load_workbook(BytesIO(data), read_only=True, data_only=True)
                    for sheet_name in workbook.sheetnames:
                        ws = workbook[sheet_name]
                        rows: list[list[str]] = []
                        for row in ws.iter_rows(values_only=True):
                            values = [cell_to_text(cell) for cell in row]
                            while values and not values[-1]:
                                values.pop()
                            if any(values):
                                rows.append(values)
                        if not rows:
                            continue
                        table_text = rows_to_tsv(rows)
                        sheet_records.append(
                            {
                                "schema_version": "raw_xlsx_sheet_v1",
                                "created_at_utc": utc_now(),
                                "archive_id": archive_id,
                                "sheet_id": f"{archive_id}:{short_hash(decoded_name + ':' + sheet_name)}",
                                "source_dataset": "election_raw_pdf",
                                "source_type": "zip_xlsx",
                                "archive_path": rel(zip_path),
                                "archive_file_name": zip_path.name,
                                "archive_sha256": source_sha,
                                "zip_member_name": decoded_name,
                                "sheet_name": sheet_name,
                                "row_count": len(rows),
                                "max_columns": max(len(row) for row in rows),
                                "text": table_text,
                                "quality": quality_for_text(table_text),
                                **flat_metadata(metadata),
                                "metadata": metadata,
                            }
                        )
                        sheet_count += 1
                    workbook.close()
                except Exception as exc:  # noqa: BLE001
                    error_count += 1
                    sheet_records.append(
                        {
                            "schema_version": "raw_xlsx_error_v1",
                            "created_at_utc": utc_now(),
                            "archive_id": archive_id,
                            "source_dataset": "election_raw_pdf",
                            "source_type": "zip_xlsx",
                            "archive_path": rel(zip_path),
                            "archive_file_name": zip_path.name,
                            "archive_sha256": source_sha,
                            "zip_member_name": decoded_name,
                            "error": f"{type(exc).__name__}: {exc}",
                            **flat_metadata(metadata),
                            "metadata": metadata,
                        }
                    )
        archive_stats.append(
            {
                "archive_id": archive_id,
                "archive_file_name": zip_path.name,
                "xlsx_files": xlsx_count,
                "sheet_records": sheet_count,
                "errors": error_count,
                "extension_counts": dict(sorted(extension_counts.items())),
                **flat_metadata(metadata),
                "metadata": metadata,
            }
        )

    xlsx_records = write_jsonl(output_dir / "xlsx_sheets.jsonl", sheet_records)
    return {
        "zip_files": len(zip_paths),
        "xlsx_sheets_jsonl": rel(output_dir / "xlsx_sheets.jsonl"),
        "xlsx_sheet_records": xlsx_records,
        "archive_stats": archive_stats,
    }


def write_readme(output_dir: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# Election Raw PDF Extraction",
        "",
        f"Created: `{manifest['created_at_utc']}`",
        "",
        "Files:",
        "",
        "- `pdf_documents.jsonl`: one record per PDF document with full extracted text.",
        "- `pdf_pages.jsonl`: one record per PDF page.",
        "- `pdf_chunks.jsonl`: training/RAG-friendly text chunks with page ranges.",
        "- `xlsx_sheets.jsonl`: one record per XLSX sheet inside companion ZIP archives.",
        "- `text/`: full text export per PDF document.",
        "- `manifest.json`: extraction summary and source stats.",
        "- `document_summary.csv`: compact PDF-level summary table.",
        "- `archive_summary.csv`: compact ZIP/XLSX-level summary table.",
        "",
        "Notes:",
        "",
        (
            "- PDF extraction uses PyMuPDF text layers plus EasyOCR fallback for detected broken CID/font pages."
            if manifest.get("ocr_garbled")
            else "- PDF extraction uses text layers through PyMuPDF; no OCR was applied."
        ),
        "- XLSX ZIP entry names may include legacy CP949 names and are decoded heuristically.",
        "- This is extracted raw material; downstream cleaning should remove boilerplate, deduplicate, and enforce PII/sentinel output policy.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_csvs(output_dir: Path, manifest: dict[str, Any]) -> None:
    document_fields = [
        "source_file_name",
        "page_count",
        "pages_extracted",
        "empty_pages",
        "chars",
        "chunks",
        "election_round",
        "election_round_start",
        "election_round_end",
        "election_type",
        "material_type",
    ]
    with (output_dir / "document_summary.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=document_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(manifest["pdf_summary"]["document_stats"])

    archive_fields = [
        "archive_file_name",
        "xlsx_files",
        "sheet_records",
        "errors",
        "election_round",
        "election_round_start",
        "election_round_end",
        "election_type",
        "material_type",
    ]
    with (output_dir / "archive_summary.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=archive_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(manifest["xlsx_summary"]["archive_stats"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--pdf-glob", default="*.pdf")
    parser.add_argument("--max-pdfs", type=int, default=None)
    parser.add_argument("--max-pages-per-pdf", type=int, default=None)
    parser.add_argument("--max-zip-files", type=int, default=None)
    parser.add_argument("--max-xlsx-per-zip", type=int, default=None)
    parser.add_argument("--skip-xlsx", action="store_true")
    parser.add_argument("--ocr-garbled", action="store_true")
    parser.add_argument("--ocr-model-dir", type=Path, default=PROJECT / "data/cache/easyocr")
    parser.add_argument("--ocr-cpu", action="store_true")
    parser.add_argument("--ocr-scale", type=float, default=2.0)
    parser.add_argument("--ocr-verbose", action="store_true")
    parser.add_argument("--chunk-max-chars", type=int, default=2400)
    parser.add_argument("--chunk-min-chars", type=int, default=120)
    args = parser.parse_args()

    output_dir = args.output_dir or DEFAULT_OUTPUT_ROOT / f"election_raw_pdf_{timestamp()}"
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()

    pdf_summary = process_pdfs(
        input_dir=args.input_dir,
        output_dir=output_dir,
        max_pdfs=args.max_pdfs,
        max_pages_per_pdf=args.max_pages_per_pdf,
        chunk_max_chars=args.chunk_max_chars,
        chunk_min_chars=args.chunk_min_chars,
        pdf_glob=args.pdf_glob,
        ocr_garbled=args.ocr_garbled,
        ocr_model_dir=args.ocr_model_dir,
        ocr_gpu=not args.ocr_cpu,
        ocr_scale=args.ocr_scale,
        ocr_verbose=args.ocr_verbose,
    )
    if args.skip_xlsx:
        xlsx_summary = {
            "zip_files": 0,
            "xlsx_sheet_records": 0,
            "archive_stats": [],
            "skipped": True,
        }
    else:
        xlsx_summary = process_zip_xlsx(
            input_dir=args.input_dir,
            output_dir=output_dir,
            max_zip_files=args.max_zip_files,
            max_xlsx_per_zip=args.max_xlsx_per_zip,
        )

    material_counter = Counter()
    election_counter = Counter()
    for item in pdf_summary["document_stats"]:
        material_counter[item["metadata"].get("material_type", "unknown")] += 1
        election_counter[item["metadata"].get("election_type", "unknown")] += 1

    manifest = {
        "schema_version": "election_raw_pdf_extraction_manifest_v1",
        "created_at_utc": started_at,
        "ended_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "input_dir": rel(args.input_dir),
        "output_dir": rel(output_dir),
        "max_pdfs": args.max_pdfs,
        "max_pages_per_pdf": args.max_pages_per_pdf,
        "max_zip_files": args.max_zip_files,
        "max_xlsx_per_zip": args.max_xlsx_per_zip,
        "pdf_glob": args.pdf_glob,
        "ocr_garbled": args.ocr_garbled,
        "ocr_model_dir": rel(args.ocr_model_dir),
        "ocr_gpu": not args.ocr_cpu,
        "ocr_scale": args.ocr_scale,
        "chunk_max_chars": args.chunk_max_chars,
        "chunk_min_chars": args.chunk_min_chars,
        "pdf_summary": pdf_summary,
        "xlsx_summary": xlsx_summary,
        "material_type_counts": dict(material_counter),
        "election_type_counts": dict(election_counter),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary_csvs(output_dir, manifest)
    write_readme(output_dir, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
