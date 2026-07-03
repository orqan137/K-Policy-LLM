#!/usr/bin/env python3
"""Stage newly added Korean sources for v0.0.8 pretraining."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from openpyxl import load_workbook


PROJECT = Path("/DATA/castle/projects/make_llm")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_RE.sub(" ", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def safety_flags(text: str) -> list[str]:
    flags = []
    if "\ufffd" in text:
        flags.append("replacement_char")
    if EMAIL_RE.search(text):
        flags.append("email_pattern")
    if RRN_RE.search(text):
        flags.append("rrn_pattern")
    return flags


def read_zip_member(zf: zipfile.ZipFile, zip_path: Path, member: str) -> bytes:
    try:
        return zf.read(member)
    except NotImplementedError:
        completed = subprocess.run(
            ["unzip", "-p", str(zip_path), member],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return completed.stdout


def json_from_zip_member(zf: zipfile.ZipFile, zip_path: Path, member: str) -> Any:
    data = read_zip_member(zf, zip_path, member)
    return json.loads(data.decode("utf-8", errors="replace"))


def iter_zip_json_members(zip_path: Path) -> Iterator[tuple[str, Any]]:
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if member.endswith("/") or not member.lower().endswith((".json", ".txt")):
                continue
            yield member, json_from_zip_member(zf, zip_path, member)


def write_record(
    fp,
    *,
    split: str,
    source_dataset: str,
    source_type: str,
    source_path: Path,
    record_id: str,
    text: str,
    metadata: dict[str, Any] | None = None,
    min_chars: int,
    counts: Counter,
    source_counts: dict[str, Counter],
) -> None:
    counts["records_seen"] += 1
    source_counts[source_dataset]["records_seen"] += 1
    text = clean_text(text)
    if len(text) < min_chars:
        counts["drop:too_short"] += 1
        source_counts[source_dataset]["drop:too_short"] += 1
        return
    flags = safety_flags(text)
    if flags:
        counts["drop:safety_flag"] += 1
        source_counts[source_dataset]["drop:safety_flag"] += 1
        for flag in flags:
            counts[f"drop:safety_flag:{flag}"] += 1
            source_counts[source_dataset][f"drop:safety_flag:{flag}"] += 1
        return
    row = {
        "record_id": record_id,
        "source_dataset": source_dataset,
        "source_type": source_type,
        "assigned_split": split,
        "text": text,
        "metadata": {
            "source_path": rel(source_path),
            "language": "ko",
            "license_status": "license_review_required",
            **(metadata or {}),
        },
    }
    fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts[f"pretrain_{split}"] += 1
    source_counts[source_dataset][f"pretrain_{split}"] += 1
    counts[f"chars_{split}"] += len(text)
    source_counts[source_dataset][f"chars_{split}"] += len(text)


def iter_expert_documents(zip_path: Path) -> Iterator[tuple[str, str, dict[str, Any]]]:
    for member, obj in iter_zip_json_members(zip_path):
        rows = obj.get("data") if isinstance(obj, dict) else None
        if not isinstance(rows, list):
            continue
        docs: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            text = str(row.get("text") or "").strip()
            if not text:
                continue
            doc_id = str(row.get("doc_id") or row.get("reg_no") or f"{member}:{len(order)}")
            if doc_id not in docs:
                docs[doc_id] = {"texts": [], "meta": row}
                order.append(doc_id)
            docs[doc_id]["texts"].append(text)
        for doc_id in order:
            meta_row = docs[doc_id]["meta"]
            title = str(meta_row.get("title") or "").strip()
            body = "\n".join(docs[doc_id]["texts"])
            if title:
                text = f"{title}\n{body}"
            else:
                text = body
            metadata = {
                "zip_member": member,
                "doc_type": meta_row.get("doc_type"),
                "title": title,
                "date": meta_row.get("date"),
                "source_name": meta_row.get("issued_by"),
            }
            yield doc_id, text, metadata


def iter_topic_dialog_texts(root: Path, split: str) -> Iterator[tuple[str, Path, str]]:
    split_dir = "1.Training" if split == "train" else "2.Validation"
    source_dir = root / "01.데이터" / split_dir / "원천데이터"
    for zip_path in sorted(source_dir.glob("*.zip")):
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                if member.endswith("/"):
                    continue
                data = read_zip_member(zf, zip_path, member)
                text = data.decode("utf-8", errors="replace")
                yield f"{zip_path.name}:{member}", zip_path, text


def iter_civil_consulting_texts(root: Path, split: str) -> Iterator[tuple[str, Path, str, dict[str, Any]]]:
    split_dir = "Training" if split == "train" else "Validation"
    source_dir = root / "3.개방데이터" / "1.데이터" / split_dir / "01.원천데이터"
    for zip_path in sorted(source_dir.glob("*.zip")):
        for member, obj in iter_zip_json_members(zip_path):
            if not isinstance(obj, list):
                continue
            for index, row in enumerate(obj):
                if not isinstance(row, dict):
                    continue
                text = str(row.get("consulting_content") or "")
                record_id = str(row.get("source_id") or f"{member}:{index}")
                metadata = {
                    "zip_member": member,
                    "source": row.get("source"),
                    "consulting_date": row.get("consulting_date"),
                    "consulting_category": row.get("consulting_category"),
                }
                yield record_id, zip_path, text, metadata


def iter_xlsx_dialog_texts(root: Path) -> Iterator[tuple[str, Path, str, dict[str, Any]]]:
    zip_path = root / "01_dialog" / "한국어대화_new_260226.zip"
    if not zip_path.exists():
        return
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if member.endswith("/") or not member.lower().endswith(".xlsx"):
                continue
            data = read_zip_member(zf, zip_path, member)
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=True) as tmp:
                tmp.write(data)
                tmp.flush()
                workbook = load_workbook(tmp.name, read_only=True, data_only=True)
                sheet = workbook.active
                header = None
                buffer: list[str] = []
                chunk_index = 0
                domain = None
                category = None
                for row in sheet.iter_rows(values_only=True):
                    if header is None:
                        header = [str(value) if value is not None else "" for value in row]
                        continue
                    values = dict(zip(header, row))
                    speaker = values.get("SPEAKER")
                    sentence = values.get("SENTENCE")
                    if sentence is None:
                        continue
                    domain = domain or values.get("DOMAIN")
                    category = category or values.get("CATEGORY")
                    line = f"{speaker}: {sentence}" if speaker else str(sentence)
                    buffer.append(line)
                    if len(buffer) >= 80:
                        text = "\n".join(buffer)
                        yield f"{member}:chunk:{chunk_index}", zip_path, text, {
                            "zip_member": member,
                            "domain": domain,
                            "category": category,
                        }
                        buffer = []
                        chunk_index += 1
                if buffer:
                    text = "\n".join(buffer)
                    yield f"{member}:chunk:{chunk_index}", zip_path, text, {
                        "zip_member": member,
                        "domain": domain,
                        "category": category,
                    }
                workbook.close()


def stage_split(args: argparse.Namespace, output_file: Path, split: str, counts: Counter, source_counts: dict[str, Counter]) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as fp:
        expert_zip = PROJECT / ("data/Training/[원천]전문분야_train.zip" if split == "train" else "data/Validation/[원천]전문분야_valid.zip")
        if expert_zip.exists():
            for doc_id, text, metadata in iter_expert_documents(expert_zip):
                write_record(
                    fp,
                    split=split,
                    source_dataset="added_korean_expert",
                    source_type="expert_domain_source",
                    source_path=expert_zip,
                    record_id=f"expert:{split}:{doc_id}",
                    text=text,
                    metadata=metadata,
                    min_chars=args.min_chars,
                    counts=counts,
                    source_counts=source_counts,
                )

        dialog_root = PROJECT / "data/020.주제별 텍스트 일상 대화 데이터"
        if dialog_root.exists():
            for record_id, source_path, text in iter_topic_dialog_texts(dialog_root, split):
                write_record(
                    fp,
                    split=split,
                    source_dataset="added_korean_topic_dialog",
                    source_type="topic_dialog_source",
                    source_path=source_path,
                    record_id=f"topic_dialog:{split}:{record_id}",
                    text=text,
                    metadata={"dialog_source": source_path.name},
                    min_chars=args.min_chars,
                    counts=counts,
                    source_counts=source_counts,
                )

        civil_root = PROJECT / "data/24.공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터"
        if civil_root.exists():
            for record_id, source_path, text, metadata in iter_civil_consulting_texts(civil_root, split):
                write_record(
                    fp,
                    split=split,
                    source_dataset="added_korean_civil_consulting",
                    source_type="civil_consulting_source",
                    source_path=source_path,
                    record_id=f"civil:{split}:{record_id}",
                    text=text,
                    metadata=metadata,
                    min_chars=args.min_chars,
                    counts=counts,
                    source_counts=source_counts,
                )

        if split == "train":
            xlsx_root = PROJECT / "data/08.한국어대화"
            if xlsx_root.exists():
                for record_id, source_path, text, metadata in iter_xlsx_dialog_texts(xlsx_root):
                    write_record(
                        fp,
                        split=split,
                        source_dataset="added_korean_xlsx_dialog",
                        source_type="xlsx_dialog_source",
                        source_path=source_path,
                        record_id=f"xlsx_dialog:{record_id}",
                        text=text,
                        metadata=metadata,
                        min_chars=args.min_chars,
                        counts=counts,
                        source_counts=source_counts,
                    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--min-chars", type=int, default=100)
    args = parser.parse_args()

    output_dir = args.output_dir or PROJECT / "data/02_clean/added_korean_v0_0_8" / f"full_{stamp()}"
    counts: Counter = Counter()
    source_counts: dict[str, Counter] = defaultdict(Counter)

    stage_split(args, output_dir / "pretrain/train.jsonl", "train", counts, source_counts)
    stage_split(args, output_dir / "pretrain/val.jsonl", "val", counts, source_counts)

    manifest = {
        "created_at_utc": utc_now(),
        "output_dir": rel(output_dir),
        "script": rel(Path(__file__)),
        "min_chars": args.min_chars,
        "counts": dict(counts),
        "source_counts": {key: dict(value) for key, value in source_counts.items()},
        "pretrain_train": str(output_dir / "pretrain/train.jsonl"),
        "pretrain_val": str(output_dir / "pretrain/val.jsonl"),
        "policy": {
            "pretrain_included": [
                "Training/[원천]전문분야_train.zip",
                "020 source train/validation zip files",
                "24 civil consulting source train/validation zip files",
                "08 xlsx dialog train zip",
            ],
            "pretrain_excluded": [
                "expert label zip files",
                "020 label zip files",
                "24 QA/summary/classification label zip files",
            ],
            "reason": "Label files are held for post-training candidates or duplicate source text; pretraining uses source text only.",
        },
        "validation_status": "created_not_yet_validated",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    latest = output_dir.parent / "latest"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(output_dir.name)
    print(json.dumps({"output_dir": rel(output_dir), "counts": dict(counts)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
