#!/usr/bin/env python3
"""Build clean_record_v1 JSONL from extracted raw datasets."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit


PROJECT = Path("/DATA/castle/projects/make_llm")
EXTRACTED_ROOT = PROJECT / "data/01_extracted"
DEFAULT_OUTPUT_DIR = PROJECT / "data/02_clean/clean_records/test_v1"
SHA256_FILE_CACHE: dict[str, tuple[int, int, str]] = {}

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
HTML_TAG_RE = re.compile(r"<[^>\n]{1,200}>")
SPACE_RE = re.compile(r"[ \t\r\f\v]+")
NEWLINE_RE = re.compile(r"\n{3,}")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
RRN_RE = re.compile(r"\b\d{6}[- ]?[1-4]\d{6}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:01[016789]|02|0[3-6]\d)[- .]?\d{3,4}[- .]?\d{4}(?!\d)")
URL_RE = re.compile(r"https?://[^\s)>\"]+")
LONG_REPEAT_RE = re.compile(r"([ㅋㅎㅠㅜ!?])\1{3,}")
HANGUL_RE = re.compile(r"[가-힣]")
DATE_DIGIT_RE = re.compile(r"(\d{4})\D?(\d{1,2})\D?(\d{1,2})")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def sha256_file(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    stat = path.stat()
    cache_key = str(path)
    cached = SHA256_FILE_CACHE.get(cache_key)
    if cached and cached[:2] == (stat.st_size, stat.st_mtime_ns):
        return cached[2]
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    SHA256_FILE_CACHE[cache_key] = (stat.st_size, stat.st_mtime_ns, value)
    return value


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_short(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def selection_key(value: str, seed: int, mode: str) -> str:
    if mode == "hash":
        return hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest()
    return value


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def normalize_date(value: Any) -> str | None:
    text = str(value or "")
    match = DATE_DIGIT_RE.search(text)
    if not match:
        return None
    year, month, day = match.groups()
    return f"{int(year):04d}{int(month):02d}{int(day):02d}"


def assembly_split_group(date_value: Any, fallback: str) -> str:
    normalized = normalize_date(date_value)
    return f"assembly_date:{normalized}" if normalized else f"assembly_unknown:{stable_short(fallback)}"


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def clean_text(text: str, *, web: bool = False) -> tuple[str, list[str]]:
    flags: list[str] = []
    text = html.unescape(text or "")
    if "\x00" in text:
        flags.append("nul_removed")
    text = CONTROL_RE.sub(" ", text)
    if HTML_TAG_RE.search(text):
        flags.append("html_tag_removed")
        text = HTML_TAG_RE.sub(" ", text)
    if web:
        text = LONG_REPEAT_RE.sub(r"\1\1\1", text)
        text = re.sub(r"\b(?:동영상\s*로딩중|관련기사|무단전재|재배포\s*금지)\b", " ", text)
    text = text.replace("(이메일)", "<|email|>")
    text = text.replace("(이름)", "<|person|>")
    text = EMAIL_RE.sub("<|email|>", text)
    text = RRN_RE.sub("<|rrn|>", text)
    text = PHONE_RE.sub("<|phone|>", text)
    text = URL_RE.sub("<|url|>", text)
    text = SPACE_RE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = NEWLINE_RE.sub("\n\n", text)
    return text.strip(), flags


def canonical_url(url: str | None) -> str | None:
    if not url:
        return None
    parsed = urlsplit(url.strip())
    if not parsed.scheme or not parsed.netloc:
        return url.strip()
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, parsed.query, ""))


def quality_for(text: str, flags: list[str], *, min_chars: int) -> dict[str, Any]:
    chars = len(text)
    hangul = len(HANGUL_RE.findall(text))
    quality_flags = list(flags)
    risk_flags: list[str] = []
    if chars < min_chars:
        quality_flags.append("too_short")
    if chars and hangul / chars < 0.2:
        quality_flags.append("low_hangul_ratio")
    if "<|rrn|>" in text or "<|phone|>" in text or "<|email|>" in text:
        risk_flags.append("personal_info_masked")
    if "<|url|>" in text:
        risk_flags.append("url_masked")
    decision = "approve"
    if "too_short" in quality_flags or "low_hangul_ratio" in quality_flags:
        decision = "reject"
    return {
        "chars": chars,
        "hangul_ratio": round(hangul / chars, 4) if chars else 0.0,
        "quality_flags": quality_flags,
        "risk_flags": risk_flags,
        "pii_masked": bool({"personal_info_masked", "url_masked"} & set(risk_flags)),
        "dedup_key": sha256_text(re.sub(r"\s+", "", text)),
        "decision": decision,
    }


def base_record(
    *,
    record_id: str,
    doc_id: str,
    source_dataset: str,
    source_type: str,
    unit_type: str,
    original_split: str,
    source_path: Path,
    paired_source_path: Path | None,
    paired_label_path: Path | None,
    text: str,
    text_parts: list[dict[str, str]],
    metadata: dict[str, Any],
    task_fields: dict[str, Any],
    split_group_id: str,
    eligible_sft: bool,
    min_chars: int,
    web: bool = False,
) -> dict[str, Any]:
    text, flags = clean_text(text, web=web)
    normalized_parts = []
    for part in text_parts:
        if not part.get("text"):
            continue
        part_text = clean_text(part.get("text", ""), web=web)[0]
        name = part["name"]
        normalized_parts.append(
            {
                "name": name,
                "role": part.get("role", name),
                "source_field": part.get("source_field", name),
                "text": part_text,
                "chars": len(part_text),
                "include_in_pretrain": bool(part.get("include_in_pretrain", name not in {"question", "answer", "summary_q", "summary_a"})),
                "include_in_sft": bool(part.get("include_in_sft", True)),
                "generated": bool(part.get("generated", False)),
            }
        )
    quality = quality_for(text, flags, min_chars=min_chars)
    source_sha = sha256_file(paired_source_path if paired_source_path else source_path)
    label_sha = sha256_file(paired_label_path if paired_label_path and paired_label_path != source_path else None)
    composite = sha256_text("|".join(v for v in (source_sha, label_sha, quality["dedup_key"]) if v))
    return {
        "schema_version": "clean_record_v1",
        "parser_version": "build_clean_records_v1",
        "created_at_utc": utc_now(),
        "record_id": record_id,
        "doc_id": doc_id,
        "text_role": "pretrain_source_mixed",
        "source_dataset": source_dataset,
        "source_type": source_type,
        "unit_type": unit_type,
        "original_split": original_split,
        "source_path": rel(source_path),
        "paired_source_path": rel(paired_source_path),
        "paired_label_path": rel(paired_label_path),
        "raw_hash": {
            "source_sha256": source_sha,
            "label_sha256": label_sha,
            "composite_sha256": composite,
        },
        "text_sha256": sha256_text(text),
        "text": text,
        "text_parts": normalized_parts,
        "metadata": metadata,
        "task_fields": task_fields,
        "quality": quality,
        "routing": {
            "split_version": "make_llm_split_v1",
            "split_group_id": split_group_id,
            "assigned_split": None,
            "decision": quality["decision"],
            "eligible_tokenizer": quality["decision"] == "approve",
            "eligible_pretrain": quality["decision"] == "approve",
            "eligible_sft": bool(eligible_sft and quality["decision"] == "approve"),
            "eligible_dpo": False,
            "eligible_eval": False,
            "reject_reason": ",".join(quality["quality_flags"]) if quality["decision"] == "reject" else None,
        },
    }


def index_by_stem(root: Path, suffix: str) -> dict[str, Path]:
    return {path.stem: path for path in root.rglob(f"*{suffix}")}


def iter_022(split: str, max_records: int | None, min_chars: int, seed: int, selection_mode: str) -> Iterator[dict[str, Any]]:
    label_root = EXTRACTED_ROOT / "022" / split / "label"
    source_index = index_by_stem(EXTRACTED_ROOT / "022" / split / "source", ".txt")
    count = 0
    label_paths = [
        path
        for path in label_root.rglob("*.json")
        if not path.name.startswith(".") and "extraction_complete" not in path.name
    ]
    for label_path in sorted(label_paths, key=lambda path: selection_key(str(path), seed, selection_mode)):
        if max_records is not None and count >= max_records:
            break
        item = load_json(label_path)
        source_path = source_index.get(label_path.stem)
        source_text = source_path.read_text(encoding="utf-8", errors="replace") if source_path else item.get("paragraph", "")
        bill_id = str(item.get("bill_id") or label_path.stem)
        unit_id = str(item.get("id") or label_path.stem)
        metadata = {
            key: item.get(key)
            for key in (
                "id",
                "bill_id",
                "title",
                "committee",
                "field",
                "enactment",
                "amendment",
                "session",
                "date",
                "proposer",
                "advisor",
                "disposal",
                "terminology",
            )
        }
        metadata["file_stem"] = label_path.stem
        task_fields = {
            "task_type": "summarization",
            "source_text": source_text,
            "extractive_summary": item.get("ext_summary"),
            "generative_summary": item.get("gen_summary"),
            "terminology": item.get("terminology"),
        }
        yield base_record(
            record_id=f"022:bill_review:{stable_short(bill_id)}:{stable_short(unit_id)}",
            doc_id=f"022:bill:{stable_short(bill_id)}",
            source_dataset="022",
            source_type="bill_review",
            unit_type="bill_review_segment",
            original_split=split,
            source_path=label_path,
            paired_source_path=source_path,
            paired_label_path=label_path,
            text=source_text,
            text_parts=[{"name": "source_text", "text": source_text, "source_field": "source_txt_or_paragraph", "include_in_pretrain": True}],
            metadata=metadata,
            task_fields=task_fields,
            split_group_id=f"022:{bill_id}",
            eligible_sft=bool(item.get("gen_summary") or item.get("ext_summary")),
            min_chars=min_chars,
        )
        count += 1


def iter_023(split: str, max_records: int | None, min_chars: int, seed: int, selection_mode: str) -> Iterator[dict[str, Any]]:
    label_root = EXTRACTED_ROOT / "023" / split / "label"
    source_index = {path.stem.replace("SRC_", "", 1): path for path in (EXTRACTED_ROOT / "023" / split / "source").rglob("*.xlsx")}
    count = 0
    label_paths = [
        path
        for path in label_root.rglob("*.json")
        if not path.name.startswith(".") and "extraction_complete" not in path.name
    ]
    for label_path in sorted(label_paths, key=lambda path: selection_key(str(path), seed, selection_mode)):
        if max_records is not None and count >= max_records:
            break
        item = load_json(label_path)
        source_key = label_path.stem.replace("LAB_", "", 1)
        source_path = source_index.get(source_key)
        question = item.get("question") if isinstance(item.get("question"), dict) else {}
        answer = item.get("answer") if isinstance(item.get("answer"), dict) else {}
        summary = item.get("context_summary") if isinstance(item.get("context_summary"), dict) else {}
        context = item.get("context") or ""
        question_text = question.get("comment") or ""
        answer_text = answer.get("comment") or ""
        text_parts = [
            {"name": "context", "text": context, "source_field": "context", "include_in_pretrain": True},
            {"name": "question", "text": question_text, "source_field": "question.comment", "include_in_pretrain": False},
            {"name": "answer", "text": answer_text, "source_field": "answer.comment", "include_in_pretrain": False},
        ]
        text = "\n\n".join(part["text"] for part in text_parts if part["text"])
        conference = str(item.get("conference_number") or item.get("id") or label_path.stem)
        unit_id = str(item.get("question_number") or source_key)
        metadata = {
            key: item.get(key)
            for key in (
                "filename",
                "original",
                "id",
                "date",
                "conference_number",
                "meeting_name",
                "generation_number",
                "committee_name",
                "meeting_number",
                "session_number",
                "agenda",
                "law",
                "qna_type",
                "questioner_name",
                "questioner_affiliation",
                "questioner_position",
                "answerer_name",
                "answerer_affiliation",
                "answerer_position",
            )
        }
        metadata["source_turns_present"] = source_path is not None
        metadata["source_turn_count"] = None
        task_fields = {
            "task_type": "qa",
            "context": context,
            "context_learn": item.get("context_learn"),
            "question": {
                "speaker": item.get("questioner_name"),
                "affiliation": item.get("questioner_affiliation"),
                "position": item.get("questioner_position"),
                "text": question_text,
                "keyword": question.get("keyword"),
            },
            "answer": {
                "speaker": item.get("answerer_name"),
                "affiliation": item.get("answerer_affiliation"),
                "position": item.get("answerer_position"),
                "text": answer_text,
                "keyword": answer.get("keyword"),
            },
            "summary_q": summary.get("summary_q"),
            "summary_a": summary.get("summary_a"),
            "generated_summary": bool(summary),
        }
        yield base_record(
            record_id=f"023:assembly_qa:{stable_short(conference)}:{stable_short(unit_id)}",
            doc_id=f"023:assembly_meeting:{stable_short(conference)}",
            source_dataset="023",
            source_type="assembly_qa",
            unit_type="qa_pair",
            original_split=split,
            source_path=label_path,
            paired_source_path=source_path,
            paired_label_path=label_path,
            text=text,
            text_parts=text_parts,
            metadata=metadata,
            task_fields=task_fields,
        split_group_id=assembly_split_group(item.get("date"), conference),
            eligible_sft=bool(question_text and answer_text),
            min_chars=min_chars,
        )
        count += 1


def iter_030(split: str, max_records: int | None, min_chars: int, seed: int, selection_mode: str) -> Iterator[dict[str, Any]]:
    source_root = EXTRACTED_ROOT / "030" / split / "source"
    count = 0
    source_paths = [
        path
        for path in source_root.rglob("*.json")
        if not path.name.startswith(".") and "extraction_complete" not in path.name
    ]
    for source_path in sorted(source_paths, key=lambda path: selection_key(str(path), seed, selection_mode)):
        item = load_json(source_path)
        sjml = item.get("SJML") if isinstance(item.get("SJML"), dict) else {}
        header = sjml.get("header") if isinstance(sjml.get("header"), dict) else {}
        source_file = str(header.get("source_file") or source_path.stem)
        articles = list(enumerate(sjml.get("text") or []))
        articles = sorted(articles, key=lambda pair: selection_key(f"{source_path}:{pair[0]}", seed, selection_mode))
        for idx, article in articles:
            if max_records is not None and count >= max_records:
                return
            if not isinstance(article, dict):
                continue
            url = canonical_url(article.get("url"))
            unit_id = stable_short(url or f"{source_file}:{idx}")
            parts = [
                str(article.get("title") or ""),
                str(article.get("subtitle") or ""),
                str(article.get("content") or ""),
            ]
            text = "\n\n".join(part for part in parts if part)
            metadata = {
                "identifier": header.get("identifier"),
                "category": header.get("category"),
                "type": header.get("type"),
                "source_file": source_file,
                "board": article.get("board"),
                "writer": article.get("writer"),
                "write_date": article.get("write_date"),
                "url": url,
                "source_site": article.get("source_site"),
                "text_index": idx,
            }
            yield base_record(
                record_id=f"030:web_article:{stable_short(source_file)}:{unit_id}",
                doc_id=f"030:web_article:{unit_id}",
                source_dataset="030",
                source_type="general_korean_web",
                unit_type="web_article",
                original_split=split,
                source_path=source_path,
                paired_source_path=source_path,
                paired_label_path=None,
                text=text,
                text_parts=[
                    {"name": "title", "text": parts[0], "include_in_pretrain": True},
                    {"name": "subtitle", "text": parts[1], "include_in_pretrain": True},
                    {"name": "content", "text": parts[2], "include_in_pretrain": True},
                ],
                metadata=metadata,
                task_fields={"task_type": "pretrain"},
                split_group_id=f"030:{url or source_file + ':' + str(idx)}",
                eligible_sft=False,
                min_chars=min_chars,
                web=True,
            )
            count += 1


def iter_nikl_newspaper(_split: str, max_records: int | None, min_chars: int, seed: int, selection_mode: str) -> Iterator[dict[str, Any]]:
    root = EXTRACTED_ROOT / "nikl_newspaper"
    count = 0
    paths = [path for path in root.rglob("*.json") if not path.name.startswith(".") and "extraction_complete" not in path.name]
    for source_path in sorted(paths, key=lambda path: selection_key(str(path), seed, selection_mode)):
        item = load_json(source_path)
        for doc_idx, doc in enumerate(item.get("document") or []):
            if max_records is not None and count >= max_records:
                return
            if not isinstance(doc, dict):
                continue
            metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
            paragraphs = [
                str(paragraph.get("form") or "")
                for paragraph in doc.get("paragraph") or []
                if isinstance(paragraph, dict) and paragraph.get("form")
            ]
            title = str(metadata.get("title") or "")
            text = "\n".join([part for part in [title, *paragraphs] if part])
            if not text:
                continue
            doc_id_raw = str(doc.get("id") or f"{source_path.stem}:{doc_idx}")
            yield base_record(
                record_id=f"nikl_newspaper:article:{stable_short(doc_id_raw)}",
                doc_id=f"nikl_newspaper:article:{stable_short(doc_id_raw)}",
                source_dataset="nikl_newspaper",
                source_type="news_article",
                unit_type="news_article",
                original_split="raw",
                source_path=source_path,
                paired_source_path=source_path,
                paired_label_path=None,
                text=text,
                text_parts=[
                    {"name": "title", "text": title, "include_in_pretrain": True},
                    {"name": "paragraph", "text": "\n".join(paragraphs), "source_field": "document.paragraph.form", "include_in_pretrain": True},
                ],
                metadata={
                    "top_id": item.get("id"),
                    "doc_id": doc.get("id"),
                    "publisher": metadata.get("publisher"),
                    "date": metadata.get("date"),
                    "topic": metadata.get("topic"),
                    "original_topic": metadata.get("original_topic"),
                    "source_file": source_path.name,
                },
                task_fields={"task_type": "pretrain"},
                split_group_id=f"news:{metadata.get('publisher') or 'unknown'}:{normalize_date(metadata.get('date')) or 'unknown'}:{stable_short(title or doc_id_raw)}",
                eligible_sft=False,
                min_chars=min_chars,
                web=True,
            )
            count += 1


def iter_nikl_kparlty(_split: str, max_records: int | None, min_chars: int, seed: int, selection_mode: str) -> Iterator[dict[str, Any]]:
    root = EXTRACTED_ROOT / "nikl_kparlty_2021"
    count = 0
    paths = [path for path in root.rglob("*.json") if not path.name.startswith(".") and "extraction_complete" not in path.name]
    for source_path in sorted(paths, key=lambda path: selection_key(str(path), seed, selection_mode)):
        item = load_json(source_path)
        for doc in item.get("document") or []:
            if max_records is not None and count >= max_records:
                return
            if not isinstance(doc, dict):
                continue
            metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
            utterances = [
                str(utterance.get("form") or "")
                for utterance in doc.get("utterance") or []
                if isinstance(utterance, dict) and utterance.get("form")
            ]
            title = str(metadata.get("title") or "")
            topic = str(metadata.get("topic") or "")
            text = "\n".join([part for part in [title, topic, *utterances] if part])
            if not text:
                continue
            doc_id_raw = str(doc.get("id") or source_path.stem)
            yield base_record(
                record_id=f"nikl_kparlty:meeting:{stable_short(doc_id_raw)}",
                doc_id=f"assembly_meeting:{stable_short(doc_id_raw)}",
                source_dataset="nikl_kparlty_2021",
                source_type="assembly_minutes",
                unit_type="meeting_minutes",
                original_split="raw",
                source_path=source_path,
                paired_source_path=source_path,
                paired_label_path=None,
                text=text,
                text_parts=[
                    {"name": "title", "text": title, "include_in_pretrain": True},
                    {"name": "topic", "text": topic, "include_in_pretrain": True},
                    {"name": "utterance", "text": "\n".join(utterances), "source_field": "document.utterance.form", "include_in_pretrain": True},
                ],
                metadata={
                    "top_id": item.get("id"),
                    "doc_id": doc.get("id"),
                    "title": title,
                    "date": metadata.get("date"),
                    "topic": topic,
                    "category": (item.get("metadata") or {}).get("category") if isinstance(item.get("metadata"), dict) else None,
                    "utterance_count": len(utterances),
                },
                task_fields={"task_type": "pretrain"},
                split_group_id=assembly_split_group(metadata.get("date"), doc_id_raw),
                eligible_sft=False,
                min_chars=min_chars,
            )
            count += 1


def iter_nikl_assembly_summary(_split: str, max_records: int | None, min_chars: int, seed: int, selection_mode: str) -> Iterator[dict[str, Any]]:
    root = EXTRACTED_ROOT / "nikl_assembly_summary"
    count = 0
    paths = [path for path in root.rglob("*.json") if not path.name.startswith(".") and "extraction_complete" not in path.name]
    for source_path in sorted(paths, key=lambda path: selection_key(str(path), seed, selection_mode)):
        item = load_json(source_path)
        for doc in item.get("document") or []:
            if max_records is not None and count >= max_records:
                return
            if not isinstance(doc, dict):
                continue
            metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
            sentences = [
                str(sentence.get("form") or "")
                for sentence in doc.get("sentence") or []
                if isinstance(sentence, dict) and sentence.get("form")
            ]
            sc = doc.get("SC") if isinstance(doc.get("SC"), dict) else {}
            title = str(metadata.get("title") or "")
            topic = str(metadata.get("topic") or "")
            text = "\n".join([part for part in [title, topic, *sentences] if part])
            if not text:
                continue
            doc_id_raw = str(doc.get("id") or source_path.stem)
            yield base_record(
                record_id=f"nikl_assembly_summary:meeting:{stable_short(doc_id_raw)}",
                doc_id=f"assembly_meeting:{stable_short(doc_id_raw)}",
                source_dataset="nikl_assembly_summary",
                source_type="assembly_summary_analysis",
                unit_type="meeting_summary_analysis",
                original_split="raw",
                source_path=source_path,
                paired_source_path=source_path,
                paired_label_path=None,
                text=text,
                text_parts=[
                    {"name": "title", "text": title, "include_in_pretrain": True},
                    {"name": "topic", "text": topic, "include_in_pretrain": True},
                    {"name": "sentence", "text": "\n".join(sentences), "source_field": "document.sentence.form", "include_in_pretrain": True},
                    {"name": "main_summary", "text": str(sc.get("main_summary") or ""), "source_field": "document.SC.main_summary", "include_in_pretrain": False},
                ],
                metadata={
                    "top_id": item.get("id"),
                    "doc_id": doc.get("id"),
                    "title": title,
                    "date": metadata.get("date"),
                    "topic": topic,
                    "category": (item.get("metadata") or {}).get("category") if isinstance(item.get("metadata"), dict) else None,
                    "sentence_count": len(sentences),
                },
                task_fields={
                    "task_type": "meeting_summary",
                    "main_summary": sc.get("main_summary"),
                    "issue_summary": sc.get("issue_summary"),
                },
                split_group_id=assembly_split_group(metadata.get("date"), doc_id_raw),
                eligible_sft=bool(sc.get("main_summary") or sc.get("issue_summary")),
                min_chars=min_chars,
            )
            count += 1


def iter_korea_policy_rss(_split: str, max_records: int | None, min_chars: int, seed: int, selection_mode: str) -> Iterator[dict[str, Any]]:
    root = EXTRACTED_ROOT / "external/korea_policy_rss"
    manifests = sorted(root.glob("*/manifest.json"))
    if not manifests:
        return
    latest_manifest = manifests[-1]
    output_path = PROJECT / load_json(latest_manifest)["output_path"]
    rows = list(iter_jsonl(output_path))
    count = 0
    for row in sorted(rows, key=lambda item: selection_key(str(item.get("link") or item.get("guid") or item.get("title")), seed, selection_mode)):
        if max_records is not None and count >= max_records:
            return
        text = str(row.get("text") or "")
        title = str(row.get("title") or "")
        link = str(row.get("link") or row.get("guid") or title)
        yield base_record(
            record_id=f"korea_policy_rss:item:{stable_short(link)}",
            doc_id=f"korea_policy_rss:item:{stable_short(link)}",
            source_dataset="korea_policy_rss",
            source_type="government_policy_rss",
            unit_type="policy_article",
            original_split="raw",
            source_path=output_path,
            paired_source_path=output_path,
            paired_label_path=None,
            text=text,
            text_parts=[
                {"name": "title", "text": title, "include_in_pretrain": True},
                {"name": "text", "text": text, "include_in_pretrain": True},
            ],
            metadata={
                "feed_id": row.get("feed_id"),
                "link": row.get("link"),
                "pub_date": row.get("pub_date"),
                "dc_date": row.get("dc_date"),
                "latest_manifest": rel(latest_manifest),
            },
            task_fields={"task_type": "pretrain"},
            split_group_id=f"korea_policy_rss:{stable_short(link)}",
            eligible_sft=False,
            min_chars=min_chars,
            web=True,
        )
        count += 1


def iter_records(datasets: list[str], splits: list[str], max_records: int | None, min_chars: int, seed: int, selection_mode: str) -> Iterator[dict[str, Any]]:
    iterators = {
        "022": iter_022,
        "023": iter_023,
        "030": iter_030,
        "nikl_newspaper": iter_nikl_newspaper,
        "nikl_kparlty_2021": iter_nikl_kparlty,
        "nikl_assembly_summary": iter_nikl_assembly_summary,
        "korea_policy_rss": iter_korea_policy_rss,
    }
    for dataset in datasets:
        if dataset in {"nikl_newspaper", "nikl_kparlty_2021", "nikl_assembly_summary", "korea_policy_rss"}:
            yield from iterators[dataset]("raw", max_records, min_chars, seed, selection_mode)
        else:
            for split in splits:
                yield from iterators[dataset](split, max_records, min_chars, seed, selection_mode)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    decisions: dict[str, int] = {}
    seen: dict[str, str] = {}
    total = 0
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            dedup_key = row["quality"]["dedup_key"]
            if dedup_key in seen:
                row["quality"]["quality_flags"].append("duplicate_exact")
                row["routing"]["decision"] = "reject"
                row["quality"]["decision"] = "reject"
                row["routing"]["eligible_tokenizer"] = False
                row["routing"]["eligible_pretrain"] = False
                row["routing"]["eligible_sft"] = False
            else:
                seen[dedup_key] = row["record_id"]
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            total += 1
            counts[row["source_dataset"]] = counts.get(row["source_dataset"], 0) + 1
            decision = row["routing"]["decision"]
            decisions[decision] = decisions.get(decision, 0) + 1
    return {"records": total, "source_dataset_counts": counts, "decision_counts": decisions}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["022", "023", "030"],
        choices=["022", "023", "030", "nikl_newspaper", "nikl_kparlty_2021", "nikl_assembly_summary", "korea_policy_rss"],
    )
    parser.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val"])
    parser.add_argument("--max-records-per-dataset-split", type=int, default=30)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-mode", choices=["path", "hash"], default="path")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    output_path = args.output_dir / "records.jsonl"
    summary = write_jsonl(output_path, iter_records(args.datasets, args.splits, args.max_records_per_dataset_split, args.min_chars, args.seed, args.selection_mode))
    manifest = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "datasets": args.datasets,
        "splits": args.splits,
        "max_records_per_dataset_split": args.max_records_per_dataset_split,
        "min_chars": args.min_chars,
        "seed": args.seed,
        "selection_mode": args.selection_mode,
        "output": rel(output_path),
        **summary,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
