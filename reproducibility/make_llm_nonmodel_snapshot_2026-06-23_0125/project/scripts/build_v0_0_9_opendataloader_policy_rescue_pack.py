#!/usr/bin/env python3
"""Build a v0.0.9 post-training pack with opendataloader PDF rescue CPT.

This builder consumes the opendataloader-pdf re-extraction output and keeps only
high-confidence Korean prose chunks. It does not use the re-extracted PDF output
as-is, because turnout/statistical pages can still be table-heavy or incomplete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_BASE_PACK = (
    PROJECT
    / "data/05_datasets/posttrain/v0_0_9_posttrain_clean_cpt_policy_raw_rescue_2026-06-13_132117"
)
DEFAULT_EXTRACTED = (
    PROJECT / "data/01_extracted/external/election_raw_pdf_opendataloader_2026-06-13_1333"
)
DEFAULT_TOKENIZER = (
    PROJECT / "data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"

SPACE_RE = re.compile(r"\s+")
HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:01[016789]|0[2-9][0-9]?)[-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìîïðñòóôõöøùûüýþÿ]"
)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
WEIRD_RE = re.compile(r"(?:[㐀-䶿⺀-⻿]{2,}|[\\\[\]`_^]{4,}|[A-Z_\\`]{5,})")
DOT_LEADER_RE = re.compile(r"[·ㆍ.]{8,}")
IMAGE_REF_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
REPEATED_WORD_RE = re.compile(r"\b([가-힣A-Za-z]{1,8})\b(?:\s+\1\b){3,}")


def utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def canonical_text(text: str) -> str:
    return SPACE_RE.sub("", text)


def sha(text: str, n: int = 20) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:n]


def iter_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, 1):
            if line.strip():
                yield line_no, json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def collect_existing_hashes(base_pack: Path) -> set[str]:
    hashes: set[str] = set()
    for path in base_pack.glob("*/*.jsonl"):
        for _, row in iter_jsonl(path):
            parts = []
            for key in ["text", "prompt", "completion", "chosen", "rejected", "answer", "reference_answer"]:
                value = row.get(key)
                if isinstance(value, str) and value:
                    parts.append(value)
            if parts:
                hashes.add(hashlib.sha256(canonical_text("\n".join(parts)).encode("utf-8")).hexdigest())
    return hashes


def collect_content(node: Any, inherited_page: int | None = None) -> list[tuple[int | None, str]]:
    chunks: list[tuple[int | None, str]] = []
    if isinstance(node, dict):
        node_type = str(node.get("type", "")).lower()
        page = node.get("page number", inherited_page)
        if node_type in {"image", "artifact"}:
            return chunks
        content = node.get("content")
        if isinstance(content, str) and content.strip():
            chunks.append((page, content))
        for key, value in node.items():
            if key in {"content", "bounding box", "font", "font size", "text color"}:
                continue
            if isinstance(value, (dict, list)):
                chunks.extend(collect_content(value, page))
    elif isinstance(node, list):
        for item in node:
            chunks.extend(collect_content(item, inherited_page))
    return chunks


def clean_text(text: str) -> str:
    text = IMAGE_REF_RE.sub(" ", text)
    text = DOT_LEADER_RE.sub(" ", text)
    text = text.replace("<br>", "\n")
    text = text.replace("|---|", " ")
    text = text.replace("|", " ")
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def text_metrics(text: str) -> dict[str, Any]:
    hangul = len(HANGUL_RE.findall(text))
    cjk = len(CJK_RE.findall(text))
    digits = sum(ch.isdigit() for ch in text)
    alpha = sum(("a" <= ch.lower() <= "z") for ch in text)
    cjk_ratio = cjk / max(1, hangul)
    digit_ratio = digits / max(1, len(text))
    hangul_ratio = hangul / max(1, len(text))
    return {
        "char_len": len(text),
        "hangul_chars": hangul,
        "hangul_ratio": round(hangul_ratio, 6),
        "cjk_chars": cjk,
        "cjk_to_hangul_ratio": round(cjk_ratio, 6),
        "digit_ratio": round(digit_ratio, 6),
        "alpha_chars": alpha,
        "replacement_count": text.count("\ufffd"),
        "cid_count": text.count("(cid:"),
        "weird_pattern_hits": len(WEIRD_RE.findall(text)),
        "repeated_word_hits": len(REPEATED_WORD_RE.findall(text)),
        "dot_leader_hits": len(DOT_LEADER_RE.findall(text)),
        "control_hits": len(CONTROL_RE.findall(text)),
        "safety_issue": bool(
            "\ufffd" in text
            or EMAIL_RE.search(text)
            or RRN_RE.search(text)
            or PHONE_RE.search(text)
            or MOJIBAKE_RE.search(text)
            or CONTROL_RE.search(text)
        ),
    }


def quality_decision(text: str) -> tuple[bool, str, dict[str, Any]]:
    metrics = text_metrics(text)
    lead = text[:1200]
    lead_number_count = len(re.findall(r"(?<!\d)\d{1,4}(?!\d)", lead))
    if ("CONTENTS" in lead or "목 차" in lead or "목차" in lead) and lead_number_count >= 20:
        return False, "table_of_contents", metrics
    if metrics["char_len"] < 700:
        return False, "too_short", metrics
    if metrics["hangul_chars"] < 250:
        return False, "low_hangul", metrics
    if metrics["cjk_to_hangul_ratio"] > 0.05:
        return False, "cjk_noise", metrics
    if metrics["replacement_count"] or metrics["cid_count"] or metrics["safety_issue"]:
        return False, "safety_or_encoding", metrics
    if metrics["weird_pattern_hits"] > 2:
        return False, "weird_encoded_text", metrics
    if metrics["repeated_word_hits"] > 2:
        return False, "repeated_word_noise", metrics
    if metrics["digit_ratio"] > 0.35 and metrics["hangul_ratio"] < 0.25:
        return False, "table_or_numeric_heavy", metrics
    return True, "keep", metrics


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?。])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_page_texts(page_texts: list[tuple[int, str]], target_chars: int = 2200) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    current: list[str] = []
    pages: list[int] = []

    def flush() -> None:
        nonlocal current, pages
        if not current:
            return
        text = clean_text(" ".join(current))
        keep, reason, metrics = quality_decision(text)
        if keep:
            chunks.append(
                {
                    "text": text,
                    "page_start": min(pages) if pages else None,
                    "page_end": max(pages) if pages else None,
                    "quality_metrics": metrics,
                }
            )
        current = []
        pages = []

    for page, text in page_texts:
        text = clean_text(text)
        if not text:
            continue
        if len(text) > target_chars * 2:
            flush()
            segment: list[str] = []
            for sent in split_sentences(text):
                if sum(len(s) for s in segment) + len(sent) > target_chars and segment:
                    chunk_text = clean_text(" ".join(segment))
                    keep, _, metrics = quality_decision(chunk_text)
                    if keep:
                        chunks.append(
                            {
                                "text": chunk_text,
                                "page_start": page,
                                "page_end": page,
                                "quality_metrics": metrics,
                            }
                        )
                    segment = []
                segment.append(sent)
            if segment:
                chunk_text = clean_text(" ".join(segment))
                keep, _, metrics = quality_decision(chunk_text)
                if keep:
                    chunks.append(
                        {
                            "text": chunk_text,
                            "page_start": page,
                            "page_end": page,
                            "quality_metrics": metrics,
                        }
                    )
            continue

        current.append(text)
        if page is not None:
            pages.append(page)
        if sum(len(s) for s in current) >= target_chars:
            flush()
    flush()
    return chunks


def load_document_chunks(extracted_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    all_chunks: list[dict[str, Any]] = []
    report = {"source_files": {}, "drop_reasons": Counter()}
    for json_path in sorted(p for p in extracted_dir.glob("*.json") if p.name != "manifest.json"):
        data = json.loads(json_path.read_text("utf-8", errors="replace"))
        source_file = data.get("file name") or (json_path.stem + ".pdf")
        by_page: dict[int, list[str]] = defaultdict(list)
        for page, content in collect_content(data.get("kids", [])):
            if page is None:
                continue
            by_page[int(page)].append(content)
        page_texts = [(page, clean_text(" ".join(parts))) for page, parts in sorted(by_page.items())]
        raw_pages = len(page_texts)
        chunks = chunk_page_texts(page_texts)
        for chunk in chunks:
            chunk["source_file_name"] = source_file
            chunk["source_json"] = rel(json_path)
        all_chunks.extend(chunks)
        report["source_files"][source_file] = {
            "raw_pages_with_text": raw_pages,
            "kept_chunks": len(chunks),
        }
    return all_chunks, report


def split_rows(chunks: list[dict[str, Any]], existing_hashes: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    seen = set(existing_hashes)
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    drop = Counter()
    by_source = Counter()
    for idx, chunk in enumerate(chunks):
        text = chunk["text"]
        digest = hashlib.sha256(canonical_text(text).encode("utf-8")).hexdigest()
        if digest in seen:
            drop["duplicate_exact_or_existing"] += 1
            continue
        seen.add(digest)
        split = "val" if int(digest[:8], 16) % 10 == 0 else "train"
        source_name = chunk["source_file_name"]
        by_source[source_name] += 1
        body = (
            f"문서: {Path(source_name).stem}\n"
            f"출처파일: {source_name}\n"
            f"추출도구: opendataloader-pdf\n"
            f"쪽: {chunk.get('page_start')}-{chunk.get('page_end')}\n"
            f"본문:\n{text}"
        )
        row = {
            "example_id": "cpt_policy_opendataloader_clean:" + sha(digest),
            "schema_version": "make_llm_cpt_policy_opendataloader_clean_v0_0_9",
            "source_dataset": "election_policy_pdf_opendataloader_2026-06-13",
            "source_group": "cpt_policy_opendataloader_clean",
            "task_type": "continued_pretraining_policy_raw_clean",
            "loss_mask_policy": "full_text",
            "text": body,
            "metadata": {
                "assigned_split": split,
                "source_file_name": source_name,
                "source_json": chunk["source_json"],
                "page_start": chunk.get("page_start"),
                "page_end": chunk.get("page_end"),
                "text_sha256": digest,
                "quality_metrics": chunk["quality_metrics"],
                "rescue_method": "opendataloader_pdf_reextract_then_strict_filter",
            },
        }
        (val if split == "val" else train).append(row)
    report = {
        "train": len(train),
        "val": len(val),
        "total": len(train) + len(val),
        "drop_reasons": dict(drop),
        "kept_by_source": dict(by_source),
    }
    return train, val, report


def token_stats(rows: list[dict[str, Any]], tokenizer_path: Path) -> dict[str, Any]:
    if not tokenizer_path.exists():
        return {"status": "skipped", "reason": f"tokenizer not found: {tokenizer_path}"}
    try:
        import sentencepiece as spm
    except Exception as exc:  # pragma: no cover
        return {"status": "skipped", "reason": f"sentencepiece import failed: {exc}"}
    sp = spm.SentencePieceProcessor()
    sp.load(str(tokenizer_path))
    lengths = [len(sp.encode(row["text"], out_type=int)) for row in rows]
    if not lengths:
        return {"status": "pass", "count": 0}
    lengths_sorted = sorted(lengths)

    def pct(q: float) -> int:
        idx = min(len(lengths_sorted) - 1, int(round((len(lengths_sorted) - 1) * q)))
        return lengths_sorted[idx]

    return {
        "status": "pass" if max(lengths) <= 4096 else "fail",
        "count": len(lengths),
        "max": max(lengths),
        "p50": pct(0.5),
        "p90": pct(0.9),
        "p99": pct(0.99),
        "gt_4096": sum(1 for n in lengths if n > 4096),
    }


def validate_added(rows: list[dict[str, Any]], tokenizer_path: Path) -> dict[str, Any]:
    ids = set()
    duplicate_ids = 0
    quality_fails = []
    for row in rows:
        row_id = row["example_id"]
        if row_id in ids:
            duplicate_ids += 1
        ids.add(row_id)
        keep, reason, metrics = quality_decision(row["text"])
        if not keep:
            quality_fails.append({"id": row_id, "reason": reason, "metrics": metrics})
    token_report = token_stats(rows, tokenizer_path)
    blocking = []
    if duplicate_ids:
        blocking.append(f"duplicate_ids:{duplicate_ids}")
    if quality_fails:
        blocking.append(f"quality_fails:{len(quality_fails)}")
    if token_report.get("status") == "fail":
        blocking.append(f"token_length_gt_4096:{token_report.get('gt_4096')}")
    return {
        "created_at": utc_now_iso(),
        "status": "pass" if not blocking else "fail",
        "blocking_errors": blocking,
        "duplicate_ids": duplicate_ids,
        "quality_fails_sample": quality_fails[:20],
        "token_report": token_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    parser.add_argument("--extracted-dir", type=Path, default=DEFAULT_EXTRACTED)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--output-name", default=None)
    args = parser.parse_args()

    base_pack = args.base_pack.resolve()
    extracted_dir = args.extracted_dir.resolve()
    output_name = (
        args.output_name
        or f"v0_0_9_posttrain_clean_cpt_policy_opendataloader_rescue_{utc_now_id()}"
    )
    out_dir = (args.output_root / output_name).resolve()
    if out_dir.exists():
        raise SystemExit(f"output already exists: {out_dir}")
    if not base_pack.is_dir():
        raise SystemExit(f"base pack not found: {base_pack}")
    if not extracted_dir.is_dir():
        raise SystemExit(f"extracted dir not found: {extracted_dir}")

    shutil.copytree(base_pack, out_dir, ignore=shutil.ignore_patterns("SUPERSEDED_BY.md"))
    existing_hashes = collect_existing_hashes(base_pack)
    chunks, extraction_report = load_document_chunks(extracted_dir)
    train, val, split_report = split_rows(chunks, existing_hashes)
    added_rows = train + val
    validation = validate_added(added_rows, args.tokenizer)

    write_jsonl(out_dir / "cpt_policy_opendataloader_clean/train.jsonl", train)
    write_jsonl(out_dir / "cpt_policy_opendataloader_clean/val.jsonl", val)

    report = {
        "created_at": utc_now_iso(),
        "base_pack": rel(base_pack),
        "extracted_dir": rel(extracted_dir),
        "candidate_chunks_before_dedup": len(chunks),
        "split_report": split_report,
        "extraction_report": extraction_report,
        "validation": validation,
    }
    (out_dir / "opendataloader_policy_rescue_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "opendataloader_policy_rescue_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["dataset_id"] = output_name
    manifest["base_pack"] = rel(base_pack)
    manifest.setdefault("policy", {})
    manifest["policy"]["opendataloader_policy_rescue"] = True
    manifest["policy"]["opendataloader_rescue_bucket"] = "cpt_policy_opendataloader_clean"
    manifest["policy"]["opendataloader_raw_output_used_as_is"] = False
    manifest.setdefault("trainable_files", {})
    manifest["trainable_files"]["cpt_policy_opendataloader_clean/train.jsonl"] = True
    manifest["trainable_files"]["cpt_policy_opendataloader_clean/val.jsonl"] = False
    manifest["opendataloader_policy_rescue_report"] = "opendataloader_policy_rescue_report.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    readme = f"""# v0.0.9 opendataloader policy rescue post-training pack

created_at: `{utc_now_iso()}`

이 pack은 `opendataloader-pdf`로 선거·정책 PDF 원천을 다시 추출한 뒤, 정상 한글 서술형 chunk만 `cpt_policy_opendataloader_clean/`으로 추가한 후보이다.

원천 PDF 재추출 산출물을 그대로 사용하지 않았다. 목차, 이미지 placeholder, 표 수치 중심 페이지, 반복어, 깨진 CJK/인코딩 패턴, 개인정보 의심 패턴은 제외하였다.

| item | value |
|---|---:|
| extracted PDFs | 18 |
| candidate chunks before dedup | {len(chunks)} |
| added train | {len(train)} |
| added val | {len(val)} |
| added total | {len(added_rows)} |
| validation status | {validation['status']} |
| token max | {validation['token_report'].get('max', '-')} |
| token gt_4096 | {validation['token_report'].get('gt_4096', '-')} |

보고서에는 “노이즈가 있던 election-policy raw 자료를 opendataloader-pdf로 재추출하고, 정상 한글 서술형 chunk만 CPT 후보로 복구하였다”라고 쓴다.
"""
    (out_dir / "OPENDATALOADER_POLICY_RESCUE_README.md").write_text(readme, encoding="utf-8")

    print(
        json.dumps(
            {
                "output": rel(out_dir),
                "added_total": len(added_rows),
                "train": len(train),
                "val": len(val),
                "validation": validation["status"],
                "token_report": validation["token_report"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
