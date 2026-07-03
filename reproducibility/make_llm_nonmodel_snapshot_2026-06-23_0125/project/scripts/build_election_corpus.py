#!/usr/bin/env python3
"""Build cleaned election corpora for pretrain, RAG, and held-out evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_INPUT_DIR = PROJECT / "data/01_extracted/external/election_raw_pdf_2026-05-22_1231"
DEFAULT_OUTPUT_DIR = PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1231"

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
SPACE_RE = re.compile(r"[ \t\r\f\v]+")
NEWLINE_RE = re.compile(r"\n{3,}")
HANGUL_RE = re.compile(r"[가-힣]")
DIGIT_RE = re.compile(r"\d")
PRIVATE_USE_RE = re.compile(r"[\ue000-\uf8ff]")
COMPAT_JAMO_RE = re.compile(r"[\u3130-\u318f]")
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
DOT_LEADER_RE = re.compile(r"[·ㆍ.]{5,}|…{2,}|o{8,}")
PAGE_NUMBER_RE = re.compile(r"^\s*\d{1,4}\s*$")
TABLE_TERM_RE = re.compile(r"선거인수|투표자수|투표율|사전투표율|득표수|개표결과")
NOISY_LABEL_RE = re.compile(
    r"^(?:○\s*)?(?:이행방법|이행기간|목\s*표|재원조달방안(?:\s*등)?|APPENDIX|Contents|목차)\s*$",
    re.IGNORECASE,
)

PRETRAIN_MATERIALS = {
    "winner_pledge_collection",
    "party_policy_collection",
    "candidate_or_party_pledge_collection",
    "election_survey_report",
}
RAG_MATERIALS = PRETRAIN_MATERIALS | {
    "turnout_analysis",
    "election_compendium",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def normalize_line(line: str) -> str:
    line = CONTROL_RE.sub(" ", line)
    line = line.replace("\ufeff", " ").replace("\u00a0", " ")
    line = SPACE_RE.sub(" ", line)
    return line.strip()


def repeated_lines(page_path: Path) -> dict[str, int]:
    doc_pages: dict[str, int] = defaultdict(int)
    by_doc: dict[str, Counter[str]] = defaultdict(Counter)
    for page in iter_jsonl(page_path):
        doc_id = page["doc_id"]
        doc_pages[doc_id] += 1
        seen_on_page: set[str] = set()
        for raw in (page.get("text") or "").splitlines():
            line = normalize_line(raw)
            line = DOT_LEADER_RE.sub("", line).strip()
            if len(line) < 3 or len(line) > 120 or PAGE_NUMBER_RE.fullmatch(line):
                continue
            if line not in seen_on_page:
                seen_on_page.add(line)
                by_doc[doc_id][line] += 1
    repeated: dict[str, int] = {}
    for doc_id, counter in by_doc.items():
        threshold = max(10, int(doc_pages[doc_id] * 0.05))
        for line, count in counter.items():
            if count >= threshold:
                repeated[f"{doc_id}\t{line}"] = count
    return repeated


def text_metrics(text: str) -> dict[str, Any]:
    chars = len(text)
    hangul = len(HANGUL_RE.findall(text))
    digits = len(DIGIT_RE.findall(text))
    private_use = len(PRIVATE_USE_RE.findall(text))
    compat_jamo = len(COMPAT_JAMO_RE.findall(text))
    cjk = len(CJK_RE.findall(text))
    replacement = text.count("\ufffd")
    lines = [line for line in text.splitlines() if line.strip()]
    dot_lines = sum(1 for line in lines if DOT_LEADER_RE.search(line))
    number_heavy_lines = 0
    for line in lines:
        tokens = re.findall(r"\d+(?:[.,]\d+)?%?", line)
        if len(tokens) >= 5:
            number_heavy_lines += 1
    return {
        "chars": chars,
        "hangul_ratio": hangul / chars if chars else 0.0,
        "digit_ratio": digits / chars if chars else 0.0,
        "private_use_ratio": private_use / chars if chars else 0.0,
        "compat_jamo_ratio": compat_jamo / chars if chars else 0.0,
        "cjk_ratio": cjk / chars if chars else 0.0,
        "replacement_ratio": replacement / chars if chars else 0.0,
        "dot_line_ratio": dot_lines / len(lines) if lines else 0.0,
        "number_heavy_line_ratio": number_heavy_lines / len(lines) if lines else 0.0,
        "line_count": len(lines),
    }


def clean_text(text: str, repeated: set[str], doc_id: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    kept: list[str] = []
    for raw in (text or "").splitlines():
        line = normalize_line(raw)
        if not line:
            kept.append("")
            continue
        if PAGE_NUMBER_RE.fullmatch(line):
            flags.append("line_page_number_removed")
            continue
        if DOT_LEADER_RE.search(line):
            flags.append("line_dot_leader_removed")
            line = DOT_LEADER_RE.sub(" ", line)
            line = SPACE_RE.sub(" ", line).strip()
        if not line:
            continue
        if NOISY_LABEL_RE.fullmatch(line):
            flags.append("line_noisy_label_removed")
            continue
        if f"{doc_id}\t{line}" in repeated:
            flags.append("line_repeated_header_removed")
            continue
        kept.append(line)
    cleaned = "\n".join(kept)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip(), sorted(set(flags))


def is_garbled(metrics: dict[str, Any]) -> bool:
    weird = metrics["cjk_ratio"] + metrics["compat_jamo_ratio"] + metrics["private_use_ratio"]
    if metrics["hangul_ratio"] >= 0.35 and metrics["replacement_ratio"] == 0 and weird < 0.08:
        return False
    return (
        metrics["replacement_ratio"] > 0
        or metrics["compat_jamo_ratio"] >= 0.01
        or metrics["private_use_ratio"] >= 0.002
        or (metrics["hangul_ratio"] < 0.05 and weird >= 0.05)
    )


def is_table_heavy(text: str, metrics: dict[str, Any]) -> bool:
    return (
        metrics["digit_ratio"] >= 0.25
        or (metrics["digit_ratio"] >= 0.18 and metrics["hangul_ratio"] < 0.25)
        or metrics["number_heavy_line_ratio"] >= 0.35
        or (TABLE_TERM_RE.search(text) is not None and metrics["digit_ratio"] >= 0.18)
    )


def is_toc_like(text: str, metrics: dict[str, Any], page_start: int | None) -> bool:
    early = page_start is not None and page_start <= 30
    return metrics["dot_line_ratio"] >= 0.30 or (early and metrics["dot_line_ratio"] >= 0.10)


def split_name(row: dict[str, Any], *, include_8th_policy_in_pretrain: bool) -> str:
    source = row.get("source_file_name") or ""
    material = row.get("material_type") or ""
    round_start = row.get("election_round_start")
    if material == "election_survey_report":
        return "eval"
    if "정당정책_모음집(지선).pdf" in source and not include_8th_policy_in_pretrain:
        return "eval"
    if round_start == 8 and material == "party_policy_collection" and "10대공약" not in source:
        return "eval"
    if round_start == 8 and material == "winner_pledge_collection":
        return "val"
    return "train"


def base_output(row: dict[str, Any], text: str, flags: list[str], metrics: dict[str, Any], split: str) -> dict[str, Any]:
    fields = {
        key: row.get(key)
        for key in [
            "doc_id",
            "chunk_id",
            "source_type",
            "source_path",
            "source_file_name",
            "source_sha256",
            "archive_file_name",
            "zip_member_name",
            "page_start",
            "page_end",
            "election_round",
            "election_round_start",
            "election_round_end",
            "election_rounds",
            "election_type",
            "material_type",
        ]
        if row.get(key) is not None
    }
    return {
        "schema_version": "election_clean_chunk_v1",
        "created_at_utc": utc_now(),
        "source_dataset": "election_raw_pdf",
        "split": split,
        **fields,
        "text": text,
        "text_sha256": sha256_text(text),
        "quality": {
            "flags": sorted(set(flags)),
            **{key: round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()},
        },
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--min-pretrain-chars", type=int, default=200)
    parser.add_argument("--include-8th-policy-in-pretrain", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    repeated = repeated_lines(args.input_dir / "pdf_pages.jsonl")
    repeated_set = set(repeated)

    pretrain_rows: list[dict[str, Any]] = []
    rag_rows: list[dict[str, Any]] = []
    heldout_rows: list[dict[str, Any]] = []
    reject_rows: list[dict[str, Any]] = []
    seen_pretrain: set[str] = set()
    stats: dict[str, Any] = {
        "input_dir": rel(args.input_dir),
        "output_dir": rel(args.output_dir),
        "repeated_line_keys": len(repeated_set),
        "counts": Counter(),
        "reject_reasons": Counter(),
        "pretrain_material_counts": Counter(),
        "rag_kind_counts": Counter(),
        "split_counts": Counter(),
    }

    for row in iter_jsonl(args.input_dir / "pdf_chunks.jsonl"):
        split = split_name(row, include_8th_policy_in_pretrain=args.include_8th_policy_in_pretrain)
        cleaned, line_flags = clean_text(row.get("text") or "", repeated_set, row["doc_id"])
        metrics = text_metrics(cleaned)
        flags = list(line_flags)
        garbled = is_garbled(metrics)
        table_heavy = is_table_heavy(cleaned, metrics)
        toc_like = is_toc_like(cleaned, metrics, row.get("page_start"))
        if garbled:
            flags.append("garbled")
        if table_heavy:
            flags.append("table_heavy")
        if toc_like:
            flags.append("toc_like")
        if len(cleaned) < args.min_pretrain_chars:
            flags.append("too_short")

        material = row.get("material_type")
        out = base_output(row, cleaned, flags, metrics, split)
        if material in RAG_MATERIALS and cleaned and not garbled and not toc_like:
            rag_kind = "table_pdf_text" if table_heavy else "narrative_text"
            rag_row = dict(out)
            rag_row["chunk_kind"] = rag_kind
            rag_rows.append(rag_row)
            stats["rag_kind_counts"][rag_kind] += 1
            if split in {"val", "eval"}:
                heldout_rows.append(rag_row)
        elif garbled or toc_like:
            stats["reject_reasons"]["rag_" + ("garbled" if garbled else "toc_like")] += 1

        pretrain_ok = (
            split == "train"
            and material in PRETRAIN_MATERIALS
            and len(cleaned) >= args.min_pretrain_chars
            and not garbled
            and not table_heavy
            and not toc_like
            and metrics["hangul_ratio"] >= 0.35
            and metrics["digit_ratio"] <= 0.20
        )
        dedup_key = sha256_text(re.sub(r"\s+", "", cleaned))
        if pretrain_ok and dedup_key not in seen_pretrain:
            seen_pretrain.add(dedup_key)
            pretrain_row = {
                "record_id": f"election_pretrain:{out.get('chunk_id', out['text_sha256'])}",
                "doc_id": out.get("doc_id"),
                "source_dataset": "election_raw_pdf",
                "source_type": out.get("material_type", "election_document"),
                "unit_type": "chunk",
                "split_group_id": out.get("doc_id"),
                "assigned_split": "train",
                "text_sha256": out["text_sha256"],
                "text": cleaned,
                "metadata": {key: value for key, value in out.items() if key not in {"text", "quality"}},
                "quality": out["quality"],
            }
            pretrain_rows.append(pretrain_row)
            stats["pretrain_material_counts"][material] += 1
        else:
            if material in PRETRAIN_MATERIALS:
                if dedup_key in seen_pretrain:
                    stats["reject_reasons"]["pretrain_duplicate"] += 1
                for flag in flags:
                    stats["reject_reasons"]["pretrain_" + flag] += 1
                if split != "train":
                    stats["reject_reasons"]["pretrain_heldout"] += 1
                if material not in PRETRAIN_MATERIALS:
                    stats["reject_reasons"]["pretrain_material"] += 1
            reject_rows.append(out)

        stats["counts"]["input_chunks"] += 1
        stats["split_counts"][split] += 1

    pretrain_path = args.output_dir / "pretrain_train.jsonl"
    rag_path = args.output_dir / "rag_chunks.jsonl"
    heldout_path = args.output_dir / "heldout_eval_source.jsonl"
    rejects_path = args.output_dir / "rejects.jsonl"
    stats["counts"]["pretrain_train"] = write_jsonl(pretrain_path, pretrain_rows)
    stats["counts"]["rag_chunks"] = write_jsonl(rag_path, rag_rows)
    stats["counts"]["heldout_eval_source"] = write_jsonl(heldout_path, heldout_rows)
    stats["counts"]["rejects"] = write_jsonl(rejects_path, reject_rows)
    stats["paths"] = {
        "pretrain_train": rel(pretrain_path),
        "rag_chunks": rel(rag_path),
        "heldout_eval_source": rel(heldout_path),
        "rejects": rel(rejects_path),
    }
    manifest = {
        "schema_version": "election_clean_corpus_manifest_v1",
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "input_dir": rel(args.input_dir),
        "output_dir": rel(args.output_dir),
        "min_pretrain_chars": args.min_pretrain_chars,
        "include_8th_policy_in_pretrain": args.include_8th_policy_in_pretrain,
        "counts": dict(stats["counts"]),
        "split_counts": dict(stats["split_counts"]),
        "reject_reasons": dict(stats["reject_reasons"]),
        "pretrain_material_counts": dict(stats["pretrain_material_counts"]),
        "rag_kind_counts": dict(stats["rag_kind_counts"]),
        "paths": stats["paths"],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
