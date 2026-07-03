#!/usr/bin/env python3
"""Build a v0.0.9 legal/policy continued pre-training pack.

The AIHub legal zips in this workspace use an enhanced deflate variant that
Python's zipfile module may not decode. This builder therefore shells out to
`unzip -p` per JSON member and never extracts archives onto disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import sentencepiece as spm


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_TOKENIZER = (
    PROJECT / "data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/cpt"
DEFAULT_PRETRAIN_MANIFEST = (
    PROJECT
    / "data/05_datasets/pretrain/"
    "v0_0_9_80k_mapreduce_ratio_fineweb2_15shards_2026-06-09_023724_fast24_1p25/manifest.json"
)
POSTTRAIN_SUITE = (
    PROJECT / "data/05_datasets/posttrain/v0_0_9_posttrain_suite_2026-06-10_115134"
)

TRAIN_SOURCES = [
    {
        "source_group": "cpt_law_revision",
        "source_dataset": "aihub_legal_law_revision",
        "doc_type": "법령제개정",
        "path": PROJECT / "data/Training/[라벨]training_법령제개정.zip",
    },
    {
        "source_group": "cpt_case_law",
        "source_dataset": "aihub_legal_case_law",
        "doc_type": "판례",
        "path": PROJECT / "data/Training/[라벨]training_판례.zip",
    },
    {
        "source_group": "cpt_bill",
        "source_dataset": "aihub_legal_bill",
        "doc_type": "의안",
        "path": PROJECT / "data/Training/[라벨]training_의안.zip",
    },
    {
        "source_group": "cpt_local_ordinance",
        "source_dataset": "aihub_local_ordinance",
        "doc_type": "자치법규_조례",
        "path": PROJECT / "data/Training/[라벨]training_자치법규_조례.zip",
    },
    {
        "source_group": "cpt_local_admin_rule",
        "source_dataset": "aihub_local_admin_rule",
        "doc_type": "자치법규_행정규칙",
        "path": PROJECT / "data/Training/[라벨]training_자치법규_행정규칙.zip",
    },
    {
        "source_group": "cpt_local_revision_text",
        "source_dataset": "aihub_local_revision_text",
        "doc_type": "자치법규_제개정문",
        "path": PROJECT / "data/Training/[라벨]training_자치법규_제개정문.zip",
    },
    {
        "source_group": "cpt_admin_rule_revision_text",
        "source_dataset": "aihub_admin_rule_revision_text",
        "doc_type": "행정규칙_제개정문",
        "path": PROJECT / "data/Training/[라벨]training_행정규칙_제개정문.zip",
    },
]

VALIDATION_SOURCES = [
    PROJECT / "data/Validation/[라벨]validation_법령제개정.zip",
    PROJECT / "data/Validation/[라벨]validation_판례.zip",
    PROJECT / "data/Validation/[라벨]validation_의안.zip",
    PROJECT / "data/Validation/[라벨]validation_자치법규_조례.zip",
    PROJECT / "data/Validation/[라벨]validation_자치법규_행정규칙.zip",
    PROJECT / "data/Validation/[라벨]validation_자치법규_제개정문.zip",
    PROJECT / "data/Validation/[라벨]validation_행정규칙_제개정문.zip",
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:01[016789]|0[2-9][0-9]?)[-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìîïðñòóôõöøùûüýþÿ]"
)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
WHITESPACE_RE = re.compile(r"\s+")
BOX_DRAWING_RE = re.compile(r"[\u2500-\u257f╔-╬]")
STANDALONE_BROKEN_MARK_RE = re.compile(r"(?:(?<=\s)|^)\?(?=\s|\d+[.)]|[-–—]|$)")
INLINE_BROKEN_MARK_RE = re.compile(r"(?<=[0-9A-Za-z가-힣])\?(?=[0-9A-Za-z가-힣])")


def utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def stable_hash(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()


def canonical_hash(text: str) -> str:
    return hashlib.sha256(WHITESPACE_RE.sub("", text).encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_text(command: list[str]) -> str:
    return subprocess.check_output(command, text=True, errors="replace")


def list_zip_json_members(zip_path: Path) -> list[str]:
    members = run_text(["unzip", "-Z1", str(zip_path)]).splitlines()
    return [member for member in members if member.lower().endswith(".json")]


def load_zip_json_member(zip_path: Path, member: str) -> dict[str, Any]:
    raw = subprocess.check_output(["unzip", "-p", str(zip_path), member])
    return json.loads(raw.decode("utf-8-sig", errors="replace"))


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    text = str(text).replace("\ufeff", " ").replace("\u200b", " ")
    text = text.replace("\\n", " ").replace("\\t", " ")
    text = CONTROL_RE.sub(" ", text)
    text = BOX_DRAWING_RE.sub(" ", text)
    text = STANDALONE_BROKEN_MARK_RE.sub(" ", text)
    text = INLINE_BROKEN_MARK_RE.sub("·", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def has_safety_issue(text: str) -> bool:
    return bool(
        "\ufffd" in text
        or EMAIL_RE.search(text)
        or RRN_RE.search(text)
        or PHONE_RE.search(text)
        or MOJIBAKE_RE.search(text)
    )


def hangul_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    hangul = sum(1 for ch in letters if "\uac00" <= ch <= "\ud7a3")
    return hangul / len(letters)


def split_from_hash(key: str, val_pct: int) -> str:
    bucket = int(stable_hash(key)[:8], 16) % 100
    return "val" if bucket < val_pct else "train"


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def collect_forbidden_hashes_from_jsonl(paths: list[Path]) -> set[str]:
    hashes: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        for row in iter_jsonl(path):
            for key in ("text", "prompt", "completion", "chosen", "rejected", "answer"):
                value = row.get(key)
                if isinstance(value, str) and value.strip():
                    hashes.add(canonical_hash(value))
    return hashes


def collect_validation_row_hashes(validation_zips: list[Path], *, max_members: int | None) -> tuple[set[str], dict[str, Any]]:
    hashes: set[str] = set()
    audit: dict[str, Any] = {"sources": {}, "errors": []}
    for zip_path in validation_zips:
        if not zip_path.exists():
            audit["errors"].append(f"missing_validation_zip:{rel(zip_path)}")
            continue
        source_counts = Counter()
        try:
            members = list_zip_json_members(zip_path)
            if max_members is not None:
                members = members[:max_members]
            for member in members:
                data = load_zip_json_member(zip_path, member)
                for item in data.get("data") or []:
                    source_counts["documents"] += 1
                    for row in item.get("rows") or []:
                        text = normalize_text(row.get("text"))
                        if text:
                            hashes.add(canonical_hash(text))
                            source_counts["row_text_hashes"] += 1
        except Exception as exc:  # noqa: BLE001 - include source in audit rather than hiding failures.
            audit["errors"].append(f"{rel(zip_path)}:{type(exc).__name__}:{exc}")
        audit["sources"][rel(zip_path)] = dict(source_counts)
    audit["total_hashes"] = len(hashes)
    return hashes, audit


def source_input_paths_from_manifest(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    raw = manifest.get("source_input_paths") or manifest.get("input_paths") or {}
    paths: set[str] = set()
    if isinstance(raw, dict):
        values = raw.values()
    elif isinstance(raw, list):
        values = raw
    else:
        values = []
    for value in values:
        if isinstance(value, list):
            paths.update(str(item) for item in value)
        elif value:
            paths.add(str(value))
    return paths


def build_doc_parts(item: dict[str, Any], *, doc_type: str) -> tuple[str, list[str], dict[str, Any]]:
    title = normalize_text(item.get("title"))
    issue_num = normalize_text(item.get("issue_num"))
    issue_date = normalize_text(item.get("issue_date"))
    author = normalize_text(item.get("author"))
    institute = normalize_text(item.get("institute"))
    rows = item.get("rows") or []
    body_parts = []
    row_hashes = []
    for row in rows:
        text = normalize_text(row.get("text"))
        if not text:
            continue
        body_parts.append(text)
        row_hashes.append(canonical_hash(text))

    header = [f"문서유형: {doc_type}"]
    if title:
        header.append(f"제목: {title}")
    if issue_num:
        header.append(f"문서번호: {issue_num}")
    if issue_date:
        header.append(f"날짜: {issue_date}")
    if author:
        header.append(f"작성자: {author}")
    if institute:
        header.append(f"기관: {institute}")
    header.append("본문:")
    meta = {
        "title": title,
        "issue_num": issue_num,
        "issue_date": issue_date,
        "author": author,
        "institute": institute,
        "row_count": len(rows),
    }
    return "\n".join(header), body_parts, {"metadata": meta, "row_hashes": row_hashes}


def token_len(sp: spm.SentencePieceProcessor, text: str) -> int:
    return len(sp.encode(text, out_type=int))


def split_long_piece_by_tokens(
    sp: spm.SentencePieceProcessor,
    text: str,
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    ids = sp.encode(text, out_type=int)
    if len(ids) <= max_tokens:
        return [text]
    chunks = []
    step = max(1, max_tokens - overlap_tokens)
    for start in range(0, len(ids), step):
        part = ids[start : start + max_tokens]
        if not part:
            continue
        chunks.append(sp.decode(part))
        if start + max_tokens >= len(ids):
            break
    return chunks


def make_chunks(
    sp: spm.SentencePieceProcessor,
    header: str,
    body_parts: list[str],
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, int]]:
    header_text = header.strip() + "\n"
    header_tokens = token_len(sp, header_text)
    body_budget = max(256, max_tokens - header_tokens - 8)
    chunks: list[tuple[str, int]] = []
    current: list[str] = [header_text]
    current_tokens = header_tokens

    def flush() -> None:
        nonlocal current, current_tokens
        if len(current) <= 1:
            return
        text = "\n".join(part.strip() for part in current if part.strip()).strip()
        n_tokens = token_len(sp, text)
        chunks.append((text, n_tokens))
        current = [header_text]
        current_tokens = header_tokens

    for piece in body_parts:
        piece_tokens = token_len(sp, piece)
        if piece_tokens > body_budget:
            flush()
            for subpiece in split_long_piece_by_tokens(
                sp, piece, max_tokens=body_budget, overlap_tokens=overlap_tokens
            ):
                text = f"{header_text}\n{subpiece}".strip()
                chunks.append((text, token_len(sp, text)))
            continue
        if current_tokens + piece_tokens + 2 > max_tokens:
            flush()
        current.append(piece)
        current_tokens += piece_tokens + 1
    flush()
    return chunks


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def percentile(sorted_values: list[int], q: float) -> int:
    if not sorted_values:
        return 0
    idx = int((len(sorted_values) - 1) * q)
    return sorted_values[idx]


def build_summary(report: dict[str, Any]) -> str:
    lines = [
        f"# {report['dataset_id']} summary",
        "",
        f"- created_at: `{report['created_at']}`",
        f"- status: `{report['status']}`",
        f"- output_dir: `{report['output_dir']}`",
        f"- tokenizer: `{report['tokenizer']}`",
        f"- tokenizer_sha256: `{report['tokenizer_sha256']}`",
        "",
        "## Counts",
        "",
        "| split | rows | tokens | max | p50 | p90 | p99 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "val"):
        stats = report["splits"].get(split, {})
        length = stats.get("token_length", {})
        lines.append(
            f"| {split} | {stats.get('rows', 0)} | {stats.get('tokens', 0)} | "
            f"{length.get('max', 0)} | {length.get('p50', 0)} | {length.get('p90', 0)} | {length.get('p99', 0)} |"
        )
    lines.extend(["", "## Source Groups", ""])
    lines.append("| source_group | rows |")
    lines.append("|---|---:|")
    for group, count in sorted(report["source_group_counts"].items()):
        lines.append(f"| {group} | {count} |")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Validation zip files are held out and are not written to train/val.",
            "- Exact row text overlap with validation row hashes is removed.",
            "- The pretrain token pack does not retain raw text, so full raw-content overlap with pretraining is not claimed.",
            "- This pack is for continued pre-training(CPT), not instruction alignment.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--pretrain-manifest", type=Path, default=DEFAULT_PRETRAIN_MANIFEST)
    parser.add_argument("--max-token-length", type=int, default=3600)
    parser.add_argument("--overlap-tokens", type=int, default=64)
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--min-hangul-ratio", type=float, default=0.20)
    parser.add_argument("--val-pct", type=int, default=5)
    parser.add_argument("--max-docs-per-source", type=int)
    parser.add_argument("--max-members-per-zip", type=int)
    parser.add_argument("--skip-validation-hash-build", action="store_true")
    parser.add_argument("--schema-label", default="v0_0_9")
    args = parser.parse_args()

    run_name = args.run_name or f"v0_0_9_legal_cpt_{utc_now_id()}"
    output_dir = args.output_root / run_name
    if output_dir.exists():
        raise SystemExit(f"refusing to overwrite existing output_dir: {output_dir}")
    output_dir.mkdir(parents=True)

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    if sp.get_piece_size() != 80000:
        raise SystemExit(f"expected 80K tokenizer, got {sp.get_piece_size()}")

    forbidden_hashes = collect_forbidden_hashes_from_jsonl(
        [
            POSTTRAIN_SUITE / "sft/val.jsonl",
            POSTTRAIN_SUITE / "sft/eval.jsonl",
            POSTTRAIN_SUITE / "dpo/val.jsonl",
            POSTTRAIN_SUITE / "grpo_numeric/val.jsonl",
            POSTTRAIN_SUITE / "grpo_numeric/eval.jsonl",
        ]
    )
    validation_audit: dict[str, Any] = {"skipped": True, "total_hashes": 0}
    if not args.skip_validation_hash_build:
        validation_hashes, validation_audit = collect_validation_row_hashes(
            VALIDATION_SOURCES, max_members=args.max_members_per_zip
        )
        forbidden_hashes.update(validation_hashes)

    pretrain_paths = source_input_paths_from_manifest(args.pretrain_manifest)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    seen_chunk_hashes: set[str] = set()
    counts = Counter()
    source_counts = Counter()
    token_lengths: dict[str, list[int]] = defaultdict(list)
    source_audit: dict[str, Any] = {}
    errors: list[str] = []

    for source in TRAIN_SOURCES:
        zip_path: Path = source["path"]
        source_group = source["source_group"]
        source_counter = Counter()
        if not zip_path.exists():
            errors.append(f"missing_train_zip:{rel(zip_path)}")
            continue
        try:
            members = list_zip_json_members(zip_path)
            if args.max_members_per_zip is not None:
                members = members[: args.max_members_per_zip]
        except Exception as exc:  # noqa: BLE001
            errors.append(f"list_members_failed:{rel(zip_path)}:{type(exc).__name__}:{exc}")
            continue

        print(
            json.dumps(
                {
                    "event": "source_start",
                    "source_group": source_group,
                    "path": rel(zip_path),
                    "members": len(members),
                    "time": utc_now_iso(),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        docs_seen_for_source = 0
        path_in_pretrain = rel(zip_path) in pretrain_paths or str(zip_path) in pretrain_paths
        for member_index, member in enumerate(members, start=1):
            if args.max_docs_per_source is not None and docs_seen_for_source >= args.max_docs_per_source:
                break
            member_counter_before = Counter(source_counter)
            print(
                json.dumps(
                    {
                        "event": "member_start",
                        "source_group": source_group,
                        "member_index": member_index,
                        "members": len(members),
                        "time": utc_now_iso(),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            try:
                data = load_zip_json_member(zip_path, member)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"load_member_failed:{rel(zip_path)}:{member}:{type(exc).__name__}:{exc}")
                continue
            for item in data.get("data") or []:
                if args.max_docs_per_source is not None and docs_seen_for_source >= args.max_docs_per_source:
                    break
                counts["documents_in"] += 1
                source_counter["documents_in"] += 1
                docs_seen_for_source += 1
                header, body_parts, doc_meta = build_doc_parts(item, doc_type=source["doc_type"])
                if not body_parts:
                    counts["drop_empty_body"] += 1
                    source_counter["drop_empty_body"] += 1
                    continue
                if any(row_hash in forbidden_hashes for row_hash in doc_meta["row_hashes"]):
                    counts["drop_validation_or_eval_row_hash_overlap"] += 1
                    source_counter["drop_validation_or_eval_row_hash_overlap"] += 1
                    continue
                doc_key = stable_hash(
                    source_group,
                    str(item.get("no") or ""),
                    str(item.get("title") or ""),
                    str(item.get("issue_num") or ""),
                    str(item.get("issue_date") or ""),
                )
                split = split_from_hash(doc_key, args.val_pct)
                for chunk_index, (text, n_tokens) in enumerate(
                    make_chunks(
                        sp,
                        header,
                        body_parts,
                        max_tokens=args.max_token_length,
                        overlap_tokens=args.overlap_tokens,
                    )
                ):
                    if len(text) < args.min_chars:
                        counts["drop_too_short"] += 1
                        source_counter["drop_too_short"] += 1
                        continue
                    if hangul_ratio(text) < args.min_hangul_ratio:
                        counts["drop_low_hangul_ratio"] += 1
                        source_counter["drop_low_hangul_ratio"] += 1
                        continue
                    if has_safety_issue(text):
                        counts["drop_safety_issue"] += 1
                        source_counter["drop_safety_issue"] += 1
                        continue
                    text_hash = canonical_hash(text)
                    if text_hash in seen_chunk_hashes:
                        counts["drop_exact_duplicate_chunk"] += 1
                        source_counter["drop_exact_duplicate_chunk"] += 1
                        continue
                    if text_hash in forbidden_hashes:
                        counts["drop_forbidden_chunk_hash_overlap"] += 1
                        source_counter["drop_forbidden_chunk_hash_overlap"] += 1
                        continue
                    if n_tokens > args.max_token_length:
                        counts["drop_over_token_limit"] += 1
                        source_counter["drop_over_token_limit"] += 1
                        continue
                    seen_chunk_hashes.add(text_hash)
                    example_id = f"cpt:{source_group}:{doc_key[:16]}:{chunk_index:04d}"
                    out = {
                        "schema_version": f"make_llm_cpt_{args.schema_label}",
                        "example_id": example_id,
                        "source_group": source_group,
                        "source_dataset": source["source_dataset"],
                        "task_type": "continued_pretraining",
                        "text": text,
                        "loss_mask_policy": "full_text",
                        "metadata": {
                            **doc_meta["metadata"],
                            "doc_type": source["doc_type"],
                            "chunk_index": chunk_index,
                            "token_count_v0_0_9_80k": n_tokens,
                            "source_zip": rel(zip_path),
                            "source_zip_sha256": sha256_file(zip_path),
                            "source_member": member,
                            "source_path_in_v0_0_9_pretrain_manifest": path_in_pretrain,
                            "split_policy": f"stable_doc_hash_val_pct_{args.val_pct}",
                            "validation_and_eval_exact_hash_overlap": False,
                            "annotation_policy": "rows[].NE omitted; only rows[].text and minimal document metadata used",
                        },
                    }
                    if split == "val":
                        val_rows.append(out)
                    else:
                        train_rows.append(out)
                    counts[f"kept_{split}"] += 1
                    source_counter[f"kept_{split}"] += 1
                    source_counts[source_group] += 1
                    token_lengths[split].append(n_tokens)
            member_delta = {
                key: source_counter[key] - member_counter_before[key]
                for key in sorted(set(source_counter) | set(member_counter_before))
                if source_counter[key] - member_counter_before[key]
            }
            print(
                json.dumps(
                    {
                        "event": "member_done",
                        "source_group": source_group,
                        "member_index": member_index,
                        "members": len(members),
                        "delta": member_delta,
                        "source_counts_so_far": dict(source_counter),
                        "time": utc_now_iso(),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        source_audit[source_group] = {
            "path": rel(zip_path),
            "source_dataset": source["source_dataset"],
            "doc_type": source["doc_type"],
            "members_processed": len(members),
            "counts": dict(source_counter),
        }
        print(
            json.dumps(
                {
                    "event": "source_done",
                    "source_group": source_group,
                    "counts": dict(source_counter),
                    "time": utc_now_iso(),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    train_rows.sort(key=lambda row: row["example_id"])
    val_rows.sort(key=lambda row: row["example_id"])
    write_jsonl(output_dir / "train.jsonl", train_rows)
    write_jsonl(output_dir / "val.jsonl", val_rows)

    split_reports: dict[str, Any] = {}
    for split, rows in [("train", train_rows), ("val", val_rows)]:
        lengths = sorted(token_lengths[split])
        split_reports[split] = {
            "rows": len(rows),
            "tokens": sum(lengths),
            "token_length": {
                "max": max(lengths) if lengths else 0,
                "p50": percentile(lengths, 0.50),
                "p90": percentile(lengths, 0.90),
                "p95": percentile(lengths, 0.95),
                "p99": percentile(lengths, 0.99),
                "gt_max_token_length": sum(1 for value in lengths if value > args.max_token_length),
            },
        }

    status = "pass" if not errors and train_rows and val_rows else "fail"
    report = {
        "dataset_id": run_name,
        "created_at": utc_now_iso(),
        "status": status,
        "output_dir": rel(output_dir),
        "tokenizer": rel(args.tokenizer),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "max_token_length": args.max_token_length,
        "schema_label": args.schema_label,
        "pretrain_manifest": rel(args.pretrain_manifest),
        "pretrain_manifest_source_path_overlap_checked": True,
        "pretrain_raw_content_overlap_checked": "not_full; token pack does not retain raw text",
        "validation_hash_audit": validation_audit,
        "posttrain_eval_val_hashes_loaded": len(forbidden_hashes),
        "splits": split_reports,
        "counts": dict(counts),
        "source_group_counts": dict(source_counts),
        "source_audit": source_audit,
        "errors": errors[:100],
        "known_risks": [
            "This is CPT data, not instruction alignment data.",
            "Validation zips are held out and not used for training.",
            "Exact row/chunk overlap with validation and existing posttrain val/eval hashes is removed.",
            "Full raw-content overlap with the v0.0.9 pretrain token pack cannot be claimed because the pretrain pack is tokenized.",
            "Synthetic SFT/DPO should be generated separately from source-grounded templates only.",
        ],
        "excluded_sources": {
            "patent": "off-target for current political/legal/policy assistant unless a patent branch is needed",
            "paper": "broad academic text; lower priority than legal/parliament/policy source text",
            "validation_zips": "held out for validation/hash audit",
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_dir / "summary.md").write_text(build_summary(report), encoding="utf-8")
    print(json.dumps({"event": "done", "status": status, "output_dir": rel(output_dir)}, ensure_ascii=False))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
