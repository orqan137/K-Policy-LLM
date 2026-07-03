#!/usr/bin/env python3
"""Estimate usable FineWeb2 Korean Hangul tokens without loading full shards."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import sentencepiece as spm


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_INPUT_DIR = PROJECT / "data/00_raw_external/huggingface/fineweb2_kor_hang_subset/data/kor_Hang/train"
DEFAULT_TOKENIZER = PROJECT / "data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model"

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìîïðñòóôõöøùûüýþÿ]"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
HANGUL_RE = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")
BOILERPLATE_RE = re.compile(
    r"정보통신망법 변경에 따라|인증하러 가기닫기|현재\s*\d+\s*/\s*\d+자|"
    r"로그인\s*회원가입|무단전재.*재배포\s*금지|저작권자.*무단복제"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def hangul_ratio(text: str) -> float:
    compact = "".join(ch for ch in text if not ch.isspace())
    if not compact:
        return 0.0
    return len(HANGUL_RE.findall(compact)) / len(compact)


def skip_reason(
    row: dict[str, Any],
    *,
    min_language_score: float,
    min_hangul_ratio: float,
    max_minhash_cluster_size: int,
    min_chars: int,
    max_chars: int,
) -> str | None:
    text = str(row.get("text") or "").strip()
    if len(text) < min_chars:
        return "too_short"
    if max_chars > 0 and len(text) > max_chars:
        return "too_long"
    if row.get("language") != "kor":
        return "not_kor"
    if row.get("language_script") != "Hang":
        return "not_hang_script"
    score = row.get("language_score")
    if score is not None and float(score) < min_language_score:
        return "low_language_score"
    cluster_size = row.get("minhash_cluster_size")
    if max_minhash_cluster_size > 0 and cluster_size is not None and int(cluster_size) > max_minhash_cluster_size:
        return "large_minhash_cluster"
    if "\ufffd" in text:
        return "replacement_char"
    if CONTROL_RE.search(text):
        return "control_char"
    if EMAIL_RE.search(text):
        return "email_pattern"
    if RRN_RE.search(text):
        return "rrn_pattern"
    if MOJIBAKE_RE.search(text):
        return "mojibake_suspect"
    if hangul_ratio(text) < min_hangul_ratio:
        return "low_hangul_ratio"
    if BOILERPLATE_RE.search(text):
        return "boilerplate"
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-samples-md", type=Path, required=True)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--row-group-stride", type=int, default=400)
    parser.add_argument("--max-row-groups-per-file", type=int, default=12)
    parser.add_argument("--desired-fineweb2-tokens", type=int, default=7_500_000_000)
    parser.add_argument("--min-language-score", type=float, default=0.90)
    parser.add_argument("--min-hangul-ratio", type=float, default=0.30)
    parser.add_argument("--max-minhash-cluster-size", type=int, default=200)
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--max-chars", type=int, default=100_000)
    parser.add_argument("--sample-previews", type=int, default=12)
    return parser.parse_args()


def sample_row_groups(num_row_groups: int, stride: int, max_groups: int) -> list[int]:
    stride = max(1, stride)
    groups = list(range(0, num_row_groups, stride))
    if max_groups > 0:
        groups = groups[:max_groups]
    if not groups and num_row_groups:
        groups = [0]
    return groups


def main() -> int:
    args = parse_args()
    if not args.tokenizer.exists():
        raise SystemExit(f"missing tokenizer: {args.tokenizer}")
    if not args.input_dir.exists():
        raise SystemExit(f"missing input dir: {args.input_dir}")

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    files = sorted(args.input_dir.glob("*.parquet"))
    if args.max_files:
        files = files[: args.max_files]
    if not files:
        raise SystemExit(f"no parquet files under {args.input_dir}")

    columns = [
        "text",
        "id",
        "url",
        "language",
        "language_score",
        "language_script",
        "minhash_cluster_size",
    ]
    totals = Counter()
    file_reports: list[dict[str, Any]] = []
    previews: list[dict[str, Any]] = []

    for path in files:
        parquet_file = pq.ParquetFile(path)
        groups = sample_row_groups(
            parquet_file.num_row_groups,
            args.row_group_stride,
            args.max_row_groups_per_file,
        )
        file_counts = Counter()
        token_total = 0
        char_total = 0
        for row_group_index in groups:
            table = parquet_file.read_row_group(row_group_index, columns=columns)
            for row in table.to_pylist():
                file_counts["rows_seen"] += 1
                reason = skip_reason(
                    row,
                    min_language_score=args.min_language_score,
                    min_hangul_ratio=args.min_hangul_ratio,
                    max_minhash_cluster_size=args.max_minhash_cluster_size,
                    min_chars=args.min_chars,
                    max_chars=args.max_chars,
                )
                if reason:
                    file_counts[f"drop:{reason}"] += 1
                    continue
                text = str(row.get("text") or "").strip()
                token_count = len(sp.encode(text, out_type=int)) + 2
                token_total += token_count
                char_total += len(text)
                file_counts["records_kept"] += 1
                if len(previews) < args.sample_previews:
                    previews.append(
                        {
                            "file": rel(path),
                            "id": row.get("id"),
                            "url": row.get("url"),
                            "tokens": token_count,
                            "chars": len(text),
                            "hangul_ratio": round(hangul_ratio(text), 4),
                            "minhash_cluster_size": row.get("minhash_cluster_size"),
                            "preview": text[:360].replace("\n", " "),
                        }
                    )

        scale = parquet_file.num_row_groups / len(groups) if groups else 0.0
        estimated_tokens = int(token_total * scale)
        estimated_records = int(file_counts["records_kept"] * scale)
        report = {
            "path": rel(path),
            "bytes": path.stat().st_size,
            "metadata_rows": parquet_file.metadata.num_rows,
            "num_row_groups": parquet_file.num_row_groups,
            "sampled_row_groups": groups,
            "sample_counts": dict(file_counts),
            "sample_tokens": token_total,
            "sample_chars": char_total,
            "estimated_tokens": estimated_tokens,
            "estimated_records": estimated_records,
            "estimated_keep_rate": (
                file_counts["records_kept"] / file_counts["rows_seen"] if file_counts["rows_seen"] else 0.0
            ),
        }
        file_reports.append(report)
        totals.update(file_counts)
        totals["sample_tokens"] += token_total
        totals["sample_chars"] += char_total
        totals["estimated_tokens"] += estimated_tokens
        totals["estimated_records"] += estimated_records
        totals["bytes"] += path.stat().st_size
        totals["metadata_rows"] += parquet_file.metadata.num_rows

    estimated_tokens = int(totals["estimated_tokens"])
    avg_tokens_per_file = estimated_tokens / len(files) if files else 0.0
    estimated_files_for_goal = (
        args.desired_fineweb2_tokens / avg_tokens_per_file if avg_tokens_per_file else None
    )
    result = {
        "created_at_utc": utc_now(),
        "purpose": "Estimate usable FineWeb2 Korean Hangul tokens for v0.0.8 pretraining ratio selection.",
        "input_dir": rel(args.input_dir),
        "tokenizer": rel(args.tokenizer),
        "filters": {
            "min_language_score": args.min_language_score,
            "min_hangul_ratio": args.min_hangul_ratio,
            "max_minhash_cluster_size": args.max_minhash_cluster_size,
            "min_chars": args.min_chars,
            "max_chars": args.max_chars,
            "drop_patterns": [
                "replacement_char",
                "control_char",
                "email_pattern",
                "rrn_pattern",
                "mojibake_suspect",
                "boilerplate",
            ],
        },
        "sampling": {
            "row_group_stride": args.row_group_stride,
            "max_row_groups_per_file": args.max_row_groups_per_file,
        },
        "desired_fineweb2_tokens": args.desired_fineweb2_tokens,
        "files": file_reports,
        "totals": dict(totals),
        "estimated_avg_tokens_per_file": avg_tokens_per_file,
        "estimated_files_for_goal": estimated_files_for_goal,
        "previews": previews,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# FineWeb2 Korean Hangul Quality Estimate",
        "",
        f"- created_at_utc: `{result['created_at_utc']}`",
        f"- input_dir: `{result['input_dir']}`",
        f"- files_sampled: `{len(files)}`",
        f"- estimated_tokens: `{estimated_tokens}`",
        f"- estimated_avg_tokens_per_file: `{avg_tokens_per_file:.0f}`",
        f"- desired_fineweb2_tokens: `{args.desired_fineweb2_tokens}`",
        f"- estimated_files_for_goal: `{estimated_files_for_goal:.2f}`" if estimated_files_for_goal else "- estimated_files_for_goal: `unknown`",
        "",
        "## File Estimates",
        "",
        "| file | sampled rows | kept | keep rate | estimated tokens |",
        "|---|---:|---:|---:|---:|",
    ]
    for report in file_reports:
        counts = report["sample_counts"]
        md_lines.append(
            f"| `{Path(report['path']).name}` | {counts.get('rows_seen', 0)} | "
            f"{counts.get('records_kept', 0)} | {report['estimated_keep_rate']:.3f} | "
            f"{report['estimated_tokens']} |"
        )
    md_lines += ["", "## Sample Previews", ""]
    for item in previews:
        md_lines.append(
            f"- `{Path(item['file']).name}` tokens={item['tokens']} hangul_ratio={item['hangul_ratio']} "
            f"cluster={item['minhash_cluster_size']}: {item['preview']}"
        )
    args.output_samples_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "output_json": rel(args.output_json), "estimated_tokens": estimated_tokens}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
