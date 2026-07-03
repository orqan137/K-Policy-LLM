#!/usr/bin/env python3
"""Create v17 by cleaning remaining '질문 내용인 ...은' refusal phrasing."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_SOURCE = (
    PROJECT
    / "data/05_datasets/posttrain/v009_general_policy_sft_mega_v16_refusal_josa_cleanup_2026-06-15_1615"
)
DEFAULT_OUTPUT = (
    PROJECT
    / "data/05_datasets/posttrain/v009_general_policy_sft_mega_v17_refusal_phrase_cleanup_2026-06-15_1630"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cleanup(text: str, counts: Counter[str]) -> str:
    out = text
    new = re.sub(r"질문 내용인 '([^']+)'은", r"질문 내용인 '\1'에 대해서는", out)
    if new != out:
        counts["regex:질문 내용인_quote_은->에 대해서는"] += 1
        out = new
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.source.exists():
        raise SystemExit(f"source not found: {args.source}")
    if args.output.exists():
        if not args.force:
            raise SystemExit(f"output exists: {args.output}")
        shutil.rmtree(args.output)

    counts: Counter[str] = Counter()
    for src in args.source.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(args.source)
        dst = args.output / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".jsonl":
            with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
                for line in fin:
                    row = json.loads(line)
                    if row.get("task_type") == "unsupported_claim_refusal_mega_v12":
                        for key in ("completion", "text"):
                            if key in row:
                                row[key] = cleanup(row[key], counts)
                        row["schema_version"] = "make_llm_posttrain_general_policy_sft_mega_v17_v0_0_9"
                        row.setdefault("metadata", {})["v17_refusal_phrase_cleanup"] = True
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[f"rows:{rel}"] += 1
        elif rel.name == "manifest.json":
            manifest = json.loads(src.read_text(encoding="utf-8"))
            manifest["refusal_phrase_cleanup_v17"] = {
                "created_at": utc_now(),
                "source_pack": str(args.source),
                "purpose": [
                    "clean remaining quoted question phrase particles in refusal completions",
                    "preserve v15/v16 repetition reduction and row counts",
                ],
                "counts": dict(counts),
                "schema_version": "make_llm_posttrain_general_policy_sft_mega_v17_v0_0_9",
            }
            dst.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        elif rel.name == "tokenizer_smoke_summary.md":
            continue
        else:
            shutil.copy2(src, dst)

    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest["refusal_phrase_cleanup_v17"] = {
        "created_at": utc_now(),
        "source_pack": str(args.source),
        "purpose": [
            "clean remaining quoted question phrase particles in refusal completions",
            "preserve v15/v16 repetition reduction and row counts",
        ],
        "counts": dict(counts),
        "schema_version": "make_llm_posttrain_general_policy_sft_mega_v17_v0_0_9",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "counts": dict(counts)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
