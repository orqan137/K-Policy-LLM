#!/usr/bin/env python3
"""Create a v0.0.8 runtime post-training pack from a v0.0.9 text pack.

The official pack can target the v0.0.9 80K tokenizer and 4096-token context,
but the current rehearsal checkpoint uses the older 64K tokenizer and shorter
runtime limits. This script makes an explicitly adapted copy for rehearsal by
filtering only rows that exceed the configured v0.0.8 SFT/DPO token limits.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import sentencepiece as spm


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_INPUT_PACK = (
    PROJECT / "data/05_datasets/posttrain/v0_0_9_posttrain_targeted_improvement_2026-06-15_010034"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"
DEFAULT_TOKENIZER = PROJECT / "data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model"


def utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def encode_len(sp: spm.SentencePieceProcessor, text: str) -> int:
    return len(sp.encode(text, out_type=int))


def sft_text(row: dict[str, Any]) -> str:
    return str(row.get("text") or f"{row.get('prompt', '')}{row.get('completion', '')}")


def dpo_len(sp: spm.SentencePieceProcessor, row: dict[str, Any]) -> int:
    prompt = str(row.get("prompt") or "")
    chosen = str(row.get("chosen") or "")
    rejected = str(row.get("rejected") or "")
    return max(encode_len(sp, prompt + chosen), encode_len(sp, prompt + rejected))


def copy_or_filter_jsonl(
    *,
    src: Path,
    dst: Path,
    sp: spm.SentencePieceProcessor,
    sft_seq_len: int,
    dpo_seq_len: int,
) -> dict[str, Any]:
    rel_name = str(src.relative_to(src.parents[1]))
    kept = []
    dropped = []
    for line_no, row in enumerate(iter_jsonl(src), start=1):
        keep = True
        n_tokens = None
        reason = None
        if rel_name.startswith("sft/"):
            n_tokens = encode_len(sp, sft_text(row))
            if n_tokens > sft_seq_len:
                keep = False
                reason = f"sft_gt_{sft_seq_len}"
        elif rel_name.startswith("dpo/"):
            n_tokens = dpo_len(sp, row)
            if n_tokens > dpo_seq_len:
                keep = False
                reason = f"dpo_gt_{dpo_seq_len}"
        if keep:
            kept.append(row)
        else:
            dropped.append(
                {
                    "line": line_no,
                    "example_id": row.get("example_id"),
                    "source_group": row.get("source_group"),
                    "task_type": row.get("task_type"),
                    "tokens": n_tokens,
                    "reason": reason,
                }
            )
    count = write_jsonl(dst, kept)
    return {
        "source": rel(src),
        "output": rel(dst),
        "kept": count,
        "dropped": len(dropped),
        "dropped_sample": dropped[:30],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-pack", type=Path, default=DEFAULT_INPUT_PACK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--sft-seq-len", type=int, default=2048)
    parser.add_argument("--dpo-seq-len", type=int, default=1536)
    args = parser.parse_args()

    input_pack = args.input_pack.resolve()
    tokenizer = args.tokenizer.resolve()
    if not input_pack.exists():
        raise SystemExit(f"missing input pack: {input_pack}")
    if not tokenizer.exists():
        raise SystemExit(f"missing tokenizer: {tokenizer}")

    output_name = args.output_name or f"v0_0_8_adapted_targeted_posttrain_64k_{utc_now_id()}"
    out_dir = (args.output_root / output_name).resolve()
    if out_dir.exists():
        raise SystemExit(f"output already exists: {out_dir}")
    out_dir.mkdir(parents=True)

    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    reports = {}
    totals = Counter()

    for src in sorted(input_pack.glob("*/*.jsonl")):
        rel_path = src.relative_to(input_pack)
        dst = out_dir / rel_path
        report = copy_or_filter_jsonl(
            src=src,
            dst=dst,
            sp=sp,
            sft_seq_len=args.sft_seq_len,
            dpo_seq_len=args.dpo_seq_len,
        )
        reports[str(rel_path)] = report
        totals["kept"] += report["kept"]
        totals["dropped"] += report["dropped"]

    for extra_name in [
        "TARGETED_IMPROVEMENT_README.md",
        "targeted_improvement_validation_report.json",
        "tokenizer_smoke_report.json",
        "tokenizer_smoke_summary.md",
    ]:
        src = input_pack / extra_name
        if src.exists():
            shutil.copy2(src, out_dir / extra_name)

    source_manifest = json.loads((input_pack / "manifest.json").read_text(encoding="utf-8"))
    manifest = dict(source_manifest)
    manifest.update(
        {
            "created_at": utc_now_iso(),
            "dataset_id": output_name,
            "stage": "v0_0_8_adapted_runtime_posttrain_pack",
            "source_pack": rel(input_pack),
            "output_dir": rel(out_dir),
            "tokenizer": rel(tokenizer),
            "tokenizer_vocab_size": sp.get_piece_size(),
            "adaptation_policy": {
                "purpose": "v0.0.8 rehearsal only; not official v0.0.9 lineage",
                "sft_seq_len": args.sft_seq_len,
                "dpo_seq_len": args.dpo_seq_len,
                "filtering": "drop rows exceeding v0.0.8 tokenizer/runtime sequence limits",
            },
            "adaptation_report": "v0_0_8_adaptation_report.json",
        }
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = {
        "created_at": utc_now_iso(),
        "status": "pass",
        "input_pack": rel(input_pack),
        "output_pack": rel(out_dir),
        "tokenizer": rel(tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "sft_seq_len": args.sft_seq_len,
        "dpo_seq_len": args.dpo_seq_len,
        "totals": dict(totals),
        "files": reports,
    }
    (out_dir / "v0_0_8_adaptation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    readme = f"""# v0.0.8 adapted targeted post-training runtime pack

created_at: `{report['created_at']}`

source_pack: `{report['input_pack']}`

이 pack은 v0.0.9 공식 개선팩을 v0.0.8 rehearsal checkpoint와 64K tokenizer에서 실행하기 위한 임시 runtime copy이다.
공식 v0.0.9 결과로 보고하지 않는다.

| item | value |
|---|---:|
| tokenizer vocab | {sp.get_piece_size()} |
| SFT seq len | {args.sft_seq_len} |
| DPO seq len | {args.dpo_seq_len} |
| kept rows | {totals['kept']} |
| dropped over-length rows | {totals['dropped']} |
"""
    (out_dir / "V0_0_8_ADAPTED_RUNTIME_README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({"output": rel(out_dir), "totals": dict(totals)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
