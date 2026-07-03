#!/usr/bin/env python3
"""Build a v0.0.9 post-training suite with DAPT + SFT + DPO + GRPO.

This script does not overwrite the existing posttrain candidate pack. It copies
the validated SFT/DPO/GRPO files into a new suite directory and adds a small,
strictly filtered DAPT hold-in set from election/policy narrative chunks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sentencepiece as spm


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"
DEFAULT_BASE_POSTTRAIN = (
    PROJECT / "data/05_datasets/posttrain/v0_0_9_posttrain_candidate_2026-06-09_144957"
)
DEFAULT_PRETRAIN_MANIFEST = (
    PROJECT
    / "data/05_datasets/pretrain/"
    "v0_0_9_80k_mapreduce_ratio_fineweb2_15shards_2026-06-09_023724_fast24_1p25/manifest.json"
)
DEFAULT_TOKENIZER = (
    PROJECT / "data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model"
)
ELECTION_DIR = PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed"
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)01[016789][-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìîïðñòóôõöøùûüýþÿ]"
)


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": rel(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256_file(path) if stat.st_size < 1024 * 1024 * 1024 else None,
    }


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, start=1):
            if line.strip():
                yield line_no, json.loads(line)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def normalize_text(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def has_safety_issue(text: str) -> bool:
    return bool(
        "\ufffd" in text
        or EMAIL_RE.search(text)
        or RRN_RE.search(text)
        or PHONE_RE.search(text)
        or MOJIBAKE_RE.search(text)
    )


def split_from_hash(key: str, *, val_pct: int = 10) -> str:
    bucket = int(stable_hash(key)[:8], 16) % 100
    return "val" if bucket < val_pct else "train"


def collect_text_sha(path: Path) -> set[str]:
    out: set[str] = set()
    if not path.exists():
        return out
    for _, row in iter_jsonl(path):
        sha = row.get("text_sha256")
        if sha:
            out.add(str(sha))
    return out


def build_dapt_rows(
    *,
    schema_label: str,
    train_cap: int | None,
    val_cap: int | None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    rag_chunks = ELECTION_DIR / "rag_chunks.jsonl"
    pretrain_train = ELECTION_DIR / "pretrain_train.jsonl"
    heldout_eval = ELECTION_DIR / "heldout_eval_source.jsonl"
    pretrain_sha = collect_text_sha(pretrain_train)
    heldout_sha = collect_text_sha(heldout_eval)
    counts = Counter()
    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    seen_text = set()

    for _, row in iter_jsonl(rag_chunks):
        counts["records_in"] += 1
        text_sha = str(row.get("text_sha256") or "")
        if text_sha in pretrain_sha:
            counts["drop_pretrain_text_sha"] += 1
            continue
        if text_sha in heldout_sha:
            counts["drop_heldout_eval_text_sha"] += 1
            continue
        if row.get("split") != "train":
            counts["drop_source_split_not_train"] += 1
            continue
        if row.get("chunk_kind") != "narrative_text":
            counts["drop_not_narrative_text"] += 1
            continue
        quality = row.get("quality") or {}
        flags = set(quality.get("flags") or [])
        if "table_heavy" in flags:
            counts["drop_table_heavy"] += 1
            continue
        text = normalize_text(row.get("text"))
        if len(text) < 300:
            counts["drop_too_short"] += 1
            continue
        if has_safety_issue(text):
            counts["drop_safety_issue"] += 1
            continue
        content_hash = stable_hash(text)
        if content_hash in seen_text:
            counts["drop_exact_text_duplicate"] += 1
            continue
        seen_text.add(content_hash)
        split = split_from_hash(str(row.get("chunk_id") or text_sha))
        out = {
            "schema_version": f"make_llm_posttrain_dapt_{schema_label}",
            "example_id": f"dapt:election_policy_holdin:{row.get('chunk_id') or text_sha[:16]}",
            "source_group": "dapt_election_policy_holdin",
            "source_dataset": row.get("source_dataset", "election_raw_pdf"),
            "task_type": "domain_adaptive_continued_pretraining",
            "text": text,
            "loss_mask_policy": "full_text",
            "metadata": {
                "source_policy": "pretrain_text_sha_and_heldout_eval_text_sha_excluded",
                "source_family_overlap_with_pretrain": True,
                "exact_text_sha_overlap_with_v0_0_9_pretrain_election_policy": False,
                "source_path": row.get("source_path"),
                "source_file_name": row.get("source_file_name"),
                "source_sha256": row.get("source_sha256"),
                "text_sha256": text_sha,
                "doc_id": row.get("doc_id"),
                "chunk_id": row.get("chunk_id"),
                "page_start": row.get("page_start"),
                "page_end": row.get("page_end"),
                "election_rounds": row.get("election_rounds"),
                "material_type": row.get("material_type"),
                "chunk_kind": row.get("chunk_kind"),
            },
        }
        split_rows[split].append(out)
        counts[f"kept_{split}"] += 1

    for split, cap in [("train", train_cap), ("val", val_cap)]:
        if cap is not None and cap >= 0 and len(split_rows[split]) > cap:
            split_rows[split] = sorted(
                split_rows[split],
                key=lambda item: stable_hash(split, item["example_id"], item["text"]),
            )[:cap]
            counts[f"cap_{split}"] = cap

    audit = {
        "source": rel(rag_chunks),
        "pretrain_text_sha_reference": rel(pretrain_train),
        "heldout_eval_text_sha_reference": rel(heldout_eval),
        "counts": dict(counts),
        "text_sha_overlap_policy": "drop rows whose text_sha256 appears in election pretrain_train or heldout_eval_source",
        "source_family_overlap_note": (
            "DAPT rows are from the election clean corpus family. Exact text_sha overlap with the "
            "election pretrain_train file and heldout eval source is removed, but source-family overlap "
            "with earlier pretraining is intentionally documented rather than hidden."
        ),
    }
    return split_rows, audit


def copy_stage_tree(src_root: Path, dst_root: Path, stage: str) -> dict[str, str]:
    src = src_root / stage
    dst = dst_root / stage
    if not src.exists():
        raise FileNotFoundError(src)
    shutil.copytree(src, dst)
    return {str(path.relative_to(dst_root)): rel(path) for path in sorted(dst.rglob("*.jsonl"))}


def flatten_source_input_paths(source_input_paths: dict[str, Any]) -> set[str]:
    paths: set[str] = set()
    for value in source_input_paths.values():
        if isinstance(value, list):
            paths.update(str(item) for item in value)
        elif value:
            paths.add(str(value))
    return paths


def tokenizer_audit_dapt(
    *,
    tokenizer: Path,
    suite_dir: Path,
    seq_len: int,
    require_vocab_size: int,
) -> dict[str, Any]:
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    errors: list[str] = []
    if sp.get_piece_size() != require_vocab_size:
        errors.append(f"tokenizer_vocab_size_mismatch:{sp.get_piece_size()} != {require_vocab_size}")
    files: dict[str, Any] = {}
    for split in ["train", "val"]:
        path = suite_dir / "dapt" / f"{split}.jsonl"
        lengths: list[int] = []
        schema_errors = 0
        for line_no, row in iter_jsonl(path):
            if f"dapt_v0_0_9" not in str(row.get("schema_version") or ""):
                schema_errors += 1
            text = str(row.get("text") or "")
            lengths.append(len(sp.encode(text, out_type=int)))
            if lengths[-1] > seq_len:
                errors.append(f"dapt/{split}.jsonl line {line_no}:gt_seq_len:{lengths[-1]}")
        lengths.sort()
        files[f"dapt/{split}.jsonl"] = {
            "count": len(lengths),
            "max": max(lengths) if lengths else 0,
            "p50": lengths[int((len(lengths) - 1) * 0.50)] if lengths else 0,
            "p90": lengths[int((len(lengths) - 1) * 0.90)] if lengths else 0,
            "p99": lengths[int((len(lengths) - 1) * 0.99)] if lengths else 0,
            "gt_seq_len": sum(1 for value in lengths if value > seq_len),
            "schema_errors": schema_errors,
        }
        if schema_errors:
            errors.append(f"dapt/{split}.jsonl:schema_errors:{schema_errors}")
    return {
        "created_at": utc_now_iso(),
        "status": "pass" if not errors else "fail",
        "tokenizer": rel(tokenizer),
        "tokenizer_sha256": sha256_file(tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "seq_len": seq_len,
        "files": files,
        "blocking_errors": errors,
    }


def build_summary(report: dict[str, Any]) -> str:
    dapt_counts = report["counts"]["dapt"]
    lines = [
        f"# {report['dataset_id']} suite summary",
        "",
        f"- created_at: `{report['created_at']}`",
        f"- status: `{report['status']}`",
        f"- output_dir: `{report['output_dir']}`",
        f"- base_posttrain_pack: `{report['base_posttrain_pack']}`",
        "",
        "## Stage Counts",
        "",
        "| stage | train | val | eval |",
        "|---|---:|---:|---:|",
        f"| DAPT | {dapt_counts.get('train', 0)} | {dapt_counts.get('val', 0)} | - |",
        f"| SFT | {report['counts']['sft'].get('train', 0)} | {report['counts']['sft'].get('val', 0)} | {report['counts']['sft'].get('eval', 0)} |",
        f"| DPO | {report['counts']['dpo'].get('train', 0)} | {report['counts']['dpo'].get('val', 0)} | - |",
        f"| GRPO numeric | {report['counts']['grpo_numeric'].get('train', 0)} | {report['counts']['grpo_numeric'].get('val', 0)} | {report['counts']['grpo_numeric'].get('eval', 0)} |",
        "",
        "## Blocking Errors",
        "",
    ]
    if report["blocking_errors"]:
        lines.extend(f"- {item}" for item in report["blocking_errors"])
    else:
        lines.append("- 없음")
    lines.extend(
        [
            "",
            "## DAPT Policy",
            "",
            "- DAPT는 chat/instruction 데이터가 아니라 domain-adaptive continued pretraining text이다.",
            "- election pretrain_train 및 heldout_eval_source와 같은 text_sha256은 제외하였다.",
            "- source-family overlap 가능성은 숨기지 않고 manifest에 기록하였다.",
            "- 실제 학습에서는 base generation gate 통과 후 짧게 적용하고, 과반복을 피하기 위해 필요시 일반 pretrain replay를 런타임 mix로 둔다.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name")
    parser.add_argument("--base-posttrain-pack", type=Path, default=DEFAULT_BASE_POSTTRAIN)
    parser.add_argument("--pretrain-manifest", type=Path, default=DEFAULT_PRETRAIN_MANIFEST)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--schema-version-label", default="v0_0_9")
    parser.add_argument("--purpose-version", default="v0.0.9")
    parser.add_argument("--dapt-train-cap", type=int, default=-1)
    parser.add_argument("--dapt-val-cap", type=int, default=-1)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--require-tokenizer-vocab-size", type=int, default=80000)
    args = parser.parse_args()

    run_name = args.run_name or f"v0_0_9_posttrain_suite_{utc_now_id()}"
    out_dir = args.output_root / run_name
    if out_dir.exists():
        raise SystemExit(f"output directory already exists: {out_dir}")
    for path in [args.base_posttrain_pack, args.pretrain_manifest, args.tokenizer]:
        if not path.exists():
            raise SystemExit(f"missing required path: {path}")
    out_dir.mkdir(parents=True)

    dapt_splits, dapt_audit = build_dapt_rows(
        schema_label=args.schema_version_label,
        train_cap=None if args.dapt_train_cap < 0 else args.dapt_train_cap,
        val_cap=None if args.dapt_val_cap < 0 else args.dapt_val_cap,
    )
    write_jsonl(out_dir / "dapt/train.jsonl", dapt_splits["train"])
    write_jsonl(out_dir / "dapt/val.jsonl", dapt_splits["val"])
    copied = {}
    for stage in ["sft", "dpo", "grpo_numeric"]:
        copied.update(copy_stage_tree(args.base_posttrain_pack, out_dir, stage))

    base_manifest = json.loads((args.base_posttrain_pack / "manifest.json").read_text(encoding="utf-8"))
    pretrain_manifest = json.loads(args.pretrain_manifest.read_text(encoding="utf-8"))
    pretrain_paths = flatten_source_input_paths(pretrain_manifest.get("source_input_paths") or {})
    input_paths = {
        "dapt_election_rag_chunks": ELECTION_DIR / "rag_chunks.jsonl",
        "base_posttrain_manifest": args.base_posttrain_pack / "manifest.json",
    }
    base_inputs = {
        key: value.get("path")
        for key, value in (base_manifest.get("input_fingerprints") or {}).items()
        if value.get("path")
    }
    suite_input_path_values = {rel(path) for path in input_paths.values()} | set(base_inputs.values())
    exact_input_overlap = sorted(pretrain_paths & suite_input_path_values)
    forbidden_parts = ["/posttrain/", "/sft/", "/dpo/", "/eval/", "/public_benchmarks/"]
    forbidden_pretrain_hits = sorted(
        path
        for path in pretrain_paths
        if any(part in f"/{path}".replace("\\", "/").lower() for part in forbidden_parts)
    )

    dapt_tokenizer_audit = tokenizer_audit_dapt(
        tokenizer=args.tokenizer,
        suite_dir=out_dir,
        seq_len=args.seq_len,
        require_vocab_size=args.require_tokenizer_vocab_size,
    )
    blocking_errors: list[str] = []
    if not dapt_splits["train"]:
        blocking_errors.append("dapt_train_empty")
    if exact_input_overlap:
        blocking_errors.append(f"exact_pretrain_suite_input_path_overlap:{len(exact_input_overlap)}")
    if forbidden_pretrain_hits:
        blocking_errors.append(f"forbidden_pretrain_input_paths:{len(forbidden_pretrain_hits)}")
    if dapt_tokenizer_audit["status"] != "pass":
        blocking_errors.append("dapt_tokenizer_audit_fail")

    counts = {
        "dapt": {split: len(rows) for split, rows in dapt_splits.items()},
        "sft": (base_manifest.get("counts") or {}).get("sft", {}),
        "dpo": (base_manifest.get("counts") or {}).get("dpo", {}),
        "grpo_numeric": (base_manifest.get("counts") or {}).get("grpo_numeric", {}),
    }
    trainable_files = {
        "dapt/train.jsonl": True,
        "dapt/val.jsonl": False,
        "sft/train.jsonl": True,
        "sft/val.jsonl": False,
        "sft/eval.jsonl": False,
        "dpo/train.jsonl": True,
        "dpo/val.jsonl": False,
        "grpo_numeric/train.jsonl": True,
        "grpo_numeric/val.jsonl": False,
        "grpo_numeric/eval.jsonl": False,
    }
    manifest = {
        "dataset_id": run_name,
        "schema_version_label": args.schema_version_label,
        "purpose": args.purpose_version,
        "created_at": utc_now_iso(),
        "output_dir": rel(out_dir),
        "base_posttrain_pack": rel(args.base_posttrain_pack),
        "pretrain_manifest": rel(args.pretrain_manifest),
        "tokenizer": rel(args.tokenizer),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "base_gate_required": True,
        "stage_order": ["base_gate", "dapt", "sft", "dpo", "grpo_numeric"],
        "counts": counts,
        "trainable_files": trainable_files,
        "training_glob_policy": {
            "policy": "recursive globs are forbidden; train only the explicit stage train files listed here",
            "dapt": ["dapt/train.jsonl"],
            "sft": ["sft/train.jsonl"],
            "dpo": ["dpo/train.jsonl"],
            "grpo_numeric": ["grpo_numeric/train.jsonl"],
            "never_train": [
                "dapt/val.jsonl",
                "sft/val.jsonl",
                "sft/eval.jsonl",
                "dpo/val.jsonl",
                "grpo_numeric/val.jsonl",
                "grpo_numeric/eval.jsonl",
            ],
        },
        "stage_policy": {
            "dapt": (
                "Domain-adaptive continued pretraining text. Use only after base generation gate pass. "
                "Do not report as instruction following improvement by itself."
            ),
            "sft": "Use after DAPT/base gate. Optimize chat format, EOS, grounded answers, refusal, numeric format.",
            "dpo": "Use after SFT gate. Maywell preference remains excluded due label inversion risk.",
            "grpo_numeric": "Use after reward parser and trainer smoke. Restrict to numeric/table verifiable reward first.",
        },
        "dapt_audit": dapt_audit,
        "dapt_tokenizer_audit": dapt_tokenizer_audit,
        "copied_stage_files": copied,
        "input_fingerprints": {
            key: file_fingerprint(path)
            for key, path in input_paths.items()
        }
        | {
            f"base:{key}": value
            for key, value in (base_manifest.get("input_fingerprints") or {}).items()
        },
        "audit_reference_fingerprints": {
            "dapt_exclude_election_pretrain_train": file_fingerprint(ELECTION_DIR / "pretrain_train.jsonl"),
            "dapt_exclude_election_heldout_eval_source": file_fingerprint(ELECTION_DIR / "heldout_eval_source.jsonl"),
        },
        "lineage_audit": {
            "pretrain_source_path_count": len(pretrain_paths),
            "suite_input_path_count": len(suite_input_path_values),
            "exact_pretrain_suite_input_path_overlap_count": len(exact_input_overlap),
            "exact_pretrain_suite_input_path_overlap_sample": exact_input_overlap[:20],
            "forbidden_pretrain_hits_count": len(forbidden_pretrain_hits),
            "forbidden_pretrain_hits_sample": forbidden_pretrain_hits[:20],
            "content_overlap_checked": "partial_for_dapt_text_sha_only",
            "content_overlap_note": (
                "DAPT excludes exact text_sha256 overlap with election pretrain_train and heldout_eval_source. "
                "SFT/DPO/GRPO are audited at path/split level; the full pretrain token pack does not retain raw text."
            ),
        },
        "known_risks": [
            "DAPT train is small and should be short; excessive epochs can overfit official-domain phrasing.",
            "DAPT source-family overlaps with election clean corpus; exact text_sha overlap with election pretrain/eval is removed.",
            "SFT/DPO/GRPO must not start for an official candidate until the base generation gate passes.",
            "Public benchmark macro must remain a support signal, not the sole best-checkpoint gate.",
        ],
        "blocking_errors": blocking_errors,
        "status": "pass" if not blocking_errors else "fail",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "suite_summary.md").write_text(build_summary(manifest), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not blocking_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
