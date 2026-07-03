#!/usr/bin/env python3
"""Rescue clean election/policy raw CPT rows from the old noisy dapt bucket.

The old ``dapt/`` bucket mixes useful Korean election-policy prose with badly
decoded table/OCR rows. This builder does not restore that bucket as-is. It
copies the current clean CPT pack and adds only rows that pass strict text
quality heuristics under a clearer name: ``cpt_policy_raw_clean``.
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


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_BASE_PACK = (
    PROJECT
    / "data/05_datasets/posttrain/v0_0_9_posttrain_clean_cpt_policy_2026-06-13_131105"
)
DEFAULT_OLD_DAPT = (
    PROJECT
    / "data/05_datasets/posttrain/v0_0_9_posttrain_repair_curriculum_2026-06-12_074210/dapt"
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
WEIRD_RE = re.compile(r"(?:[A-Z_\[\]\\`^]{2,}[UOS][A-Z_\[\]\\`^]*|[㐀-䶿⺀-⻿]{2,}|[\\\[\]`_^]{4,})")


def utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def canonical_hash(text: str) -> str:
    return hashlib.sha256(SPACE_RE.sub("", text).encode("utf-8", errors="replace")).hexdigest()


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, 1):
            if line.strip():
                yield line_no, json.loads(line)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def quality_decision(text: str) -> tuple[bool, dict[str, Any]]:
    hangul = len(HANGUL_RE.findall(text))
    cjk = len(CJK_RE.findall(text))
    cjk_ratio = cjk / max(1, hangul)
    weird_hits = len(WEIRD_RE.findall(text))
    control_hits = len(CONTROL_RE.findall(text))
    safety = bool(
        "\ufffd" in text
        or EMAIL_RE.search(text)
        or RRN_RE.search(text)
        or PHONE_RE.search(text)
        or MOJIBAKE_RE.search(text)
        or control_hits
    )
    keep = (
        len(text) >= 700
        and hangul >= 250
        and cjk_ratio <= 0.05
        and weird_hits <= 2
        and not safety
    )
    return keep, {
        "char_len": len(text),
        "hangul_chars": hangul,
        "cjk_chars": cjk,
        "cjk_to_hangul_ratio": round(cjk_ratio, 6),
        "weird_pattern_hits": weird_hits,
        "control_hits": control_hits,
        "safety_issue": safety,
    }


def rescue_rows(old_dapt_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    rescued: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    seen = set()
    drop_reasons = Counter()
    by_source = Counter()
    by_source_keep = Counter()

    for split in ["train", "val"]:
        for line_no, row in iter_jsonl(old_dapt_dir / f"{split}.jsonl"):
            text = row.get("text", "")
            keep, metrics = quality_decision(text)
            md = dict(row.get("metadata", {}))
            source_name = md.get("source_file_name", "unknown")
            by_source[source_name] += 1

            if not keep:
                if metrics["safety_issue"]:
                    drop_reasons["safety_issue"] += 1
                elif metrics["hangul_chars"] < 250:
                    drop_reasons["low_hangul"] += 1
                elif metrics["cjk_to_hangul_ratio"] > 0.05:
                    drop_reasons["cjk_or_ocr_noise"] += 1
                elif metrics["weird_pattern_hits"] > 2:
                    drop_reasons["weird_encoded_table"] += 1
                elif metrics["char_len"] < 700:
                    drop_reasons["too_short"] += 1
                else:
                    drop_reasons["other"] += 1
                continue

            digest = canonical_hash(text)
            if digest in seen:
                drop_reasons["duplicate_text"] += 1
                continue
            seen.add(digest)
            by_source_keep[source_name] += 1

            md.update(
                {
                    "rescued_from": "dapt_election_policy_raw_bucket",
                    "rescue_filter": "hangul>=250,cjk_ratio<=0.05,weird<=2,no_safety_issue,len>=700",
                    "rescue_quality_metrics": metrics,
                    "old_example_id": row.get("example_id"),
                    "old_split": split,
                    "old_line_no": line_no,
                }
            )
            new_row = dict(row)
            old_id = str(row.get("example_id", f"{split}:{line_no}"))
            new_row["schema_version"] = "make_llm_cpt_policy_raw_clean_v0_0_9"
            new_row["example_id"] = "cpt_policy_raw_clean:" + hashlib.sha256(
                old_id.encode("utf-8")
            ).hexdigest()[:20]
            new_row["source_group"] = "cpt_policy_raw_clean"
            new_row["task_type"] = "continued_pretraining_policy_raw_clean"
            new_row["metadata"] = md
            rescued[split].append(new_row)

    report = {
        "old_dapt_dir": rel(old_dapt_dir),
        "rescued_counts": {k: len(v) for k, v in rescued.items()},
        "rescued_total": sum(len(v) for v in rescued.values()),
        "drop_reasons": dict(drop_reasons),
        "source_total": dict(by_source),
        "source_keep": dict(by_source_keep),
    }
    return rescued, report


def validate_pack(out_dir: Path) -> dict[str, Any]:
    files = {}
    blocking = []
    for path in sorted(out_dir.glob("*/*.jsonl")):
        rel_name = str(path.relative_to(out_dir))
        ids = set()
        dup_ids = 0
        safety_hits = 0
        cjk_suspicious = 0
        count = 0
        for _, row in iter_jsonl(path):
            count += 1
            row_id = row.get("example_id") or row.get("id")
            if row_id in ids:
                dup_ids += 1
            ids.add(row_id)
            text = "\n".join(
                str(row.get(k, ""))
                for k in ["text", "prompt", "completion", "chosen", "rejected", "answer", "reference_answer"]
                if isinstance(row.get(k, ""), str)
            )
            keep, metrics = quality_decision(text)
            if metrics["safety_issue"]:
                safety_hits += 1
            if metrics["cjk_to_hangul_ratio"] > 0.3 and metrics["cjk_chars"] >= 20:
                cjk_suspicious += 1
        files[rel_name] = {
            "count": count,
            "duplicate_ids": dup_ids,
            "safety_hits": safety_hits,
            "cjk_ocr_suspicious": cjk_suspicious,
        }
        if dup_ids:
            blocking.append(f"{rel_name}:duplicate_ids:{dup_ids}")
        if rel_name.startswith("cpt_policy_raw_clean/") and (safety_hits or cjk_suspicious):
            blocking.append(f"{rel_name}:quality_fail")
    return {
        "created_at": utc_now_iso(),
        "status": "pass" if not blocking else "fail",
        "blocking_errors": blocking,
        "files": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    parser.add_argument("--old-dapt-dir", type=Path, default=DEFAULT_OLD_DAPT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-name", default=None)
    args = parser.parse_args()

    base_pack = args.base_pack.resolve()
    old_dapt_dir = args.old_dapt_dir.resolve()
    output_name = args.output_name or f"v0_0_9_posttrain_clean_cpt_policy_raw_rescue_{utc_now_id()}"
    out_dir = (args.output_root / output_name).resolve()
    if out_dir.exists():
        raise SystemExit(f"output already exists: {out_dir}")

    shutil.copytree(base_pack, out_dir, ignore=shutil.ignore_patterns("SUPERSEDED_BY.md"))

    rescued, rescue_report = rescue_rows(old_dapt_dir)
    write_jsonl(out_dir / "cpt_policy_raw_clean/train.jsonl", rescued["train"])
    write_jsonl(out_dir / "cpt_policy_raw_clean/val.jsonl", rescued["val"])

    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset_id"] = output_name
    manifest["base_pack"] = rel(base_pack)
    manifest["policy"]["rescued_policy_raw_clean"] = True
    manifest["policy"]["old_dapt_restored_as_is"] = False
    manifest["policy"]["old_dapt_recovered_bucket"] = "cpt_policy_raw_clean"
    manifest["trainable_files"]["cpt_policy_raw_clean/train.jsonl"] = True
    manifest["trainable_files"]["cpt_policy_raw_clean/val.jsonl"] = False
    manifest["rescue_report"] = "policy_raw_rescue_report.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    validation = validate_pack(out_dir)
    (out_dir / "policy_raw_rescue_report.json").write_text(
        json.dumps(rescue_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "policy_raw_rescue_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    readme = f"""# v0.0.9 policy raw rescue pack

created_at: `{utc_now_iso()}`

이 pack은 기존 clean CPT policy pack에 `cpt_policy_raw_clean/`을 추가한 후보이다.
기존 `dapt/` bucket을 그대로 되살린 것이 아니라, OCR/인코딩 노이즈가 낮은 row만 선별하였다.

| item | value |
|---|---:|
| old dapt rows | 345 |
| rescued train | {len(rescued['train'])} |
| rescued val | {len(rescued['val'])} |
| rescued total | {rescue_report['rescued_total']} |
| validation status | {validation['status']} |

보고서에는 `dapt/`를 그대로 사용했다고 쓰지 않는다. “노이즈가 큰 raw DAPT bucket은 그대로 쓰지 않고, 정상 한글 서술 row만 `cpt_policy_raw_clean`으로 복구하였다”라고 쓴다.
"""
    (out_dir / "POLICY_RAW_RESCUE_README.md").write_text(readme, encoding="utf-8")

    print(json.dumps({"output": rel(out_dir), "rescued_total": rescue_report["rescued_total"], "validation": validation["status"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
