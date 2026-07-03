#!/usr/bin/env python3
"""Audit AIHub 029 purchased-books corpus upload and zip integrity."""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_ROOT = PROJECT / "data/029.대규모 구매도서 기반 한국어 말뭉치 데이터"
DEFAULT_OUTPUT_ROOT = PROJECT / "results/01_data_preprocessing/029_purchased_books"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def classify(path: Path, root: Path) -> tuple[str, str]:
    rel_parts = path.relative_to(root).parts
    split = "unknown"
    kind = "unknown"
    if any("1.Training" in part for part in rel_parts):
        split = "train"
    elif any("2.Validation" in part for part in rel_parts):
        split = "validation"
    if "원천데이터" in rel_parts:
        kind = "source"
    elif "라벨링데이터" in rel_parts:
        kind = "label"
    return split, kind


def snapshot(root: Path) -> dict[str, Any]:
    files = sorted(path for path in root.rglob("*") if path.is_file())
    entries = []
    total_bytes = 0
    latest_mtime = 0.0
    counts_by_bucket: Counter[str] = Counter()
    bytes_by_bucket: Counter[str] = Counter()
    ext_counts: Counter[str] = Counter()
    for path in files:
        stat = path.stat()
        total_bytes += stat.st_size
        latest_mtime = max(latest_mtime, stat.st_mtime)
        split, kind = classify(path, root)
        bucket = f"{split}:{kind}"
        counts_by_bucket[bucket] += 1
        bytes_by_bucket[bucket] += stat.st_size
        ext_counts[path.suffix.lower() or "<none>"] += 1
        entries.append(
            {
                "path": str(path.relative_to(root)),
                "bytes": stat.st_size,
                "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "split": split,
                "kind": kind,
                "suffix": path.suffix.lower(),
            }
        )
    return {
        "created_at_utc": utc_now(),
        "root": str(root),
        "file_count": len(files),
        "zip_count": sum(1 for path in files if path.suffix.lower() == ".zip"),
        "total_bytes": total_bytes,
        "latest_mtime_utc": datetime.fromtimestamp(latest_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if latest_mtime
        else None,
        "counts_by_bucket": dict(sorted(counts_by_bucket.items())),
        "bytes_by_bucket": dict(sorted(bytes_by_bucket.items())),
        "extension_counts": dict(sorted(ext_counts.items())),
        "files": entries,
    }


def stable_enough(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return (
        first["file_count"] == second["file_count"]
        and first["zip_count"] == second["zip_count"]
        and first["total_bytes"] == second["total_bytes"]
        and first["latest_mtime_utc"] == second["latest_mtime_utc"]
    )


def audit_zip(path: Path, root: Path) -> dict[str, Any]:
    split, kind = classify(path, root)
    row: dict[str, Any] = {
        "path": str(path.relative_to(root)),
        "bytes": path.stat().st_size,
        "split": split,
        "kind": kind,
        "status": "pending",
        "member_count": 0,
        "uncompressed_bytes": 0,
        "member_extension_counts": {},
        "bad_member": None,
        "error": None,
    }
    try:
        with zipfile.ZipFile(path) as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            row["member_count"] = len(infos)
            row["uncompressed_bytes"] = sum(info.file_size for info in infos)
            ext_counts: Counter[str] = Counter()
            for info in infos:
                ext_counts[Path(info.filename).suffix.lower() or "<none>"] += 1
            row["member_extension_counts"] = dict(sorted(ext_counts.items()))
            bad = zf.testzip()
            if bad is None:
                row["status"] = "pass"
            else:
                row["status"] = "fail"
                row["bad_member"] = bad
    except Exception as exc:  # noqa: BLE001 - audit should record any zip failure.
        row["status"] = "fail"
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    latest = report["snapshot_after_wait"] if report.get("snapshot_after_wait") else report["snapshot_before_wait"]
    zip_summary = report.get("zip_summary") or {}
    lines = [
        "# 029 구매도서 말뭉치 업로드 감사",
        "",
        f"- created_at_utc: `{report['created_at_utc']}`",
        f"- root: `{latest['root']}`",
        f"- upload_stable: `{report['upload_stable']}`",
        f"- file_count: `{latest['file_count']}`",
        f"- zip_count: `{latest['zip_count']}`",
        f"- total_bytes: `{latest['total_bytes']}`",
        f"- latest_mtime_utc: `{latest['latest_mtime_utc']}`",
        "",
        "## Bucket Counts",
        "",
    ]
    for bucket, count in latest["counts_by_bucket"].items():
        lines.append(f"- `{bucket}`: `{count}` files")
    lines.extend(["", "## Zip Integrity", ""])
    if not report.get("zip_audits"):
        lines.append("- zip integrity was not run.")
    else:
        for key, value in zip_summary.items():
            lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--stability-wait-seconds", type=float, default=120.0)
    parser.add_argument("--test-zips", action="store_true")
    parser.add_argument("--allow-unstable-zip-test", action="store_true")
    parser.add_argument("--max-zips", type=int, default=None)
    args = parser.parse_args()

    if not args.root.exists():
        raise SystemExit(f"missing 029 root: {args.root}")
    output_dir = args.output_dir or DEFAULT_OUTPUT_ROOT / datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=False)

    first = snapshot(args.root)
    second = None
    if args.stability_wait_seconds > 0:
        time.sleep(args.stability_wait_seconds)
        second = snapshot(args.root)
    upload_stable = stable_enough(first, second) if second else True

    zip_audits: list[dict[str, Any]] = []
    if args.test_zips and (upload_stable or args.allow_unstable_zip_test):
        zips = sorted(path for path in args.root.rglob("*.zip") if path.is_file())
        if args.max_zips is not None:
            zips = zips[: args.max_zips]
        for path in zips:
            zip_audits.append(audit_zip(path, args.root))

    zip_status_counts: Counter[str] = Counter(row["status"] for row in zip_audits)
    member_ext_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in zip_audits:
        bucket = f"{row['split']}:{row['kind']}"
        for ext, count in row["member_extension_counts"].items():
            member_ext_counts[bucket][ext] += count

    report = {
        "created_at_utc": utc_now(),
        "script": "scripts/audit_029_purchased_books.py",
        "root": str(args.root),
        "output_dir": str(output_dir),
        "stability_wait_seconds": args.stability_wait_seconds,
        "upload_stable": upload_stable,
        "snapshot_before_wait": first,
        "snapshot_after_wait": second,
        "zip_test_requested": args.test_zips,
        "allow_unstable_zip_test": args.allow_unstable_zip_test,
        "zip_summary": {
            "tested_zips": len(zip_audits),
            "status_counts": dict(sorted(zip_status_counts.items())),
            "member_extensions_by_bucket": {
                key: dict(sorted(counter.items())) for key, counter in sorted(member_ext_counts.items())
            },
        },
        "zip_audits": zip_audits,
        "notes": [
            "This audit records file structure and zip integrity only.",
            "It does not extract or publish raw book text.",
            "Run preprocessing only after upload_stable=true and all required zip files pass integrity checks.",
        ],
    }
    (output_dir / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(output_dir / "audit.md", report)
    print(json.dumps({k: report[k] for k in ["output_dir", "upload_stable", "zip_summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
