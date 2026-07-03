#!/usr/bin/env python3
"""Extract and inventory make_llm raw archive folders."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path("/DATA/castle/projects/make_llm")
RAW_ZIP_ROOT = PROJECT / "data/00_raw_zips"
EXTRACTED_RAW_ROOT = PROJECT / "data/01_extracted"
MANIFEST_ROOT = PROJECT / "data/manifests"
REVIEW_DIR = PROJECT / "results/00_data_audit"
NOTES_DIR = PROJECT / "notes"


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")


def safe_name(value: str) -> str:
    value = value.strip().replace(" ", "_")
    value = re.sub(r"[^\w가-힣.\-]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_") or "unnamed"


def dataset_id(path: Path) -> str:
    return path.name.split(".", 1)[0]


def dataset_slug(path: Path) -> str:
    return safe_name(path.name)


def infer_split(path: Path) -> str:
    parts = set(path.parts)
    text = str(path)
    if "Training" in parts or "1.Training" in parts or "train" in parts:
        return "Training"
    if "Validation" in parts or "2.Validation" in parts or "val" in parts:
        return "Validation"
    if "Sublabel" in parts or "sublabel" in parts:
        return "Sublabel"
    return "unknown"


def infer_kind(path: Path) -> str:
    text = str(path)
    parts = set(path.parts)
    if "원천데이터" in text or "01.원천데이터" in text or "source" in parts:
        return "source"
    if "라벨링데이터" in text or "02.라벨링데이터" in text or "label" in parts:
        return "label"
    if "Sublabel" in text or "sublabel" in parts:
        return "sublabel"
    return "unknown"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def safe_member_path(name: str) -> Path | None:
    # AI Hub archives sometimes store names with a leading slash. Treat all
    # members as relative paths, and ignore traversal attempts.
    cleaned = name.replace("\\", "/").lstrip("/")
    if not cleaned:
        return None
    rel = Path(cleaned)
    if rel.is_absolute() or any(part == ".." for part in rel.parts):
        return None
    return rel


def zip_stats(zip_path: Path) -> dict[str, object]:
    with zipfile.ZipFile(zip_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
    extensions = Counter(Path(i.filename).suffix.lower() or "<none>" for i in infos)
    return {
        "file_count": len(infos),
        "uncompressed_bytes": sum(i.file_size for i in infos),
        "extensions": ";".join(f"{k}:{v}" for k, v in sorted(extensions.items())),
    }


def extract_zip(zip_path: Path, destination: Path, force: bool = False) -> dict[str, object]:
    destination.mkdir(parents=True, exist_ok=True)
    done_path = destination / ".extraction_complete.json"
    if done_path.exists() and not force:
        return {"status": "skipped_existing", "extracted_files": None}

    tmp_destination = destination.with_name(destination.name + ".tmp_extract")
    if tmp_destination.exists():
        shutil.rmtree(tmp_destination)
    tmp_destination.mkdir(parents=True)

    extracted = 0
    skipped = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = safe_member_path(info.filename)
            if rel is None:
                skipped += 1
                continue
            out_path = tmp_destination / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted += 1

    if destination.exists():
        shutil.rmtree(destination)
    tmp_destination.rename(destination)
    done_path = destination / ".extraction_complete.json"
    done_path.write_text(
        json.dumps(
            {
                "zip_path": str(zip_path),
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "extracted_files": extracted,
                "skipped_members": skipped,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"status": "extracted", "extracted_files": extracted, "skipped_members": skipped}


def iter_dataset_dirs(selected: set[str] | None) -> list[Path]:
    dirs = [p for p in RAW_ZIP_ROOT.iterdir() if p.is_dir()]
    dirs = sorted(dirs, key=lambda p: p.name)
    if selected:
        dirs = [p for p in dirs if dataset_id(p) in selected]
    return dirs


def destination_for_zip(dataset_dir: Path, zip_path: Path) -> Path:
    did = dataset_id(dataset_dir)
    split = infer_split(zip_path)
    kind = infer_kind(zip_path)
    split_dir = {"Training": "train", "Validation": "val", "Sublabel": "sublabel"}.get(split, "misc")
    kind_dir = {"source": "source", "label": "label", "sublabel": ""}.get(kind, "misc")
    if kind_dir:
        return EXTRACTED_RAW_ROOT / did / split_dir / kind_dir / safe_name(zip_path.stem)
    return EXTRACTED_RAW_ROOT / did / split_dir / safe_name(zip_path.stem)


def build_archive_rows(dataset_dirs: list[Path], run_stamp: str, force: bool) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset_dir in dataset_dirs:
        did = dataset_id(dataset_dir)
        print(f"[dataset] {dataset_dir.name}", flush=True)
        for zip_path in sorted(dataset_dir.rglob("*.zip")):
            destination = destination_for_zip(dataset_dir, zip_path)
            stats = zip_stats(zip_path)
            extraction = extract_zip(zip_path, destination, force=force)
            row = {
                "run_stamp_utc": run_stamp,
                "dataset_id": did,
                "dataset_name": dataset_dir.name,
                "split": infer_split(zip_path),
                "kind": infer_kind(zip_path),
                "zip_name": zip_path.name,
                "zip_bytes": zip_path.stat().st_size,
                "zip_sha256": sha256_file(zip_path),
                "member_count": stats["file_count"],
                "uncompressed_bytes": stats["uncompressed_bytes"],
                "extensions": stats["extensions"],
                "extract_status": extraction["status"],
                "extracted_files": extraction.get("extracted_files"),
                "skipped_members": extraction.get("skipped_members", 0),
                "zip_path": str(zip_path),
                "extract_path": str(destination),
            }
            rows.append(row)
            print(
                f"  {zip_path.name}: {row['extract_status']} "
                f"members={row['member_count']} out={destination}",
                flush=True,
            )
    return rows


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_dataset_summary(rows: list[dict[str, object]], run_stamp: str, summary_path: Path, note_path: Path) -> None:
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset_id"]].append(row)

    summary: dict[str, object] = {
        "run_stamp_utc": run_stamp,
        "raw_zip_root": str(RAW_ZIP_ROOT),
        "extracted_raw_root": str(EXTRACTED_RAW_ROOT),
        "datasets": {},
    }
    lines = [
        "# make_llm raw 폴더 압축해제 및 정리",
        "",
        f"Date: {run_stamp[:10]} {run_stamp[11:]} UTC",
        "Project: `/DATA/castle/projects/make_llm`",
        "",
        "## Scope",
        "",
        f"- Raw zip root: `{RAW_ZIP_ROOT}`",
        f"- Extracted raw root: `{EXTRACTED_RAW_ROOT}`",
        f"- Manifest root: `{MANIFEST_ROOT}`",
        f"- Review summary JSON: `{summary_path}`",
        "",
        "## Dataset Summary",
        "",
        "| dataset | archives | members | compressed_gib | uncompressed_gib | extracted_root |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for did, dataset_rows in sorted(by_dataset.items()):
        dataset_name = str(dataset_rows[0]["dataset_name"])
        archives = len(dataset_rows)
        members = sum(int(r["member_count"]) for r in dataset_rows)
        zip_bytes = sum(int(r["zip_bytes"]) for r in dataset_rows)
        raw_bytes = sum(int(r["uncompressed_bytes"]) for r in dataset_rows)
        extracted_root = EXTRACTED_RAW_ROOT / did
        summary["datasets"][did] = {
            "dataset_name": dataset_name,
            "archives": archives,
            "members": members,
            "compressed_bytes": zip_bytes,
            "uncompressed_bytes": raw_bytes,
            "extract_root": str(extracted_root),
            "by_split_kind": {},
        }
        split_kind = defaultdict(lambda: {"archives": 0, "members": 0, "uncompressed_bytes": 0})
        for row in dataset_rows:
            key = f"{row['split']}::{row['kind']}"
            split_kind[key]["archives"] += 1
            split_kind[key]["members"] += int(row["member_count"])
            split_kind[key]["uncompressed_bytes"] += int(row["uncompressed_bytes"])
        summary["datasets"][did]["by_split_kind"] = dict(sorted(split_kind.items()))
        lines.append(
            f"| {dataset_name} | {archives} | {members} | {zip_bytes / 1024**3:.2f} | {raw_bytes / 1024**3:.2f} | `{extracted_root}` |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Original zip files live under `projects/make_llm/data/00_raw_zips/`.",
            "- Extraction strips leading slashes from zip members and writes a `.extraction_complete.json` marker in each extracted archive directory.",
            "- Manifest rows include zip SHA-256, member counts, byte sizes, archive paths, and extraction paths.",
            "- Some zip entry names from AI Hub archives are mojibake when listed by standard zip tooling; downstream processing should prefer JSON metadata fields when available.",
        ]
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    note_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", help="Dataset numeric ids to process, e.g. 022 030. Default: all.")
    parser.add_argument("--force", action="store_true", help="Re-extract archives even if completion markers exist.")
    args = parser.parse_args()

    run_stamp = stamp()
    selected = set(args.datasets) if args.datasets else None
    dataset_dirs = iter_dataset_dirs(selected)
    if not dataset_dirs:
        print("No dataset directories selected.", file=sys.stderr)
        return 1

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    rows = build_archive_rows(dataset_dirs, run_stamp, force=args.force)
    if not rows:
        print("No zip archives found.", file=sys.stderr)
        return 1

    manifest_path = MANIFEST_ROOT / f"make_llm_{run_stamp}_raw_archive_manifest.csv"
    summary_path = REVIEW_DIR / f"make_llm_{run_stamp}_raw_archive_summary.json"
    note_path = NOTES_DIR / f"make_llm_{run_stamp}_raw_압축해제_정리.md"

    write_csv(rows, manifest_path)
    write_dataset_summary(rows, run_stamp, summary_path, note_path)

    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "summary": str(summary_path),
                "note": str(note_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
