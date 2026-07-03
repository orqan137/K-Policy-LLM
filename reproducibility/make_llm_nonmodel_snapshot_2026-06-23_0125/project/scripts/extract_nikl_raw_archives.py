#!/usr/bin/env python3
"""Extract top-level NIKL raw zip archives into organized source folders."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path("/DATA/castle/projects/make_llm")
RAW_ROOT = PROJECT / "data/00_raw_zips"
EXTRACTED_ROOT = PROJECT / "data/01_extracted"
MANIFEST_ROOT = PROJECT / "data/manifests"
AUDIT_ROOT = PROJECT / "results/00_data_audit"
NOTES_ROOT = PROJECT / "notes"


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_member_path(name: str) -> Path | None:
    cleaned = name.replace("\\", "/").lstrip("/")
    if not cleaned:
        return None
    path = Path(cleaned)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        return None
    return path


def source_for(zip_path: Path) -> tuple[str, str, str]:
    name = zip_path.name
    if name.startswith("NIKL_KParlty"):
        return "nikl_kparlty_2021", "assembly_minutes", "pretrain_assembly"
    if name.startswith("NIKL_SBSC") or name.startswith("NIKL_SC"):
        return "nikl_assembly_summary", "assembly_summary_analysis", "review_for_sft_eval"
    if "NEWSPAPER" in name:
        return "nikl_newspaper", "news_article", "pretrain_tokenizer"
    return "nikl_misc", "unknown", "review"


def is_open_for_write(path: Path) -> bool:
    try:
        result = subprocess.run(
            ["lsof", str(path)],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except FileNotFoundError:
        return False
    lines = [line for line in result.stdout.splitlines()[1:] if line.strip()]
    return any("w" in line.split()[3] for line in lines if len(line.split()) >= 4)


def zip_stats(zip_path: Path) -> dict[str, object]:
    with zipfile.ZipFile(zip_path) as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        bad_member = zf.testzip()
    extensions = Counter(Path(info.filename).suffix.lower() or "<none>" for info in infos)
    return {
        "zip_status": "ok" if bad_member is None else "bad_member",
        "bad_member": bad_member,
        "entries": len(infos),
        "json_entries": sum(1 for info in infos if Path(info.filename).suffix.lower() == ".json"),
        "pdf_entries": sum(1 for info in infos if Path(info.filename).suffix.lower() == ".pdf"),
        "uncompressed_bytes": sum(info.file_size for info in infos),
        "extensions": ";".join(f"{key}:{value}" for key, value in sorted(extensions.items())),
        "sample_json_path": next((info.filename for info in infos if Path(info.filename).suffix.lower() == ".json"), ""),
    }


def extract_zip(zip_path: Path, destination: Path, force: bool) -> dict[str, object]:
    done_path = destination / ".extraction_complete.json"
    if done_path.exists() and not force:
        return {"extract_status": "skipped_existing", "extracted_files": None, "skipped_members": 0}

    tmp_destination = destination.with_name(destination.name + ".tmp_extract")
    if tmp_destination.exists():
        shutil.rmtree(tmp_destination)
    tmp_destination.mkdir(parents=True, exist_ok=True)

    extracted = 0
    skipped = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member = safe_member_path(info.filename)
            if member is None:
                skipped += 1
                continue
            output = tmp_destination / member
            output.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, output.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted += 1

    if destination.exists():
        shutil.rmtree(destination)
    tmp_destination.rename(destination)
    marker = {
        "source_zip": rel(zip_path),
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "extracted_files": extracted,
        "skipped_members": skipped,
    }
    done_path.write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"extract_status": "extracted", "extracted_files": extracted, "skipped_members": skipped}


def candidate_zips(include_uploading: bool, only: set[str] | None) -> list[Path]:
    zips = sorted(RAW_ROOT.glob("NIKL*.zip"))
    if only:
        zips = [path for path in zips if path.name in only]
    if include_uploading:
        return zips
    return [path for path in zips if not is_open_for_write(path)]


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_note(rows: list[dict[str, object]], note_path: Path, run_stamp: str) -> None:
    by_dataset: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row["source_dataset"])].append(row)

    lines = [
        "# make_llm NIKL raw zip 해제 정리",
        "",
        f"Date: {run_stamp[:10]} {run_stamp[11:]} UTC",
        "Project: `/DATA/castle/projects/make_llm`",
        "",
        "## Summary",
        "",
        "| source_dataset | archives | status | json_entries | uncompressed_gib | extracted_root |",
        "|---|---:|---|---:|---:|---|",
    ]
    for dataset, dataset_rows in sorted(by_dataset.items()):
        statuses = ",".join(sorted({str(row["extract_status"]) for row in dataset_rows}))
        json_entries = sum(int(row["json_entries"]) for row in dataset_rows)
        raw_bytes = sum(int(row["uncompressed_bytes"]) for row in dataset_rows)
        lines.append(
            f"| {dataset} | {len(dataset_rows)} | {statuses} | {json_entries} | {raw_bytes / 1024**3:.2f} | "
            f"`{EXTRACTED_ROOT / dataset}` |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Top-level NIKL zip files are kept in `data/00_raw_zips/`.",
            "- Extracted archives are separated by source family, not merged into `030` or `023`.",
            "- Archives currently open for writing are skipped unless `--include-uploading` is passed.",
            "- Each extracted archive directory gets `.extraction_complete.json`.",
        ]
    )
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--include-uploading", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", nargs="*", help="Specific top-level zip file names to process.")
    args = parser.parse_args()

    run_stamp = stamp()
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    NOTES_ROOT.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    only = set(args.only) if args.only else None
    for zip_path in candidate_zips(include_uploading=args.include_uploading, only=only):
        source_dataset, source_type, intended_use = source_for(zip_path)
        archive_stem = zip_path.stem
        destination = EXTRACTED_ROOT / source_dataset / archive_stem
        row: dict[str, object] = {
            "run_stamp_utc": run_stamp,
            "zip_name": zip_path.name,
            "zip_path": rel(zip_path),
            "size_bytes": zip_path.stat().st_size,
            "zip_sha256": sha256_file(zip_path),
            "source_dataset": source_dataset,
            "source_type": source_type,
            "intended_use": intended_use,
            "extract_path": rel(destination),
        }
        if zip_path.stat().st_size == 0:
            row.update(
                {
                    "zip_status": "zero_bytes",
                    "bad_member": "",
                    "entries": 0,
                    "json_entries": 0,
                    "pdf_entries": 0,
                    "uncompressed_bytes": 0,
                    "extensions": "",
                    "sample_json_path": "",
                    "extract_status": "skipped_zero_bytes",
                    "extracted_files": None,
                    "skipped_members": 0,
                }
            )
            skipped.append(row)
            rows.append(row)
            continue
        try:
            row.update(zip_stats(zip_path))
        except zipfile.BadZipFile:
            row.update(
                {
                    "zip_status": "bad_zip",
                    "bad_member": "",
                    "entries": 0,
                    "json_entries": 0,
                    "pdf_entries": 0,
                    "uncompressed_bytes": 0,
                    "extensions": "",
                    "sample_json_path": "",
                    "extract_status": "skipped_bad_zip",
                    "extracted_files": None,
                    "skipped_members": 0,
                }
            )
            skipped.append(row)
            rows.append(row)
            continue
        if row["zip_status"] != "ok":
            row.update({"extract_status": "skipped_bad_member", "extracted_files": None, "skipped_members": 0})
            skipped.append(row)
            rows.append(row)
            continue
        if args.dry_run:
            row.update({"extract_status": "dry_run", "extracted_files": None, "skipped_members": 0})
        else:
            row.update(extract_zip(zip_path, destination, force=args.force))
        rows.append(row)
        print(f"{zip_path.name}: {row['extract_status']} -> {rel(destination)}", flush=True)

    if not args.include_uploading:
        for zip_path in sorted(RAW_ROOT.glob("NIKL*.zip")):
            if only and zip_path.name not in only:
                continue
            if is_open_for_write(zip_path) and zip_path.name not in {str(row["zip_name"]) for row in rows}:
                source_dataset, source_type, intended_use = source_for(zip_path)
                rows.append(
                    {
                        "run_stamp_utc": run_stamp,
                        "zip_name": zip_path.name,
                        "zip_path": rel(zip_path),
                        "size_bytes": zip_path.stat().st_size,
                        "zip_sha256": "",
                        "source_dataset": source_dataset,
                        "source_type": source_type,
                        "intended_use": intended_use,
                        "extract_path": rel(EXTRACTED_ROOT / source_dataset / zip_path.stem),
                        "zip_status": "open_for_write",
                        "bad_member": "",
                        "entries": 0,
                        "json_entries": 0,
                        "pdf_entries": 0,
                        "uncompressed_bytes": 0,
                        "extensions": "",
                        "sample_json_path": "",
                        "extract_status": "skipped_open_for_write",
                        "extracted_files": None,
                        "skipped_members": 0,
                    }
                )

    if not rows:
        print("No NIKL zip files found.", file=sys.stderr)
        return 1

    csv_path = MANIFEST_ROOT / f"make_llm_{run_stamp}_nikl_extraction_manifest.csv"
    json_path = AUDIT_ROOT / f"make_llm_{run_stamp}_nikl_extraction_summary.json"
    note_path = NOTES_ROOT / f"make_llm_{run_stamp}_nikl_zip_해제_정리.md"
    write_csv(rows, csv_path)
    json_path.write_text(
        json.dumps(
            {
                "run_stamp_utc": run_stamp,
                "manifest": rel(csv_path),
                "note": rel(note_path),
                "rows": rows,
                "skipped": skipped,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_note(rows, note_path, run_stamp)
    print(json.dumps({"manifest": rel(csv_path), "summary": rel(json_path), "note": rel(note_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
