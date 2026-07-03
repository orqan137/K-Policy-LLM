#!/usr/bin/env python3
"""Read-only data readiness audit for make_llm v0.0.7 planning."""

from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DATA_ROOT = PROJECT / "data"
RESULT_ROOT = PROJECT / "results/01_data_audits"
NEW_121_ROOT = DATA_ROOT / "00_raw_external/121.한국어 성능이 개선된 초거대AI 언어모델 개발 및 데이터"
NEMOTRON_ROOT = Path("/DATA/castle/common/datasets/nvidia_nemotron_personas_korea/raw_snapshot")

TEXT_EXTENSIONS = {".json", ".jsonl", ".txt", ".csv", ".tsv", ".xml", ".md"}
MOJIBAKE_MARKERS = ("�", "Ã", "Â", "ì", "í", "î", "ï", "ð", "ê", "ë", "ä", "å")
SUSPICIOUS_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone_kr": re.compile(r"01[016789][-\s]?\d{3,4}[-\s]?\d{4}"),
    "resident_like": re.compile(r"\d{6}[-\s]?[1-4]\d{6}"),
}


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def decode_sample(data: bytes) -> tuple[str, str]:
    for encoding in ("utf-8", "utf-8-sig", "cp949", "euc-kr"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8-replace"


def text_quality(text: str) -> dict[str, Any]:
    length = len(text)
    hangul = sum(1 for ch in text if "\uac00" <= ch <= "\ud7a3")
    replacement = text.count("�")
    controls = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\r\t")
    mojibake = sum(text.count(marker) for marker in MOJIBAKE_MARKERS)
    suspicious = {name: len(pattern.findall(text)) for name, pattern in SUSPICIOUS_PATTERNS.items()}
    return {
        "chars": length,
        "hangul_chars": hangul,
        "hangul_ratio": round(hangul / length, 6) if length else 0,
        "replacement_chars": replacement,
        "control_chars": controls,
        "mojibake_marker_hits": mojibake,
        "suspicious_patterns": suspicious,
    }


def read_zip_sample(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int) -> dict[str, Any]:
    with zf.open(info) as fp:
        data = fp.read(max_bytes)
    text, encoding = decode_sample(data)
    quality = text_quality(text)
    stripped = text.lstrip()
    json_shape = "unknown"
    if stripped.startswith("{"):
        json_shape = "object"
    elif stripped.startswith("["):
        json_shape = "array"
    return {
        "member": info.filename,
        "file_size": info.file_size,
        "compress_size": info.compress_size,
        "encoding_guess": encoding,
        "json_shape_hint": json_shape if Path(info.filename).suffix.lower() == ".json" else None,
        "quality": quality,
        "preview": text[:500].replace("\n", " "),
    }


def audit_zip(path: Path, sample_members: int, sample_bytes: int) -> dict[str, Any]:
    row: dict[str, Any] = {
        "path": str(path),
        "rel_path": rel(path),
        "size_bytes": path.stat().st_size,
        "status": "unknown",
        "member_count": None,
        "uncompressed_bytes": None,
        "extensions": {},
        "sample_members": [],
        "error": None,
    }
    try:
        with zipfile.ZipFile(path) as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            row["status"] = "listable"
            row["member_count"] = len(infos)
            row["uncompressed_bytes"] = sum(info.file_size for info in infos)
            row["extensions"] = dict(Counter(Path(info.filename).suffix.lower() or "<none>" for info in infos))
            text_infos = [info for info in infos if Path(info.filename).suffix.lower() in TEXT_EXTENSIONS]
            # Prefer small text files when available; otherwise read bounded prefixes of large JSON files.
            text_infos = sorted(text_infos, key=lambda info: (info.file_size > sample_bytes * 4, info.file_size, info.filename))
            for info in text_infos[:sample_members]:
                row["sample_members"].append(read_zip_sample(zf, info, sample_bytes))
    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        row["status"] = "not_listable"
        row["error"] = str(exc)
    return row


def sample_jsonl(path: Path, max_lines: int, max_bytes_per_line: int = 200_000) -> dict[str, Any]:
    count = 0
    parsed = 0
    keys = Counter()
    quality_total = Counter()
    previews: list[str] = []
    with path.open("rb") as fp:
        for raw in fp:
            if count >= max_lines:
                break
            count += 1
            raw = raw[:max_bytes_per_line]
            text, _ = decode_sample(raw)
            q = text_quality(text)
            quality_total.update(
                {
                    "chars": q["chars"],
                    "hangul_chars": q["hangul_chars"],
                    "replacement_chars": q["replacement_chars"],
                    "control_chars": q["control_chars"],
                    "mojibake_marker_hits": q["mojibake_marker_hits"],
                    "email": q["suspicious_patterns"]["email"],
                    "phone_kr": q["suspicious_patterns"]["phone_kr"],
                    "resident_like": q["suspicious_patterns"]["resident_like"],
                }
            )
            if len(previews) < 3:
                previews.append(text[:400].replace("\n", " "))
            try:
                obj = json.loads(text)
                parsed += 1
                if isinstance(obj, dict):
                    keys.update(obj.keys())
            except json.JSONDecodeError:
                pass
    return {
        "path": str(path),
        "rel_path": rel(path),
        "sampled_lines": count,
        "json_parsed_lines": parsed,
        "top_keys": keys.most_common(20),
        "quality_totals": dict(quality_total),
        "previews": previews,
    }


def audit_jsonl_targets() -> list[dict[str, Any]]:
    targets: list[Path] = []
    for root in [
        DATA_ROOT / "02_clean",
        DATA_ROOT / "03_reviewed",
        DATA_ROOT / "05_datasets/sft",
        DATA_ROOT / "05_datasets/dpo",
        DATA_ROOT / "05_datasets/eval",
    ]:
        if root.exists():
            targets.extend(sorted(root.rglob("*.jsonl")))
    sampled: list[dict[str, Any]] = []
    for path in targets:
        sampled.append(sample_jsonl(path, max_lines=200))
    return sampled


def audit_xlsx_samples(max_files: int) -> dict[str, Any]:
    result: dict[str, Any] = {"openpyxl_available": False, "samples": []}
    try:
        import openpyxl  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        result["error"] = str(exc)
        return result
    result["openpyxl_available"] = True
    all_xlsx_files = sorted((DATA_ROOT / "01_extracted").rglob("*.xlsx"))
    result["total_xlsx_files"] = len(all_xlsx_files)
    if max_files <= 0:
        xlsx_files = []
    elif len(all_xlsx_files) <= max_files:
        xlsx_files = all_xlsx_files
    else:
        indexes = sorted({round(i * (len(all_xlsx_files) - 1) / (max_files - 1)) for i in range(max_files)})
        xlsx_files = [all_xlsx_files[index] for index in indexes]
    result["sampled_xlsx_files"] = len(xlsx_files)
    result["sample_strategy"] = "evenly_spaced_sorted_paths"
    status_counts: Counter = Counter()
    quality_totals: Counter = Counter()
    for path in xlsx_files:
        item: dict[str, Any] = {"path": str(path), "rel_path": rel(path), "status": "unknown"}
        try:
            workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
            item["status"] = "opened"
            item["sheet_count"] = len(workbook.sheetnames)
            item["sheet_names"] = workbook.sheetnames[:10]
            sheet = workbook[workbook.sheetnames[0]]
            texts: list[str] = []
            for ridx, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                for value in row:
                    if isinstance(value, str) and value.strip():
                        texts.append(value)
                if ridx >= 20:
                    break
            joined = "\n".join(texts[:100])
            item["quality"] = text_quality(joined)
            item["preview"] = joined[:400].replace("\n", " ")
            workbook.close()
        except Exception as exc:  # pragma: no cover - data dependent
            item["status"] = "failed"
            item["error"] = str(exc)
        status_counts[item["status"]] += 1
        quality = item.get("quality")
        if isinstance(quality, dict):
            quality_totals["replacement_chars"] += int(quality.get("replacement_chars", 0))
            quality_totals["mojibake_marker_hits"] += int(quality.get("mojibake_marker_hits", 0))
            quality_totals["control_chars"] += int(quality.get("control_chars", 0))
        result["samples"].append(item)
    result["status_counts"] = dict(status_counts)
    result["quality_totals"] = dict(quality_totals)
    return result


def audit_manifests() -> list[dict[str, Any]]:
    manifests = sorted((DATA_ROOT / "05_datasets").rglob("manifest.json"))
    rows: list[dict[str, Any]] = []
    for path in manifests:
        row: dict[str, Any] = {"path": str(path), "rel_path": rel(path), "status": "unknown"}
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            row["status"] = "parsed"
            row["top_keys"] = list(obj)[:30] if isinstance(obj, dict) else []
            for key in ["tokens", "usable_tokens", "blocks", "seq_len", "train_count", "val_count", "eval_count"]:
                if isinstance(obj, dict) and key in obj:
                    row[key] = obj[key]
            if isinstance(obj, dict) and "source_stats" in obj:
                row["source_stats_keys"] = list(obj["source_stats"])[:30]
            if isinstance(obj, dict) and "mix" in obj:
                row["mix"] = obj["mix"]
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = str(exc)
        rows.append(row)
    return rows


def audit_nemotron() -> dict[str, Any]:
    result: dict[str, Any] = {"path": str(NEMOTRON_ROOT), "available": NEMOTRON_ROOT.exists()}
    if not NEMOTRON_ROOT.exists():
        return result
    try:
        import pyarrow.parquet as pq  # type: ignore

        files = sorted((NEMOTRON_ROOT / "data").glob("*.parquet"))
        schemas = []
        rows = 0
        for path in files:
            pf = pq.ParquetFile(path)
            rows += pf.metadata.num_rows
            schemas.append(pf.schema_arrow)
        result.update(
            {
                "parquet_files": len(files),
                "rows": rows,
                "schema_consistent": all(schema.equals(schemas[0]) for schema in schemas) if schemas else None,
                "columns": schemas[0].names if schemas else [],
            }
        )
    except Exception as exc:
        result["error"] = str(exc)
    return result


def write_tsv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "rel_path",
        "size_bytes",
        "status",
        "member_count",
        "uncompressed_bytes",
        "extensions",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    zip_rows = summary["zip_inventory"]
    not_listable = [row for row in zip_rows if row["status"] != "listable"]
    new_121 = [row for row in zip_rows if "121.한국어 성능이 개선된 초거대AI" in row["path"]]
    jsonl_rows = summary["jsonl_samples"]
    quality_flags = []
    for row in jsonl_rows:
        q = row["quality_totals"]
        if q.get("replacement_chars", 0) or q.get("mojibake_marker_hits", 0):
            quality_flags.append(row)

    lines = [
        "# make_llm v0.0.7 Data Readiness Audit",
        "",
        f"- created_at_utc: `{summary['created_at_utc']}`",
        f"- zip files scanned: `{len(zip_rows)}`",
        f"- new 121 zip files scanned: `{len(new_121)}`",
        f"- zip files not listable: `{len(not_listable)}`",
        f"- jsonl files sampled: `{len(jsonl_rows)}`",
        "",
        "## Not Listable Zip Files",
        "",
    ]
    if not_listable:
        for row in not_listable[:20]:
            lines.append(f"- `{row['rel_path']}`: {row.get('error')}")
    else:
        lines.append("- none")

    lines.extend(["", "## New 121 Dataset Shape", ""])
    for row in new_121[:80]:
        lines.append(
            f"- `{row['rel_path']}`: status={row['status']}, "
            f"size={row['size_bytes']}, members={row.get('member_count')}, ext={row.get('extensions')}"
        )

    lines.extend(["", "## JSONL Quality Flags", ""])
    if quality_flags:
        for row in quality_flags[:30]:
            q = row["quality_totals"]
            lines.append(
                f"- `{row['rel_path']}`: replacement={q.get('replacement_chars', 0)}, "
                f"mojibake={q.get('mojibake_marker_hits', 0)}, sampled={row['sampled_lines']}"
            )
    else:
        lines.append("- no sampled JSONL replacement/mojibake flags")

    lines.extend(["", "## Nemotron", ""])
    lines.append(f"```json\n{json.dumps(summary['nemotron'], ensure_ascii=False, indent=2)}\n```")

    lines.extend(["", "## Xlsx Samples", ""])
    xlsx = summary["xlsx_samples"]
    lines.append(f"- openpyxl_available: `{xlsx.get('openpyxl_available')}`")
    lines.append(f"- total_xlsx_files: `{xlsx.get('total_xlsx_files')}`")
    lines.append(f"- sampled_xlsx_files: `{xlsx.get('sampled_xlsx_files')}`")
    lines.append(f"- sample_strategy: `{xlsx.get('sample_strategy')}`")
    lines.append(f"- status_counts: `{xlsx.get('status_counts')}`")
    lines.append(f"- quality_totals: `{xlsx.get('quality_totals')}`")
    for item in xlsx.get("samples", [])[:20]:
        q = item.get("quality", {})
        lines.append(
            f"- `{item.get('rel_path')}`: status={item.get('status')}, "
            f"replacement={q.get('replacement_chars')}, mojibake={q.get('mojibake_marker_hits')}, "
            f"hangul_ratio={q.get('hangul_ratio')}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sample-members", type=int, default=3)
    parser.add_argument("--sample-bytes", type=int, default=512_000)
    parser.add_argument("--xlsx-max-files", type=int, default=20)
    args = parser.parse_args()

    stamp = utc_stamp()
    output_dir = args.output_dir or RESULT_ROOT / f"v0_0_7_data_readiness_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    zip_roots = [DATA_ROOT / "00_raw_zips", DATA_ROOT / "00_raw_external"]
    zip_paths: list[Path] = []
    for root in zip_roots:
        if root.exists():
            zip_paths.extend(sorted(root.rglob("*.zip")))

    zip_inventory = [audit_zip(path, args.sample_members, args.sample_bytes) for path in zip_paths]
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": str(PROJECT),
        "zip_inventory": zip_inventory,
        "dataset_manifests": audit_manifests(),
        "jsonl_samples": audit_jsonl_targets(),
        "xlsx_samples": audit_xlsx_samples(args.xlsx_max_files),
        "nemotron": audit_nemotron(),
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_tsv(zip_inventory, output_dir / "zip_inventory.tsv")
    write_markdown(summary, output_dir / "summary.md")
    print(output_dir)


if __name__ == "__main__":
    main()
