#!/usr/bin/env python3
"""Prepare official public benchmark manifests and optional HF snapshots."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_CONFIG = PROJECT / "configs/04_eval/public_benchmarks.yaml"
COMMON_DATASETS = Path("/DATA/castle/common/datasets")

sys.path.insert(0, str(COMMON_DATASETS))
from hf_snapshot_download import workspace_snapshot_download  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def dir_stats(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "files": 0, "bytes": 0}
    files = [item for item in path.rglob("*") if item.is_file()]
    return {"exists": True, "files": len(files), "bytes": sum(item.stat().st_size for item in files)}


def write_readme(path: Path, rows: list[dict[str, Any]], created_at: str) -> None:
    lines = [
        "# Public Benchmark Preparation",
        "",
        f"Created: `{created_at}`",
        "",
        "Official benchmark snapshots are stored under `/DATA/castle/common/datasets/eval_benchmarks` when available.",
        "This project-local directory keeps manifests and later normalized evaluation views only.",
        "",
        "| benchmark | repo | status | local_dir | note |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        note = row.get("error") or row.get("license_note") or ""
        lines.append(
            f"| {row['benchmark_id']} | `{row['repo_id']}` | {row['status']} | `{row['local_dir']}` | {note} |"
        )
    lines.extend(
        [
            "",
            "Rules:",
            "",
            "- These benchmarks are eval-only. Do not include them in tokenizer, pretraining, SFT, DPO, or prompt generation.",
            "- `KMMLU-Pro` is gated on Hugging Face and needs license acknowledgement before download.",
            "- KoBALT `sampling_YN=1` items are reserved for human preference tests and should not be included in public benchmark scoring.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--download-public", action="store_true", help="Download non-gated public snapshots.")
    parser.add_argument("--include-gated", action="store_true", help="Also try gated benchmarks. Requires accepted license/auth.")
    parser.add_argument("--benchmark", action="append", help="Benchmark id filter; can be repeated.")
    args = parser.parse_args()

    config = load_config(args.config)
    filters = set(args.benchmark or [])
    output_root = Path(config["output"]["project_eval_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    created_at = utc_now()
    rows: list[dict[str, Any]] = []

    for item in config["benchmarks"]:
        benchmark_id = item["benchmark_id"]
        if filters and benchmark_id not in filters:
            continue
        local_dir = Path(item["local_dir"])
        gated = bool(item.get("gated"))
        should_download = (args.download_public and not gated) or (args.include_gated and gated)
        stats_before = dir_stats(local_dir)
        status = "ready_existing" if stats_before["exists"] else "metadata_only"
        error = None
        if gated and not args.include_gated:
            status = "ready_existing_gated" if stats_before["exists"] else "skipped_gated"
        elif should_download:
            try:
                workspace_snapshot_download(
                    repo_id=item["repo_id"],
                    repo_type=item.get("repo_type", "dataset"),
                    revision=item.get("revision", "main"),
                    local_dir=local_dir,
                    max_workers=1,
                )
                status = "downloaded"
            except Exception as exc:  # noqa: BLE001
                status = "download_failed"
                error = f"{type(exc).__name__}: {exc}"
        stats = dir_stats(local_dir)
        rows.append(
            {
                "benchmark_id": benchmark_id,
                "display_name": item.get("display_name"),
                "repo_id": item["repo_id"],
                "repo_type": item.get("repo_type", "dataset"),
                "revision": item.get("revision", "main"),
                "gated": gated,
                "expected_size": item.get("expected_size"),
                "task_type": item.get("task_type"),
                "metric": item.get("metric"),
                "status": status,
                "local_dir": str(local_dir),
                "local_exists": stats["exists"],
                "local_files": stats["files"],
                "local_bytes": stats["bytes"],
                "source_url": item.get("source_url"),
                "paper_url": item.get("paper_url"),
                "protocol_url": item.get("protocol_url"),
                "license_note": item.get("license_note"),
                "error": error,
                "notes": item.get("notes", []),
            }
        )

    manifest = {
        "created_at_utc": created_at,
        "script": rel(Path(__file__)),
        "config": rel(args.config),
        "download_public": args.download_public,
        "include_gated": args.include_gated,
        "benchmarks": rows,
    }
    manifest_path = output_root / "manifest.json"
    readme_path = output_root / "README.md"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_readme(readme_path, rows, created_at)
    print(json.dumps({"manifest": rel(manifest_path), "readme": rel(readme_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
