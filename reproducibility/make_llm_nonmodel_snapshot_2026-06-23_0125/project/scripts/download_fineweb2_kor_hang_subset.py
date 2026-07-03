#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi

PROJECT = Path("/DATA/castle/projects/make_llm")
COMMON_DATASETS = Path("/DATA/castle/common/datasets")
DEFAULT_LOCAL_DIR = PROJECT / "data/00_raw_external/huggingface/fineweb2_kor_hang_subset"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download selected HuggingFaceFW/fineweb-2 Korean train shards."
    )
    parser.add_argument("--repo-id", default="HuggingFaceFW/fineweb-2")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--num-train-shards", type=int, default=2)
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=PROJECT / "results/run_manifests/fineweb2_kor_hang_subset_latest.json",
    )
    parser.add_argument(
        "--include-readme",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.num_train_shards <= 0:
        raise ValueError("--num-train-shards must be positive")

    sys.path.insert(0, str(COMMON_DATASETS))
    from hf_snapshot_download import workspace_snapshot_download

    api = HfApi()
    files = list(
        api.list_repo_tree(
            args.repo_id,
            repo_type="dataset",
            revision=args.revision,
            path_in_repo="data/kor_Hang/train",
            recursive=False,
        )
    )
    train_files = sorted(
        [
            {"path": item.path, "size": int(item.size or 0)}
            for item in files
            if getattr(item, "path", "").endswith(".parquet")
        ],
        key=lambda row: row["path"],
    )
    selected = train_files[: args.num_train_shards]
    if len(selected) < args.num_train_shards:
        raise RuntimeError(
            f"Requested {args.num_train_shards} shards, found only {len(selected)}"
        )

    allow_patterns = [row["path"] for row in selected]
    if args.include_readme:
        allow_patterns.append("README.md")

    args.local_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    started_at = utc_now()
    print(
        json.dumps(
            {
                "event": "download_start",
                "started_at_utc": started_at,
                "repo_id": args.repo_id,
                "revision": args.revision,
                "local_dir": str(args.local_dir),
                "selected_train_shards": selected,
                "selected_bytes": sum(row["size"] for row in selected),
                "allow_patterns": allow_patterns,
                "max_workers": 1,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    result_dir = workspace_snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=args.local_dir,
        allow_patterns=allow_patterns,
        max_workers=1,
    )

    completed_at = utc_now()
    downloaded = []
    for row in selected:
        path = args.local_dir / row["path"]
        downloaded.append(
            {
                "path": str(path),
                "expected_size": row["size"],
                "exists": path.exists(),
                "actual_size": path.stat().st_size if path.exists() else 0,
            }
        )

    manifest = {
        "dataset": "HuggingFaceFW/fineweb-2",
        "subset": "kor_Hang",
        "split": "train",
        "purpose": "v0.0.8 FineWeb2 Korean partial probe before selecting 9.5B-10.5B token sample",
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "local_dir": str(args.local_dir),
        "snapshot_download_result": result_dir,
        "selected_train_shards": selected,
        "selected_bytes": sum(row["size"] for row in selected),
        "downloaded_files": downloaded,
        "max_workers": 1,
        "notes": [
            "Only selected train parquet shards are downloaded.",
            "The test split is intentionally excluded from pretraining download.",
            "Token count must be estimated locally with the project tokenizer before deciding final shard count.",
        ],
    }
    args.manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"event": "download_complete", **manifest}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
