#!/usr/bin/env python3
"""Create a public-safe summary for a v0.0.7 pack manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PUBLIC_KEYS = [
    "version",
    "mode",
    "split",
    "created_at_utc",
    "tokenizer_vocab_size",
    "special_ids",
    "seq_len",
    "target_tokens",
    "target_mix_ratio",
    "source_caps",
    "near_duplicate_policy",
    "exact_dedup_policy",
    "repeated_tokens",
    "repeated_token_ratio",
    "counts",
    "group_records",
    "source_records",
    "tokens_by_source_group",
    "tokens_by_source_name",
    "tokens_by_language",
    "actual_mix_ratio",
    "groups",
    "group_counts",
    "source_counts",
    "raw_tokens_after_dedup",
    "packed_tokens",
    "dropped_tail_tokens",
    "num_shards",
    "validation_status",
]


def shard_summary(shard: dict[str, Any]) -> dict[str, Any]:
    return {
        "tokens": shard.get("tokens"),
        "blocks": shard.get("blocks"),
        "shape": shard.get("shape"),
        "source_mix_tokens": shard.get("source_mix_tokens"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    public_manifest = {key: manifest.get(key) for key in PUBLIC_KEYS if key in manifest}
    public_manifest["shards"] = [shard_summary(item) for item in manifest.get("shards") or []]
    public_manifest["public_sanitized"] = True
    public_manifest["excluded_fields"] = [
        "absolute paths",
        "command",
        "env_path",
        "progress_log_path",
        "sample_decode_path",
        "sample decode text",
        "shard paths",
        "shard sha256 values",
        "tokenizer path/hash",
        "source input paths",
    ]
    output = args.output or args.manifest.with_name("manifest_public_sanitized.json")
    output.write_text(json.dumps(public_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
