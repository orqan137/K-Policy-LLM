#!/usr/bin/env python3
"""Validate v0.0.7 packed pretraining shard manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pack_dir", type=Path)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--check-compat", action="store_true")
    args = parser.parse_args()

    manifest_path = args.pack_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seq_len = int(manifest["seq_len"])
    issues: list[str] = []
    shard_reports: list[dict[str, Any]] = []
    total_tokens = 0
    total_blocks = 0

    for shard in manifest.get("shards", []):
        path = Path(shard["path"])
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            issues.append(f"missing shard: {path}")
            continue
        actual_sha = sha256_file(path)
        if actual_sha != shard.get("sha256"):
            issues.append(f"sha256 mismatch: {path}")
        payload = torch.load(path, map_location="cpu")
        input_ids = payload.get("input_ids")
        if input_ids is None:
            issues.append(f"missing input_ids in shard: {path}")
            continue
        if input_ids.ndim != 2:
            issues.append(f"input_ids is not 2-D: {path} shape={tuple(input_ids.shape)}")
        if int(input_ids.shape[1]) != seq_len:
            issues.append(f"seq_len mismatch: {path} shape={tuple(input_ids.shape)} expected={seq_len}")
        if input_ids.dtype != torch.long:
            issues.append(f"dtype mismatch: {path} dtype={input_ids.dtype}")
        tokens = int(input_ids.numel())
        blocks = int(input_ids.shape[0])
        if tokens != int(shard.get("tokens", -1)):
            issues.append(f"token count mismatch: {path}")
        total_tokens += tokens
        total_blocks += blocks
        shard_reports.append({"path": str(path), "tokens": tokens, "blocks": blocks, "sha256": actual_sha})

    compat_report = None
    compat_path_value = manifest.get("compat_single_pt")
    if args.check_compat and compat_path_value:
        compat_path = Path(compat_path_value)
        if not compat_path.is_absolute():
            compat_path = Path.cwd() / compat_path
        if not compat_path.exists():
            issues.append(f"missing compat input_ids.pt: {compat_path}")
        else:
            payload = torch.load(compat_path, map_location="cpu")
            input_ids = payload.get("input_ids")
            compat_tokens = int(input_ids.numel()) if input_ids is not None else 0
            compat_blocks = int(input_ids.shape[0]) if input_ids is not None and input_ids.ndim == 2 else 0
            if compat_tokens != total_tokens:
                issues.append(f"compat token count mismatch: {compat_tokens} != {total_tokens}")
            compat_report = {"path": str(compat_path), "tokens": compat_tokens, "blocks": compat_blocks}

    if total_tokens != int(manifest.get("packed_tokens", 0)):
        issues.append(f"manifest packed_tokens mismatch: {manifest.get('packed_tokens')} != {total_tokens}")

    report = {
        "status": "pass" if not issues else "fail",
        "issues": issues,
        "pack_dir": str(args.pack_dir),
        "seq_len": seq_len,
        "total_tokens": total_tokens,
        "total_blocks": total_blocks,
        "num_shards": len(shard_reports),
        "shards": shard_reports,
        "compat": compat_report,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.write_report:
        (args.pack_dir / "validation_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["validation_status"] = report["status"]
        manifest["validation_summary_path"] = str(args.pack_dir / "validation_summary.json")
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
