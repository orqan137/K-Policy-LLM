#!/usr/bin/env python3
"""Append one packed pretraining tensor to another without replacing base blocks."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


PROJECT = Path("/DATA/castle/projects/make_llm")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def load_blocks(dataset_dir: Path) -> torch.Tensor:
    path = dataset_dir / "input_ids.pt"
    payload = torch.load(path, map_location="cpu")
    blocks = payload["input_ids"]
    if blocks.ndim != 2:
        raise SystemExit(f"expected 2-D tensor: {path} shape={tuple(blocks.shape)}")
    return blocks


def read_manifest(dataset_dir: Path) -> dict:
    path = dataset_dir / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dataset", type=Path, required=True)
    parser.add_argument("--extra-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--extra-repeat", type=int, default=1)
    parser.add_argument("--shuffle-blocks", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.extra_repeat < 1:
        raise SystemExit("--extra-repeat must be >= 1")
    base = load_blocks(args.base_dataset)
    extra = load_blocks(args.extra_dataset)
    if base.shape[1] != extra.shape[1]:
        raise SystemExit(f"seq_len mismatch: base={base.shape[1]} extra={extra.shape[1]}")

    extra_full = extra.repeat((args.extra_repeat, 1))
    combined = torch.cat([base, extra_full], dim=0)
    if args.shuffle_blocks:
        generator = torch.Generator()
        generator.manual_seed(args.seed)
        combined = combined[torch.randperm(combined.shape[0], generator=generator)]
    combined = combined.contiguous()

    tmp_dir = args.output_dir.with_name(f".{args.output_dir.name}.tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    input_ids_path = tmp_dir / "input_ids.pt"
    torch.save(
        {
            "input_ids": combined,
            "seq_len": int(combined.shape[1]),
            "tokens": int(combined.numel()),
            "blocks": int(combined.shape[0]),
        },
        input_ids_path,
    )

    manifest = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "command": " ".join(sys.argv),
        "append_method": "base_all_blocks_plus_extra_repeated_blocks",
        "seed": args.seed,
        "shuffle_blocks": args.shuffle_blocks,
        "base_dataset": rel(args.base_dataset),
        "base_input_ids_sha256": sha256_file(args.base_dataset / "input_ids.pt"),
        "base_blocks": int(base.shape[0]),
        "base_tokens": int(base.numel()),
        "extra_dataset": rel(args.extra_dataset),
        "extra_input_ids_sha256": sha256_file(args.extra_dataset / "input_ids.pt"),
        "extra_blocks_available": int(extra.shape[0]),
        "extra_repeat": args.extra_repeat,
        "extra_blocks_appended": int(extra_full.shape[0]),
        "extra_tokens_appended": int(extra_full.numel()),
        "extra_ratio_of_final_blocks": round(float(extra_full.shape[0]) / float(combined.shape[0]), 8),
        "seq_len": int(combined.shape[1]),
        "blocks": int(combined.shape[0]),
        "tokens": int(combined.numel()),
        "tensor_shape": list(combined.shape),
        "tensor_dtype": str(combined.dtype),
        "base_manifest": read_manifest(args.base_dataset),
        "extra_manifest": read_manifest(args.extra_dataset),
        "output": rel(args.output_dir),
        "input_ids_pt": rel(args.output_dir / "input_ids.pt"),
    }
    (tmp_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    tmp_dir.rename(args.output_dir)
    print(json.dumps({"output": rel(args.output_dir), "tokens": int(combined.numel()), "blocks": int(combined.shape[0]), "extra_ratio": manifest["extra_ratio_of_final_blocks"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
