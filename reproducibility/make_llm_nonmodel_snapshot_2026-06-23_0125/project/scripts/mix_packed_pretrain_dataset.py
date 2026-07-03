#!/usr/bin/env python3
"""Mix two packed pretraining tensors at block granularity."""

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
    if not path.exists():
        raise SystemExit(f"missing packed tensor: {path}")
    payload = torch.load(path, map_location="cpu")
    blocks = payload["input_ids"]
    if blocks.ndim != 2:
        raise SystemExit(f"expected 2-D input_ids in {path}, got shape={tuple(blocks.shape)}")
    return blocks


def read_manifest(dataset_dir: Path) -> dict:
    path = dataset_dir / "manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dataset", type=Path, required=True)
    parser.add_argument("--extra-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--extra-ratio", type=float, default=0.05)
    parser.add_argument("--target-blocks", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not (0.0 < args.extra_ratio < 1.0):
        raise SystemExit("--extra-ratio must be between 0 and 1")

    base = load_blocks(args.base_dataset)
    extra = load_blocks(args.extra_dataset)
    if base.shape[1] != extra.shape[1]:
        raise SystemExit(f"seq_len mismatch: base={base.shape[1]} extra={extra.shape[1]}")
    if extra.shape[0] == 0:
        raise SystemExit("extra dataset has zero blocks")

    target_blocks = int(args.target_blocks or base.shape[0])
    if target_blocks <= 0:
        raise SystemExit("--target-blocks must be positive")
    extra_blocks = max(1, round(target_blocks * args.extra_ratio))
    base_blocks = target_blocks - extra_blocks
    if base_blocks <= 0:
        raise SystemExit("extra ratio leaves no base blocks")
    if base_blocks > base.shape[0]:
        raise SystemExit(f"not enough base blocks without replacement: requested={base_blocks} available={base.shape[0]}")

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    base_perm = torch.randperm(base.shape[0], generator=generator)[:base_blocks]
    extra_perm = torch.randperm(extra.shape[0], generator=generator)
    repeat = (extra_blocks + extra.shape[0] - 1) // extra.shape[0]
    extra_index = extra_perm.repeat(repeat)[:extra_blocks]

    mixed = torch.cat([base.index_select(0, base_perm), extra.index_select(0, extra_index)], dim=0)
    final_perm = torch.randperm(mixed.shape[0], generator=generator)
    mixed = mixed.index_select(0, final_perm).contiguous()

    tmp_dir = args.output_dir.with_name(f".{args.output_dir.name}.tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    input_ids_path = tmp_dir / "input_ids.pt"
    torch.save(
        {
            "input_ids": mixed,
            "seq_len": int(mixed.shape[1]),
            "tokens": int(mixed.numel()),
            "blocks": int(mixed.shape[0]),
        },
        input_ids_path,
    )

    base_manifest = read_manifest(args.base_dataset)
    extra_manifest = read_manifest(args.extra_dataset)
    manifest = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "command": " ".join(sys.argv),
        "mix_method": "block_level_base_plus_repeated_extra",
        "seed": args.seed,
        "base_dataset": rel(args.base_dataset),
        "base_input_ids_sha256": sha256_file(args.base_dataset / "input_ids.pt"),
        "base_blocks_available": int(base.shape[0]),
        "base_blocks_used": int(base_blocks),
        "extra_dataset": rel(args.extra_dataset),
        "extra_input_ids_sha256": sha256_file(args.extra_dataset / "input_ids.pt"),
        "extra_blocks_available": int(extra.shape[0]),
        "extra_blocks_used": int(extra_blocks),
        "extra_repeat_factor_effective": round(float(extra_blocks) / float(extra.shape[0]), 6),
        "extra_ratio_requested": args.extra_ratio,
        "extra_ratio_actual": round(float(extra_blocks) / float(target_blocks), 8),
        "seq_len": int(mixed.shape[1]),
        "blocks": int(mixed.shape[0]),
        "tokens": int(mixed.numel()),
        "tensor_shape": list(mixed.shape),
        "tensor_dtype": str(mixed.dtype),
        "base_manifest": base_manifest,
        "extra_manifest": extra_manifest,
        "output": rel(args.output_dir),
        "input_ids_pt": rel(args.output_dir / "input_ids.pt"),
    }
    (tmp_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    tmp_dir.rename(args.output_dir)
    print(json.dumps({"output": rel(args.output_dir), "tokens": int(mixed.numel()), "blocks": int(mixed.shape[0]), "extra_ratio_actual": manifest["extra_ratio_actual"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
