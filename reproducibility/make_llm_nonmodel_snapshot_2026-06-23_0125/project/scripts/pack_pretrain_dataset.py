#!/usr/bin/env python3
"""Pack cleaned text JSONL into fixed-length token blocks."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch


PROJECT = Path("/DATA/castle/projects/make_llm")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, default=PROJECT / "data/02_clean/pretrain_text/train.jsonl")
    parser.add_argument("--tokenizer", type=Path, default=PROJECT / "data/04_tokenizer/tokenizer.model")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/05_datasets/pretrain/smoke")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-docs", type=int, default=None)
    args = parser.parse_args()

    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise SystemExit("sentencepiece is not installed. Run scripts/sync_env.sh first.") from exc

    if not args.input_jsonl.exists():
        raise SystemExit(f"missing input_jsonl: {args.input_jsonl}")
    if not args.tokenizer.exists():
        raise SystemExit(f"missing tokenizer: {args.tokenizer}")

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    bos_id = sp.bos_id()
    eos_id = sp.eos_id()

    token_ids: list[int] = []
    docs = 0
    skipped_empty = 0
    source_dataset_docs: dict[str, int] = defaultdict(int)
    source_dataset_tokens: dict[str, int] = defaultdict(int)
    source_type_docs: dict[str, int] = defaultdict(int)
    source_type_tokens: dict[str, int] = defaultdict(int)
    with args.input_jsonl.open(encoding="utf-8") as fp:
        for line in fp:
            if args.max_docs is not None and docs >= args.max_docs:
                break
            record = json.loads(line)
            text = record.get("text") or ""
            if not text:
                skipped_empty += 1
                continue
            ids = sp.encode(text, out_type=int)
            if not ids:
                skipped_empty += 1
                continue
            source_dataset = record.get("source_dataset", "unknown")
            source_type = record.get("source_type", "unknown")
            token_count = len(ids) + int(bos_id >= 0) + int(eos_id >= 0)
            if bos_id >= 0:
                token_ids.append(bos_id)
            token_ids.extend(ids)
            if eos_id >= 0:
                token_ids.append(eos_id)
            docs += 1
            source_dataset_docs[source_dataset] += 1
            source_dataset_tokens[source_dataset] += token_count
            source_type_docs[source_type] += 1
            source_type_tokens[source_type] += token_count

    usable = (len(token_ids) // args.seq_len) * args.seq_len
    if usable == 0:
        raise SystemExit("not enough tokens to create one packed block")
    blocks = torch.tensor(token_ids[:usable], dtype=torch.long).view(-1, args.seq_len)
    dropped_tail_tokens = len(token_ids) - usable

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"input_ids": blocks, "seq_len": args.seq_len, "docs": docs, "tokens": usable}, args.output_dir / "input_ids.pt")
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": " ".join(sys.argv),
        "input_jsonl": rel(args.input_jsonl),
        "input_jsonl_sha256": sha256_file(args.input_jsonl),
        "tokenizer": rel(args.tokenizer),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "special_ids": {
            "pad": sp.pad_id(),
            "unk": sp.unk_id(),
            "bos": bos_id,
            "eos": eos_id,
        },
        "seq_len": args.seq_len,
        "max_docs": args.max_docs,
        "docs": docs,
        "skipped_empty_docs": skipped_empty,
        "tokens": usable,
        "raw_tokens_before_drop": len(token_ids),
        "dropped_tail_tokens": dropped_tail_tokens,
        "dropped_tail_ratio": dropped_tail_tokens / len(token_ids) if token_ids else 0.0,
        "blocks": int(blocks.shape[0]),
        "tensor_shape": list(blocks.shape),
        "tensor_dtype": str(blocks.dtype),
        "source_dataset_docs": dict(source_dataset_docs),
        "source_dataset_tokens": dict(source_dataset_tokens),
        "source_type_docs": dict(source_type_docs),
        "source_type_tokens": dict(source_type_tokens),
        "output": rel(args.output_dir),
        "input_ids_pt": rel(args.output_dir / "input_ids.pt"),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output_dir), "docs": docs, "tokens": usable, "blocks": int(blocks.shape[0])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
