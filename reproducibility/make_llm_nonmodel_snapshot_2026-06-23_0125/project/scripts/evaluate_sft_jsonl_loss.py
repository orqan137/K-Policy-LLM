#!/usr/bin/env python3
"""Evaluate assistant-only SFT loss for a checkpoint on a JSONL split."""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import LlamaForCausalLM

from train_tiny_reasoning_sft import ReasoningSftDataset, collate


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_OUTPUT_ROOT = PROJECT / "results/03_evals/sft_loss"


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def evaluate(model: LlamaForCausalLM, loader: DataLoader, device: torch.device, max_batches: int | None) -> tuple[float, int, int]:
    model.eval()
    losses: list[float] = []
    examples = 0
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            losses.append(float(outputs.loss.detach().cpu()))
            examples += int(batch["input_ids"].shape[0])
            if max_batches is not None and idx + 1 >= max_batches:
                break
    return (sum(losses) / len(losses) if losses else float("nan"), len(losses), examples)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=PROJECT / "data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-alias", default=None)
    parser.add_argument("--checkpoint-alias", default=None)
    parser.add_argument("--eval-name", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()

    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise SystemExit("sentencepiece is not installed. Run scripts/sync_env.sh first.") from exc

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    dataset = ReasoningSftDataset(args.jsonl, sp, args.seq_len, args.max_examples)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=lambda batch: collate(batch, sp.pad_id()))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()

    model = LlamaForCausalLM.from_pretrained(args.checkpoint_dir, torch_dtype=dtype).to(device=device)
    loss, batches, examples = evaluate(model, loader, device, args.max_batches)
    peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / 1024 / 1024 if device.type == "cuda" else None

    run_alias = args.run_alias or args.checkpoint_dir.parent.name
    checkpoint_alias = args.checkpoint_alias or args.checkpoint_dir.name
    eval_name = args.eval_name or args.jsonl.stem
    output_dir = args.output_root / run_alias / checkpoint_alias / f"{eval_name}_{timestamp()}"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "checkpoint_dir": rel(args.checkpoint_dir),
        "run_alias": run_alias,
        "checkpoint_alias": checkpoint_alias,
        "jsonl": rel(args.jsonl),
        "eval_name": eval_name,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "dtype": str(dtype),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "max_examples": args.max_examples,
        "max_batches": args.max_batches,
        "encoded_examples": len(dataset),
        "evaluated_examples": examples,
        "evaluated_batches": batches,
        "loss": loss,
        "ppl": math.exp(loss) if math.isfinite(loss) and loss < 50 else None,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "output_dir": rel(output_dir),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
