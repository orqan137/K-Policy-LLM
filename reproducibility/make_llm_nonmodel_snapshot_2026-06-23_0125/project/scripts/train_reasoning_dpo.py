#!/usr/bin/env python3
"""Run direct preference optimization for make_llm reasoning pairs."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import LlamaForCausalLM


PROJECT = Path("/DATA/castle/projects/make_llm")
IGNORE_INDEX = -100


def now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


@dataclass
class DpoItem:
    chosen_input_ids: list[int]
    chosen_labels: list[int]
    rejected_input_ids: list[int]
    rejected_labels: list[int]
    source_dataset: str
    task_type: str


class ReasoningDpoDataset(Dataset[DpoItem]):
    def __init__(self, path: Path, tokenizer: Any, max_seq_len: int, max_examples: int | None = None):
        self.items: list[DpoItem] = []
        with path.open(encoding="utf-8") as fp:
            for line in fp:
                if max_examples is not None and len(self.items) >= max_examples:
                    break
                row = json.loads(line)
                prompt_ids = tokenizer.encode(row["prompt"], out_type=int)
                chosen_ids = tokenizer.encode(row["chosen"], out_type=int)
                rejected_ids = tokenizer.encode(row["rejected"], out_type=int)
                chosen_input_ids, chosen_labels = self._encode_pair(tokenizer, prompt_ids, chosen_ids, max_seq_len)
                rejected_input_ids, rejected_labels = self._encode_pair(tokenizer, prompt_ids, rejected_ids, max_seq_len)
                if all(label == IGNORE_INDEX for label in chosen_labels) or all(label == IGNORE_INDEX for label in rejected_labels):
                    continue
                self.items.append(
                    DpoItem(
                        chosen_input_ids=chosen_input_ids,
                        chosen_labels=chosen_labels,
                        rejected_input_ids=rejected_input_ids,
                        rejected_labels=rejected_labels,
                        source_dataset=row.get("source_dataset", ""),
                        task_type=row.get("task_type", ""),
                    )
                )
        if not self.items:
            raise SystemExit(f"empty DPO dataset after encoding: {path}")

    @staticmethod
    def _encode_pair(tokenizer: Any, prompt_ids: list[int], response_ids: list[int], max_seq_len: int) -> tuple[list[int], list[int]]:
        input_ids = [tokenizer.bos_id()] + prompt_ids + response_ids + [tokenizer.eos_id()]
        labels = [IGNORE_INDEX] * (1 + len(prompt_ids)) + response_ids + [tokenizer.eos_id()]
        if len(input_ids) > max_seq_len:
            keep_response = min(len(response_ids) + 1, max_seq_len // 2)
            keep_prompt = max_seq_len - keep_response
            input_ids = input_ids[:keep_prompt] + input_ids[-keep_response:]
            labels = [IGNORE_INDEX] * keep_prompt + labels[-keep_response:]
        return input_ids, labels

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> DpoItem:
        return self.items[idx]


def pad_rows(rows: list[list[int]], pad_id: int) -> torch.Tensor:
    max_len = max(len(row) for row in rows)
    return torch.tensor([row + [pad_id] * (max_len - len(row)) for row in rows], dtype=torch.long)


def pad_labels(rows: list[list[int]]) -> torch.Tensor:
    max_len = max(len(row) for row in rows)
    return torch.tensor([row + [IGNORE_INDEX] * (max_len - len(row)) for row in rows], dtype=torch.long)


def collate(batch: list[DpoItem], pad_id: int) -> dict[str, torch.Tensor]:
    chosen_input_ids = pad_rows([item.chosen_input_ids for item in batch], pad_id)
    rejected_input_ids = pad_rows([item.rejected_input_ids for item in batch], pad_id)
    return {
        "chosen_input_ids": chosen_input_ids,
        "chosen_attention_mask": (chosen_input_ids != pad_id).long(),
        "chosen_labels": pad_labels([item.chosen_labels for item in batch]),
        "rejected_input_ids": rejected_input_ids,
        "rejected_attention_mask": (rejected_input_ids != pad_id).long(),
        "rejected_labels": pad_labels([item.rejected_labels for item in batch]),
    }


def sequence_logps(model: LlamaForCausalLM, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    loss_mask = shifted_labels != IGNORE_INDEX
    safe_labels = shifted_labels.masked_fill(~loss_mask, 0)
    token_logps = torch.gather(F.log_softmax(logits, dim=-1), dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_logps * loss_mask).sum(dim=-1)


def dpo_batch_loss(policy: LlamaForCausalLM, reference: LlamaForCausalLM, batch: dict[str, torch.Tensor], beta: float) -> tuple[torch.Tensor, dict[str, float]]:
    policy_chosen = sequence_logps(policy, batch["chosen_input_ids"], batch["chosen_attention_mask"], batch["chosen_labels"])
    policy_rejected = sequence_logps(policy, batch["rejected_input_ids"], batch["rejected_attention_mask"], batch["rejected_labels"])
    with torch.no_grad():
        ref_chosen = sequence_logps(reference, batch["chosen_input_ids"], batch["chosen_attention_mask"], batch["chosen_labels"])
        ref_rejected = sequence_logps(reference, batch["rejected_input_ids"], batch["rejected_attention_mask"], batch["rejected_labels"])
    policy_margin = policy_chosen - policy_rejected
    ref_margin = ref_chosen - ref_rejected
    logits = beta * (policy_margin - ref_margin)
    loss = -F.logsigmoid(logits).mean()
    metrics = {
        "loss": float(loss.detach().cpu()),
        "policy_margin": float(policy_margin.mean().detach().cpu()),
        "reference_margin": float(ref_margin.mean().detach().cpu()),
        "preference_accuracy": float((policy_margin > policy_rejected.new_zeros(policy_rejected.shape)).float().mean().detach().cpu()),
    }
    return loss, metrics


def evaluate(policy: LlamaForCausalLM, reference: LlamaForCausalLM, loader: DataLoader, device: torch.device, beta: float, max_batches: int) -> dict[str, float]:
    policy.eval()
    losses: list[float] = []
    accuracies: list[float] = []
    margins: list[float] = []
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            loss, metrics = dpo_batch_loss(policy, reference, batch, beta)
            losses.append(float(loss.detach().cpu()))
            accuracies.append(metrics["preference_accuracy"])
            margins.append(metrics["policy_margin"])
            if idx + 1 >= max_batches:
                break
    policy.train()
    return {
        "loss": sum(losses) / len(losses) if losses else float("nan"),
        "preference_accuracy": sum(accuracies) / len(accuracies) if accuracies else float("nan"),
        "policy_margin": sum(margins) / len(margins) if margins else float("nan"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", type=Path, default=PROJECT / "data/05_datasets/dpo/heuristic_preference_v1/train.jsonl")
    parser.add_argument("--eval-jsonl", type=Path, default=PROJECT / "data/05_datasets/dpo/heuristic_preference_v1/val.jsonl")
    parser.add_argument("--tokenizer", type=Path, default=PROJECT / "data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model")
    parser.add_argument("--policy-checkpoint", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=PROJECT / "results/02_training_runs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=358)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-eval-examples", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=8)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--skip-save", action="store_true")
    parser.add_argument("--run-id-prefix", default="phase1_1p2b_reasoning_dpo_v1")
    parser.add_argument("--run-type", default="heuristic_preference_dpo_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise SystemExit("sentencepiece is not installed. Run scripts/sync_env.sh first.") from exc

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    train_dataset = ReasoningDpoDataset(args.train_jsonl, sp, args.seq_len, args.max_train_examples)
    eval_dataset = ReasoningDpoDataset(args.eval_jsonl, sp, args.seq_len, args.max_eval_examples) if args.eval_jsonl.exists() else None
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.micro_batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
        collate_fn=lambda batch: collate(batch, sp.pad_id()),
    )
    eval_loader = (
        DataLoader(eval_dataset, batch_size=args.micro_batch_size, shuffle=False, collate_fn=lambda batch: collate(batch, sp.pad_id()))
        if eval_dataset
        else None
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()

    reference_checkpoint = args.reference_checkpoint or args.policy_checkpoint
    policy = LlamaForCausalLM.from_pretrained(args.policy_checkpoint, torch_dtype=dtype).to(device=device)
    reference = LlamaForCausalLM.from_pretrained(reference_checkpoint, torch_dtype=dtype).to(device=device)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    if args.gradient_checkpointing:
        policy.gradient_checkpointing_enable()
        policy.config.use_cache = False
    policy.train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    run_id = f"{args.run_id_prefix}_{now_id()}"
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if (args.train_jsonl.parent / "manifest.json").exists():
        shutil.copyfile(args.train_jsonl.parent / "manifest.json", run_dir / "dataset_manifest.json")

    initial_eval = evaluate(policy, reference, eval_loader, device, args.beta, args.max_eval_batches) if eval_loader else None
    step = 0
    optimizer_steps = 0
    metrics_history: list[dict[str, float]] = []
    optimizer.zero_grad(set_to_none=True)
    while step < args.max_steps:
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss, metrics = dpo_batch_loss(policy, reference, batch, args.beta)
            (loss / args.gradient_accumulation_steps).backward()
            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            step += 1
            metrics_history.append(metrics)
            print(json.dumps({"step": step, "optimizer_steps": optimizer_steps, **metrics}, ensure_ascii=False))
            if step >= args.max_steps:
                break

    final_eval = evaluate(policy, reference, eval_loader, device, args.beta, args.max_eval_batches) if eval_loader else None
    checkpoint_path = None
    if not args.skip_save:
        checkpoint_path = run_dir / "checkpoint_final"
        policy.save_pretrained(checkpoint_path, safe_serialization=True)
    peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / 1024 / 1024 if device.type == "cuda" else None
    summary = {
        "run_id": run_id,
        "run_type": args.run_type,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "dtype": str(dtype),
        "seed": args.seed,
        "policy_checkpoint": str(args.policy_checkpoint),
        "reference_checkpoint": str(reference_checkpoint),
        "model_parameters": int(sum(parameter.numel() for parameter in policy.parameters())),
        "gradient_checkpointing": args.gradient_checkpointing,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "tokenizer": str(args.tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "train_jsonl": str(args.train_jsonl),
        "eval_jsonl": str(args.eval_jsonl),
        "train_examples": len(train_dataset),
        "eval_examples": len(eval_dataset) if eval_dataset else 0,
        "seq_len": args.seq_len,
        "micro_batch_size": args.micro_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "beta": args.beta,
        "steps": step,
        "optimizer_steps": optimizer_steps,
        "initial_eval": initial_eval,
        "final_eval": final_eval,
        "first_train_loss": metrics_history[0]["loss"],
        "last_train_loss": metrics_history[-1]["loss"],
        "min_train_loss": min(item["loss"] for item in metrics_history),
        "max_train_loss": max(item["loss"] for item in metrics_history),
        "last_policy_margin": metrics_history[-1]["policy_margin"],
        "last_reference_margin": metrics_history[-1]["reference_margin"],
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "skip_save": args.skip_save,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
