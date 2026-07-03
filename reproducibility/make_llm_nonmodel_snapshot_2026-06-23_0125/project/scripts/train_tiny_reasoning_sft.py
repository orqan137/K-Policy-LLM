#!/usr/bin/env python3
"""Run a tiny reasoning SFT smoke test with assistant-only loss masking."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import LlamaConfig, LlamaForCausalLM


PROJECT = Path("/DATA/castle/projects/make_llm")
IGNORE_INDEX = -100
VERSION_RE = re.compile(r"v\d+(?:[._]\d+){2}")


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def normalize_version(text: str | Path | None) -> str | None:
    if text is None:
        return None
    match = VERSION_RE.search(str(text))
    return match.group(0).replace(".", "_") if match else None


def enforce_version_checkpoint_policy(
    *,
    run_id_prefix: str,
    run_type: str,
    checkpoint: Path | None,
    allow_cross_version: bool,
) -> None:
    if checkpoint is None or allow_cross_version:
        return
    run_version = normalize_version(run_id_prefix) or normalize_version(run_type)
    if run_version is None:
        return
    checkpoint_version = normalize_version(checkpoint)
    if checkpoint_version != run_version:
        raise SystemExit(
            "versioned SFT run cannot initialize from a different-version checkpoint by default: "
            f"{run_version=} {checkpoint_version=} checkpoint={checkpoint}. "
            "Use an explicitly named adapted/ablation run and --allow-cross-version-base-checkpoint only when this is intentional."
        )


def make_model_config(model_cfg: dict, vocab_size: int, seq_len: int) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=max(int(model_cfg["vocab_size"]), vocab_size),
        hidden_size=int(model_cfg["hidden_size"]),
        intermediate_size=int(model_cfg["intermediate_size"]),
        num_hidden_layers=int(model_cfg["num_hidden_layers"]),
        num_attention_heads=int(model_cfg["num_attention_heads"]),
        num_key_value_heads=int(model_cfg.get("num_key_value_heads", model_cfg["num_attention_heads"])),
        max_position_embeddings=max(int(model_cfg["max_position_embeddings"]), seq_len),
        rope_theta=float(model_cfg.get("rope_theta", 10000.0)),
        rms_norm_eps=float(model_cfg.get("rms_norm_eps", 1e-5)),
        attention_dropout=float(model_cfg.get("attention_dropout", 0.0)),
        hidden_act="silu",
        tie_word_embeddings=bool(model_cfg.get("tie_word_embeddings", True)),
        bos_token_id=2,
        eos_token_id=3,
        pad_token_id=0,
    )


@dataclass
class SftItem:
    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]
    source_dataset: str
    task_type: str


class ReasoningSftDataset(Dataset[SftItem]):
    def __init__(self, path: Path, tokenizer: Any, max_seq_len: int, max_examples: int | None = None):
        self.items: list[SftItem] = []
        with path.open(encoding="utf-8") as fp:
            for line in fp:
                if max_examples is not None and len(self.items) >= max_examples:
                    break
                row = json.loads(line)
                prompt_ids = tokenizer.encode(row["prompt"], out_type=int)
                completion_ids = tokenizer.encode(row["completion"], out_type=int)
                input_ids = [tokenizer.bos_id()] + prompt_ids + completion_ids + [tokenizer.eos_id()]
                labels = [IGNORE_INDEX] * (1 + len(prompt_ids)) + completion_ids + [tokenizer.eos_id()]
                if len(input_ids) > max_seq_len:
                    keep_completion = min(len(completion_ids) + 1, max_seq_len // 2)
                    keep_prompt = max_seq_len - keep_completion
                    input_ids = input_ids[:keep_prompt] + input_ids[-keep_completion:]
                    labels = [IGNORE_INDEX] * keep_prompt + labels[-keep_completion:]
                if all(label == IGNORE_INDEX for label in labels):
                    continue
                self.items.append(
                    SftItem(
                        input_ids=input_ids,
                        labels=labels,
                        attention_mask=[1] * len(input_ids),
                        source_dataset=row.get("source_dataset", ""),
                        task_type=row.get("task_type", ""),
                    )
                )
        if not self.items:
            raise SystemExit(f"empty SFT dataset after encoding: {path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> SftItem:
        return self.items[idx]


def collate(batch: list[SftItem], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(item.input_ids) for item in batch)
    input_ids = []
    labels = []
    attention_mask = []
    for item in batch:
        pad = max_len - len(item.input_ids)
        input_ids.append(item.input_ids + [pad_id] * pad)
        labels.append(item.labels + [IGNORE_INDEX] * pad)
        attention_mask.append(item.attention_mask + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def evaluate(model: LlamaForCausalLM, loader: DataLoader, device: torch.device, max_batches: int = 8) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            losses.append(float(outputs.loss.detach().cpu()))
            if idx + 1 >= max_batches:
                break
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", type=Path, default=PROJECT / "data/05_datasets/sft/reasoning_test_v1/train.jsonl")
    parser.add_argument("--eval-jsonl", type=Path, default=PROJECT / "data/05_datasets/sft/reasoning_test_v1/val.jsonl")
    parser.add_argument("--tokenizer", type=Path, default=PROJECT / "data/04_tokenizer/reasoning_test_v1/tokenizer.model")
    parser.add_argument("--model-config", type=Path, default=PROJECT / "configs/02_model/tiny.yaml")
    parser.add_argument("--base-checkpoint", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=PROJECT / "results/02_training_runs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-eval-examples", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=8)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument("--save-every-steps", type=int, default=0)
    parser.add_argument("--max-checkpoints-to-keep", type=int, default=8)
    parser.add_argument("--best-checkpoint-name", default="checkpoint_best_eval")
    parser.add_argument("--best-min-delta", type=float, default=0.0)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--skip-save", action="store_true")
    parser.add_argument("--run-id-prefix", default="reasoning_sft_smoke")
    parser.add_argument("--run-type", default="reasoning_sft")
    parser.add_argument("--allow-cross-version-base-checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    enforce_version_checkpoint_policy(
        run_id_prefix=args.run_id_prefix,
        run_type=args.run_type,
        checkpoint=args.base_checkpoint,
        allow_cross_version=args.allow_cross_version_base_checkpoint,
    )

    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise SystemExit("sentencepiece is not installed. Run scripts/sync_env.sh first.") from exc

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_dataset = ReasoningSftDataset(args.train_jsonl, sp, args.seq_len, args.max_train_examples)
    eval_dataset = ReasoningSftDataset(args.eval_jsonl, sp, args.seq_len, args.max_eval_examples) if args.eval_jsonl.exists() else None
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

    model_cfg = load_yaml(args.model_config)
    if args.base_checkpoint:
        model = LlamaForCausalLM.from_pretrained(args.base_checkpoint, torch_dtype=dtype).to(device=device)
    else:
        config = make_model_config(model_cfg, sp.get_piece_size(), args.seq_len)
        model = LlamaForCausalLM(config).to(device=device, dtype=dtype)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    run_id = f"{args.run_id_prefix}_{now_id()}"
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.model_config, run_dir / "model_config.yaml")
    if (args.train_jsonl.parent / "manifest.json").exists():
        shutil.copyfile(args.train_jsonl.parent / "manifest.json", run_dir / "dataset_manifest.json")

    saved_checkpoints: list[str] = []

    def save_checkpoint(name: str) -> Path:
        path = run_dir / name
        if path.exists():
            shutil.rmtree(path)
        model.save_pretrained(path, safe_serialization=True)
        saved_checkpoints.append(str(path))
        return path

    def update_checkpoint_alias(alias_name: str, target: Path) -> Path | None:
        alias_path = run_dir / alias_name
        if alias_path.is_symlink() or alias_path.is_file():
            alias_path.unlink()
        elif alias_path.exists():
            shutil.rmtree(alias_path)
        try:
            os.symlink(target.name, alias_path, target_is_directory=True)
            return alias_path
        except OSError:
            (run_dir / f"{alias_name}.pointer.json").write_text(
                json.dumps({"target": str(target), "alias": str(alias_path)}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return None

    def save_best_checkpoint(step: int) -> tuple[Path, Path | None]:
        best_path = save_checkpoint(f"{args.best_checkpoint_name}_step_{step:08d}")
        alias_path = update_checkpoint_alias(args.best_checkpoint_name, best_path)
        return best_path, alias_path

    def prune_step_checkpoints() -> None:
        if args.max_checkpoints_to_keep <= 0:
            return
        step_dirs = sorted(run_dir.glob("checkpoint_step_*"), key=lambda item: item.name)
        while len(step_dirs) > args.max_checkpoints_to_keep:
            victim = step_dirs.pop(0)
            shutil.rmtree(victim)

    eval_history: list[dict[str, Any]] = []
    best_eval_loss: float | None = None
    best_eval_step: int | None = None
    best_checkpoint_path: Path | None = None
    best_checkpoint_alias_path: Path | None = None

    initial_eval_loss = evaluate(model, eval_loader, device, args.max_eval_batches) if eval_loader else None
    if initial_eval_loss is not None:
        eval_history.append({"step": 0, "eval_loss": initial_eval_loss})
        best_eval_loss = initial_eval_loss
        best_eval_step = 0
        if not args.skip_save:
            best_checkpoint_path, best_checkpoint_alias_path = save_best_checkpoint(0)

    losses: list[float] = []
    global_step = 0
    micro_step = 0
    epoch = 0
    accumulation_losses: list[float] = []
    optimizer.zero_grad(set_to_none=True)
    while global_step < args.max_steps:
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.gradient_accumulation_steps
            loss.backward()
            loss_value = float(outputs.loss.detach().cpu())
            accumulation_losses.append(loss_value)
            micro_step += 1
            if micro_step % args.gradient_accumulation_steps != 0:
                continue

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            step_loss = sum(accumulation_losses) / len(accumulation_losses)
            accumulation_losses.clear()
            losses.append(step_loss)
            print(
                json.dumps(
                    {
                        "step": global_step,
                        "micro_step": micro_step,
                        "epoch": epoch,
                        "loss": step_loss,
                        "ppl": math.exp(min(step_loss, 20)),
                    }
                )
            )
            if args.eval_every_steps and eval_loader and global_step % args.eval_every_steps == 0:
                eval_loss = evaluate(model, eval_loader, device, args.max_eval_batches)
                eval_history.append({"step": global_step, "eval_loss": eval_loss})
                print(json.dumps({"step": global_step, "eval_loss": eval_loss, "eval_ppl": math.exp(min(eval_loss, 20))}))
                if best_eval_loss is None or eval_loss < best_eval_loss - args.best_min_delta:
                    best_eval_loss = eval_loss
                    best_eval_step = global_step
                    if not args.skip_save:
                        best_checkpoint_path, best_checkpoint_alias_path = save_best_checkpoint(global_step)
            if args.save_every_steps and global_step % args.save_every_steps == 0 and not args.skip_save:
                save_checkpoint(f"checkpoint_step_{global_step:08d}")
                prune_step_checkpoints()
            if global_step >= args.max_steps:
                break
        epoch += 1

    final_eval_loss = evaluate(model, eval_loader, device, args.max_eval_batches) if eval_loader else None
    if final_eval_loss is not None:
        eval_history.append({"step": global_step, "eval_loss": final_eval_loss, "final": True})
        if best_eval_loss is None or final_eval_loss < best_eval_loss - args.best_min_delta:
            best_eval_loss = final_eval_loss
            best_eval_step = global_step
            if not args.skip_save:
                best_checkpoint_path, best_checkpoint_alias_path = save_best_checkpoint(global_step)
    checkpoint_path = None
    if not args.skip_save:
        checkpoint_path = save_checkpoint("checkpoint_final")
    peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / 1024 / 1024 if device.type == "cuda" else None
    device_total_gib = torch.cuda.get_device_properties(device).total_memory / 1024**3 if device.type == "cuda" else None
    examples_seen = micro_step * args.micro_batch_size
    summary = {
        "run_id": run_id,
        "run_type": args.run_type,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "device_total_gib": device_total_gib,
        "dtype": str(dtype),
        "seed": args.seed,
        "model_config": str(args.model_config),
        "base_checkpoint": str(args.base_checkpoint) if args.base_checkpoint else None,
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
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
        "effective_batch_size": args.micro_batch_size * args.gradient_accumulation_steps,
        "max_eval_batches": args.max_eval_batches,
        "eval_every_steps": args.eval_every_steps,
        "save_every_steps": args.save_every_steps,
        "max_checkpoints_to_keep": args.max_checkpoints_to_keep,
        "best_checkpoint_name": args.best_checkpoint_name,
        "best_min_delta": args.best_min_delta,
        "steps": global_step,
        "step_semantics": "optimizer_update_steps",
        "micro_steps": micro_step,
        "examples_seen": examples_seen,
        "epochs_seen": examples_seen / len(train_dataset),
        "full_epochs_completed": examples_seen // len(train_dataset),
        "epoch_passes_started": epoch,
        "initial_eval_loss": initial_eval_loss,
        "final_eval_loss": final_eval_loss,
        "best_eval_loss": best_eval_loss,
        "best_eval_step": best_eval_step,
        "best_eval_checkpoint": str(best_checkpoint_path) if best_checkpoint_path else None,
        "best_eval_checkpoint_alias": str(best_checkpoint_alias_path) if best_checkpoint_alias_path else None,
        "eval_history": eval_history,
        "first_train_loss": losses[0],
        "last_train_loss": losses[-1],
        "min_train_loss": min(losses),
        "max_train_loss": max(losses),
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "saved_checkpoints": saved_checkpoints,
        "skip_save": args.skip_save,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
