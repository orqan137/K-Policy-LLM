#!/usr/bin/env python3
"""Run TRL GRPO for numeric post-training probes.

This script is the first real TRL GRPO path for make_llm. It is intentionally
kept narrow: numeric turnout QA with deterministic rewards from answer_key.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, LlamaTokenizer
from trl import GRPOConfig, GRPOTrainer


PROJECT = Path("/DATA/castle/projects/make_llm")
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def read_jsonl(path: Path, max_examples: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                {
                    "prompt": row["prompt"],
                    "answer_key": row.get("answer_key") or {},
                    "example_id": row.get("example_id", ""),
                    "task_type": row.get("task_type", ""),
                    "source_group": row.get("source_group", ""),
                }
            )
            if max_examples is not None and len(rows) >= max_examples:
                break
    if not rows:
        raise SystemExit(f"empty dataset: {path}")
    return rows


def load_make_llm_tokenizer(path: Path) -> LlamaTokenizer:
    tokenizer = LlamaTokenizer(
        vocab_file=str(path),
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<pad>",
        add_bos_token=True,
        add_eos_token=False,
        legacy=False,
    )
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if len(tokenizer) != tokenizer.vocab_size:
        raise SystemExit(
            f"tokenizer has added tokens unexpectedly: len={len(tokenizer)} vocab_size={tokenizer.vocab_size}"
        )
    expected = {"pad": 0, "unk": 1, "bos": 2, "eos": 3}
    actual = {
        "pad": tokenizer.pad_token_id,
        "unk": tokenizer.unk_token_id,
        "bos": tokenizer.bos_token_id,
        "eos": tokenizer.eos_token_id,
    }
    if actual != expected:
        raise SystemExit(f"unexpected tokenizer special ids: expected={expected} actual={actual}")
    return tokenizer


def numbers(text: str) -> list[float]:
    out: list[float] = []
    for match in NUMBER_RE.finditer(text.replace(",", "")):
        try:
            out.append(float(match.group(0)))
        except ValueError:
            continue
    return out


def numeric_close(candidates: list[float], expected: float, tolerance: float) -> bool:
    return any(abs(candidate - expected) <= tolerance for candidate in candidates)


def has_repeat(text: str, n: int = 4, threshold: int = 3) -> bool:
    compact = re.sub(r"\s+", " ", text.strip())
    if len(compact) < n * threshold:
        return False
    grams: dict[str, int] = {}
    for idx in range(0, max(0, len(compact) - n + 1)):
        gram = compact[idx : idx + n]
        grams[gram] = grams.get(gram, 0) + 1
        if grams[gram] >= threshold:
            return True
    return False


def make_numeric_reward(end_token_id: int | None):
    def numeric_reward(
        prompts: list[str],
        completions: list[str],
        completion_ids: list[list[int]] | None = None,
        answer_key: list[dict[str, Any]] | None = None,
        **_: Any,
    ) -> list[float]:
        rewards: list[float] = []
        answer_key = answer_key or [{} for _ in completions]
        completion_ids = completion_ids or [[] for _ in completions]
        for completion, token_ids, key in zip(completions, completion_ids, answer_key, strict=False):
            if not isinstance(key, dict):
                key = {}
            expected = float(key.get("value", 0.0))
            tolerance = float(key.get("tolerance", 0.05))
            left = str(key.get("left", ""))
            right = str(key.get("right", ""))
            left_value = float(key.get("left_value", 0.0))
            right_value = float(key.get("right_value", 0.0))
            unit = str(key.get("unit", "%p"))
            higher = left if left_value >= right_value else right
            found = numbers(completion)

            reward = 0.0
            reward += 1.2 if numeric_close(found, expected, tolerance) else 0.0
            reward += 0.25 if numeric_close(found, left_value, tolerance) else 0.0
            reward += 0.25 if numeric_close(found, right_value, tolerance) else 0.0
            reward += 0.25 if unit and unit in completion else 0.0
            reward += 0.15 if left and left in completion else 0.0
            reward += 0.15 if right and right in completion else 0.0
            reward += 0.2 if higher and higher in completion else 0.0
            reward += 0.1 if 8 <= len(completion.strip()) <= 160 else 0.0
            reward -= 0.6 if has_repeat(completion) else 0.0
            reward -= 0.5 if not completion.strip() else 0.0
            if end_token_id is not None and token_ids and end_token_id not in token_ids:
                reward -= 0.1
            rewards.append(float(reward))
        return rewards

    numeric_reward.__name__ = "numeric_exact_with_unit_reward"
    return numeric_reward


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--policy-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=PROJECT / "results/02_training_runs")
    parser.add_argument("--run-id-prefix", default="grpo_numeric_trl")
    parser.add_argument("--run-type", default="grpo_numeric_trl")
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-eval-examples", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--max-prompt-length", type=int, default=512)
    parser.add_argument("--max-completion-length", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--beta", type=float, default=0.03)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--loss-type", default="grpo")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--skip-save", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = load_make_llm_tokenizer(args.tokenizer)
    end_token_id = tokenizer.convert_tokens_to_ids("<|end|>")
    if end_token_id == tokenizer.unk_token_id:
        end_token_id = None

    train_rows = read_jsonl(args.train_jsonl, args.max_train_examples)
    eval_rows = read_jsonl(args.eval_jsonl, args.max_eval_examples) if args.eval_jsonl.exists() else None
    train_dataset = Dataset.from_list(train_rows)
    eval_dataset = Dataset.from_list(eval_rows) if eval_rows else None

    dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.policy_checkpoint,
        torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.eos_token_id = tokenizer.eos_token_id

    run_id = f"{args.run_id_prefix}_{now_id()}"
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    save_strategy = "no" if args.save_steps <= 0 else "steps"
    generation_kwargs = {
        "eos_token_id": [tokenizer.eos_token_id, end_token_id] if end_token_id is not None else tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    grpo_args = GRPOConfig(
        output_dir=str(run_dir),
        run_name=run_id,
        report_to=[],
        seed=args.seed,
        remove_unused_columns=False,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_strategy=save_strategy,
        save_steps=max(args.save_steps, 1),
        save_total_limit=args.save_total_limit,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        beta=args.beta,
        epsilon=args.epsilon,
        loss_type=args.loss_type,
        generation_kwargs=generation_kwargs,
        log_completions=False,
    )

    started_at_utc = utc_now()
    started_at = time.time()
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=make_numeric_reward(end_token_id),
        args=grpo_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    train_result = trainer.train()
    checkpoint_path = None
    if not args.skip_save:
        checkpoint_path = run_dir / "checkpoint_final"
        trainer.save_model(str(checkpoint_path))
        tokenizer.save_pretrained(str(checkpoint_path))

    peak_gpu_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else None
    summary = {
        "run_id": run_id,
        "run_type": args.run_type,
        "algorithm_status": "official_trl_grpo_trainer",
        "started_at_utc": started_at_utc,
        "elapsed_seconds": time.time() - started_at,
        "policy_checkpoint": str(args.policy_checkpoint),
        "tokenizer": str(args.tokenizer),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_special_ids": {
            "pad": tokenizer.pad_token_id,
            "unk": tokenizer.unk_token_id,
            "bos": tokenizer.bos_token_id,
            "eos": tokenizer.eos_token_id,
            "end": end_token_id,
        },
        "train_jsonl": str(args.train_jsonl),
        "eval_jsonl": str(args.eval_jsonl),
        "train_examples": len(train_rows),
        "eval_examples": len(eval_rows) if eval_rows else 0,
        "max_steps": args.max_steps,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_generations": args.num_generations,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "epsilon": args.epsilon,
        "loss_type": args.loss_type,
        "bf16": args.bf16,
        "fp16": args.fp16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "train_metrics": train_result.metrics,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "skip_save": args.skip_save,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if (args.train_jsonl.parent / "manifest.json").exists():
        shutil.copyfile(args.train_jsonl.parent / "manifest.json", run_dir / "dataset_manifest.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
