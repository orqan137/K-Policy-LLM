#!/usr/bin/env python3
"""Run small numeric-reward policy updates for make_llm post-training probes.

This is intentionally labeled GRPO-like/PPO-like rather than official TRL PPO or
GRPO. It uses generated completions, deterministic numeric rewards, and a small
policy-gradient style loss to test whether the v0.0.7 SFT checkpoint can still be
moved by reward feedback.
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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


PROJECT = Path("/DATA/castle/projects/make_llm")
IGNORE_INDEX = -100
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass
class GeneratedSample:
    row: dict[str, Any]
    prompt_ids: list[int]
    completion_ids: list[int]
    completion: str
    reward: float
    reward_parts: dict[str, float]
    output_tokens: int
    hit_max_tokens: bool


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
            rows.append(json.loads(line))
            if max_examples is not None and len(rows) >= max_examples:
                break
    if not rows:
        raise SystemExit(f"empty dataset: {path}")
    return rows


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def numbers(text: str) -> list[float]:
    out = []
    for match in NUMBER_RE.finditer(text.replace(",", "")):
        try:
            out.append(float(match.group(0)))
        except ValueError:
            continue
    return out


def numeric_close(candidates: list[float], expected: float, tolerance: float) -> bool:
    return any(abs(candidate - expected) <= tolerance for candidate in candidates)


def format_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}".rstrip("0").rstrip(".")


def has_repeat(text: str, n: int = 4, threshold: int = 3) -> bool:
    compact = re.sub(r"\s+", " ", text.strip())
    if len(compact) < n * 3:
        return False
    grams: dict[str, int] = {}
    for idx in range(0, max(0, len(compact) - n + 1)):
        gram = compact[idx : idx + n]
        grams[gram] = grams.get(gram, 0) + 1
        if grams[gram] >= threshold:
            return True
    return False


def reward_completion(row: dict[str, Any], completion: str, output_tokens: int, max_new_tokens: int) -> tuple[float, dict[str, float]]:
    key = row.get("answer_key") or {}
    expected = float(key.get("value", 0.0))
    tolerance = float(key.get("tolerance", 0.05))
    left = str(key.get("left", ""))
    right = str(key.get("right", ""))
    left_value = float(key.get("left_value", 0.0))
    right_value = float(key.get("right_value", 0.0))
    unit = str(key.get("unit", "%p"))
    higher = left if left_value >= right_value else right
    found = numbers(completion)

    parts: dict[str, float] = {}
    parts["expected_value"] = 1.2 if numeric_close(found, expected, tolerance) else 0.0
    parts["left_value"] = 0.25 if numeric_close(found, left_value, tolerance) else 0.0
    parts["right_value"] = 0.25 if numeric_close(found, right_value, tolerance) else 0.0
    parts["unit"] = 0.25 if unit and unit in completion else 0.0
    parts["left_name"] = 0.15 if left and left in completion else 0.0
    parts["right_name"] = 0.15 if right and right in completion else 0.0
    parts["higher_name"] = 0.2 if higher and higher in completion else 0.0
    parts["brief"] = 0.1 if 8 <= len(completion) <= 160 else 0.0
    parts["repeat_penalty"] = -0.6 if has_repeat(completion) else 0.0
    parts["max_token_penalty"] = -0.4 if output_tokens >= max_new_tokens else 0.0
    if not completion.strip():
        parts["empty_penalty"] = -0.5
    reward = sum(parts.values())
    return reward, parts


def decode_new_text(sp: spm.SentencePieceProcessor, new_ids: list[int], stop_ids: set[int]) -> tuple[str, list[int]]:
    trimmed: list[int] = []
    for token_id in new_ids:
        if token_id in stop_ids:
            break
        trimmed.append(token_id)
    return sp.decode(trimmed).strip(), trimmed


def generate_one(
    *,
    model: torch.nn.Module,
    sp: spm.SentencePieceProcessor,
    row: dict[str, Any],
    device: torch.device,
    max_prompt_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> GeneratedSample:
    prompt_ids = [sp.bos_id()] + list(sp.encode(row["prompt"], out_type=int))
    if len(prompt_ids) > max_prompt_tokens:
        prompt_ids = [prompt_ids[0]] + prompt_ids[-(max_prompt_tokens - 1) :]
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    end_id = sp.piece_to_id("<|end|>")
    stop_ids = {sp.eos_id()}
    if end_id >= 0:
        stop_ids.add(end_id)
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "eos_token_id": sorted(stop_ids),
        "pad_token_id": sp.pad_id(),
        "use_cache": True,
        "repetition_penalty": repetition_penalty,
        "no_repeat_ngram_size": no_repeat_ngram_size,
    }
    if temperature > 0:
        kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k})
    else:
        kwargs.update({"do_sample": False})
    model.eval()
    with torch.inference_mode():
        output = model.generate(input_tensor, **kwargs)
    output_ids = output[0].detach().cpu().tolist()
    raw_new_ids = output_ids[len(prompt_ids) :]
    completion, completion_ids = decode_new_text(sp, raw_new_ids, stop_ids)
    reward, reward_parts = reward_completion(row, completion, len(raw_new_ids), max_new_tokens)
    return GeneratedSample(
        row=row,
        prompt_ids=prompt_ids,
        completion_ids=completion_ids,
        completion=completion,
        reward=reward,
        reward_parts=reward_parts,
        output_tokens=len(raw_new_ids),
        hit_max_tokens=len(raw_new_ids) >= max_new_tokens and not any(token_id in stop_ids for token_id in raw_new_ids),
    )


def build_training_batch(
    samples: list[GeneratedSample],
    sp: spm.SentencePieceProcessor,
    max_seq_len: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    rows: list[list[int]] = []
    labels: list[list[int]] = []
    eos_id = sp.eos_id()
    for sample in samples:
        completion_ids = sample.completion_ids[:]
        if not completion_ids:
            completion_ids = list(sp.encode(format_number(float(sample.row["answer_key"]["value"])), out_type=int))
        input_ids = sample.prompt_ids + completion_ids + [eos_id]
        label_ids = [IGNORE_INDEX] * len(sample.prompt_ids) + completion_ids + [eos_id]
        if len(input_ids) > max_seq_len:
            keep_completion = min(len(completion_ids) + 1, max_seq_len // 2)
            keep_prompt = max_seq_len - keep_completion
            input_ids = input_ids[:keep_prompt] + input_ids[-keep_completion:]
            label_ids = [IGNORE_INDEX] * keep_prompt + label_ids[-keep_completion:]
        rows.append(input_ids)
        labels.append(label_ids)
    max_len = max(len(row) for row in rows)
    padded = [row + [sp.pad_id()] * (max_len - len(row)) for row in rows]
    padded_labels = [row + [IGNORE_INDEX] * (max_len - len(row)) for row in labels]
    input_tensor = torch.tensor(padded, dtype=torch.long, device=device)
    label_tensor = torch.tensor(padded_labels, dtype=torch.long, device=device)
    return {
        "input_ids": input_tensor,
        "attention_mask": (input_tensor != sp.pad_id()).long(),
        "labels": label_tensor,
    }


def token_logps(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = outputs.logits[:, :-1, :]
    labels = batch["labels"][:, 1:]
    mask = labels != IGNORE_INDEX
    safe_labels = labels.masked_fill(~mask, 0)
    gathered = torch.gather(F.log_softmax(logits, dim=-1), dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    token_counts = mask.sum(dim=-1).clamp_min(1)
    mean_logps = (gathered * mask).sum(dim=-1) / token_counts
    return mean_logps, gathered, mask


def summarize_rewards(samples: list[GeneratedSample]) -> dict[str, float]:
    rewards = [sample.reward for sample in samples]
    if not rewards:
        return {"mean_reward": float("nan"), "min_reward": float("nan"), "max_reward": float("nan")}
    return {
        "mean_reward": sum(rewards) / len(rewards),
        "min_reward": min(rewards),
        "max_reward": max(rewards),
        "hit_max_rate": sum(1 for sample in samples if sample.hit_max_tokens) / len(samples),
        "repeat_rate": sum(1 for sample in samples if sample.reward_parts.get("repeat_penalty", 0.0) < 0) / len(samples),
        "unit_rate": sum(1 for sample in samples if sample.reward_parts.get("unit", 0.0) > 0) / len(samples),
        "expected_value_rate": sum(1 for sample in samples if sample.reward_parts.get("expected_value", 0.0) > 0) / len(samples),
    }


def evaluate_rewards(
    *,
    model: torch.nn.Module,
    rows: list[dict[str, Any]],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    args: argparse.Namespace,
    sample_limit: int,
) -> dict[str, float]:
    samples = [
        generate_one(
            model=model,
            sp=sp,
            row=row,
            device=device,
            max_prompt_tokens=args.max_prompt_tokens,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        for row in rows[:sample_limit]
    ]
    return summarize_rewards(samples)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["grpo_like", "ppo_like"], required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--policy-checkpoint", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=PROJECT / "results/02_training_runs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-train-examples", type=int, default=256)
    parser.add_argument("--max-eval-examples", type=int, default=64)
    parser.add_argument("--eval-sample-limit", type=int, default=24)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--prompt-batch-size", type=int, default=1)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-prompt-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--kl-coef", type=float, default=0.03)
    parser.add_argument("--advantage-clip", type=float, default=3.0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=4)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--skip-save", action="store_true")
    parser.add_argument("--run-id-prefix", default="numeric_reward_policy")
    parser.add_argument("--run-type", default="numeric_reward_policy_probe")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    train_rows = read_jsonl(args.train_jsonl, args.max_train_examples)
    eval_rows = read_jsonl(args.eval_jsonl, args.max_eval_examples)
    random.shuffle(train_rows)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()

    policy = AutoModelForCausalLM.from_pretrained(
        args.policy_checkpoint,
        torch_dtype=dtype if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)
    reference = None
    reference_checkpoint = args.reference_checkpoint or args.policy_checkpoint
    if args.mode == "ppo_like":
        reference = AutoModelForCausalLM.from_pretrained(
            reference_checkpoint,
            torch_dtype=dtype if device.type == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
        ).to(device)
        reference.eval()
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
    if args.gradient_checkpointing:
        policy.gradient_checkpointing_enable()
        policy.config.use_cache = False

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    run_id = f"{args.run_id_prefix}_{now_id()}"
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if (args.train_jsonl.parent / "manifest.json").exists():
        shutil.copyfile(args.train_jsonl.parent / "manifest.json", run_dir / "dataset_manifest.json")
    sample_log_path = run_dir / "generated_reward_samples.jsonl"

    initial_eval = evaluate_rewards(model=policy, rows=eval_rows, sp=sp, device=device, args=args, sample_limit=args.eval_sample_limit)
    reward_history: list[dict[str, Any]] = []
    started_at_utc = utc_now()
    started_at = time.time()
    cursor = 0
    baseline = 0.0

    with sample_log_path.open("w", encoding="utf-8") as sample_fp:
        for step in range(1, args.max_steps + 1):
            selected = [train_rows[(cursor + offset) % len(train_rows)] for offset in range(args.prompt_batch_size)]
            cursor = (cursor + args.prompt_batch_size) % len(train_rows)
            generated: list[GeneratedSample] = []
            generations_per_prompt = args.num_generations if args.mode == "grpo_like" else 1
            for row in selected:
                for _ in range(generations_per_prompt):
                    generated.append(
                        generate_one(
                            model=policy,
                            sp=sp,
                            row=row,
                            device=device,
                            max_prompt_tokens=args.max_prompt_tokens,
                            max_new_tokens=args.max_new_tokens,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            top_k=args.top_k,
                            repetition_penalty=args.repetition_penalty,
                            no_repeat_ngram_size=args.no_repeat_ngram_size,
                        )
                    )

            rewards = torch.tensor([sample.reward for sample in generated], dtype=torch.float32, device=device)
            if args.mode == "grpo_like":
                advantages: list[float] = []
                offset = 0
                for _ in selected:
                    group = rewards[offset : offset + generations_per_prompt]
                    std = group.std(unbiased=False).clamp_min(1e-4)
                    advantages.extend(((group - group.mean()) / std).detach().cpu().tolist())
                    offset += generations_per_prompt
                advantage_tensor = torch.tensor(advantages, dtype=torch.float32, device=device)
            else:
                mean_reward = float(rewards.mean().detach().cpu())
                baseline = 0.9 * baseline + 0.1 * mean_reward if step > 1 else mean_reward
                advantage_tensor = rewards - baseline
            advantage_tensor = advantage_tensor.clamp(-args.advantage_clip, args.advantage_clip)

            batch = build_training_batch(generated, sp, args.max_seq_len, device)
            policy.train()
            mean_logps, policy_token_logps, loss_mask = token_logps(policy, batch)
            ce = -mean_logps
            loss = (advantage_tensor.detach() * ce).mean()
            kl_mse = torch.zeros((), dtype=torch.float32, device=device)
            if args.mode == "ppo_like" and reference is not None:
                with torch.no_grad():
                    _, reference_token_logps, _ = token_logps(reference, batch)
                kl_mse = (((policy_token_logps - reference_token_logps) ** 2) * loss_mask).sum() / loss_mask.sum().clamp_min(1)
                loss = loss + args.kl_coef * kl_mse

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()

            reward_summary = summarize_rewards(generated)
            step_summary = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "mean_advantage": float(advantage_tensor.mean().detach().cpu()),
                "kl_mse": float(kl_mse.detach().cpu()),
                **reward_summary,
            }
            reward_history.append(step_summary)
            print(json.dumps(step_summary, ensure_ascii=False))
            for sample in generated:
                sample_fp.write(
                    json.dumps(
                        {
                            "step": step,
                            "example_id": sample.row.get("example_id"),
                            "completion": sample.completion,
                            "reward": sample.reward,
                            "reward_parts": sample.reward_parts,
                            "output_tokens": sample.output_tokens,
                            "hit_max_tokens": sample.hit_max_tokens,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            sample_fp.flush()

    final_eval = evaluate_rewards(model=policy, rows=eval_rows, sp=sp, device=device, args=args, sample_limit=args.eval_sample_limit)
    checkpoint_path = None
    if not args.skip_save:
        checkpoint_path = run_dir / "checkpoint_final"
        policy.save_pretrained(checkpoint_path, safe_serialization=True)
    peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / 1024 / 1024 if device.type == "cuda" else None
    summary = {
        "run_id": run_id,
        "run_type": args.run_type,
        "method_family": args.mode,
        "algorithm_status": "local_reward_policy_probe_not_official_trl",
        "started_at_utc": started_at_utc,
        "elapsed_seconds": time.time() - started_at,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "dtype": str(dtype),
        "seed": args.seed,
        "policy_checkpoint": str(args.policy_checkpoint),
        "reference_checkpoint": str(reference_checkpoint) if args.mode == "ppo_like" else None,
        "model_parameters": int(sum(parameter.numel() for parameter in policy.parameters())),
        "gradient_checkpointing": args.gradient_checkpointing,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "tokenizer": str(args.tokenizer),
        "train_jsonl": str(args.train_jsonl),
        "eval_jsonl": str(args.eval_jsonl),
        "train_examples": len(train_rows),
        "eval_examples": len(eval_rows),
        "max_steps": args.max_steps,
        "prompt_batch_size": args.prompt_batch_size,
        "num_generations": args.num_generations if args.mode == "grpo_like" else 1,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "max_seq_len": args.max_seq_len,
        "learning_rate": args.learning_rate,
        "kl_coef": args.kl_coef if args.mode == "ppo_like" else None,
        "initial_eval_reward": initial_eval,
        "final_eval_reward": final_eval,
        "first_step": reward_history[0],
        "last_step": reward_history[-1],
        "mean_step_reward": sum(item["mean_reward"] for item in reward_history) / len(reward_history),
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "generated_reward_samples": str(sample_log_path),
        "skip_save": args.skip_save,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
