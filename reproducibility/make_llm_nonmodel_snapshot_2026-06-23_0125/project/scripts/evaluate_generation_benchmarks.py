#!/usr/bin/env python3
"""Evaluate generation-style common LLM benchmarks for the project model."""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM


PROJECT = Path("/DATA/castle/projects/make_llm")
CACHE_DIR = Path("/DATA/castle/common/cache/hf/huggingface/datasets")
DEFAULT_OUTPUT_ROOT = PROJECT / "results/03_evals/generation_benchmarks"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def encode(sp: spm.SentencePieceProcessor, text: str) -> list[int]:
    return list(sp.encode(text, out_type=int))


def decode(sp: spm.SentencePieceProcessor, ids: list[int]) -> str:
    return sp.decode([int(x) for x in ids if int(x) >= 0])


def normalize_number(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = text.replace(",", "").strip()
    if cleaned.endswith("."):
        cleaned = cleaned[:-1]
    return cleaned


def extract_gsm8k_target(answer: str) -> str | None:
    match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", answer)
    if match:
        return normalize_number(match.group(1))
    numbers = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", answer)
    return normalize_number(numbers[-1]) if numbers else None


def normalize_math_answer(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = cleaned.replace("\\left", "").replace("\\right", "")
    cleaned = cleaned.strip("$")
    return cleaned


def extract_boxed_answer(text: str) -> str | None:
    matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if matches:
        return normalize_math_answer(matches[-1])
    numbers = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if numbers:
        return normalize_math_answer(numbers[-1].replace(",", ""))
    return None


def extract_generated_number(text: str) -> str | None:
    marker = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if marker:
        return normalize_number(marker.group(1))
    numbers = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return normalize_number(numbers[-1]) if numbers else None


def normalize_word(text: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", text.strip().lower())


def first_generated_word(text: str) -> str:
    match = re.search(r"\S+", text.strip())
    return match.group(0) if match else ""


@torch.inference_mode()
def generate_batch(
    *,
    model: AutoModelForCausalLM,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    prompts: list[str],
    max_prompt_length: int,
    max_new_tokens: int,
) -> list[str]:
    pad_token_id = sp.pad_id() if sp.pad_id() >= 0 else max(sp.eos_id(), 0)
    eos_token_id = sp.eos_id() if sp.eos_id() >= 0 else None
    encoded = [encode(sp, prompt)[-max_prompt_length:] for prompt in prompts]
    max_len = max(len(ids) for ids in encoded)
    input_ids = []
    attention_mask = []
    for ids in encoded:
        pad_len = max_len - len(ids)
        input_ids.append([pad_token_id] * pad_len + ids)
        attention_mask.append([0] * pad_len + [1] * len(ids))
    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device)
    mask_tensor = torch.tensor(attention_mask, dtype=torch.long, device=device)
    generated = model.generate(
        input_ids=input_tensor,
        attention_mask=mask_tensor,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        use_cache=True,
    )
    outputs: list[str] = []
    for row in generated:
        outputs.append(decode(sp, row[max_len:].detach().cpu().tolist()))
    return outputs


def load_gsm8k(max_examples: int | None) -> list[dict[str, Any]]:
    dataset = load_dataset("gsm8k", "main", split="test", cache_dir=str(CACHE_DIR))
    if max_examples is not None:
        dataset = dataset.select(range(min(max_examples, len(dataset))))
    rows = []
    for idx, item in enumerate(dataset):
        rows.append(
            {
                "benchmark_id": "gsm8k",
                "example_id": f"gsm8k:{idx:05d}",
                "prompt": f"Question: {item['question']}\nAnswer:",
                "target": extract_gsm8k_target(item["answer"]),
                "raw_answer": item["answer"],
            }
        )
    return rows


def load_lambada(max_examples: int | None) -> list[dict[str, Any]]:
    dataset = load_dataset("EleutherAI/lambada_openai", split="test", cache_dir=str(CACHE_DIR))
    if max_examples is not None:
        dataset = dataset.select(range(min(max_examples, len(dataset))))
    rows = []
    for idx, item in enumerate(dataset):
        text = str(item["text"]).strip()
        parts = text.rsplit(maxsplit=1)
        if len(parts) != 2:
            continue
        context, target = parts
        rows.append(
            {
                "benchmark_id": "lambada_openai",
                "example_id": f"lambada_openai:{idx:05d}",
                "prompt": context + " ",
                "target": target,
                "raw_text": text,
            }
        )
    return rows


def load_math500(max_examples: int | None) -> list[dict[str, Any]]:
    dataset = load_dataset("HuggingFaceH4/MATH-500", split="test", cache_dir=str(CACHE_DIR))
    if max_examples is not None:
        dataset = dataset.select(range(min(max_examples, len(dataset))))
    rows = []
    for idx, item in enumerate(dataset):
        rows.append(
            {
                "benchmark_id": "math500",
                "example_id": f"math500:{item.get('unique_id', idx)}",
                "prompt": f"Problem: {item['problem']}\nAnswer with the final answer in \\\\boxed{{}}.\nSolution:",
                "target": normalize_math_answer(item["answer"]),
                "subject": item.get("subject"),
                "level": item.get("level"),
            }
        )
    return rows


def evaluate_rows(
    *,
    benchmark_id: str,
    rows: list[dict[str, Any]],
    model: AutoModelForCausalLM,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    batch_size: int,
    max_prompt_length: int,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        outputs = generate_batch(
            model=model,
            sp=sp,
            device=device,
            prompts=[row["prompt"] for row in batch],
            max_prompt_length=max_prompt_length,
            max_new_tokens=max_new_tokens,
        )
        for row, output in zip(batch, outputs):
            if benchmark_id == "gsm8k":
                prediction = extract_generated_number(output)
                target = row["target"]
                correct = prediction is not None and target is not None and prediction == target
            elif benchmark_id == "math500":
                prediction = extract_boxed_answer(output)
                target = row["target"]
                correct = prediction is not None and target is not None and normalize_math_answer(prediction) == target
            elif benchmark_id == "lambada_openai":
                prediction = first_generated_word(output)
                target = str(row["target"])
                correct = normalize_word(prediction) == normalize_word(target)
            else:
                prediction = output
                target = row.get("target")
                correct = False
            predictions.append(
                {
                    "benchmark_id": benchmark_id,
                    "example_id": row["example_id"],
                    "target": target,
                    "prediction": prediction,
                    "raw_generation": output,
                    "correct": bool(correct),
                }
            )
    return predictions


def summarize(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(predictions)
    correct = sum(1 for row in predictions if row["correct"])
    return {
        "examples": total,
        "correct": correct,
        "accuracy": correct / total if total else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--benchmark", action="append", choices=["gsm8k", "lambada_openai", "math500"])
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-alias", default=None)
    parser.add_argument("--checkpoint-alias", default=None)
    parser.add_argument("--eval-tier", default="generation_eval")
    parser.add_argument("--max-examples-per-benchmark", type=int, default=None)
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-prompt-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens-gsm8k", type=int, default=128)
    parser.add_argument("--max-new-tokens-lambada", type=int, default=8)
    parser.add_argument("--max-new-tokens-math500", type=int, default=256)
    args = parser.parse_args()

    started_at = utc_now()
    started = time.time()
    benchmarks = args.benchmark or ["gsm8k", "lambada_openai"]
    run_alias = args.run_alias or args.checkpoint_dir.parent.name
    checkpoint_alias = args.checkpoint_alias or args.checkpoint_dir.name
    output_dir = args.output_root / run_alias / checkpoint_alias / f"{args.eval_tier}_{timestamp()}"
    output_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "started_at_utc": started_at,
        "script": rel(Path(__file__)),
        "checkpoint_dir": rel(args.checkpoint_dir),
        "tokenizer": rel(args.tokenizer),
        "benchmarks": benchmarks,
        "output_dir": rel(output_dir),
        "run_alias": run_alias,
        "checkpoint_alias": checkpoint_alias,
        "eval_tier": args.eval_tier,
        "max_examples_per_benchmark": args.max_examples_per_benchmark,
        "device": args.device,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "max_prompt_length": args.max_prompt_length,
        "max_new_tokens_gsm8k": args.max_new_tokens_gsm8k,
        "max_new_tokens_lambada": args.max_new_tokens_lambada,
        "max_new_tokens_math500": args.max_new_tokens_math500,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint_dir,
        torch_dtype=dtype if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    all_predictions: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for benchmark_id in benchmarks:
        if benchmark_id == "gsm8k":
            rows = load_gsm8k(args.max_examples_per_benchmark)
            max_new_tokens = args.max_new_tokens_gsm8k
        elif benchmark_id == "lambada_openai":
            rows = load_lambada(args.max_examples_per_benchmark)
            max_new_tokens = args.max_new_tokens_lambada
        elif benchmark_id == "math500":
            rows = load_math500(args.max_examples_per_benchmark)
            max_new_tokens = args.max_new_tokens_math500
        else:
            raise ValueError(f"Unsupported benchmark: {benchmark_id}")
        predictions = evaluate_rows(
            benchmark_id=benchmark_id,
            rows=rows,
            model=model,
            sp=sp,
            device=device,
            batch_size=args.batch_size,
            max_prompt_length=args.max_prompt_length,
            max_new_tokens=max_new_tokens,
        )
        summaries[benchmark_id] = summarize(predictions)
        all_predictions.extend(predictions)

    predictions_path = output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as fp:
        for row in all_predictions:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        **run_config,
        "ended_at_utc": utc_now(),
        "elapsed_seconds": time.time() - started,
        "device_resolved": str(device),
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "predictions_path": rel(predictions_path),
        "benchmarks_summary": summaries,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
