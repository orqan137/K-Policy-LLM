#!/usr/bin/env python3
"""Evaluate a HF-style causal LM checkpoint on normalized public MCQ benchmarks."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch
from transformers import AutoModelForCausalLM


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_BENCH_ROOT = PROJECT / "data/05_datasets/eval/public_benchmarks/normalized"
DEFAULT_OUTPUT_ROOT = PROJECT / "results/03_evals/public_benchmarks"
BENCHMARK_FILES = {
    "arc_challenge": "arc_challenge.jsonl",
    "arc_easy": "arc_easy.jsonl",
    "boolq": "boolq.jsonl",
    "click": "click.jsonl",
    "commonsenseqa": "commonsenseqa.jsonl",
    "hellaswag": "hellaswag.jsonl",
    "kmmlu_pro": "kmmlu_pro.jsonl",
    "kobalt_700": "kobalt_700_public.jsonl",
    "mmlu": "mmlu.jsonl",
    "mmlu_pro": "mmlu_pro.jsonl",
    "openbookqa": "openbookqa.jsonl",
    "truthfulqa_mc1": "truthfulqa_mc1.jsonl",
    "winogrande": "winogrande.jsonl",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def format_prompt(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") or {}
    language = metadata.get("language")
    if language == "en":
        parts = [
            "Choose the correct answer. Write only the option letter.",
            "",
            "Question:",
            str(row.get("question") or "").strip(),
        ]
        choices_header = "Choices:"
        answer_header = "Answer:"
    else:
        parts = [
            "다음 문제의 정답을 고르세요. 답은 보기 기호 하나만 쓰세요.",
            "",
            "문제:",
            str(row.get("question") or "").strip(),
        ]
        choices_header = "보기:"
        answer_header = "정답:"
    choices = row.get("choices")
    labels = row.get("choice_labels") or []
    if choices:
        parts.extend(["", choices_header])
        for label, choice in zip(labels, choices):
            parts.append(f"{label}. {choice}")
    parts.extend(["", answer_header])
    return "\n".join(parts)


def encode(sp: spm.SentencePieceProcessor, text: str) -> list[int]:
    return list(sp.encode(text, out_type=int))


@torch.inference_mode()
def score_continuation_batch(
    model: AutoModelForCausalLM,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    pairs: list[dict[str, Any]],
    dtype: torch.dtype,
    max_length: int,
    pad_token_id: int,
) -> list[float]:
    encoded: list[tuple[list[int], list[int], list[int]]] = []
    for pair in pairs:
        prompt_ids = encode(sp, pair["prompt"])
        continuation_ids = encode(sp, pair["continuation"])
        if not continuation_ids:
            encoded.append(([], [], []))
            continue
        input_ids = prompt_ids + continuation_ids
        if len(input_ids) > max_length:
            overflow = len(input_ids) - max_length
            prompt_ids = prompt_ids[overflow:]
            input_ids = prompt_ids + continuation_ids
        encoded.append((prompt_ids, continuation_ids, input_ids))

    max_len = max((len(input_ids) for _, _, input_ids in encoded), default=0)
    if max_len == 0:
        return [-math.inf for _ in encoded]

    batch_ids = [
        input_ids + [pad_token_id] * (max_len - len(input_ids))
        for _, _, input_ids in encoded
    ]
    tensor = torch.tensor(batch_ids, dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
        logits = model(input_ids=tensor).logits

    scores: list[float] = []
    for row_idx, (prompt_ids, continuation_ids, input_ids) in enumerate(encoded):
        if not continuation_ids:
            scores.append(-math.inf)
            continue
        start = len(prompt_ids)
        total = 0.0
        for offset, token_id in enumerate(continuation_ids):
            logit_index = start + offset - 1
            if logit_index < 0:
                total = -math.inf
                break
            log_probs = torch.log_softmax(logits[row_idx, logit_index].float(), dim=-1)
            total += float(log_probs[token_id].detach().cpu())
        scores.append(total)
    return scores


@torch.inference_mode()
def score_continuation(
    model: AutoModelForCausalLM,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    prompt: str,
    continuation: str,
    dtype: torch.dtype,
    max_length: int,
) -> float:
    prompt_ids = encode(sp, prompt)
    continuation_ids = encode(sp, continuation)
    if not continuation_ids:
        return -math.inf
    input_ids = prompt_ids + continuation_ids
    if len(input_ids) > max_length:
        overflow = len(input_ids) - max_length
        prompt_ids = prompt_ids[overflow:]
        input_ids = prompt_ids + continuation_ids
    tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
        logits = model(input_ids=tensor).logits[0]
    start = len(prompt_ids)
    total = 0.0
    for offset, token_id in enumerate(continuation_ids):
        logit_index = start + offset - 1
        if logit_index < 0:
            return -math.inf
        log_probs = torch.log_softmax(logits[logit_index].float(), dim=-1)
        total += float(log_probs[token_id].detach().cpu())
    return total


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    category_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        category = str(row.get("category") or "unknown")
        category_counts[category]["total"] += 1
        if row["correct"]:
            category_counts[category]["correct"] += 1
    return {
        "examples": total,
        "correct": correct,
        "accuracy": correct / total if total else None,
        "category_accuracy": {
            category: {
                "examples": counts["total"],
                "correct": counts["correct"],
                "accuracy": counts["correct"] / counts["total"] if counts["total"] else None,
            }
            for category, counts in sorted(category_counts.items())
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True, help="SentencePiece tokenizer.model path.")
    parser.add_argument("--benchmark", action="append", choices=sorted(BENCHMARK_FILES), help="Repeatable benchmark id.")
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCH_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--registry-path", type=Path, default=PROJECT / "results/03_evals/checkpoint_registry.jsonl")
    parser.add_argument("--run-alias", default=None)
    parser.add_argument("--checkpoint-alias", default=None)
    parser.add_argument("--eval-tier", default="light_eval")
    parser.add_argument("--max-examples-per-benchmark", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--pair-batch-size", type=int, default=1, help="Batch prompt+choice scoring pairs. 1 preserves the old path.")
    args = parser.parse_args()

    started_at = utc_now()
    started = time.time()
    benchmarks = args.benchmark or sorted(BENCHMARK_FILES)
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
        "benchmark_root": rel(args.benchmark_root),
        "output_dir": rel(output_dir),
        "run_alias": run_alias,
        "checkpoint_alias": checkpoint_alias,
        "eval_tier": args.eval_tier,
        "max_examples_per_benchmark": args.max_examples_per_benchmark,
        "device": args.device,
        "max_length": args.max_length,
        "dtype": args.dtype,
        "pair_batch_size": args.pair_batch_size,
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
    benchmark_summaries: dict[str, Any] = {}
    for benchmark in benchmarks:
        path = args.benchmark_root / BENCHMARK_FILES[benchmark]
        rows = read_jsonl(path)
        if args.max_examples_per_benchmark is not None:
            rows = rows[: args.max_examples_per_benchmark]
        predictions: list[dict[str, Any]] = []
        pair_batch_size = max(1, int(args.pair_batch_size))
        pending_pairs: list[dict[str, Any]] = []
        pending_rows: list[dict[str, Any]] = []

        def flush_pending() -> None:
            if not pending_pairs:
                return
            if pair_batch_size == 1:
                pair_scores = [
                    score_continuation(
                        model=model,
                        sp=sp,
                        device=device,
                        prompt=pair["prompt"],
                        continuation=pair["continuation"],
                        dtype=dtype,
                        max_length=args.max_length,
                    )
                    for pair in pending_pairs
                ]
            else:
                pair_scores = score_continuation_batch(
                    model=model,
                    sp=sp,
                    device=device,
                    pairs=pending_pairs,
                    dtype=dtype,
                    max_length=args.max_length,
                    pad_token_id=sp.pad_id() if sp.pad_id() >= 0 else max(sp.eos_id(), 0),
                )
            grouped_scores: dict[int, dict[str, float]] = defaultdict(dict)
            for pair, score in zip(pending_pairs, pair_scores):
                grouped_scores[int(pair["row_index"])][str(pair["label"])] = score
            for row_info in pending_rows:
                row = row_info["row"]
                scores = grouped_scores[int(row_info["row_index"])]
                prediction = max(scores, key=scores.get) if scores else None
                answer_label = row.get("answer_label")
                out = {
                    "benchmark_id": benchmark,
                    "example_id": row.get("example_id"),
                    "category": row.get("category"),
                    "subcategory": row.get("subcategory"),
                    "answer_label": answer_label,
                    "prediction": prediction,
                    "correct": prediction == answer_label,
                    "scores": scores,
                }
                predictions.append(out)
                all_predictions.append(out)
            pending_pairs.clear()
            pending_rows.clear()

        for row_index, row in enumerate(rows):
            labels = list(row.get("choice_labels") or [])
            prompt = format_prompt(row)
            pending_rows.append({"row_index": row_index, "row": row})
            pending_pairs.extend(
                {
                    "row_index": row_index,
                    "label": label,
                    "prompt": prompt,
                    "continuation": f" {label}",
                }
                for label in labels
            )
            if len(pending_pairs) >= pair_batch_size:
                flush_pending()
        flush_pending()
        benchmark_summaries[benchmark] = summarize(predictions)

    predictions_path = output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as fp:
        for row in all_predictions:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    ended_at = utc_now()
    summary = {
        **run_config,
        "ended_at_utc": ended_at,
        "elapsed_seconds": time.time() - started,
        "device_resolved": str(device),
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "predictions_path": rel(predictions_path),
        "benchmarks_summary": benchmark_summaries,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    registry_row = {
        "record_type": "public_benchmark_eval",
        "created_at_utc": ended_at,
        "checkpoint_dir": rel(args.checkpoint_dir),
        "checkpoint_alias": checkpoint_alias,
        "run_alias": run_alias,
        "eval_tier": args.eval_tier,
        "benchmarks": benchmarks,
        "max_examples_per_benchmark": args.max_examples_per_benchmark,
        "summary_path": rel(output_dir / "summary.json"),
        "predictions_path": rel(predictions_path),
        "elapsed_seconds": summary["elapsed_seconds"],
        "metrics": {
            benchmark: {
                "examples": item["examples"],
                "accuracy": item["accuracy"],
            }
            for benchmark, item in benchmark_summaries.items()
        },
    }
    args.registry_path.parent.mkdir(parents=True, exist_ok=True)
    with args.registry_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(registry_row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
