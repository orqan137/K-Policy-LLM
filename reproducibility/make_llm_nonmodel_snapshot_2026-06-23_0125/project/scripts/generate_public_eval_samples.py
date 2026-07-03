#!/usr/bin/env python3
"""Generate public benchmark sample answers for qualitative inspection."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch
from transformers import AutoModelForCausalLM

from evaluate_public_benchmarks import BENCHMARK_FILES, DEFAULT_BENCH_ROOT, format_prompt


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_OUTPUT_ROOT = PROJECT / "results/03_evals/public_benchmark_samples"
LETTER_RE = re.compile(r"\b([A-Z])\b")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def decode_new_text(sp: spm.SentencePieceProcessor, output_ids: list[int], input_len: int, stop_ids: set[int]) -> str:
    new_ids = []
    for token_id in output_ids[input_len:]:
        if token_id in stop_ids:
            break
        new_ids.append(token_id)
    return sp.decode(new_ids).strip()


def parse_letter(text: str, labels: list[str]) -> str | None:
    stripped = text.strip().upper()
    if not stripped:
        return None
    for label in sorted(labels, key=len, reverse=True):
        if stripped.startswith(label.upper()):
            return label
    match = LETTER_RE.search(stripped)
    if match and match.group(1) in set(labels):
        return match.group(1)
    return None


def sample_rows(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    if count <= 0 or count >= len(rows):
        return rows
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), count))
    return [rows[idx] for idx in indices]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--benchmark", action="append", choices=sorted(BENCHMARK_FILES), required=True)
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCH_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-alias", default="public_sample_generation")
    parser.add_argument("--checkpoint-alias", default=None)
    parser.add_argument("--samples-per-benchmark", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    started_at = time.time()
    started_at_utc = utc_now()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint_dir,
        torch_dtype=dtype if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    run_dir = args.output_root / (args.run_alias + "_" + timestamp())
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = run_dir / "generations.jsonl"

    stop_ids = {sp.eos_id()}
    results: list[dict[str, Any]] = []
    with output_path.open("w", encoding="utf-8") as out:
        for benchmark in args.benchmark:
            path = args.benchmark_root / BENCHMARK_FILES[benchmark]
            rows = sample_rows(read_jsonl(path), args.samples_per_benchmark, args.seed)
            for row in rows:
                prompt = format_prompt(row)
                prompt_ids = [sp.bos_id()] + list(sp.encode(prompt, out_type=int))
                if len(prompt_ids) > args.max_input_tokens:
                    prompt_ids = prompt_ids[-args.max_input_tokens:]
                input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                generation_kwargs: dict[str, Any] = {
                    "max_new_tokens": args.max_new_tokens,
                    "eos_token_id": sp.eos_id(),
                    "pad_token_id": sp.pad_id(),
                    "do_sample": args.temperature > 0,
                    "temperature": args.temperature if args.temperature > 0 else None,
                }
                generation_kwargs = {key: value for key, value in generation_kwargs.items() if value is not None}
                with torch.inference_mode():
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                        output = model.generate(input_tensor, **generation_kwargs)
                completion = decode_new_text(sp, output[0].detach().cpu().tolist(), len(prompt_ids), stop_ids)
                labels = [str(item) for item in (row.get("choice_labels") or [])]
                prediction = parse_letter(completion, labels)
                answer = str(row.get("answer_label") or row.get("answer") or "")
                result = {
                    "benchmark_id": benchmark,
                    "example_id": row.get("example_id"),
                    "category": row.get("category"),
                    "question": row.get("question"),
                    "choices": row.get("choices"),
                    "choice_labels": labels,
                    "answer_label": answer,
                    "completion": completion,
                    "prediction": prediction,
                    "correct": prediction == answer,
                    "prompt": prompt,
                }
                results.append(result)
                out.write(json.dumps(result, ensure_ascii=False) + "\n")

    by_benchmark: dict[str, Counter[str]] = {}
    for row in results:
        counter = by_benchmark.setdefault(str(row["benchmark_id"]), Counter())
        counter["examples"] += 1
        if row["correct"]:
            counter["correct"] += 1
        if row["prediction"] is None:
            counter["unparsed"] += 1

    summary = {
        "started_at_utc": started_at_utc,
        "elapsed_seconds": time.time() - started_at,
        "checkpoint_dir": str(args.checkpoint_dir),
        "checkpoint_alias": args.checkpoint_alias,
        "tokenizer": str(args.tokenizer),
        "benchmarks": args.benchmark,
        "samples_per_benchmark": args.samples_per_benchmark,
        "device": str(device),
        "dtype": str(dtype),
        "output_path": str(output_path),
        "overall": {
            "examples": len(results),
            "correct": sum(1 for row in results if row["correct"]),
            "accuracy": (sum(1 for row in results if row["correct"]) / len(results)) if results else None,
            "unparsed": sum(1 for row in results if row["prediction"] is None),
        },
        "by_benchmark": {
            benchmark: {
                "examples": counts["examples"],
                "correct": counts["correct"],
                "accuracy": counts["correct"] / counts["examples"] if counts["examples"] else None,
                "unparsed": counts["unparsed"],
            }
            for benchmark, counts in sorted(by_benchmark.items())
        },
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device) / 1024 / 1024 if device.type == "cuda" else None,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
