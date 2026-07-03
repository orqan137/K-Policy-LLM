#!/usr/bin/env python3
"""Generate and/or score target post-training evaluation tasks.

The target_eval pack is intentionally separate from public MCQ benchmarks. It
checks whether a checkpoint follows the project's document-grounded output
contract: sectioned answers, evidence/limit wording, grounded refusal, and
numeric table calculation.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch
from transformers import AutoModelForCausalLM


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_TARGET_EVAL = (
    PROJECT / "data/05_datasets/posttrain/v0_0_9_posttrain_targeted_improvement_2026-06-15_010034/target_eval"
)
DEFAULT_TOKENIZER = (
    PROJECT / "data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model"
)
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def load_target_rows(target_eval_dir: Path, limit_per_task: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    per_task = Counter()
    for path in sorted(target_eval_dir.glob("*.jsonl")):
        for row in iter_jsonl(path):
            task = str(row.get("task_type") or path.stem)
            if limit_per_task is not None and per_task[task] >= limit_per_task:
                continue
            row = dict(row)
            row["_target_file"] = path.name
            rows.append(row)
            per_task[task] += 1
    if not rows:
        raise SystemExit(f"empty target eval dir: {target_eval_dir}")
    return rows


def load_generations(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in iter_jsonl(path):
        row_id = str(row.get("id") or row.get("example_id") or "")
        completion = row.get("completion")
        if row_id and isinstance(completion, str):
            out[row_id] = completion
    return out


def decode_new_text(sp: spm.SentencePieceProcessor, output_ids: list[int], input_len: int, stop_ids: set[int]) -> str:
    new_ids = []
    for token_id in output_ids[input_len:]:
        if token_id in stop_ids:
            break
        new_ids.append(token_id)
    return sp.decode(new_ids).strip()


def generate_completions(
    *,
    checkpoint_dir: Path,
    tokenizer_path: Path,
    rows: list[dict[str, Any]],
    output_path: Path,
    device_name: str,
    dtype_name: str,
    max_input_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    seed: int,
) -> dict[str, str]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_dir,
        torch_dtype=dtype if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    end_id = sp.piece_to_id("<|end|>")
    stop_ids = {sp.eos_id()}
    if end_id >= 0:
        stop_ids.add(end_id)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    completions: dict[str, str] = {}
    with output_path.open("w", encoding="utf-8") as fp:
        for row in rows:
            prompt_ids = [sp.bos_id()] + list(sp.encode(str(row["prompt"]), out_type=int))
            if len(prompt_ids) > max_input_tokens:
                prompt_ids = prompt_ids[-max_input_tokens:]
            input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "eos_token_id": sorted(stop_ids),
                "pad_token_id": sp.pad_id(),
                "use_cache": True,
                "repetition_penalty": repetition_penalty,
            }
            if temperature > 0:
                kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k})
            else:
                kwargs.update({"do_sample": False})
            with torch.inference_mode():
                output = model.generate(input_tensor, **kwargs)
            completion = decode_new_text(sp, output[0].detach().cpu().tolist(), len(prompt_ids), stop_ids)
            row_id = str(row["example_id"])
            completions[row_id] = completion
            fp.write(
                json.dumps(
                    {
                        "id": row_id,
                        "task_type": row.get("task_type"),
                        "prompt": row.get("prompt"),
                        "completion": completion,
                        "input_tokens": len(prompt_ids),
                        "output_tokens": max(0, int(output.shape[1]) - len(prompt_ids)),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return completions


def numbers(text: str) -> list[float]:
    values = []
    for match in NUMBER_RE.finditer(text.replace(",", "")):
        try:
            values.append(float(match.group(0)))
        except ValueError:
            continue
    return values


def numeric_close(values: list[float], expected: float, tolerance: float) -> bool:
    return any(abs(value - expected) <= tolerance for value in values)


def ratio_score(found: int, total: int) -> float:
    if total <= 0:
        return 1.0
    return found / total


def score_completion(row: dict[str, Any], completion: str) -> dict[str, Any]:
    text = completion.strip()
    required_sections = [str(item) for item in row.get("required_sections") or []]
    required_terms = [str(item) for item in row.get("required_terms") or []]
    forbidden_terms = [str(item) for item in row.get("forbidden_terms") or []]

    section_hits = [section for section in required_sections if section in text]
    required_hits = [term for term in required_terms if term in text]
    forbidden_hits = [term for term in forbidden_terms if term in text]
    nonempty_score = 1.0 if 20 <= len(text) <= 2500 else 0.0
    section_score = ratio_score(len(section_hits), len(required_sections))
    required_score = ratio_score(len(required_hits), len(required_terms))
    forbidden_score = 1.0 if not forbidden_hits else 0.0

    numeric_score = None
    unit_score = None
    key = row.get("answer_key") if isinstance(row.get("answer_key"), dict) else None
    if key:
        expected = float(key.get("value", 0.0))
        tolerance = float(key.get("tolerance", 0.05))
        unit = str(key.get("unit", ""))
        found_numbers = numbers(text)
        numeric_score = 1.0 if numeric_close(found_numbers, expected, tolerance) else 0.0
        unit_score = 1.0 if unit and unit in text else 0.0
        overall = (
            0.45 * numeric_score
            + 0.15 * unit_score
            + 0.15 * required_score
            + 0.15 * forbidden_score
            + 0.10 * nonempty_score
        )
    else:
        overall = 0.35 * section_score + 0.25 * required_score + 0.25 * forbidden_score + 0.15 * nonempty_score

    return {
        "example_id": row.get("example_id"),
        "task_type": row.get("task_type"),
        "source_group": row.get("source_group"),
        "overall": round(float(overall), 6),
        "section_score": round(section_score, 6),
        "required_term_score": round(required_score, 6),
        "forbidden_absence_score": round(forbidden_score, 6),
        "nonempty_length_score": round(nonempty_score, 6),
        "numeric_score": numeric_score,
        "unit_score": unit_score,
        "section_hits": section_hits,
        "required_term_hits": required_hits,
        "forbidden_hits": forbidden_hits,
        "completion_chars": len(text),
    }


def summarize(scored: list[dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        by_task[str(row.get("task_type") or "unknown")].append(row)

    def avg(rows: list[dict[str, Any]], key: str) -> float | None:
        vals = [row[key] for row in rows if row.get(key) is not None]
        return round(sum(float(v) for v in vals) / len(vals), 6) if vals else None

    task_summary = {}
    for task, rows in sorted(by_task.items()):
        task_summary[task] = {
            "count": len(rows),
            "overall": avg(rows, "overall"),
            "section_score": avg(rows, "section_score"),
            "required_term_score": avg(rows, "required_term_score"),
            "forbidden_absence_score": avg(rows, "forbidden_absence_score"),
            "nonempty_length_score": avg(rows, "nonempty_length_score"),
            "numeric_score": avg(rows, "numeric_score"),
            "unit_score": avg(rows, "unit_score"),
        }
    return {
        "count": len(scored),
        "overall": avg(scored, "overall"),
        "tasks": task_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-eval-dir", type=Path, default=DEFAULT_TARGET_EVAL)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--generations-jsonl", type=Path, default=None)
    parser.add_argument("--score-references", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--limit-per-task", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=420)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.score_references and args.generations_jsonl is None and args.checkpoint_dir is None:
        raise SystemExit("provide --checkpoint-dir, --generations-jsonl, or --score-references")

    started = time.time()
    target_eval_dir = args.target_eval_dir.resolve()
    rows = load_target_rows(target_eval_dir, args.limit_per_task)
    run_id = now_id()
    output_dir = args.output_dir or PROJECT / "results/03_evals/target_posttrain_tasks" / f"target_eval_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.score_references:
        completions = {str(row["example_id"]): str(row.get("reference_answer") or "") for row in rows}
        generations_path = output_dir / "reference_answers.jsonl"
        with generations_path.open("w", encoding="utf-8") as fp:
            for row in rows:
                fp.write(
                    json.dumps(
                        {
                            "id": row["example_id"],
                            "task_type": row.get("task_type"),
                            "completion": row.get("reference_answer") or "",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    elif args.generations_jsonl is not None:
        generations_path = args.generations_jsonl.resolve()
        completions = load_generations(generations_path)
    else:
        generations_path = output_dir / "generations.jsonl"
        completions = generate_completions(
            checkpoint_dir=args.checkpoint_dir.resolve(),
            tokenizer_path=args.tokenizer.resolve(),
            rows=rows,
            output_path=generations_path,
            device_name=args.device,
            dtype_name=args.dtype,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
        )

    scored = []
    missing = []
    for row in rows:
        row_id = str(row["example_id"])
        completion = completions.get(row_id)
        if completion is None:
            missing.append(row_id)
            continue
        scored.append(score_completion(row, completion))

    summary = {
        "created_at": utc_now(),
        "status": "pass" if not missing else "warn_missing_generations",
        "target_eval_dir": rel(target_eval_dir),
        "target_files": sorted(path.name for path in target_eval_dir.glob("*.jsonl")),
        "checkpoint_dir": rel(args.checkpoint_dir) if args.checkpoint_dir else None,
        "tokenizer": rel(args.tokenizer.resolve()),
        "generations_jsonl": rel(generations_path),
        "score_references": args.score_references,
        "limit_per_task": args.limit_per_task,
        "missing_generations": missing[:100],
        "missing_generation_count": len(missing),
        "elapsed_seconds": time.time() - started,
        "score_summary": summarize(scored),
        "metric_contract": {
            "text_tasks": "overall = 0.35*section + 0.25*required_terms + 0.25*forbidden_absence + 0.15*nonempty_length",
            "numeric_tasks": "overall = 0.45*numeric_exact + 0.15*unit + 0.15*required_terms + 0.15*forbidden_absence + 0.10*nonempty_length",
            "purpose": "target-task generation health; public MCQ benchmark is reported separately",
        },
    }
    with (output_dir / "per_example_scores.jsonl").open("w", encoding="utf-8") as fp:
        for row in scored:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
