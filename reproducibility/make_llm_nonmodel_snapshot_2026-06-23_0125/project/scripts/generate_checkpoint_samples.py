#!/usr/bin/env python3
"""Generate qualitative samples from a make_llm checkpoint."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch
from transformers import AutoModelForCausalLM


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_SYSTEM = "너는 한국 정치·법률 자료를 근거로 답하는 정책 분석 보조자다. 근거가 부족하면 단정하지 않고, 문서에 있는 근거와 해석을 구분한다."


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def chat_prompt(system: str, user: str) -> str:
    return f"<|system|>\n{system}\n<|end|>\n<|user|>\n{user}\n<|end|>\n<|assistant|>\n"


def decode_new_text(sp: spm.SentencePieceProcessor, output_ids: list[int], input_len: int, stop_ids: set[int]) -> str:
    new_ids = output_ids[input_len:]
    trimmed = []
    for token_id in new_ids:
        if token_id in stop_ids:
            break
        trimmed.append(token_id)
    return sp.decode(trimmed).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSONL with id and either prompt or user/system fields.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    started = time.time()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint_dir,
        torch_dtype=dtype if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    end_id = sp.piece_to_id("<|end|>")
    stop_ids = {sp.eos_id()}
    if end_id >= 0:
        stop_ids.add(end_id)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(args.prompts)
    run_config = {
        "started_at_utc": utc_now(),
        "checkpoint_dir": rel(args.checkpoint_dir),
        "tokenizer": rel(args.tokenizer),
        "prompts": rel(args.prompts),
        "output": rel(args.output),
        "device": args.device,
        "device_resolved": str(device),
        "dtype": args.dtype,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
        "seed": args.seed,
    }

    with args.output.open("w", encoding="utf-8") as fp:
        for row in rows:
            prompt = row.get("prompt")
            if not prompt:
                prompt = chat_prompt(str(row.get("system") or DEFAULT_SYSTEM), str(row["user"]))
            prompt_ids = [sp.bos_id()] + list(sp.encode(prompt, out_type=int))
            if len(prompt_ids) > args.max_input_tokens:
                prompt_ids = prompt_ids[-args.max_input_tokens :]
            input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            generate_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "eos_token_id": sorted(stop_ids),
                "pad_token_id": sp.pad_id(),
                "use_cache": True,
                "repetition_penalty": args.repetition_penalty,
                "no_repeat_ngram_size": args.no_repeat_ngram_size,
            }
            if args.temperature > 0:
                generate_kwargs.update({"do_sample": True, "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k})
            else:
                generate_kwargs.update({"do_sample": False})
            with torch.inference_mode():
                output = model.generate(input_tensor, **generate_kwargs)
            output_ids = output[0].detach().cpu().tolist()
            completion = decode_new_text(sp, output_ids, len(prompt_ids), stop_ids)
            fp.write(
                json.dumps(
                    {
                        "id": row.get("id"),
                        "task": row.get("task"),
                        "prompt": prompt,
                        "completion": completion,
                        "input_tokens": len(prompt_ids),
                        "output_tokens": max(0, len(output_ids) - len(prompt_ids)),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        **run_config,
        "ended_at_utc": utc_now(),
        "elapsed_seconds": time.time() - started,
        "examples": len(rows),
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
