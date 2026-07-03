#!/usr/bin/env python3
"""Probe GPU memory for a LLaMA-style model forward/backward step."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from transformers import LlamaConfig, LlamaForCausalLM


PROJECT = Path("/DATA/castle/projects/make_llm")


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def make_config(cfg: dict, vocab_size: int | None = None, max_position_embeddings: int | None = None) -> LlamaConfig:
    heads = int(cfg["num_attention_heads"])
    hidden = int(cfg["hidden_size"])
    head_dim = int(cfg.get("head_dim", hidden // heads))
    if head_dim * heads != hidden:
        raise SystemExit(f"hidden_size must equal head_dim*num_attention_heads for HF LlamaConfig: {hidden} != {head_dim}*{heads}")
    return LlamaConfig(
        vocab_size=int(vocab_size or cfg["vocab_size"]),
        hidden_size=hidden,
        intermediate_size=int(cfg["intermediate_size"]),
        num_hidden_layers=int(cfg["num_hidden_layers"]),
        num_attention_heads=heads,
        num_key_value_heads=int(cfg.get("num_key_value_heads", heads)),
        max_position_embeddings=int(max_position_embeddings or cfg["max_position_embeddings"]),
        rope_theta=float(cfg.get("rope_theta", 10000.0)),
        rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        attention_dropout=float(cfg.get("attention_dropout", 0.0)),
        hidden_act="silu",
        tie_word_embeddings=bool(cfg.get("tie_word_embeddings", True)),
        bos_token_id=2,
        eos_token_id=3,
        pad_token_id=0,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", type=Path, default=PROJECT / "configs/02_model/make_llm_1.2b.yaml")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--optimizer", choices=["none", "adamw"], default="none")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        props = torch.cuda.get_device_properties(device)
        device_name = props.name
        device_total_gib = props.total_memory / 1024**3
    else:
        device_name = str(device)
        device_total_gib = None
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    cfg = load_yaml(args.model_config)
    config = make_config(cfg, vocab_size=args.vocab_size, max_position_embeddings=max(args.seq_len, int(cfg["max_position_embeddings"])))

    torch.cuda.empty_cache()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    model = LlamaForCausalLM(config).to(device=device, dtype=dtype)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.train()
    optimizer = None
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    input_ids = torch.randint(0, config.vocab_size, (args.batch_size, args.seq_len), device=device, dtype=torch.long)
    if device.type == "cuda":
        torch.cuda.synchronize()
        after_init = torch.cuda.max_memory_allocated()
    else:
        after_init = 0

    step_start = time.time()
    outputs = model(input_ids=input_ids, labels=input_ids)
    loss = outputs.loss
    if args.backward:
        loss.backward()
        if optimizer is not None:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - step_start
    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
    params = sum(p.numel() for p in model.parameters())
    report = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_config": str(args.model_config),
        "params": params,
        "params_b": params / 1e9,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "vocab_size": config.vocab_size,
        "dtype": args.dtype,
        "device": str(device),
        "device_name": device_name,
        "device_total_gib": device_total_gib,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "backward": args.backward,
        "optimizer": args.optimizer,
        "gradient_checkpointing": args.gradient_checkpointing,
        "loss": float(loss.detach().cpu()),
        "init_seconds": step_start - start,
        "step_seconds": elapsed,
        "tokens_per_second": args.batch_size * args.seq_len / elapsed if elapsed else None,
        "memory_gib": {
            "peak_after_init": after_init / 1024**3,
            "peak_total": peak / 1024**3,
        },
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
