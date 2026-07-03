#!/usr/bin/env python3
"""Estimate decoder-only model parameter and memory sizes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


PROJECT = Path("/DATA/castle/projects/make_llm")


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def estimate(cfg: dict) -> dict:
    vocab = int(cfg["vocab_size"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    layers = int(cfg["num_hidden_layers"])
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg.get("num_key_value_heads", heads))
    head_dim = int(cfg.get("head_dim", hidden // heads))
    tie = bool(cfg.get("tie_word_embeddings", True))

    q = hidden * (heads * head_dim)
    k = hidden * (kv_heads * head_dim)
    v = hidden * (kv_heads * head_dim)
    o = (heads * head_dim) * hidden
    # LLaMA-style SwiGLU: gate_proj, up_proj, down_proj.
    ffn = hidden * inter * 2 + inter * hidden
    norms = hidden * 2
    layer_params = q + k + v + o + ffn + norms
    embed = vocab * hidden
    lm_head = 0 if tie else vocab * hidden
    final_norm = hidden
    total = embed + lm_head + final_norm + layer_params * layers

    bf16_weights_gib = total * 2 / 1024**3
    fp32_master_gib = total * 4 / 1024**3
    adam_states_gib = total * 8 / 1024**3
    grad_gib = total * 2 / 1024**3
    train_state_gib = bf16_weights_gib + fp32_master_gib + adam_states_gib + grad_gib

    return {
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "tie_word_embeddings": tie,
        "params": {
            "embedding": embed,
            "per_layer": layer_params,
            "transformer_layers": layer_params * layers,
            "lm_head": lm_head,
            "total": total,
            "total_b": total / 1e9,
        },
        "memory_gib": {
            "bf16_weights_only": bf16_weights_gib,
            "bf16_gradients": grad_gib,
            "fp32_master_weights": fp32_master_gib,
            "adam_states_fp32_m_v": adam_states_gib,
            "rough_training_state_total_adamw": train_state_gib,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="*", type=Path, default=[PROJECT / "configs/02_model/make_llm_1.2b.yaml"])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = {}
    for path in args.configs:
        report[str(path)] = estimate(load_yaml(path))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
