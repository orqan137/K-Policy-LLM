#!/usr/bin/env python3
"""Run a tiny decoder-only pretraining smoke test."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from transformers import LlamaConfig, LlamaForCausalLM


PROJECT = Path("/DATA/castle/projects/make_llm")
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
    run_prefix: str,
    checkpoint: Path | None,
    allow_cross_version: bool,
) -> None:
    if checkpoint is None or allow_cross_version:
        return
    run_version = normalize_version(run_prefix)
    if run_version is None:
        return
    checkpoint_version = normalize_version(checkpoint)
    if checkpoint_version != run_version:
        raise SystemExit(
            "versioned pretrain run cannot resume from a different-version checkpoint by default: "
            f"{run_version=} {checkpoint_version=} checkpoint={checkpoint}. "
            "Use an explicitly named adapted/ablation run and --allow-cross-version-resume only when this is intentional."
        )


def make_model_config(model_cfg: dict, vocab_size: int) -> LlamaConfig:
    hidden_size = int(model_cfg["hidden_size"])
    num_attention_heads = int(model_cfg["num_attention_heads"])
    configured_head_dim = model_cfg.get("head_dim")
    configured_vocab_size = int(model_cfg["vocab_size"])
    if configured_vocab_size != int(vocab_size):
        if bool(model_cfg.get("allow_tokenizer_vocab_resize", False)):
            configured_vocab_size = max(configured_vocab_size, int(vocab_size))
        else:
            raise ValueError(
                "model config vocab_size must match tokenizer vocab size for official runs: "
                f"model_config_vocab_size={configured_vocab_size} tokenizer_vocab_size={vocab_size}. "
                "Set allow_tokenizer_vocab_resize: true only for an explicitly documented ablation."
            )
    if hidden_size % num_attention_heads != 0:
        raise ValueError(f"hidden_size must be divisible by num_attention_heads: {hidden_size=} {num_attention_heads=}")
    inferred_head_dim = hidden_size // num_attention_heads
    if configured_head_dim is not None and int(configured_head_dim) != inferred_head_dim:
        raise ValueError(f"configured head_dim does not match hidden_size / num_attention_heads: {configured_head_dim=} {inferred_head_dim=}")
    return LlamaConfig(
        vocab_size=configured_vocab_size,
        hidden_size=hidden_size,
        intermediate_size=int(model_cfg["intermediate_size"]),
        num_hidden_layers=int(model_cfg["num_hidden_layers"]),
        num_attention_heads=num_attention_heads,
        num_key_value_heads=int(model_cfg.get("num_key_value_heads", model_cfg["num_attention_heads"])),
        max_position_embeddings=int(model_cfg["max_position_embeddings"]),
        rope_theta=float(model_cfg.get("rope_theta", 10000.0)),
        rms_norm_eps=float(model_cfg.get("rms_norm_eps", 1e-5)),
        attention_dropout=float(model_cfg.get("attention_dropout", 0.0)),
        hidden_act="silu",
        tie_word_embeddings=bool(model_cfg.get("tie_word_embeddings", True)),
        bos_token_id=2,
        eos_token_id=3,
        pad_token_id=0,
        unk_token_id=1,
    )


def unwrap_model(model):
    return getattr(model, "_orig_mod", model)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def hardlink_copytree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=os.link)


def latest_public_eval_summary(run_id: str, checkpoint_name: str) -> Path | None:
    root = PROJECT / "results/03_evals/public_benchmarks" / run_id / checkpoint_name
    candidates = list(root.glob("light_eval_*/summary.json"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def public_eval_metric(summary: dict, metric_name: str) -> float | None:
    benchmark_summaries = summary.get("benchmarks_summary") or {}
    metrics = {
        benchmark: values.get("accuracy")
        for benchmark, values in benchmark_summaries.items()
        if values.get("accuracy") is not None
    }
    if not metrics:
        return None
    if metric_name == "overall_avg":
        return sum(metrics.values()) / len(metrics)
    if metric_name == "kr_avg":
        keys = ["kmmlu_pro", "kobalt_700", "click"]
        values = [metrics[key] for key in keys if key in metrics]
        return sum(values) / len(values) if values else None
    return metrics.get(metric_name)


def parse_token_milestones(value: str | None) -> list[int]:
    if not value:
        return []
    milestones: set[int] = set()
    for item in value.split(","):
        item = item.strip().replace("_", "")
        if not item:
            continue
        if item.lower().endswith("b"):
            tokens = int(float(item[:-1]) * 1_000_000_000)
        else:
            tokens = int(item)
        if tokens <= 0:
            raise ValueError(f"token milestones must be positive: {value}")
        milestones.add(tokens)
    return sorted(milestones)


def token_milestone_checkpoint_name(tokens: int) -> str:
    if tokens % 1_000_000_000 == 0:
        return f"checkpoint_tokens_{tokens // 1_000_000_000:03d}b"
    if tokens % 1_000_000 == 0:
        return f"checkpoint_tokens_{tokens // 1_000_000:06d}m"
    return f"checkpoint_tokens_{tokens:012d}"


def load_packed_tensor(path: Path) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu")
    input_ids = payload["input_ids"] if isinstance(payload, dict) else payload
    if not isinstance(input_ids, torch.Tensor):
        raise SystemExit(f"packed tensor payload is not a tensor: {path}")
    if input_ids.ndim != 2:
        raise SystemExit(f"packed tensor must be 2D [blocks, seq_len]: {path} shape={tuple(input_ids.shape)}")
    if input_ids.numel() == 0:
        raise SystemExit(f"empty packed dataset tensor: {path}")
    if input_ids.dtype != torch.long:
        raise SystemExit(f"packed tensor must use torch.long token ids: {path} dtype={input_ids.dtype}")
    return input_ids


def chunked_causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor, chunk_tokens: int) -> torch.Tensor:
    """Compute next-token LM loss without materializing full float32 logits."""
    if chunk_tokens <= 0:
        return F.cross_entropy(logits[:, :-1, :].contiguous().view(-1, logits.shape[-1]).float(), labels[:, 1:].contiguous().view(-1))
    total_tokens = labels[:, 1:].numel()
    loss_sum = logits.new_zeros((), dtype=torch.float32)
    vocab_size = logits.shape[-1]
    for batch_index in range(logits.shape[0]):
        batch_logits = logits[batch_index, :-1, :]
        batch_labels = labels[batch_index, 1:]
        for start in range(0, batch_labels.numel(), chunk_tokens):
            end = min(start + chunk_tokens, batch_labels.numel())
            loss_sum = loss_sum + F.cross_entropy(
                batch_logits[start:end].reshape(-1, vocab_size).float(),
                batch_labels[start:end].reshape(-1),
                reduction="sum",
            )
    return loss_sum / total_tokens


def resolve_shard_path(dataset_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute() and path.exists():
        return path
    for candidate in (PROJECT / path, dataset_dir / path, path):
        if candidate.exists():
            return candidate
    raise SystemExit(f"missing dataset shard from manifest: {raw_path}")


def load_dataset_spec(dataset_dir: Path, prefer_shards: bool) -> dict:
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    single_path = dataset_dir / "input_ids.pt"
    if single_path.exists() and not prefer_shards:
        input_ids = load_packed_tensor(single_path)
        return {
            "mode": "single_pt",
            "manifest": manifest,
            "input_ids": input_ids,
            "shards": [],
            "seq_len": int(input_ids.shape[1]),
            "blocks": int(input_ids.shape[0]),
        }

    shard_entries = manifest.get("shards") or []
    if not shard_entries:
        if single_path.exists():
            input_ids = load_packed_tensor(single_path)
            return {
                "mode": "single_pt",
                "manifest": manifest,
                "input_ids": input_ids,
                "shards": [],
                "seq_len": int(input_ids.shape[1]),
                "blocks": int(input_ids.shape[0]),
            }
        raise SystemExit(f"missing packed dataset: {single_path} or manifest shards under {dataset_dir}")

    shards: list[dict] = []
    total_blocks = 0
    seq_len = int(manifest.get("seq_len") or 0)
    for entry in shard_entries:
        shard_path = resolve_shard_path(dataset_dir, str(entry["path"]))
        shape = entry.get("shape") or []
        shard_blocks = int(entry.get("blocks") or (shape[0] if len(shape) >= 1 else 0))
        shard_seq_len = int(shape[1]) if len(shape) >= 2 else seq_len
        if shard_blocks <= 0:
            probe = load_packed_tensor(shard_path)
            shard_blocks = int(probe.shape[0])
            shard_seq_len = int(probe.shape[1])
            del probe
        if seq_len == 0:
            seq_len = shard_seq_len
        if shard_seq_len != seq_len:
            raise SystemExit(f"shard seq_len mismatch: expected={seq_len} actual={shard_seq_len} path={shard_path}")
        total_blocks += shard_blocks
        shards.append({"path": shard_path, "blocks": shard_blocks})
    if seq_len <= 0 or total_blocks <= 0:
        raise SystemExit(f"invalid shard manifest: seq_len={seq_len} total_blocks={total_blocks}")
    return {
        "mode": "sharded_pt",
        "manifest": manifest,
        "input_ids": None,
        "shards": shards,
        "seq_len": seq_len,
        "blocks": total_blocks,
    }


class PackedBatchIterator:
    """Stateful packed-token iterator so official runs can resume data position."""

    def __init__(self, dataset_spec: dict, batch_size: int, seed: int):
        self.dataset_spec = dataset_spec
        self.batch_size = batch_size
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)
        self.shard_rng = random.Random(seed)
        self.epoch = 0
        self.mode = dataset_spec["mode"]
        self.single_input_ids = dataset_spec["input_ids"]
        self.single_order: torch.Tensor | None = None
        self.single_pos = 0
        self.shards = list(dataset_spec["shards"])
        self.shard_order: list[int] = []
        self.shard_pos = 0
        self.current_shard_idx: int | None = None
        self.current_shard_ids: torch.Tensor | None = None
        self.current_order: torch.Tensor | None = None
        self.current_pos = 0

    def state_dict(self) -> dict:
        return {
            "mode": self.mode,
            "batch_size": self.batch_size,
            "epoch": self.epoch,
            "torch_generator_state": self.generator.get_state(),
            "python_shard_rng_state": self.shard_rng.getstate(),
            "single_order": self.single_order,
            "single_pos": self.single_pos,
            "shard_order": self.shard_order,
            "shard_pos": self.shard_pos,
            "current_shard_idx": self.current_shard_idx,
            "current_order": self.current_order,
            "current_pos": self.current_pos,
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state.get("batch_size", self.batch_size)) != self.batch_size:
            raise SystemExit(
                "cannot restore data iterator with a different micro_batch_size: "
                f"saved={state.get('batch_size')} current={self.batch_size}"
            )
        if str(state.get("mode", self.mode)) != self.mode:
            raise SystemExit(
                "cannot restore data iterator with a different dataset mode: "
                f"saved={state.get('mode')} current={self.mode}"
            )
        self.epoch = int(state.get("epoch", 0))
        if state.get("torch_generator_state") is not None:
            self.generator.set_state(state["torch_generator_state"])
        if state.get("python_shard_rng_state") is not None:
            self.shard_rng.setstate(state["python_shard_rng_state"])
        self.single_order = state.get("single_order")
        self.single_pos = int(state.get("single_pos", 0))
        self.shard_order = list(state.get("shard_order") or [])
        self.shard_pos = int(state.get("shard_pos", 0))
        self.current_shard_idx = state.get("current_shard_idx")
        self.current_order = state.get("current_order")
        self.current_pos = int(state.get("current_pos", 0))
        self.current_shard_ids = None
        if self.current_shard_idx is not None:
            self.current_shard_ids = load_packed_tensor(self.shards[int(self.current_shard_idx)]["path"])

    def __iter__(self):
        return self

    def __next__(self) -> torch.Tensor:
        if self.single_input_ids is not None:
            return self._next_single()
        return self._next_sharded()

    def _next_single(self) -> torch.Tensor:
        input_ids = self.single_input_ids
        assert input_ids is not None
        if self.single_order is None or self.single_pos >= len(self.single_order):
            self.single_order = torch.randperm(input_ids.shape[0], generator=self.generator)
            self.single_pos = 0
            self.epoch += 1
        usable = (len(self.single_order) // self.batch_size) * self.batch_size
        if usable == 0:
            raise SystemExit(
                f"dataset has fewer blocks than micro_batch_size: blocks={len(self.single_order)} "
                f"batch_size={self.batch_size}"
            )
        if self.single_pos >= usable:
            self.single_order = None
            return self._next_single()
        start = self.single_pos
        self.single_pos += self.batch_size
        return input_ids[self.single_order[start : start + self.batch_size]]

    def _next_sharded(self) -> torch.Tensor:
        while True:
            if not self.shard_order or self.shard_pos >= len(self.shard_order):
                self.shard_order = list(range(len(self.shards)))
                self.shard_rng.shuffle(self.shard_order)
                self.shard_pos = 0
                self.epoch += 1
            if self.current_shard_ids is None or self.current_order is None:
                self.current_shard_idx = self.shard_order[self.shard_pos]
                self.current_shard_ids = load_packed_tensor(self.shards[self.current_shard_idx]["path"])
                self.current_order = torch.randperm(self.current_shard_ids.shape[0], generator=self.generator)
                self.current_pos = 0
            usable = (len(self.current_order) // self.batch_size) * self.batch_size
            if usable == 0:
                raise SystemExit(
                    f"dataset shard has fewer blocks than micro_batch_size: "
                    f"path={self.shards[int(self.current_shard_idx)]['path']} "
                    f"blocks={len(self.current_order)} batch_size={self.batch_size}"
                )
            if self.current_pos >= usable:
                self.current_shard_ids = None
                self.current_order = None
                self.current_shard_idx = None
                self.current_pos = 0
                self.shard_pos += 1
                continue
            start = self.current_pos
            self.current_pos += self.batch_size
            return self.current_shard_ids[self.current_order[start : start + self.batch_size]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-config", type=Path, default=PROJECT / "configs/03_train/pretrain_smoke.yaml")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--stop-after-seconds", type=float, default=None)
    parser.add_argument("--skip-save", action="store_true")
    parser.add_argument("--save-every-steps", type=int, default=None)
    parser.add_argument(
        "--save-token-milestones",
        default=None,
        help="Comma-separated token counts such as 3b,6b,9b or 3000000000,6000000000. "
        "Crossing each milestone writes a retained checkpoint_tokens_* snapshot.",
    )
    parser.add_argument("--max-checkpoints-to-keep", type=int, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--resume-model-only", action="store_true")
    parser.add_argument("--resume-strict-data-state", action="store_true")
    parser.add_argument("--allow-cross-version-resume", action="store_true")
    parser.add_argument("--checkpoint-registry", type=Path, default=PROJECT / "results/02_training_runs/checkpoint_registry.jsonl")
    parser.add_argument("--eval-public-on-save", action="store_true")
    parser.add_argument(
        "--eval-public-async-on-save",
        action="store_true",
        help="Launch public eval as a detached subprocess on save instead of blocking training. "
        "This records an eval queue row but does not update best checkpoint inside the trainer.",
    )
    parser.add_argument(
        "--eval-public-on-token-milestones-only",
        action="store_true",
        help="When public eval is enabled, run/queue it only for token milestone and final checkpoints, not rolling recovery checkpoints.",
    )
    parser.add_argument("--eval-benchmark", action="append", default=None)
    parser.add_argument("--eval-max-examples-per-benchmark", type=int, default=50)
    parser.add_argument("--eval-cuda-visible-devices", default=None)
    parser.add_argument("--eval-device", default="cuda:0")
    parser.add_argument("--eval-pair-batch-size", type=int, default=1)
    parser.add_argument("--public-eval-monitor-metric", default="kr_avg")
    parser.add_argument("--early-stop-public-patience", type=int, default=None)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--early-stop-min-checkpoints", type=int, default=0)
    parser.add_argument("--best-checkpoint-name", default="checkpoint_best_public")
    parser.add_argument("--prefer-shards", action="store_true")
    args = parser.parse_args()
    if args.resume_model_only and args.resume_strict_data_state:
        raise SystemExit("--resume-model-only cannot be combined with --resume-strict-data-state")

    train_cfg = load_yaml(args.train_config)
    run_prefix = str(train_cfg.get("run_id_prefix") or train_cfg.get("run_type") or "pretrain_smoke")
    enforce_version_checkpoint_policy(
        run_prefix=run_prefix,
        checkpoint=args.resume_from,
        allow_cross_version=args.allow_cross_version_resume,
    )
    model_cfg_path = args.model_config or Path(train_cfg["model_config"])
    model_cfg = load_yaml(model_cfg_path)
    dataset_dir = args.dataset or Path(train_cfg["train_data"])
    tokenizer_path = args.tokenizer or Path(train_cfg.get("tokenizer_path", PROJECT / "data/04_tokenizer/tokenizer.model"))
    if not tokenizer_path.exists():
        raise SystemExit(f"missing tokenizer: {tokenizer_path}")

    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise SystemExit("sentencepiece is not installed. Run scripts/sync_env.sh first.") from exc

    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    dataset_spec = load_dataset_spec(dataset_dir, prefer_shards=args.prefer_shards)
    dataset_seq_len = int(dataset_spec["seq_len"])
    dataset_blocks = int(dataset_spec["blocks"])

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and train_cfg.get("precision") == "bf16" else torch.float32
    seed = int(train_cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
        if bool(train_cfg.get("allow_tf32", False)):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision(str(train_cfg.get("float32_matmul_precision", "high")))

    config = make_model_config(model_cfg, sp.get_piece_size())
    config.torch_dtype = dtype
    flash_attention_available = importlib.util.find_spec("flash_attn") is not None
    flash_attention_requested = bool(train_cfg.get("flash_attention", False))
    attention_backend = train_cfg.get("attention_backend")
    if attention_backend is not None:
        attention_backend = str(attention_backend).strip().lower()
        if attention_backend in {"", "default", "auto"}:
            attention_backend = None
        elif attention_backend not in {"eager", "sdpa", "flash_attention_2"}:
            raise SystemExit(f"unsupported attention_backend={attention_backend!r}; use eager, sdpa, or flash_attention_2")
    if flash_attention_requested and not flash_attention_available:
        raise SystemExit("flash_attention is requested, but flash_attn is not installed in this environment")
    if flash_attention_requested:
        config._attn_implementation = "flash_attention_2"
        attention_backend = "flash_attention_2"
    elif attention_backend:
        config._attn_implementation = attention_backend
    if args.resume_from:
        from_pretrained_kwargs = {"torch_dtype": dtype}
        if attention_backend:
            from_pretrained_kwargs["attn_implementation"] = attention_backend
        model = LlamaForCausalLM.from_pretrained(args.resume_from, **from_pretrained_kwargs).to(device=device)
        if attention_backend:
            model.config._attn_implementation = attention_backend
    else:
        model = LlamaForCausalLM(config).to(device=device, dtype=dtype)
    gradient_checkpointing = bool(train_cfg.get("gradient_checkpointing", False))
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    batch_size = int(train_cfg["micro_batch_size"])
    optimizer_fused_requested = bool(train_cfg.get("optimizer_fused", False))
    optimizer_kwargs = {
        "lr": float(train_cfg["learning_rate"]),
        "weight_decay": float(train_cfg["weight_decay"]),
    }
    optimizer_fused_actual = False
    if optimizer_fused_requested and device.type == "cuda":
        optimizer_kwargs["fused"] = True
        optimizer_fused_actual = True
    try:
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
    except TypeError:
        optimizer_kwargs.pop("fused", None)
        optimizer_fused_actual = False
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
    max_steps = int(args.max_steps or train_cfg["max_steps"])
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 1))
    resumed_state = None
    resume_trainer_state: dict | None = None
    if args.resume_from and not args.resume_model_only:
        state_path = args.resume_from / "training_state.pt"
        if state_path.exists():
            resumed_state = torch.load(state_path, map_location="cpu")
        elif args.resume_strict_data_state:
            raise SystemExit(
                "resume checkpoint does not contain training_state.pt. "
                "Official resume requires a full trainer checkpoint with optimizer, RNG, and data_iterator state."
            )
        trainer_state_path = args.resume_from / "trainer_state.json"
        if trainer_state_path.exists():
            resume_trainer_state = json.loads(trainer_state_path.read_text(encoding="utf-8"))
    resume_step_for_schedule = int(resumed_state.get("step", 0)) if resumed_state else 0
    resume_optimizer_steps_for_schedule = int(resumed_state.get("optimizer_steps", 0)) if resumed_state else 0
    if train_cfg.get("max_optimizer_steps_override") is not None:
        max_optimizer_steps = int(train_cfg["max_optimizer_steps_override"])
    elif resumed_state:
        remaining_micro_steps = max(0, max_steps - resume_step_for_schedule)
        max_optimizer_steps = resume_optimizer_steps_for_schedule + max(1, math.ceil(remaining_micro_steps / grad_accum))
    else:
        max_optimizer_steps = max(1, math.ceil(max_steps / grad_accum))
    warmup_steps = int(train_cfg.get("warmup_steps", 0) or 0)
    lr_schedule = str(train_cfg.get("lr_schedule", "cosine"))

    def lr_lambda(current_optimizer_step: int) -> float:
        if warmup_steps > 0 and current_optimizer_step < warmup_steps:
            return max(1e-8, float(current_optimizer_step + 1) / float(warmup_steps))
        if lr_schedule == "constant":
            return 1.0
        decay_steps = max(1, max_optimizer_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(current_optimizer_step - warmup_steps) / float(decay_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    if resumed_state:
            if "optimizer" in resumed_state:
                optimizer.load_state_dict(resumed_state["optimizer"])
            if "scheduler" in resumed_state:
                scheduler.load_state_dict(resumed_state["scheduler"])
            if resumed_state.get("torch_rng_state") is not None:
                torch.set_rng_state(resumed_state["torch_rng_state"])
            if device.type == "cuda" and resumed_state.get("cuda_rng_state_all") is not None:
                torch.cuda.set_rng_state_all(resumed_state["cuda_rng_state_all"])
            if resumed_state.get("python_random_state") is not None:
                random.setstate(resumed_state["python_random_state"])
    batch_iter = PackedBatchIterator(dataset_spec, batch_size=batch_size, seed=seed)
    data_iterator_state_loaded = False
    if resumed_state:
        iterator_state = resumed_state.get("data_iterator")
        if iterator_state is not None:
            batch_iter.load_state_dict(iterator_state)
            data_iterator_state_loaded = True
        elif args.resume_strict_data_state:
            raise SystemExit(
                "resume checkpoint does not contain data_iterator state. "
                "Use an older-checkpoint migration/adapted run without --resume-strict-data-state, "
                "or resume from a checkpoint saved by the updated trainer."
            )
        else:
            print(
                "WARNING: resume checkpoint has no data_iterator state; optimizer/scheduler/RNG were restored, "
                "but packed-data position will restart from the beginning. Use --resume-strict-data-state for official runs.",
                file=sys.stderr,
            )
    torch_compile_requested = bool(train_cfg.get("torch_compile", False))
    torch_compile_actual = False
    torch_compile_mode = str(train_cfg.get("torch_compile_mode", "default"))
    torch_compile_mark_step_begin = bool(train_cfg.get("torch_compile_mark_step_begin", False))
    torch_compile_disable_cudagraphs = bool(train_cfg.get("torch_compile_disable_cudagraphs", False))
    torch_compile_options = train_cfg.get("torch_compile_options")
    if torch_compile_options is not None and not isinstance(torch_compile_options, dict):
        raise SystemExit("torch_compile_options must be a mapping when provided")
    if torch_compile_disable_cudagraphs:
        torch_compile_options = dict(torch_compile_options or {})
        torch_compile_options["triton.cudagraphs"] = False
    if torch_compile_requested:
        if not hasattr(torch, "compile"):
            raise SystemExit("torch_compile requested but torch.compile is unavailable")
        if torch_compile_options:
            if torch_compile_mode not in {"", "default"}:
                print(
                    "WARNING: torch_compile_options are set; PyTorch does not allow mode and options together, "
                    f"so torch_compile_mode={torch_compile_mode!r} is ignored.",
                    file=sys.stderr,
                )
            compile_kwargs = {"options": torch_compile_options}
        else:
            compile_kwargs = {"mode": torch_compile_mode}
        model = torch.compile(model, **compile_kwargs)
        torch_compile_actual = True
    save_every_steps = args.save_every_steps
    if save_every_steps is None and train_cfg.get("save_every_steps") is not None:
        save_every_steps = int(train_cfg["save_every_steps"])
    if save_every_steps is not None and save_every_steps > 0 and save_every_steps % grad_accum != 0:
        raise SystemExit(
            f"save_every_steps must align to gradient_accumulation_steps to avoid mid-accumulation checkpoints: "
            f"{save_every_steps=} {grad_accum=}"
        )
    if max_steps % grad_accum != 0:
        raise SystemExit(
            f"max_steps must align to gradient_accumulation_steps so the run ends on an optimizer boundary: "
            f"{max_steps=} {grad_accum=}"
        )

    if not args.resume_from:
        run_id = f"{run_prefix}_{now_id()}"
    elif args.resume_model_only:
        run_id = f"{run_prefix}_initweights_{now_id()}"
    else:
        run_id = f"{run_prefix}_resume_{now_id()}"
    output_root = Path(train_cfg["output_root"])
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.train_config, run_dir / "train_config.yaml")
    shutil.copyfile(model_cfg_path, run_dir / "model_config.yaml")
    (run_dir / "dataset_manifest.json").write_text((dataset_dir / "manifest.json").read_text(encoding="utf-8"), encoding="utf-8")

    losses: list[float] = []
    step = int(resumed_state.get("step", 0)) if resumed_state else 0
    optimizer_steps = int(resumed_state.get("optimizer_steps", 0)) if resumed_state else 0
    started_at = time.time()
    stop_reason = "max_steps"
    progress_path = run_dir / "progress.jsonl"
    checkpoints: list[Path] = []
    eval_history_path = run_dir / "public_eval_history.jsonl"
    best_public_score: float | None = None
    best_public_checkpoint: str | None = None
    best_public_summary: str | None = None
    best_public_step: int | None = None
    public_eval_count = 0
    public_eval_bad_count = 0
    early_stop_requested = False
    token_milestones = parse_token_milestones(args.save_token_milestones)
    saved_token_milestones = {
        int(value) for value in (resumed_state.get("saved_token_milestones", []) if resumed_state else [])
    }
    log_every_steps = max(1, int(train_cfg.get("log_every_steps", 1)))
    loss_chunk_tokens = int(train_cfg.get("loss_chunk_tokens", 0) or 0)
    resumed_start_step = int(resumed_state.get("step", 0)) if resumed_state else 0
    if resume_trainer_state and resume_trainer_state.get("tokens_seen") is not None:
        resumed_tokens_seen = int(resume_trainer_state["tokens_seen"])
    elif resumed_state:
        resumed_tokens_seen = dataset_seq_len * batch_size * resumed_start_step
    else:
        resumed_tokens_seen = 0

    def current_tokens_seen() -> int:
        return resumed_tokens_seen + dataset_seq_len * batch_size * max(0, step - resumed_start_step)

    def save_checkpoint(name: str, *, final: bool = False, eval_public: bool = True) -> Path:
        nonlocal best_public_score
        nonlocal best_public_checkpoint
        nonlocal best_public_summary
        nonlocal best_public_step
        nonlocal public_eval_count
        nonlocal public_eval_bad_count
        nonlocal early_stop_requested
        checkpoint_dir = run_dir / name
        tmp_dir = run_dir / f".{name}.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        model_to_save = unwrap_model(model)
        model_to_save.save_pretrained(tmp_dir, safe_serialization=True)
        torch.save(
            {
                "step": step,
                "optimizer_steps": optimizer_steps,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "python_random_state": random.getstate(),
                "data_iterator": batch_iter.state_dict(),
                "saved_token_milestones": sorted(saved_token_milestones),
            },
            tmp_dir / "training_state.pt",
        )
        (tmp_dir / "trainer_state.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "checkpoint_name": name,
                    "step": step,
                    "optimizer_steps": optimizer_steps,
                    "tokens_seen": current_tokens_seen(),
                    "resumed_tokens_seen": resumed_tokens_seen,
                    "final": final,
                    "data_iterator_state_saved": True,
                    "token_milestones": token_milestones,
                    "saved_token_milestones": sorted(saved_token_milestones),
                    "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir)
        tmp_dir.rename(checkpoint_dir)
        checkpoints.append(checkpoint_dir)
        registry_row = {
            "record_type": "saved_checkpoint",
            "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "run_id": run_id,
            "checkpoint_name": name,
            "checkpoint_dir": str(checkpoint_dir),
            "step": step,
            "optimizer_steps": optimizer_steps,
            "tokens_seen": current_tokens_seen(),
            "final": final,
            "train_run_dir": str(run_dir),
            "progress_path": str(progress_path),
        }
        append_jsonl(args.checkpoint_registry, registry_row)
        if args.max_checkpoints_to_keep is not None and args.max_checkpoints_to_keep > 0:
            nonfinal = [path for path in checkpoints if path.exists() and path.name.startswith("checkpoint_step_")]
            protected_checkpoints = {Path(best_public_checkpoint).resolve()} if best_public_checkpoint else set()
            while len(nonfinal) > args.max_checkpoints_to_keep:
                removable_index = next(
                    (
                        index
                        for index, candidate in enumerate(nonfinal)
                        if candidate.resolve() not in protected_checkpoints
                    ),
                    None,
                )
                if removable_index is None:
                    break
                old = nonfinal.pop(removable_index)
                shutil.rmtree(old, ignore_errors=True)
        if args.eval_public_on_save and eval_public:
            eval_benchmarks = args.eval_benchmark or ["kmmlu_pro", "kobalt_700", "click"]
            eval_log_dir = run_dir / "eval_logs"
            eval_log_dir.mkdir(parents=True, exist_ok=True)
            eval_log = eval_log_dir / f"{name}_public_smoke.log"
            evaluator_script = "evaluate_public_benchmarks.py"
            if args.eval_public_async_on_save:
                evaluator_script = "evaluate_public_benchmarks_and_update_best.py"
            cmd = [
                sys.executable,
                str(PROJECT / "scripts" / evaluator_script),
                "--checkpoint-dir",
                str(checkpoint_dir),
                "--tokenizer",
                str(tokenizer_path),
                "--max-examples-per-benchmark",
                str(args.eval_max_examples_per_benchmark),
                "--device",
                args.eval_device,
                "--eval-tier",
                "light_eval",
                "--run-alias",
                run_id,
                "--checkpoint-alias",
                name,
                "--pair-batch-size",
                str(args.eval_pair_batch_size),
            ]
            if args.eval_public_async_on_save:
                cmd.extend(
                    [
                        "--run-dir",
                        str(run_dir),
                        "--best-checkpoint-name",
                        args.best_checkpoint_name,
                        "--monitor-metric",
                        args.public_eval_monitor_metric,
                        "--checkpoint-registry",
                        str(args.checkpoint_registry),
                    ]
                )
            for benchmark in eval_benchmarks:
                cmd.extend(["--benchmark", benchmark])
            env = os.environ.copy()
            if args.eval_cuda_visible_devices is not None:
                env["CUDA_VISIBLE_DEVICES"] = args.eval_cuda_visible_devices
                env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
            if args.eval_public_async_on_save:
                with eval_log.open("w", encoding="utf-8") as fp:
                    process = subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=fp,
                        stderr=subprocess.STDOUT,
                        text=True,
                        start_new_session=True,
                    )
                append_jsonl(
                    run_dir / "public_eval_queue.jsonl",
                    {
                        "record_type": "checkpoint_light_eval_queued",
                        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "run_id": run_id,
                        "checkpoint_name": name,
                        "checkpoint_dir": str(checkpoint_dir),
                        "eval_log": str(eval_log),
                        "pid": process.pid,
                        "benchmarks": eval_benchmarks,
                        "eval_max_examples_per_benchmark": args.eval_max_examples_per_benchmark,
                        "eval_pair_batch_size": args.eval_pair_batch_size,
                        "monitor_metric": args.public_eval_monitor_metric,
                        "command": cmd,
                    },
                )
                append_jsonl(
                    args.checkpoint_registry,
                    {
                        "record_type": "checkpoint_light_eval_queued",
                        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "run_id": run_id,
                        "checkpoint_name": name,
                        "checkpoint_dir": str(checkpoint_dir),
                        "eval_log": str(eval_log),
                        "pid": process.pid,
                        "benchmarks": eval_benchmarks,
                        "eval_max_examples_per_benchmark": args.eval_max_examples_per_benchmark,
                        "eval_pair_batch_size": args.eval_pair_batch_size,
                        "monitor_metric": args.public_eval_monitor_metric,
                    },
                )
                return checkpoint_dir
            with eval_log.open("w", encoding="utf-8") as fp:
                completed = subprocess.run(cmd, env=env, stdout=fp, stderr=subprocess.STDOUT, text=True)
            summary_path = latest_public_eval_summary(run_id, name)
            monitor_score = None
            metric_values = None
            improved = False
            if summary_path is not None and summary_path.exists():
                eval_summary = json.loads(summary_path.read_text(encoding="utf-8"))
                metric_values = {
                    benchmark: values.get("accuracy")
                    for benchmark, values in (eval_summary.get("benchmarks_summary") or {}).items()
                }
                monitor_score = public_eval_metric(eval_summary, args.public_eval_monitor_metric)
                public_eval_count += 1
                if monitor_score is not None and (
                    best_public_score is None
                    or monitor_score > best_public_score + args.early_stop_min_delta
                ):
                    improved = True
                    best_public_score = monitor_score
                    best_public_checkpoint = str(checkpoint_dir)
                    best_public_summary = str(summary_path)
                    best_public_step = step
                    public_eval_bad_count = 0
                    hardlink_copytree(checkpoint_dir, run_dir / args.best_checkpoint_name)
                    (run_dir / f"{args.best_checkpoint_name}.json").write_text(
                        json.dumps(
                            {
                                "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "metric": args.public_eval_monitor_metric,
                                "score": monitor_score,
                                "source_checkpoint": str(checkpoint_dir),
                                "source_checkpoint_name": name,
                                "step": step,
                                "optimizer_steps": optimizer_steps,
                                "summary_path": str(summary_path),
                                "metrics": metric_values,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                elif monitor_score is not None:
                    public_eval_bad_count += 1
                append_jsonl(
                    eval_history_path,
                    {
                        "record_type": "public_eval_monitor",
                        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "checkpoint_name": name,
                        "checkpoint_dir": str(checkpoint_dir),
                        "step": step,
                        "optimizer_steps": optimizer_steps,
                        "metric": args.public_eval_monitor_metric,
                        "score": monitor_score,
                        "improved": improved,
                        "best_score": best_public_score,
                        "best_checkpoint": best_public_checkpoint,
                        "bad_count": public_eval_bad_count,
                        "patience": args.early_stop_public_patience,
                        "summary_path": str(summary_path),
                        "metrics": metric_values,
                    },
                )
                if (
                    args.early_stop_public_patience is not None
                    and public_eval_count >= args.early_stop_min_checkpoints
                    and public_eval_bad_count >= args.early_stop_public_patience
                ):
                    early_stop_requested = True
            append_jsonl(
                args.checkpoint_registry,
                {
                    "record_type": "checkpoint_light_eval",
                    "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "run_id": run_id,
                    "checkpoint_name": name,
                    "checkpoint_dir": str(checkpoint_dir),
                    "eval_log": str(eval_log),
                    "returncode": completed.returncode,
                    "benchmarks": eval_benchmarks,
                    "eval_max_examples_per_benchmark": args.eval_max_examples_per_benchmark,
                    "eval_pair_batch_size": args.eval_pair_batch_size,
                    "summary_path": str(summary_path) if summary_path else None,
                    "monitor_metric": args.public_eval_monitor_metric,
                    "monitor_score": monitor_score,
                    "monitor_improved": improved,
                    "monitor_bad_count": public_eval_bad_count,
                    "early_stop_requested": early_stop_requested,
                },
            )
        return checkpoint_dir

    optimizer.zero_grad(set_to_none=True)
    while step < max_steps:
        batch = next(batch_iter).to(device)
        if torch_compile_mark_step_begin and torch_compile_actual and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        if loss_chunk_tokens > 0:
            outputs = model(input_ids=batch, use_cache=False)
            raw_loss = chunked_causal_lm_loss(outputs.logits, batch, loss_chunk_tokens)
        else:
            outputs = model(input_ids=batch, labels=batch, use_cache=False)
            raw_loss = outputs.loss
        loss = raw_loss / grad_accum
        loss.backward()
        if (step + 1) % grad_accum == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
        loss_value = float(raw_loss.detach().cpu())
        losses.append(loss_value)
        step += 1
        elapsed_seconds = time.time() - started_at
        tokens_seen = current_tokens_seen()
        should_log_progress = step % log_every_steps == 0 or step <= resumed_start_step + 5
        if should_log_progress:
            progress = {
                "step": step,
                "optimizer_steps": optimizer_steps,
                "loss": loss_value,
                "ppl": math.exp(min(loss_value, 20)),
                "elapsed_seconds": elapsed_seconds,
                "tokens_seen": tokens_seen,
                "lr": optimizer.param_groups[0]["lr"],
            }
            with progress_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(progress, ensure_ascii=False) + "\n")
            print(json.dumps(progress, ensure_ascii=False))
        # Avoid keeping compiled graph outputs alive into the next model invocation.
        del outputs, raw_loss, loss, batch
        if save_every_steps and step % save_every_steps == 0 and not args.skip_save:
            save_checkpoint(
                f"checkpoint_step_{step:08d}",
                eval_public=not args.eval_public_on_token_milestones_only,
            )
            if early_stop_requested:
                stop_reason = "early_stop_public_eval"
                break
        if token_milestones and not args.skip_save and step % grad_accum == 0:
            for milestone in token_milestones:
                if milestone in saved_token_milestones or tokens_seen < milestone:
                    continue
                saved_token_milestones.add(milestone)
                save_checkpoint(token_milestone_checkpoint_name(milestone))
                if early_stop_requested:
                    stop_reason = "early_stop_public_eval"
                    break
            if stop_reason == "early_stop_public_eval":
                break
        if args.stop_after_seconds is not None and elapsed_seconds >= args.stop_after_seconds:
            stop_reason = "stop_after_seconds"
            break
        if stop_reason in {"stop_after_seconds", "early_stop_public_eval"}:
            break

    checkpoint_path = None
    if not args.skip_save:
        checkpoint_path = save_checkpoint("checkpoint_final", final=True)
    peak_gpu_memory_mb = None
    device_name = str(device)
    device_total_gib = None
    if device.type == "cuda":
        peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / 1024 / 1024
        device_name = torch.cuda.get_device_name(device)
        device_total_gib = torch.cuda.get_device_properties(device).total_memory / 1024**3
    summary = {
        "run_id": run_id,
        "device": str(device),
        "device_name": device_name,
        "device_total_gib": device_total_gib,
        "dtype": str(dtype),
        "seed": seed,
        "model_config": str(model_cfg_path),
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "gradient_checkpointing": gradient_checkpointing,
        "allow_tf32": bool(train_cfg.get("allow_tf32", False)),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "tokenizer": str(tokenizer_path),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "flash_attention_requested": flash_attention_requested,
        "flash_attention_available": flash_attention_available,
        "attention_backend_requested": attention_backend,
        "attention_backend_actual": getattr(unwrap_model(model).config, "_attn_implementation", None),
        "optimizer_fused_requested": optimizer_fused_requested,
        "optimizer_fused_actual": optimizer_fused_actual,
        "torch_compile_requested": torch_compile_requested,
        "torch_compile_actual": torch_compile_actual,
        "torch_compile_mode": torch_compile_mode,
        "torch_compile_mark_step_begin": torch_compile_mark_step_begin,
        "torch_compile_disable_cudagraphs": torch_compile_disable_cudagraphs,
        "torch_compile_options": torch_compile_options,
        "loss_chunk_tokens": loss_chunk_tokens,
        "dataset": str(dataset_dir),
        "dataset_mode": dataset_spec["mode"],
        "dataset_blocks": dataset_blocks,
        "dataset_shards": len(dataset_spec["shards"]),
        "prefer_shards": args.prefer_shards,
        "seq_len": dataset_seq_len,
        "micro_batch_size": batch_size,
        "effective_tokens_per_step": dataset_seq_len * batch_size * grad_accum,
        "tokens_per_micro_step": dataset_seq_len * batch_size,
        "tokens_per_optimizer_step": dataset_seq_len * batch_size * grad_accum,
        "steps": step,
        "optimizer_steps": optimizer_steps,
        "max_optimizer_steps": max_optimizer_steps,
        "warmup_steps": warmup_steps,
        "lr_schedule": lr_schedule,
        "final_lr": optimizer.param_groups[0]["lr"],
        "max_steps_requested": max_steps,
        "tokens_seen_final": current_tokens_seen(),
        "resumed_tokens_seen": resumed_tokens_seen,
        "resumed_start_step": resumed_start_step,
        "stop_after_seconds": args.stop_after_seconds,
        "stop_reason": stop_reason,
        "elapsed_seconds": time.time() - started_at,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "min_loss": min(losses),
        "max_loss": max(losses),
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "checkpoint_registry": str(args.checkpoint_registry),
        "save_every_steps": save_every_steps,
        "save_token_milestones": token_milestones,
        "saved_token_milestones": sorted(saved_token_milestones),
        "max_checkpoints_to_keep": args.max_checkpoints_to_keep,
        "resume_from": str(args.resume_from) if args.resume_from else None,
        "resume_model_only": args.resume_model_only,
        "resume_strict_data_state": args.resume_strict_data_state,
        "data_iterator_state_loaded": data_iterator_state_loaded,
        "eval_public_on_save": args.eval_public_on_save,
        "eval_public_async_on_save": args.eval_public_async_on_save,
        "eval_public_on_token_milestones_only": args.eval_public_on_token_milestones_only,
        "eval_public_benchmarks": args.eval_benchmark or ["kmmlu_pro", "kobalt_700", "click"],
        "eval_max_examples_per_benchmark": args.eval_max_examples_per_benchmark,
        "eval_pair_batch_size": args.eval_pair_batch_size,
        "public_eval_monitor_metric": args.public_eval_monitor_metric,
        "early_stop_public_patience": args.early_stop_public_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
        "early_stop_min_checkpoints": args.early_stop_min_checkpoints,
        "public_eval_count": public_eval_count,
        "public_eval_bad_count": public_eval_bad_count,
        "best_public_score": best_public_score,
        "best_public_checkpoint": best_public_checkpoint,
        "best_public_summary": best_public_summary,
        "best_public_step": best_public_step,
        "best_checkpoint_name": args.best_checkpoint_name,
        "eval_history_path": str(eval_history_path),
        "skip_save": args.skip_save,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
