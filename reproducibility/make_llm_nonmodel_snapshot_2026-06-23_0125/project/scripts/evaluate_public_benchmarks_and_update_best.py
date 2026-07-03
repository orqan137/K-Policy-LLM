#!/usr/bin/env python3
"""Run public benchmark eval for one checkpoint and update async best metadata."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path("/DATA/castle/projects/make_llm")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def hardlink_copytree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=os.link)


@contextlib.contextmanager
def file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-alias", required=True)
    parser.add_argument("--checkpoint-alias", required=True)
    parser.add_argument("--best-checkpoint-name", default="checkpoint_best_public")
    parser.add_argument("--monitor-metric", default="kr_avg")
    parser.add_argument("--checkpoint-registry", type=Path, default=PROJECT / "results/02_training_runs/checkpoint_registry.jsonl")
    parser.add_argument("--max-examples-per-benchmark", type=int, default=50)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eval-tier", default="light_eval")
    parser.add_argument("--pair-batch-size", type=int, default=1)
    parser.add_argument("--benchmark", action="append", default=None)
    args = parser.parse_args()

    benchmarks = args.benchmark or ["kmmlu_pro", "kobalt_700", "click"]
    cmd = [
        sys.executable,
        str(PROJECT / "scripts/evaluate_public_benchmarks.py"),
        "--checkpoint-dir",
        str(args.checkpoint_dir),
        "--tokenizer",
        str(args.tokenizer),
        "--max-examples-per-benchmark",
        str(args.max_examples_per_benchmark),
        "--device",
        args.device,
        "--eval-tier",
        args.eval_tier,
        "--run-alias",
        args.run_alias,
        "--checkpoint-alias",
        args.checkpoint_alias,
        "--pair-batch-size",
        str(args.pair_batch_size),
    ]
    for benchmark in benchmarks:
        cmd.extend(["--benchmark", benchmark])

    started_at = utc_now()
    completed = subprocess.run(cmd, env=os.environ.copy(), text=True)
    summary_path = latest_public_eval_summary(args.run_alias, args.checkpoint_alias)
    monitor_score = None
    metric_values = None
    improved = False
    if summary_path is not None and summary_path.exists():
        eval_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metric_values = {
            benchmark: values.get("accuracy")
            for benchmark, values in (eval_summary.get("benchmarks_summary") or {}).items()
        }
        monitor_score = public_eval_metric(eval_summary, args.monitor_metric)
        best_json = args.run_dir / f"{args.best_checkpoint_name}.json"
        lock_path = args.run_dir / f"{args.best_checkpoint_name}.lock"
        with file_lock(lock_path):
            previous_best_score = None
            if best_json.exists():
                try:
                    previous_best_score = json.loads(best_json.read_text(encoding="utf-8")).get("score")
                except json.JSONDecodeError:
                    previous_best_score = None
            if monitor_score is not None and (
                previous_best_score is None or monitor_score > float(previous_best_score)
            ):
                improved = True
                hardlink_copytree(args.checkpoint_dir, args.run_dir / args.best_checkpoint_name)
                best_json.write_text(
                    json.dumps(
                        {
                            "created_at_utc": utc_now(),
                            "metric": args.monitor_metric,
                            "score": monitor_score,
                            "source_checkpoint": str(args.checkpoint_dir),
                            "source_checkpoint_name": args.checkpoint_alias,
                            "summary_path": str(summary_path),
                            "metrics": metric_values,
                            "async_eval": True,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    history_row = {
        "record_type": "public_eval_monitor_async",
        "created_at_utc": utc_now(),
        "started_at_utc": started_at,
        "run_id": args.run_alias,
        "checkpoint_name": args.checkpoint_alias,
        "checkpoint_dir": str(args.checkpoint_dir),
        "returncode": completed.returncode,
        "benchmarks": benchmarks,
        "eval_max_examples_per_benchmark": args.max_examples_per_benchmark,
        "eval_pair_batch_size": args.pair_batch_size,
        "metric": args.monitor_metric,
        "score": monitor_score,
        "improved": improved,
        "best_checkpoint": str(args.run_dir / args.best_checkpoint_name) if improved else None,
        "summary_path": str(summary_path) if summary_path else None,
        "metrics": metric_values,
    }
    append_jsonl(args.run_dir / "public_eval_history.jsonl", history_row)
    append_jsonl(args.checkpoint_registry, history_row)
    print(json.dumps(history_row, ensure_ascii=False, indent=2))
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
