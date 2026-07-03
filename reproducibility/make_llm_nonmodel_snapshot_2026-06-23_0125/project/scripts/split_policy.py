#!/usr/bin/env python3
"""Deterministic split policy shared by clean, tokenizer, and pretrain builders."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any


SPLIT_VERSION = "make_llm_split_v1"
STREAMING_SPLIT_VERSION = "make_llm_streaming_split_v1"
RATIOS = {
    "022": {"train": 0.90, "val": 0.05, "eval": 0.05},
    "023": {"train": 0.90, "val": 0.05, "eval": 0.05},
    "030": {"train": 0.98, "val": 0.01, "eval": 0.01},
    "nikl_newspaper": {"train": 0.98, "val": 0.01, "eval": 0.01},
    "nikl_kparlty_2021": {"train": 0.90, "val": 0.05, "eval": 0.05},
    "nikl_assembly_summary": {"train": 0.85, "val": 0.05, "eval": 0.10},
    "korea_policy_rss": {"train": 0.95, "val": 0.025, "eval": 0.025},
}
DEFAULT_RATIOS = {"train": 0.90, "val": 0.05, "eval": 0.05}
ASSEMBLY_RATIOS = {"train": 0.90, "val": 0.05, "eval": 0.05}


def split_hash(group_id: str) -> str:
    return hashlib.sha256(f"{SPLIT_VERSION}|{group_id}".encode("utf-8")).hexdigest()


def split_fraction(value: str, *, version: str = STREAMING_SPLIT_VERSION) -> float:
    digest = hashlib.sha256(f"{version}|{value}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) / float(16**16)


def ratios_for_streaming(source_dataset: str, split_group_id: str) -> dict[str, float]:
    if split_group_id.startswith(("assembly_date:", "assembly_unknown:")):
        return ASSEMBLY_RATIOS
    return RATIOS.get(source_dataset, DEFAULT_RATIOS)


def assign_split_streaming(source_dataset: str, split_group_id: str) -> str:
    ratios = ratios_for_streaming(source_dataset, split_group_id)
    value = split_fraction(split_group_id)
    if value < ratios["eval"]:
        return "eval"
    if value < ratios["eval"] + ratios["val"]:
        return "val"
    return "train"


def counts_for(n: int, ratios: dict[str, float]) -> dict[str, int]:
    if n == 0:
        return {"train": 0, "val": 0, "eval": 0}
    eval_count = round(n * ratios["eval"])
    val_count = round(n * ratios["val"])
    if n >= 3:
        eval_count = max(1, eval_count)
        val_count = max(1, val_count)
    if eval_count + val_count >= n:
        eval_count = 1 if n >= 3 else 0
        val_count = 1 if n >= 3 else 0
    train_count = n - val_count - eval_count
    return {"train": train_count, "val": val_count, "eval": eval_count}


def assign_groups(groups: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Assign a split per group using the same policy everywhere.

    Groups are keyed only by `split_group_id`. If multiple source datasets share
    a group id, such as assembly records on the same date, they intentionally
    receive one shared split to avoid cross-dataset holdout leakage.
    """

    by_dataset: dict[str, list[str]] = defaultdict(list)
    for group_id, meta in groups.items():
        by_dataset[meta["source_dataset"]].append(group_id)

    assignments: dict[str, str] = {}
    for dataset, group_ids in by_dataset.items():
        ordered = sorted(group_ids, key=split_hash)
        counts = counts_for(len(ordered), RATIOS.get(dataset, DEFAULT_RATIOS))
        eval_ids = set(ordered[: counts["eval"]])
        val_ids = set(ordered[counts["eval"] : counts["eval"] + counts["val"]])
        for group_id in ordered:
            if group_id in eval_ids:
                assignments[group_id] = "eval"
            elif group_id in val_ids:
                assignments[group_id] = "val"
            else:
                assignments[group_id] = "train"
    return assignments
