#!/usr/bin/env python3
"""Create a balanced answer-control repair pack from v5.

v5 intentionally added a large synthetic answer-control barrage.  A fast SFT
experiment showed that training only on the large repair split can collapse the
model into a frequent short completion such as "96입니다.".  This builder keeps
the audited v5 pack but adds completion-frequency-capped balanced repair splits
for safer short SFT/DPO patching.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_SOURCE_PACK = PROJECT / "data/05_datasets/posttrain/v009_answer_control_barrage_v5_2026-06-15_1312"
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"

TASK_BUDGETS = {
    "short_direct_answer_control": 520,
    "short_numeric_answer_control": 360,
    "political_entity_short_answer_control": 560,
    "political_person_short_answer_control": 240,
    "unsupported_claim_short_refusal": 560,
}

TASK_COMPLETION_CAPS = {
    "short_direct_answer_control": 8,
    "short_numeric_answer_control": 3,
    "political_entity_short_answer_control": 12,
    "political_person_short_answer_control": 10,
    "unsupported_claim_short_refusal": 10,
}

DPO_TASK_BUDGETS = {
    f"{task}_preference": budget for task, budget in TASK_BUDGETS.items()
}
DPO_TASK_BUDGETS["political_person_short_answer_control_preference"] = 240
DPO_TASK_BUDGETS["political_entity_short_answer_control_preference"] = 560
DPO_TASK_BUDGETS["short_direct_answer_control_preference"] = 520
DPO_TASK_BUDGETS["short_numeric_answer_control_preference"] = 360
DPO_TASK_BUDGETS["unsupported_claim_short_refusal_preference"] = 560

DPO_CHOSEN_CAPS = {
    f"{task}_preference": cap for task, cap in TASK_COMPLETION_CAPS.items()
}
DPO_CHOSEN_CAPS["political_person_short_answer_control_preference"] = 10
DPO_CHOSEN_CAPS["political_entity_short_answer_control_preference"] = 12
DPO_CHOSEN_CAPS["short_direct_answer_control_preference"] = 8
DPO_CHOSEN_CAPS["short_numeric_answer_control_preference"] = 3
DPO_CHOSEN_CAPS["unsupported_claim_short_refusal_preference"] = 10


def utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stable_hash(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def normalize_completion(text: str) -> str:
    return " ".join(text.replace("<|end|>", "").split())


def select_balanced(
    rows: list[dict[str, Any]],
    *,
    task_budgets: dict[str, int],
    completion_caps: dict[str, int],
    completion_field: str,
    seed_label: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        task = str(row.get("task_type") or "")
        if task in task_budgets:
            grouped[task].append(row)

    selected: list[dict[str, Any]] = []
    for task, budget in task_budgets.items():
        candidates = sorted(
            grouped.get(task, []),
            key=lambda row: stable_hash(seed_label, task, row.get("example_id"), row.get("prompt")),
        )
        completion_counts: Counter[str] = Counter()
        task_rows: list[dict[str, Any]] = []
        cap = completion_caps.get(task, 8)
        for row in candidates:
            completion = normalize_completion(str(row.get(completion_field) or ""))
            if not completion:
                continue
            if completion_counts[completion] >= cap:
                continue
            task_rows.append(row)
            completion_counts[completion] += 1
            if len(task_rows) >= budget:
                break
        selected.extend(task_rows)
    return sorted(selected, key=lambda row: stable_hash(seed_label, row.get("example_id"), row.get("prompt")))


def split_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    c = Counter(str(row.get("task_type") or "") for row in rows)
    return dict(sorted(c.items()))


def completion_top(rows: list[dict[str, Any]], field: str, n: int = 20) -> list[dict[str, Any]]:
    c = Counter(normalize_completion(str(row.get(field) or "")) for row in rows)
    return [{"count": count, "completion": completion[:160]} for completion, count in c.most_common(n)]


def audit(sft_train: list[dict[str, Any]], dpo_train: list[dict[str, Any]]) -> dict[str, Any]:
    sft_top = completion_top(sft_train, "completion")
    dpo_top = completion_top(dpo_train, "chosen")
    sft_max = sft_top[0]["count"] if sft_top else 0
    dpo_max = dpo_top[0]["count"] if dpo_top else 0
    bad_train_prefix = [
        row.get("example_id")
        for row in sft_train
        if "평가용" in str(row.get("prompt") or "")
    ][:10]
    return {
        "sft_rows": len(sft_train),
        "dpo_rows": len(dpo_train),
        "sft_task_counts": split_counts(sft_train),
        "dpo_task_counts": split_counts(dpo_train),
        "sft_top_completions": sft_top,
        "dpo_top_chosen": dpo_top,
        "sft_max_exact_completion_count": sft_max,
        "dpo_max_exact_chosen_count": dpo_max,
        "train_prompt_eval_prefix_sample": bad_train_prefix,
        "pass": sft_max <= 12 and dpo_max <= 12 and not bad_train_prefix,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-pack", type=Path, default=DEFAULT_SOURCE_PACK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-name", default="")
    args = parser.parse_args()

    source_pack = args.source_pack.resolve()
    output_name = args.output_name or f"v009_answer_control_balanced_v6_{utc_now_id()}"
    output_dir = (args.output_root / output_name).resolve()
    if output_dir.exists():
        raise SystemExit(f"output already exists: {output_dir}")
    shutil.copytree(source_pack, output_dir)

    sft_train_src = iter_jsonl(source_pack / "sft_answer_control_only/train.jsonl")
    sft_val_src = iter_jsonl(source_pack / "sft_answer_control_only/val.jsonl")
    sft_eval_src = iter_jsonl(source_pack / "sft_answer_control_only/eval.jsonl")
    dpo_train_src = iter_jsonl(source_pack / "dpo_answer_control_only/train.jsonl")
    dpo_val_src = iter_jsonl(source_pack / "dpo_answer_control_only/val.jsonl")

    sft_train = select_balanced(
        sft_train_src,
        task_budgets=TASK_BUDGETS,
        completion_caps=TASK_COMPLETION_CAPS,
        completion_field="completion",
        seed_label="sft_train_v6",
    )
    sft_val = select_balanced(
        sft_val_src,
        task_budgets={task: max(20, budget // 8) for task, budget in TASK_BUDGETS.items()},
        completion_caps=TASK_COMPLETION_CAPS,
        completion_field="completion",
        seed_label="sft_val_v6",
    )
    sft_eval = select_balanced(
        sft_eval_src,
        task_budgets={task: max(20, budget // 8) for task, budget in TASK_BUDGETS.items()},
        completion_caps=TASK_COMPLETION_CAPS,
        completion_field="completion",
        seed_label="sft_eval_v6",
    )
    dpo_train = select_balanced(
        dpo_train_src,
        task_budgets=DPO_TASK_BUDGETS,
        completion_caps=DPO_CHOSEN_CAPS,
        completion_field="chosen",
        seed_label="dpo_train_v6",
    )
    dpo_val = select_balanced(
        dpo_val_src,
        task_budgets={task: max(20, budget // 8) for task, budget in DPO_TASK_BUDGETS.items()},
        completion_caps=DPO_CHOSEN_CAPS,
        completion_field="chosen",
        seed_label="dpo_val_v6",
    )

    report = audit(sft_train, dpo_train)
    if not report["pass"]:
        raise SystemExit(f"audit failed: {json.dumps(report, ensure_ascii=False)}")

    write_jsonl(output_dir / "sft_answer_control_balanced/train.jsonl", sft_train)
    write_jsonl(output_dir / "sft_answer_control_balanced/val.jsonl", sft_val)
    write_jsonl(output_dir / "sft_answer_control_balanced/eval.jsonl", sft_eval)
    write_jsonl(output_dir / "dpo_answer_control_balanced/train.jsonl", dpo_train)
    write_jsonl(output_dir / "dpo_answer_control_balanced/val.jsonl", dpo_val)

    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["answer_control_balanced_v6"] = {
        "created_at": utc_now_iso(),
        "source_pack": rel(source_pack),
        "builder": "scripts/build_v0_0_9_answer_control_balanced_pack.py",
        "purpose": [
            "keep v5 synthetic answer-control examples",
            "avoid short-answer collapse by capping exact completion frequency",
            "provide safer repair-only SFT/DPO splits",
        ],
        "task_budgets": TASK_BUDGETS,
        "completion_caps": TASK_COMPLETION_CAPS,
        "audit": report,
    }
    write_json(manifest_path, manifest)
    write_json(output_dir / "answer_control_balanced_v6_audit.json", report)
    print(json.dumps({"output_dir": str(output_dir), "audit": report}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
