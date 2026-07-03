#!/usr/bin/env python3
"""Build heuristic chosen/rejected DPO pairs from reasoning SFT JSONL."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_SFT_DIR = PROJECT / "data/05_datasets/sft/reasoning_full_v1"
DEFAULT_OUTPUT_DIR = PROJECT / "data/05_datasets/dpo/heuristic_preference_v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def rejected_completion(row: dict) -> str:
    task_type = row.get("task_type") or "reasoning"
    if task_type == "bill_review_reasoning":
        final = (
            "이 사안은 대체로 타당해 보인다. 관련 법률안은 필요한 절차를 정비하려는 취지로 이해되며, "
            "세부 쟁점은 추가 검토가 필요하다. 문서의 구체적 근거보다는 일반적인 정책 필요성 관점에서 긍정적으로 볼 수 있다."
        )
    elif task_type == "assembly_qa_reasoning":
        final = (
            "답변자는 질문 취지에 어느 정도 동의한 것으로 보인다. 회의 맥락상 예산과 정책 조정이 중요하므로, "
            "구체 발언을 따로 구분하지 않아도 전반적으로 긍정적인 답변이었다고 정리할 수 있다."
        )
    else:
        final = (
            "제공된 자료는 전반적으로 중요한 내용을 담고 있으며, 정책적으로 타당한 방향을 제시한다고 볼 수 있다. "
            "자세한 근거는 추가 확인이 필요하다."
        )
    return (
        "<|think|>\n"
        "문서의 핵심 근거를 자세히 나누지 않고 일반적인 인상으로 판단한다.\n"
        "<|evidence|>\n"
        "- 구체적인 문서 근거를 선별하지 못했다.\n"
        "<|final|>\n"
        f"{final}\n"
        "<|end|>"
    )


def convert_file(input_path: Path, output_path: Path, split: str) -> Counter:
    counts: Counter[str] = Counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            out = {
                "schema_version": "heuristic_preference_dpo_v1",
                "example_id": f"dpo:{row['example_id']}",
                "source_example_id": row["example_id"],
                "source_record_id": row.get("source_record_id"),
                "source_dataset": row.get("source_dataset"),
                "source_type": row.get("source_type"),
                "assigned_split": split,
                "task_type": row.get("task_type"),
                "prompt": row["prompt"],
                "chosen": row["completion"],
                "rejected": rejected_completion(row),
                "rubric": "Prefer answers that are grounded in the provided context, cite concrete evidence, and separate document evidence from interpretation.",
                "preference_source": "heuristic_rejected_groundedness_degradation",
                "metadata": row.get("metadata", {}),
            }
            dst.write(json.dumps(out, ensure_ascii=False) + "\n")
            counts["examples"] += 1
            counts[f"source:{row.get('source_dataset')}"] += 1
            counts[f"task:{row.get('task_type')}"] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-dir", type=Path, default=DEFAULT_SFT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "eval"])
    args = parser.parse_args()

    manifest = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "sft_dir": rel(args.sft_dir),
        "output_dir": rel(args.output_dir),
        "schema_version": "heuristic_preference_dpo_v1",
        "splits": {},
        "notes": [
            "This is a first DPO training-process dataset, not human or teacher preference data.",
            "Chosen completions come from reasoning_full_v1 SFT targets.",
            "Rejected completions are heuristic groundedness-degraded responses.",
            "Do not report this as a human-preference DPO result.",
        ],
    }
    for split in args.splits:
        input_path = args.sft_dir / f"{split}.jsonl"
        if not input_path.exists():
            continue
        counts = convert_file(input_path, args.output_dir / f"{split}.jsonl", split)
        manifest["splits"][split] = dict(counts)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "README.md").write_text(
        "# heuristic_preference_v1\n\n"
        "First DPO training-process dataset for make_llm.\n\n"
        "This is real DPO input data, but the preference labels are heuristic rather than human- or teacher-judged. "
        "Use it to validate the DPO training path and produce an initial preference-tuned checkpoint, not as a final alignment result.\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
