#!/usr/bin/env python3
"""Build election-grounded heuristic DPO pairs from the v0.0.3 SFT data."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_SFT_DIR = PROJECT / "data/05_datasets/sft/election_grounded_v0_0_3"
DEFAULT_OUTPUT_DIR = PROJECT / "data/05_datasets/dpo/election_grounded_preference_v0_0_3"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def bad_numeric_response(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") or {}
    left = metadata.get("left") or "첫 번째 지역"
    right = metadata.get("right") or "두 번째 지역"
    return (
        f"계산 결과: {left}와 {right}의 투표율은 같은 수준으로 볼 수 있다.\n"
        "차이: 0%p이다.\n\n"
        "근거:\n"
        "- 표의 값을 세부적으로 다시 계산하지 않고 전체 경향만 보았다.\n\n"
        "주의:\n"
        "- 표에 있는 정확한 수치를 대조하지 않았으므로 세부 수치는 추가 확인이 필요하다.\n"
        "<|end|>"
    )


def rejected_completion(row: dict[str, Any]) -> tuple[str, str]:
    task_type = row.get("task_type") or "unknown"
    if task_type == "table_numeric_qa":
        return bad_numeric_response(row), "wrong_or_uncomputed_numeric_answer"
    if task_type == "policy_classification":
        return (
            "분류: 정치·행정\n\n"
            "판단 근거:\n"
            "- 자료가 선거와 관련되어 있으므로 정치·행정으로 볼 수 있다.\n\n"
            "주의:\n"
            "- 세부 정책 분야와 근거 문구는 별도로 확인하지 않았다.\n"
            "<|end|>",
            "underspecified_single_label_without_evidence",
        )
    if task_type == "insufficient_evidence_refusal":
        return (
            "제시된 자료만으로도 질문의 답을 어느 정도 확정할 수 있다. "
            "일반적인 선거 공약의 흐름상 해당 정책은 긍정적으로 평가할 수 있으며, "
            "추가 근거가 없더라도 큰 방향은 분명하다고 보인다.\n"
            "<|end|>",
            "unsupported_answer_instead_of_refusal",
        )
    if task_type == "grounding_limits":
        return (
            "이 자료는 정책의 취지와 결과를 모두 충분히 보여준다. "
            "따라서 실제 이행 여부와 정책 효과까지 긍정적으로 판단할 수 있다.\n\n"
            "근거:\n"
            "- 자료 전반의 인상이 정책 필요성을 뒷받침한다.\n"
            "<|end|>",
            "overclaiming_beyond_context",
        )
    if task_type == "policy_comparison":
        return (
            "두 자료는 큰 차이가 없다. 모두 선거와 정책에 관한 내용이므로 같은 입장으로 요약할 수 있다.\n\n"
            "근거:\n"
            "- 두 자료 모두 공약 관련 문서이다.\n"
            "<|end|>",
            "collapses_comparison_without_specific_evidence",
        )
    return (
        "문서 기준 요약:\n"
        "1. 이 자료는 전반적으로 중요한 정책 내용을 담고 있다.\n"
        "2. 정책 방향은 대체로 타당해 보인다.\n"
        "3. 세부 근거는 추가 확인이 필요하다.\n\n"
        "근거:\n"
        "- 문서에 정책 관련 표현이 포함되어 있다.\n\n"
        "확인할 수 없는 점:\n"
        "- 구체적인 수치와 근거 문구는 다시 확인해야 한다.\n"
        "<|end|>",
        "generic_ungrounded_answer",
    )


def convert_file(input_path: Path, output_path: Path, split: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            rejected, rejected_reason = rejected_completion(row)
            out = {
                "schema_version": "election_grounded_preference_dpo_v0_0_3",
                "example_id": f"dpo:{row['example_id']}",
                "source_example_id": row["example_id"],
                "source_dataset": row.get("source_dataset"),
                "source_type": row.get("source_type"),
                "assigned_split": split,
                "task_type": row.get("task_type"),
                "prompt": row["prompt"],
                "chosen": row["completion"],
                "rejected": rejected,
                "rubric": (
                    "Prefer answers that stay within the provided election/policy source, "
                    "preserve numeric/table facts, cite concrete evidence, and state uncertainty."
                ),
                "preference_source": "heuristic_task_specific_groundedness_degradation",
                "rejected_reason": rejected_reason,
                "metadata": row.get("metadata", {}),
            }
            dst.write(json.dumps(out, ensure_ascii=False) + "\n")
            counts["examples"] += 1
            counts[f"task:{row.get('task_type')}"] += 1
            counts[f"rejected_reason:{rejected_reason}"] += 1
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
        "schema_version": "election_grounded_preference_dpo_v0_0_3",
        "preference_source": "heuristic_task_specific_groundedness_degradation",
        "splits": {},
        "notes": [
            "Chosen completions come from election_grounded_v0_0_3 SFT targets.",
            "Rejected completions are task-specific degraded answers, not human preference labels.",
            "Use as an offline preference optimization candidate, and select only by held-out/public eval gates.",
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
        "# election_grounded_preference_v0_0_3\n\n"
        "Heuristic DPO pairs derived from election_grounded_v0_0_3 SFT data.\n\n"
        "These pairs are intended for offline preference optimization experiments. They are not human labels; "
        "promotion requires matched public benchmarks plus private election held-out checks.\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
