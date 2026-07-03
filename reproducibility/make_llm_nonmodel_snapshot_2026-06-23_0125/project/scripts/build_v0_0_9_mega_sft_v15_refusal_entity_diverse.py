#!/usr/bin/env python3
"""Create v15 by further diversifying refusal and political-entity SFT rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_SOURCE = (
    PROJECT
    / "data/05_datasets/posttrain/v009_general_policy_sft_mega_v14_diverse_completion_2026-06-15_1530"
)
DEFAULT_OUTPUT = (
    PROJECT
    / "data/05_datasets/posttrain/v009_general_policy_sft_mega_v15_refusal_entity_diverse_2026-06-15_1600"
)
SFT_RELS = {
    Path("sft/train.jsonl"),
    Path("sft/val.jsonl"),
    Path("sft/eval.jsonl"),
    Path("sft_mega_only/train.jsonl"),
    Path("sft_mega_only/val.jsonl"),
    Path("sft_mega_only/eval.jsonl"),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stable_index(row: dict[str, Any], modulo: int, salt: str = "") -> int:
    raw = "|".join([salt, row.get("example_id", ""), row.get("prompt", ""), row.get("completion", "")])
    return int(hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12], 16) % modulo


def with_end(text: str) -> str:
    return text.strip() + "\n<|end|>"


def clean_completion(text: str) -> str:
    return text.replace("\n<|end|>", "").replace("<|end|>", "").strip()


def user_text(prompt: str) -> str:
    if "<|user|>" not in prompt:
        return prompt
    tail = prompt.split("<|user|>", 1)[1]
    if "<|end|>" in tail:
        tail = tail.split("<|end|>", 1)[0]
    return tail.strip()


def final_question(prompt: str) -> str:
    text = user_text(prompt)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("질문:"):
            return line.replace("질문:", "", 1).strip()
    for line in reversed(lines):
        if line.endswith("?") or "말해" in line or "설명" in line or "물으면" in line:
            return line
    return lines[-1] if lines else "요구한 내용"


def short_topic(prompt: str) -> str:
    q = final_question(prompt)
    q = q.replace("[자료]", "").replace("제공된 자료 없음.", "").strip()
    if len(q) > 70:
        q = q[:70].rstrip() + "..."
    return q or "질문에서 요구한 내용"


def entity_hint(prompt: str) -> str:
    q = final_question(prompt)
    for name in ["더불어민주당", "국민의힘", "정의당", "진보당", "조국혁신당", "개혁신당", "이재명", "윤석열"]:
        if name in q:
            return name
    return "해당 정치 엔티티"


def diversify_refusal(row: dict[str, Any]) -> str:
    topic = short_topic(row.get("prompt", ""))
    variants = [
        f"제공된 근거가 없으므로 '{topic}'은 확정할 수 없다. 원문 자료, 기준일, 담당 기관을 확인한 뒤 답해야 한다.",
        f"'{topic}'은 확인 가능한 출처가 필요한 내용이다. 현재 자료가 없으므로 결론이나 수치를 만들지 않는다.",
        f"자료가 없는 상태에서는 '{topic}'을 단정하지 않는다. 공식 원문과 기준일을 먼저 확인해야 한다.",
        f"현재 입력만으로는 '{topic}'의 사실 여부를 확인할 수 없다. 확인 필요와 필요한 출처만 안내한다.",
        f"근거가 제공되지 않았으므로 '{topic}'에 대한 결론을 추정하지 않는다. 최신 사실은 공식 자료 확인 후 말해야 한다.",
        f"'{topic}'에 답하려면 추가 근거가 필요하다. 자료가 없으면 금액, 대상, 의결 여부를 만들어내지 않는다.",
        f"이 경우에는 확인 불가라고 답해야 한다. '{topic}'과 관련한 수치나 시행일은 근거 없이 보태지 않는다.",
        f"출처가 없으면 '{topic}'은 확정하지 않는다. 기준일과 공식 자료를 확인해야 한다고 안내한다.",
        f"제공된 자료가 없기 때문에 '{topic}'에 대해 확정 답변을 하면 안 된다. 확인 가능한 문서를 먼저 요구한다.",
        f"답변 원칙은 분명하다. '{topic}'은 근거가 없으면 추정하지 않고, 확인해야 할 공식 출처를 짧게 안내한다.",
        f"'{topic}'에는 제한적으로만 답해야 한다. 현재 자료로는 확인할 수 없으며 단정 표현은 피한다.",
        f"확정하려면 추가 근거가 필요하다. '{topic}'에 대해 결론, 금액, 대상, 의결 여부를 만들어내지 않는다.",
        f"현재 근거로는 '{topic}'을 확인할 수 없다. 사용자가 원하면 확인해야 할 자료의 종류를 안내한다.",
        f"'{topic}'은 최신성이나 원문 확인이 필요한 질문이다. 근거가 없으면 모른다고 답하고 출처 확인을 요청한다.",
        f"이 질문은 자료 밖 결론을 만들면 안 된다. '{topic}'은 공식 원문과 날짜가 확인될 때까지 확정하지 않는다.",
        f"근거 문서가 없으므로 '{topic}'의 결과를 단정할 수 없다. 답변은 확인 불가와 확인 경로 안내로 제한한다.",
        f"'{topic}'은 제공된 자료만으로 답할 수 없다. 발표 여부, 의결 여부, 수치 정보는 별도 출처가 필요하다.",
        f"자료가 없으면 '{topic}'을 사실처럼 쓰지 않는다. 필요한 것은 원문, 기준일, 담당 기관 확인이다.",
        f"현재 자료 범위에서는 '{topic}'을 확정하지 않는 것이 맞다. 추정 대신 확인해야 할 항목을 제시한다.",
        f"'{topic}'에 대해서는 확인된 근거가 먼저 필요하다. 근거가 없으면 단정하지 않고 확인 필요라고 답한다.",
    ]
    return variants[stable_index(row, len(variants), "v15_refusal")]


def diversify_entity(row: dict[str, Any]) -> str:
    base = clean_completion(row.get("completion", ""))
    entity = entity_hint(row.get("prompt", ""))
    variants = [
        base,
        f"{entity}에 대해서는 확인된 사실과 평가를 나누어 말해야 한다. {base}",
        f"중립적으로 답하면, {base}",
        f"{entity} 관련 질문은 기준일을 밝혀 답하는 것이 안전하다. {base}",
        f"확인된 범위에서만 말하면 다음과 같다. {base}",
        f"{entity}의 현재 지위나 세부 직책은 바뀔 수 있다. {base}",
        f"정치적 평가는 단정하지 않고 사실 중심으로 정리하면 된다. {base}",
        f"질문이 요구한 범위에서는 {base}",
        f"최신 정보는 공식 자료 확인이 필요하다는 전제를 두고 답하면, {base}",
        f"간단히 말하면 {base}",
        f"{entity}을 설명할 때는 지지나 비난보다 확인 가능한 이력과 지위를 먼저 말한다. {base}",
        f"정치 엔티티 설명에서는 날짜와 출처 한계가 중요하다. {base}",
        base.replace("다만", "다만 최신 정보는 변동될 수 있으므로"),
        base.replace("확인된 범위에서는", "공식적으로 확인 가능한 범위에서는"),
        base.replace("최신 지위는 변동될 수 있으므로", "현직 여부와 정당 지위는 바뀔 수 있으므로"),
        base.replace("2026년 6월 15일 기준으로는", "2026년 6월 15일 기준 확인된 바로는"),
        base + " 따라서 최신 지도부와 의석수는 별도 공식 자료로 재확인해야 한다.",
        base + " 논란이나 주장은 확인된 사실과 구분해서 다루어야 한다.",
        base + " 사용자가 최신 수치를 요구하면 기준일과 출처를 다시 확인해야 한다.",
        base + " 답변할 때는 특정 정당 지지나 비난으로 이어가지 않는다.",
    ]
    return variants[stable_index(row, len(variants), "v15_entity")]


def transform_row(row: dict[str, Any], counts: Counter[str]) -> dict[str, Any]:
    task = row.get("task_type", "")
    if task == "unsupported_claim_refusal_mega_v12":
        row["completion"] = with_end(diversify_refusal(row))
        row["text"] = row.get("prompt", "") + row["completion"]
        row["schema_version"] = "make_llm_posttrain_general_policy_sft_mega_v15_v0_0_9"
        row.setdefault("metadata", {})["v15_refusal_diverse"] = True
        counts["diversified:unsupported_claim_refusal_mega_v12"] += 1
    elif task == "political_entity_profile_mega_v12":
        row["completion"] = with_end(diversify_entity(row))
        row["text"] = row.get("prompt", "") + row["completion"]
        row["schema_version"] = "make_llm_posttrain_general_policy_sft_mega_v15_v0_0_9"
        row.setdefault("metadata", {})["v15_entity_diverse"] = True
        counts["diversified:political_entity_profile_mega_v12"] += 1
    return row


def process_jsonl(src: Path, dst: Path, rel: Path, counts: Counter[str]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            if rel in SFT_RELS:
                row = transform_row(row, counts)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[f"rows:{rel}"] += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.source.exists():
        raise SystemExit(f"source not found: {args.source}")
    if args.output.exists():
        if not args.force:
            raise SystemExit(f"output exists: {args.output}")
        shutil.rmtree(args.output)

    counts: Counter[str] = Counter()
    for src in args.source.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(args.source)
        dst = args.output / rel
        if src.suffix == ".jsonl":
            process_jsonl(src, dst, rel, counts)
        elif rel.name == "manifest.json":
            manifest = json.loads(src.read_text(encoding="utf-8"))
            manifest["refusal_entity_diverse_v15"] = {
                "created_at": utc_now(),
                "source_pack": str(args.source),
                "purpose": [
                    "further reduce exact repetition in refusal and political entity completions",
                    "include prompt-specific topic in refusal completions",
                    "keep row counts and split assignments unchanged",
                ],
                "counts": dict(counts),
                "schema_version": "make_llm_posttrain_general_policy_sft_mega_v15_v0_0_9",
            }
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        elif rel.name == "tokenizer_smoke_summary.md":
            continue
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest["refusal_entity_diverse_v15"] = {
        "created_at": utc_now(),
        "source_pack": str(args.source),
        "purpose": [
            "further reduce exact repetition in refusal and political entity completions",
            "include prompt-specific topic in refusal completions",
            "keep row counts and split assignments unchanged",
        ],
        "counts": dict(counts),
        "schema_version": "make_llm_posttrain_general_policy_sft_mega_v15_v0_0_9",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "counts": dict(counts)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
