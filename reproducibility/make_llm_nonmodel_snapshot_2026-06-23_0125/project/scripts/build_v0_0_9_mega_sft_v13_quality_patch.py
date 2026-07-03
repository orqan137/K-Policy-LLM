#!/usr/bin/env python3
"""Create a v13 quality-patched mega SFT pack.

The v12 mega pack was large enough for long SFT, but follow-up audit found
Korean particle errors in welfare rows and meeting-summary completions that did
not always follow the requested section schema.  This script derives a new
pack without mutating v12.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_SOURCE = (
    PROJECT
    / "data/05_datasets/posttrain/v009_general_policy_sft_mega_v12_clean_scale3_2026-06-15_1450"
)
DEFAULT_OUTPUT = (
    PROJECT
    / "data/05_datasets/posttrain/v009_general_policy_sft_mega_v13_quality_patch_2026-06-15_1500"
)


REPLACEMENTS = {
    "아동수당는": "아동수당은",
    "아이돌봄는": "아이돌봄은",
    "노인맞춤돌봄는": "노인맞춤돌봄은",
    "기초연금는": "기초연금은",
    "장애인연금는": "장애인연금은",
    "장애인활동지원는": "장애인활동지원은",
    "기초생활보장는": "기초생활보장은",
    "출산지원는": "출산지원은",
    "돌봄를": "돌봄을",
    "보안를": "보안을",
    "접근성를": "접근성을",
    "재원를": "재원을",
    "규제, 공정경쟁, 접근성, 보안를": "규제, 공정경쟁, 접근성, 보안을",
    "교원, 교육재정, 평가 방식, 돌봄를": "교원, 교육재정, 평가 방식, 돌봄을",
}

MEETING_SECTIONS = ["안건", "주요 발언", "쟁점", "결정 여부", "추가 확인"]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def apply_replacements(text: str, counts: Counter[str]) -> str:
    out = text
    for old, new in REPLACEMENTS.items():
        n = out.count(old)
        if n:
            counts[f"replace:{old}->{new}"] += n
            out = out.replace(old, new)
    return out


def transform_strings(obj: Any, counts: Counter[str]) -> Any:
    if isinstance(obj, str):
        return apply_replacements(obj, counts)
    if isinstance(obj, list):
        return [transform_strings(v, counts) for v in obj]
    if isinstance(obj, dict):
        return {k: transform_strings(v, counts) for k, v in obj.items()}
    return obj


def extract_user_text(prompt: str) -> str:
    if "<|user|>" not in prompt:
        return prompt
    tail = prompt.split("<|user|>", 1)[1]
    if "<|end|>" in tail:
        tail = tail.split("<|end|>", 1)[0]
    return tail.strip()


def extract_meeting_text(prompt: str) -> str:
    user = extract_user_text(prompt)
    marker = "회의록:"
    if marker not in user:
        return ""
    return user.split(marker, 1)[1].strip()


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?。다])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def infer_topic(old_completion: str, meeting_text: str) -> str:
    match = re.search(r"이 발췌는\s+(.+?)에 관한 논의다", old_completion)
    if match:
        return match.group(1).strip()
    for keyword, topic in [
        ("복지시설", "복지시설 안전 점검"),
        ("전세사기", "전세사기 피해 지원"),
        ("응급의료", "지역 의료 공백"),
        ("청년", "청년고용 지원사업"),
        ("지방교육재정", "공교육 돌봄 확대"),
        ("지역화폐", "지역화폐 예산"),
        ("탄소", "기후·환경 정책"),
    ]:
        if keyword in meeting_text:
            return topic
    return "제공된 회의록 발췌의 정책 현안"


def infer_decision(meeting_text: str, old_completion: str) -> str:
    combined = meeting_text + " " + old_completion
    decision_markers = [
        "표결은 진행하지 않았다",
        "최종 대책은 확정되지 않았다",
        "최종 의결은 확인되지 않았다",
        "추가 검토로 정리되었다",
        "후속 자료 제출이 요구되었다",
        "최종 의결과 제출 자료의 범위는 별도로 확인해야 한다",
    ]
    for marker in decision_markers:
        if marker in combined:
            return marker
    if "표결" in combined and "진행하지 않았다" in combined:
        return "표결은 진행하지 않았다"
    if "확정되지 않았다" in combined:
        return "최종 결정은 확정되지 않았다"
    if "확인되지 않았다" in combined:
        return "최종 의결은 확인되지 않았다"
    return "이 발췌만으로 최종 의결 여부는 확인되지 않는다"


def transform_meeting_completion(row: dict[str, Any], counts: Counter[str]) -> dict[str, Any]:
    if row.get("task_type") != "meeting_minutes_summary_mega_v12":
        return row
    completion = row.get("completion", "")
    if all(section in completion for section in MEETING_SECTIONS):
        return row

    prompt = row.get("prompt", "")
    meeting_text = extract_meeting_text(prompt)
    sentences = split_sentences(meeting_text)
    topic = infer_topic(completion, meeting_text)
    decision = infer_decision(meeting_text, completion)

    member_sentence = next((s for s in sentences if "위원은" in s), "")
    ministry_sentence = next((s for s in sentences if "담당 부처" in s), "")
    chair_sentence = next((s for s in sentences if "위원장" in s), "")
    main_parts = [s for s in [member_sentence, ministry_sentence, chair_sentence] if s]
    main_text = " ".join(main_parts) if main_parts else "발췌문에 나타난 주요 발언을 기준으로 정리해야 한다."

    issue_bits = []
    if member_sentence:
        issue_bits.append("위원의 문제 제기")
    if ministry_sentence:
        issue_bits.append("담당 부처의 답변")
    if chair_sentence or "자료" in meeting_text:
        issue_bits.append("후속 자료 제출 여부")
    if not issue_bits:
        issue_bits.append("쟁점과 후속 조치의 범위")

    new_completion = (
        f"안건: {topic}.\n"
        f"주요 발언: {main_text}\n"
        f"쟁점: {', '.join(issue_bits)}를 구분해 보아야 한다.\n"
        f"결정 여부: {decision}.\n"
        "추가 확인: 원문 회의록, 제출 요구 자료, 표결 여부, 담당 기관의 후속 보고 범위를 확인해야 한다.\n"
        "<|end|>"
    )
    row["completion"] = new_completion
    if "prompt" in row:
        row["text"] = row["prompt"] + row["completion"]
    row["schema_version"] = "make_llm_posttrain_general_policy_sft_mega_v13_v0_0_9"
    row.setdefault("metadata", {})["v13_quality_patch"] = "meeting_sections_normalized"
    counts["meeting_sections_normalized"] += 1
    return row


def iter_files(source: Path) -> list[Path]:
    return [p for p in source.rglob("*") if p.is_file()]


def write_jsonl(source: Path, target: Path, counts: Counter[str]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8") as fin, target.open("w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            row = transform_strings(row, counts)
            row = transform_meeting_completion(row, counts)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[f"rows:{source.relative_to(args_source_root)}"] += 1


args_source_root: Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    global args_source_root
    args_source_root = args.source

    if not args.source.exists():
        raise SystemExit(f"source not found: {args.source}")
    if args.output.exists():
        if not args.force:
            raise SystemExit(f"output exists: {args.output}")
        shutil.rmtree(args.output)

    counts: Counter[str] = Counter()
    for source_file in iter_files(args.source):
        rel = source_file.relative_to(args.source)
        target_file = args.output / rel
        if source_file.suffix == ".jsonl":
            write_jsonl(source_file, target_file, counts)
        elif rel.name == "manifest.json":
            manifest = json.loads(source_file.read_text(encoding="utf-8"))
            manifest["quality_patch_v13"] = {
                "created_at": utc_now(),
                "source_pack": str(args.source),
                "purpose": [
                    "fix Korean particle errors found in welfare comparison rows",
                    "normalize meeting-summary completions to requested five-section structure",
                    "preserve v12 row counts while improving train target quality",
                ],
                "counts": dict(counts),
            }
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        elif rel.name == "tokenizer_smoke_summary.md":
            continue
        else:
            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, target_file)

    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {}
    manifest["quality_patch_v13"] = {
        "created_at": utc_now(),
        "source_pack": str(args.source),
        "purpose": [
            "fix Korean particle errors found in welfare comparison rows",
            "normalize meeting-summary completions to requested five-section structure",
            "preserve v12 row counts while improving train target quality",
        ],
        "counts": dict(counts),
        "schema_version": "make_llm_posttrain_general_policy_sft_mega_v13_v0_0_9",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"output": str(args.output), "counts": dict(counts)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
