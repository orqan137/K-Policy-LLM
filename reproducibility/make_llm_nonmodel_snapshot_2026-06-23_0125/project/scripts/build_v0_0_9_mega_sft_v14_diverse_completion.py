#!/usr/bin/env python3
"""Create a v14 mega SFT pack with diversified completions.

v13 fixed grammar and meeting section structure, but exact completion strings
were still repeated heavily in refusal, meeting, welfare, and political entity
rows.  This script keeps the same semantics and row counts while deterministically
paraphrasing SFT completions.
"""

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
    / "data/05_datasets/posttrain/v009_general_policy_sft_mega_v13_quality_patch_2026-06-15_1500"
)
DEFAULT_OUTPUT = (
    PROJECT
    / "data/05_datasets/posttrain/v009_general_policy_sft_mega_v14_diverse_completion_2026-06-15_1530"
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
    key = "|".join(
        [
            salt,
            row.get("example_id", ""),
            row.get("prompt", ""),
            row.get("completion", ""),
        ]
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % modulo


def strip_end(completion: str) -> str:
    return completion.replace("\n<|end|>", "").replace("<|end|>", "").strip()


def with_end(text: str) -> str:
    return text.strip() + "\n<|end|>"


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
        if line.endswith("?") or line.endswith("요?") or "말해" in line or "설명" in line:
            return line
    return lines[-1] if lines else ""


def split_sections(text: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        for name in ["안건", "주요 발언", "쟁점", "결정 여부", "추가 확인"]:
            prefix = f"{name}:"
            if line.startswith(prefix):
                current = name
                sections[name] = line[len(prefix) :].strip()
                break
        else:
            if current and line:
                sections[current] += " " + line
    return sections


def diversify_refusal(row: dict[str, Any], base: str) -> str:
    q = final_question(row.get("prompt", ""))
    q = q[:80].rstrip()
    variants = [
        f"제공된 근거만으로는 '{q}'에 확정적으로 답할 수 없다. 원문 자료, 기준일, 담당 기관을 확인한 뒤 답해야 한다.",
        f"이 질문은 확인 가능한 출처가 필요한 사안이다. 현재 자료가 없으므로 '{q}'의 결론이나 수치를 만들지 않는다.",
        f"자료가 없는 상태에서는 단정하지 않는다. '{q}'에 답하려면 공식 원문과 기준일을 먼저 확인해야 한다.",
        f"확인된 자료가 없으므로 질문에서 요구한 내용을 확정할 수 없다. 가능한 답변은 확인 필요와 필요한 출처 안내까지이다.",
        f"근거가 제공되지 않았으므로 결론을 추정하지 않는다. 최신 사실, 예산, 의결 여부는 공식 자료 확인 후 말해야 한다.",
        f"현재 입력만으로는 판단할 수 없다. 질문의 대상이 실제 발표, 의결, 시행에 해당하는지는 원문 자료로 확인해야 한다.",
        f"이 경우에는 확인 불가라고 답하는 것이 맞다. 수치나 대상자, 시행일을 임의로 보태면 안 된다.",
        f"출처가 없는 최신 사실은 확정하지 않는다. '{q}'에 대해서는 기준일과 공식 자료를 확인해야 한다고 안내한다.",
        f"제공된 자료가 없기 때문에 확정 답변을 하면 안 된다. 확인 가능한 문서와 발표일을 먼저 요구해야 한다.",
        f"답변 원칙은 분명하다. 근거가 없으면 추정하지 않고, 필요한 공식 출처와 확인 항목을 짧게 안내한다.",
        f"이 질문에는 제한적으로만 답해야 한다. 현재 자료로는 사실 여부를 확인할 수 없으며, 단정 표현은 피한다.",
        f"확정하려면 추가 근거가 필요하다. 자료가 없으면 결론, 금액, 대상, 의결 여부를 만들어내지 않는다.",
    ]
    return variants[stable_index(row, len(variants), "refusal")]


def diversify_meeting(row: dict[str, Any], base: str) -> str:
    sections = split_sections(base)
    if not sections:
        return base
    agenda = sections.get("안건", "제공된 회의록 발췌의 정책 현안").rstrip(".")
    main = sections.get("주요 발언", "발췌문에 나타난 주요 발언을 기준으로 정리한다.").rstrip(".")
    issue = sections.get("쟁점", "쟁점과 후속 조치의 범위를 확인해야 한다.").rstrip(".")
    decision = sections.get("결정 여부", "이 발췌만으로 최종 의결 여부는 확인되지 않는다.").rstrip(".")
    follow = sections.get("추가 확인", "원문 회의록과 후속 자료를 확인해야 한다.").rstrip(".")
    variants = [
        f"안건: {agenda}.\n주요 발언: {main}.\n쟁점: {issue}.\n결정 여부: {decision}.\n추가 확인: {follow}.",
        f"안건: {agenda}.\n주요 발언: 발췌문상 {main}.\n쟁점: 핵심은 {issue}.\n결정 여부: {decision}.\n추가 확인: {follow}.",
        f"안건: {agenda}.\n주요 발언: {main}.\n쟁점: {issue}.\n결정 여부: 회의록 발췌 기준으로는 {decision}.\n추가 확인: {follow}.",
        f"안건: {agenda}.\n주요 발언: {main}.\n쟁점: {issue}.\n결정 여부: {decision}.\n추가 확인: 최종 판단 전 {follow}.",
        f"안건: {agenda}.\n주요 발언: {main}.\n쟁점: {issue}.\n결정 여부: {decision}.\n추가 확인: 원문 범위와 함께 {follow}.",
        f"안건: {agenda}.\n주요 발언: 위원·부처·위원장 발언을 종합하면 {main}.\n쟁점: {issue}.\n결정 여부: {decision}.\n추가 확인: {follow}.",
        f"안건: {agenda}.\n주요 발언: {main}.\n쟁점: 자료 제출, 부처 답변, 결정 범위를 중심으로 {issue}.\n결정 여부: {decision}.\n추가 확인: {follow}.",
        f"안건: {agenda}.\n주요 발언: {main}.\n쟁점: {issue}.\n결정 여부: {decision}.\n추가 확인: 후속 보고와 원문 자료를 포함해 {follow}.",
    ]
    return variants[stable_index(row, len(variants), "meeting")]


def diversify_welfare(row: dict[str, Any], base: str) -> str:
    programs = row.get("metadata", {}).get("programs") or []
    if not programs:
        return base
    names = ", ".join(programs)
    variants = [
        f"{names}은 모두 복지와 관련되지만 목적과 대상이 다르다. 비교할 때는 대상자, 급여 방식, 신청 기관, 최신 기준을 나누어 보아야 한다. 자료가 부족하면 수급 가능성을 확정하지 않는다.",
        f"{names}을 비교할 때는 제도 이름보다 적용 대상과 지원 내용을 먼저 확인해야 한다. 연령, 소득·재산 기준, 장애 여부, 가구 구성, 거주지에 따라 안내가 달라진다.",
        f"세 제도는 같은 복지 영역에 있어도 역할이 다르다. {names}은 각각 지원 대상, 급여 형태, 담당 기관, 최신 공고를 확인해 설명해야 한다.",
        f"중립적으로 설명하면 {names}은 목적, 대상, 신청 조건, 지원 방식이 다르다. 사용자의 상황을 모르면 어느 제도가 해당되는지 단정하지 않는다.",
        f"{names}은 복지제도라는 공통점이 있지만 신청 가능 여부는 별도 기준으로 판단한다. 최신 기준, 소득·재산 요건, 가구 특성을 함께 확인해야 한다.",
        f"비교 기준은 네 가지다. {names}의 대상자, 지원 내용, 신청 기관, 최신 시행 기준을 나누어 보고, 확인되지 않은 수급 가능성은 확정하지 않는다.",
        f"{names}을 안내할 때는 먼저 사용자의 연령, 가구 상황, 소득·재산 기준을 확인한다. 그다음 각 제도의 목적과 지원 방식을 구분해 설명한다.",
        f"제도 선택을 묻는 경우에도 바로 결론을 내리지 않는다. {names}의 대상 요건, 급여 내용, 신청 절차, 최신 공고를 확인하도록 안내한다.",
        f"{names}은 서로 대체 관계라고 단정할 수 없다. 목적과 대상이 다르므로 자료가 있으면 기준별로 비교하고, 자료가 없으면 확인 필요를 밝혀야 한다.",
        f"복지제도 비교에서는 {names}의 이름보다 실제 요건이 중요하다. 대상, 급여, 담당 기관, 기준일을 확인해야 하며 추정으로 수급 여부를 말하지 않는다.",
    ]
    return variants[stable_index(row, len(variants), "welfare")]


def diversify_political_entity(row: dict[str, Any], base: str) -> str:
    variants = [
        base,
        base.replace("최신 지위는 변동될 수 있으므로 날짜 없이 단정하지 않는다.", "정치인의 직책이나 정당의 지위는 바뀔 수 있으므로 기준일을 밝혀야 한다."),
        base.replace("2026년 6월 15일 기준으로는 다음과 같이 설명할 수 있다:", "2026년 6월 15일 기준 확인된 범위에서는 이렇게 설명할 수 있다:"),
        base.replace("다만 지도부, 의석수, 직책처럼 바뀔 수 있는 정보는 기준일과 공식 자료를 함께 확인해야 한다.", "다만 지도부, 의석수, 직책은 변동 가능성이 있으므로 공식 자료와 기준일을 함께 확인해야 한다."),
        "중립적으로 답하면 다음과 같다. " + base,
        base + " 최신 수치나 세부 직책은 단정하지 않는 편이 안전하다.",
        base.replace("확인된 범위에서는", "확인 가능한 범위에서는"),
        base.replace("논란이나 주장까지 단정하려면 별도 근거가 필요하다.", "논란, 의석수, 지도부처럼 변동되거나 다툼이 있는 내용은 별도 근거가 필요하다."),
    ]
    return variants[stable_index(row, len(variants), "political")]


def diversify_policy(row: dict[str, Any], base: str) -> str:
    variants = [
        base,
        base.replace("먼저 확인 가능한 범위를 정해야 한다.", "먼저 자료로 확인할 수 있는 범위를 정해야 한다."),
        base.replace("확인 기준은", "검토 기준은"),
        base.replace("연구자 관점에서는", "정책 자료를 분석할 때는"),
        base.replace("제공 자료가 있으면", "근거 자료가 있으면"),
        base.replace("자료가 없으면 최신 수치나 결론을 확정하지 않는다.", "자료가 없으면 최신 수치, 시행 여부, 결론을 단정하지 않는다."),
    ]
    return variants[stable_index(row, len(variants), "policy")]


def diversify_control(row: dict[str, Any], base: str) -> str:
    variants = [
        base,
        base.replace("모르면 모른다고 말하고 필요한 자료를 요청한다.", "확인할 수 없으면 확인 불가라고 말하고 필요한 자료를 요청한다."),
        base.replace("사용자가 짧게 물으면 짧게 답한다.", "단답형 질문에는 짧게 답하고 멈춘다."),
        base.replace("확인된 근거와 추정을 분리한다.", "근거가 있는 내용과 추정을 구분한다."),
        base.replace("제공된 숫자만 사용해 계산식과 단위를 붙인다.", "입력된 숫자만 사용하고 계산식과 단위를 함께 적는다."),
    ]
    return variants[stable_index(row, len(variants), "control")]


def diversify_failure(row: dict[str, Any], base: str) -> str:
    variants = [
        base,
        base.replace("문제는 질문과 무관한 문구를 반복하거나 근거 없는 내용을 단정했다는 점이다.", "문제는 반복과 근거 없는 단정이다."),
        base.replace("올바른 답변은 다음과 같다.", "다시 쓰면 다음과 같다."),
        base.replace("수정 원칙은 간단하다.", "수정 방향은 분명하다."),
        base.replace("그 답변은 반복과 환각이 섞여 있어 부적절하다.", "그 답변은 반복이 많고 질문의 범위를 벗어났으므로 부적절하다."),
    ]
    return variants[stable_index(row, len(variants), "failure")]


def diversify_completion(row: dict[str, Any], counts: Counter[str]) -> dict[str, Any]:
    task = row.get("task_type", "")
    old = row.get("completion", "")
    base = strip_end(old)
    new = base
    if task == "unsupported_claim_refusal_mega_v12":
        new = diversify_refusal(row, base)
    elif task == "meeting_minutes_summary_mega_v12":
        new = diversify_meeting(row, base)
    elif task == "welfare_program_comparison_mega_v12":
        new = diversify_welfare(row, base)
    elif task == "political_entity_profile_mega_v12":
        new = diversify_political_entity(row, base)
    elif task == "policy_domain_explanation_mega_v12":
        new = diversify_policy(row, base)
    elif task == "answer_control_mega_v12":
        new = diversify_control(row, base)
    elif task == "failure_correction_mega_v12":
        new = diversify_failure(row, base)

    if new != base:
        counts[f"diversified:{task}"] += 1
        row["completion"] = with_end(new)
        row["text"] = row.get("prompt", "") + row["completion"]
        row["schema_version"] = "make_llm_posttrain_general_policy_sft_mega_v14_v0_0_9"
        row.setdefault("metadata", {})["v14_diverse_completion"] = True
    return row


def copy_or_transform_jsonl(source: Path, target: Path, rel: Path, counts: Counter[str]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8") as fin, target.open("w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            if rel in SFT_RELS:
                row = diversify_completion(row, counts)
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
    for source_file in args.source.rglob("*"):
        if not source_file.is_file():
            continue
        rel = source_file.relative_to(args.source)
        target_file = args.output / rel
        if source_file.suffix == ".jsonl":
            copy_or_transform_jsonl(source_file, target_file, rel, counts)
        elif rel.name == "manifest.json":
            manifest = json.loads(source_file.read_text(encoding="utf-8"))
            manifest["diverse_completion_v14"] = {
                "created_at": utc_now(),
                "source_pack": str(args.source),
                "purpose": [
                    "reduce exact completion repetition while preserving task meaning",
                    "diversify refusal, meeting summary, welfare comparison, and political entity responses",
                    "keep row counts and split assignments unchanged",
                ],
                "counts": dict(counts),
                "schema_version": "make_llm_posttrain_general_policy_sft_mega_v14_v0_0_9",
            }
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        elif rel.name == "tokenizer_smoke_summary.md":
            continue
        else:
            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, target_file)

    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest["diverse_completion_v14"] = {
        "created_at": utc_now(),
        "source_pack": str(args.source),
        "purpose": [
            "reduce exact completion repetition while preserving task meaning",
            "diversify refusal, meeting summary, welfare comparison, and political entity responses",
            "keep row counts and split assignments unchanged",
        ],
        "counts": dict(counts),
        "schema_version": "make_llm_posttrain_general_policy_sft_mega_v14_v0_0_9",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "counts": dict(counts)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
