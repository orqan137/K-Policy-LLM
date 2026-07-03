#!/usr/bin/env python3
"""Export heuristic reasoning SFT examples from clean_record_v1 JSONL."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_INPUT = PROJECT / "data/02_clean/clean_records/test_v2/records.split.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT / "data/05_datasets/sft/reasoning_test_v1"
SYSTEM_PROMPT = "너는 한국 정치·법률 자료를 근거로 답하는 정책 분석 보조자다. 근거가 부족하면 단정하지 않고, 문서에 있는 근거와 해석을 구분한다."
SPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"[.!?。]\s+|\n+")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def compact(text: str | None, max_chars: int | None = None) -> str:
    value = SPACE_RE.sub(" ", (text or "").replace("\r", "\n")).strip()
    if max_chars is not None and len(value) > max_chars:
        return value[: max_chars - 1].rstrip() + "…"
    return value


def sentences(text: str | None, limit: int = 3, max_chars: int = 900) -> list[str]:
    chunks = [compact(chunk) for chunk in SENTENCE_SPLIT_RE.split(text or "") if compact(chunk)]
    if not chunks:
        return []
    picked: list[str] = []
    total = 0
    for chunk in chunks:
        if len(picked) >= limit:
            break
        if total + len(chunk) > max_chars and picked:
            break
        picked.append(compact(chunk, max_chars=max_chars // max(1, limit)))
        total += len(picked[-1])
    return picked


def bullet_lines(items: list[str], fallback: str) -> str:
    if not items:
        return f"- {fallback}"
    return "\n".join(f"- {item}" for item in items)


def chat_prompt(system: str, user: str) -> str:
    return f"<|system|>\n{system}\n<|end|>\n<|user|>\n{user}\n<|end|>\n<|assistant|>\n"


def completion(think: str, evidence: list[str], final: str) -> str:
    return (
        f"<|think|>\n{compact(think, 1400)}\n"
        f"<|evidence|>\n{bullet_lines(evidence, '문서에서 직접 확인 가능한 근거가 제한적이다.')}\n"
        f"<|final|>\n{compact(final, 1400)}\n<|end|>"
    )


def build_022(record: dict[str, Any]) -> dict[str, Any] | None:
    task = record.get("task_fields") or {}
    meta = record.get("metadata") or {}
    source_text = compact(task.get("source_text") or record.get("text"), 1800)
    final = compact(task.get("generative_summary") or task.get("extractive_summary"), 1300)
    if not source_text or not final:
        return None
    title = compact(meta.get("title") or "제목 미상", 180)
    committee = compact(meta.get("committee") or "위원회 미상", 80)
    field = compact(meta.get("field") or "분야 미상", 120)
    terminology = compact(task.get("terminology") or meta.get("terminology") or "", 220)
    user = (
        "다음 법률안 검토자료를 근거로 핵심 쟁점, 판단 근거, 남는 한계를 설명하라.\n\n"
        f"제목: {title}\n위원회: {committee}\n분야: {field}\n주요 용어: {terminology or '없음'}\n"
        f"<|context|>\n{source_text}"
    )
    think = (
        f"문서는 {committee} 소관의 법률안 검토자료다. 먼저 제목과 분야를 통해 대상 법률과 정책 영역을 확인한다. "
        "다음으로 검토자료가 제시한 개정 취지, 타당하다고 본 근거, 보완 또는 한계 문구를 분리한다. "
        "최종 답변에서는 문서가 직접 말한 판단을 중심으로 요약하고, 법적 명확성이나 자료 보완처럼 남는 쟁점은 별도로 구분한다."
    )
    evidence = sentences(task.get("extractive_summary") or source_text, limit=3)
    return {
        "task_type": "bill_review_reasoning",
        "prompt": chat_prompt(SYSTEM_PROMPT, user),
        "completion": completion(think, evidence, final),
        "metadata": {
            "title": title,
            "committee": committee,
            "field": field,
            "teacher_source": "heuristic_from_022_summary",
        },
    }


def build_023(record: dict[str, Any]) -> dict[str, Any] | None:
    task = record.get("task_fields") or {}
    meta = record.get("metadata") or {}
    question = task.get("question") or {}
    answer = task.get("answer") or {}
    context = compact(task.get("context") or record.get("text"), 1500)
    question_text = compact((question or {}).get("text") or task.get("summary_q"), 800)
    answer_text = compact((answer or {}).get("text") or task.get("summary_a"), 1200)
    final = compact(task.get("summary_a") or answer_text, 1200)
    if not context or not question_text or not final:
        return None
    meeting = compact(meta.get("meeting_name") or "회의명 미상", 80)
    committee = compact(meta.get("committee_name") or "위원회 미상", 120)
    agenda = compact(meta.get("agenda") or "", 160)
    user = (
        "다음 국회 회의록 맥락과 질문을 근거로 답변자의 입장과 근거를 설명하라. "
        "문서에 없는 정치적 의도는 단정하지 말라.\n\n"
        f"회의: {meeting}\n위원회: {committee}\n안건: {agenda or '미상'}\n"
        f"질문자: {compact(meta.get('questioner_name') or '', 60)} {compact(meta.get('questioner_position') or '', 60)}\n"
        f"답변자: {compact(meta.get('answerer_name') or '', 60)} {compact(meta.get('answerer_affiliation') or '', 80)} {compact(meta.get('answerer_position') or '', 60)}\n"
        f"<|context|>\n{context}\n\n<|question|>\n{question_text}"
    )
    think = compact(
        task.get("context_learn")
        or (
            "질문은 예산 또는 정책 조정 의견을 제시하고, 답변은 감액·수정·원안 유지 등 입장을 밝힌다. "
            "답변자의 소속과 발언 내용을 확인한 뒤, 근거가 되는 제도적 역할·예산 필요성·정책 효과를 구분한다."
        ),
        1400,
    )
    evidence = sentences(answer_text or context, limit=3)
    return {
        "task_type": "assembly_qa_reasoning",
        "prompt": chat_prompt(SYSTEM_PROMPT, user),
        "completion": completion(think, evidence, final),
        "metadata": {
            "meeting": meeting,
            "committee": committee,
            "qna_type": meta.get("qna_type"),
            "teacher_source": "heuristic_from_023_context_learn",
        },
    }


def build_example(record: dict[str, Any]) -> dict[str, Any] | None:
    if record.get("source_dataset") == "022":
        payload = build_022(record)
    elif record.get("source_dataset") == "023":
        payload = build_023(record)
    else:
        payload = None
    if not payload:
        return None
    routing = record.get("routing") or {}
    prompt = payload["prompt"]
    comp = payload["completion"]
    return {
        "schema_version": "reasoning_sft_v1",
        "example_id": f"reasoning:{record['record_id']}",
        "source_record_id": record["record_id"],
        "source_dataset": record["source_dataset"],
        "source_type": record["source_type"],
        "assigned_split": routing.get("assigned_split"),
        "task_type": payload["task_type"],
        "prompt": prompt,
        "completion": comp,
        "text": prompt + comp,
        "loss_mask_policy": "assistant_completion_only",
        "metadata": payload["metadata"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-records-per-split", type=int, default=128)
    parser.add_argument("--max-records-per-split-source", type=int, default=None)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "eval"], choices=["train", "val", "eval"])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_counts: Counter[str] = Counter()
    split_source_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    handles = {split: (args.output_dir / f"{split}.jsonl").open("w", encoding="utf-8") for split in args.splits}
    try:
        with args.input.open(encoding="utf-8") as fp:
            for line in fp:
                record = json.loads(line)
                routing = record.get("routing") or {}
                split = routing.get("assigned_split")
                if split not in handles:
                    continue
                source_dataset = record.get("source_dataset") or ""
                if split_counts[split] >= args.max_records_per_split:
                    continue
                split_source_key = f"{split}:{source_dataset}"
                if args.max_records_per_split_source is not None and split_source_counts[split_source_key] >= args.max_records_per_split_source:
                    continue
                if routing.get("decision") != "approve" or not routing.get("eligible_sft"):
                    skipped["not_sft_eligible"] += 1
                    continue
                example = build_example(record)
                if not example:
                    skipped["build_failed"] += 1
                    continue
                handles[split].write(json.dumps(example, ensure_ascii=False) + "\n")
                split_counts[split] += 1
                split_source_counts[split_source_key] += 1
                task_counts[example["task_type"]] += 1
                source_counts[example["source_dataset"]] += 1
    finally:
        for fp in handles.values():
            fp.close()

    manifest = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "input": rel(args.input),
        "output_dir": rel(args.output_dir),
        "schema_version": "reasoning_sft_v1",
        "splits": dict(split_counts),
        "split_source_counts": dict(split_source_counts),
        "task_counts": dict(task_counts),
        "source_dataset_counts": dict(source_counts),
        "skipped": dict(skipped),
        "max_records_per_split": args.max_records_per_split,
        "max_records_per_split_source": args.max_records_per_split_source,
        "notes": [
            "This is a smoke-test SFT export.",
            "Reasoning traces are heuristic/template traces from available labels, not teacher-verified CoT.",
        ],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
