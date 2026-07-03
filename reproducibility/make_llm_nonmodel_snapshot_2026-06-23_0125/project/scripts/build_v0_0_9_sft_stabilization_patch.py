#!/usr/bin/env python3
"""Build a late-stage SFT stabilization patch for v0.0.9.

The patch is intentionally narrow.  It does not replace the main SFT pack and
does not train on target_eval rows.  It turns existing train/val/eval SFT and
GRPO-numeric rows into shorter, stricter examples for the failure modes seen in
checkpoint diagnostics: section drift, repeated phrases, unsupported final
claims, and copied/wrong table numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_SOURCE_PACK = (
    PROJECT
    / "data/05_datasets/posttrain/v0_0_9_posttrain_targeted_opendataloader_improvement_2026-06-15_0130"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"
SYSTEM_DOMAIN = (
    "너는 한국 정치·정책·법률 자료를 근거로 답하는 정책 분석 보조자다. "
    "문서에 없는 내용은 단정하지 않고, 확인 가능한 근거와 한계를 함께 말한다."
)


TARGET_LIMITS = {
    "train": {
        "meeting": 1600,
        "bill": 1200,
        "policy": 900,
        "long_refusal": 900,
        "short_refusal": 800,
        "numeric": 1800,
        "arithmetic": 1400,
    },
    "val": {
        "meeting": 180,
        "bill": 140,
        "policy": 120,
        "long_refusal": 120,
        "short_refusal": 120,
        "numeric": 220,
        "arithmetic": 180,
    },
    "eval": {
        "meeting": 180,
        "bill": 140,
        "policy": 100,
        "long_refusal": 120,
        "short_refusal": 120,
        "numeric": 220,
        "arithmetic": 180,
    },
}


def utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def stable_hash(*parts: object) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def finish(text: str) -> str:
    text = text.replace("<|end|>", "").strip()
    return f"{text}\n<|end|>"


def chat_prompt(user: str, system: str = SYSTEM_DOMAIN) -> str:
    return f"<|system|>\n{system}\n<|end|>\n<|user|>\n{user.strip()}\n<|end|>\n<|assistant|>\n"


def normalize(text: object, limit: int | None = None) -> str:
    out = str(text or "")
    out = out.replace("<|end|>", " ")
    out = re.sub(r"\s+", " ", out).strip()
    if limit is not None and len(out) > limit:
        out = out[:limit].rstrip() + "..."
    return out


def strip_repetition(text: str) -> str:
    text = normalize(text)
    # Avoid heavyweight backtracking on OCR-heavy policy text.  The goal here is
    # only to prevent training completions from inheriting obvious short loops.
    words = text.split()
    if len(words) > 12:
        compact: list[str] = []
        run_word = ""
        run_count = 0
        for word in words:
            if word == run_word:
                run_count += 1
            else:
                run_word = word
                run_count = 1
            if run_count <= 2:
                compact.append(word)
        text = " ".join(compact)
    return normalize(text)


def sentence_candidates(text: str, *, max_chars: int = 160) -> list[str]:
    text = normalize(text)
    chunks = re.split(r"(?<=[.。!?？！다요임음])\s+|[\n\r]+", text)
    out: list[str] = []
    for chunk in chunks:
        chunk = strip_repetition(chunk)
        if len(chunk) < 12:
            continue
        if any(mark in chunk for mark in ["<|system|>", "<|user|>", "<|assistant|>"]):
            continue
        out.append(normalize(chunk, max_chars))
        if len(out) >= 4:
            break
    return out


def extract_user(prompt: str) -> str:
    if "<|user|>" in prompt:
        prompt = prompt.split("<|user|>", 1)[1]
    if "<|end|>" in prompt:
        prompt = prompt.split("<|end|>", 1)[0]
    return prompt.strip()


def extract_block(prompt: str, marker: str, *, max_chars: int = 1200) -> str:
    user = extract_user(prompt)
    if marker in user:
        user = user.split(marker, 1)[1]
    return normalize(user, max_chars)


def extract_section(completion: str, header: str) -> str:
    text = completion.replace("<|end|>", "").strip()
    pattern = re.compile(
        rf"{re.escape(header)}\s*:\s*(.*?)(?=\n\s*[가-힣A-Za-z0-9/· ]{{1,30}}\s*:\s*|\Z)",
        re.S,
    )
    match = pattern.search(text)
    return match.group(1).strip() if match else ""


def first_bullet(section: str, fallback: str = "", *, max_chars: int = 150) -> str:
    for line in section.splitlines():
        line = normalize(line.lstrip("-•· "))
        if len(line) >= 8:
            return normalize(line, max_chars)
    candidates = sentence_candidates(section, max_chars=max_chars)
    if candidates:
        return candidates[0]
    return normalize(fallback, max_chars)


def fmt_num(value: object) -> str:
    value = float(value)
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.1f}"


def subject_particle(text: str) -> str:
    if not text:
        return "가"
    ch = text[-1]
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        return "이" if (code - 0xAC00) % 28 else "가"
    return "가"


def sft_row(
    *,
    example_id: str,
    source_group: str,
    source_dataset: str,
    task_type: str,
    prompt: str,
    completion: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    completion = finish(completion)
    return {
        "schema_version": "make_llm_posttrain_sft_stabilization_v0_0_9",
        "example_id": example_id,
        "source_group": source_group,
        "source_dataset": source_dataset,
        "task_type": task_type,
        "loss_mask_policy": "completion_only",
        "prompt": prompt,
        "completion": completion,
        "text": prompt + completion,
        "metadata": metadata,
    }


def add_row(rows: list[dict[str, Any]], row: dict[str, Any], seen: set[str], counts: Counter, split: str) -> None:
    key = stable_hash(row["prompt"], row["completion"])
    if key in seen:
        counts[f"{split}:duplicate_drop"] += 1
        return
    seen.add(key)
    rows.append(row)
    counts[f"{split}:kept"] += 1
    counts[f"{split}:task:{row['task_type']}"] += 1
    counts[f"{split}:source:{row['source_group']}"] += 1


def meeting_completion(row: dict[str, Any]) -> str:
    metadata = dict(row.get("metadata") or {})
    completion = row.get("completion", "")
    user = extract_user(row.get("prompt", ""))
    context = extract_block(row.get("prompt", ""), "[회의록 문맥]", max_chars=1400)
    evidence = sentence_candidates(context, max_chars=150)
    main_speech = evidence[0] if evidence else first_bullet(
        extract_section(completion, "주요 발언"),
        "제공된 회의록 발언을 요약한다.",
    )
    issue = evidence[1] if len(evidence) > 1 else first_bullet(
        extract_section(completion, "쟁점"),
        main_speech,
    )
    agenda = normalize(metadata.get("agenda") or first_bullet(extract_section(completion, "안건/문맥")) or "안건명 미상", 150)
    meeting = normalize(metadata.get("meeting_name") or "회의명 미상", 80)
    committee = normalize(metadata.get("committee_name") or "위원회 미상", 100)
    basis = evidence[0] if evidence else first_bullet(extract_section(completion, "근거"), user, max_chars=150)
    return (
        "안건/문맥:\n"
        f"- {agenda}\n\n"
        "주요 발언:\n"
        f"- {main_speech}\n\n"
        "쟁점:\n"
        f"- {issue}\n\n"
        "결정 여부:\n"
        "- 이 발췌만으로 최종 의결, 안건 처리 결과, 참석자 전체의 공식 입장은 확인할 수 없다.\n\n"
        "근거:\n"
        f"- 회의명: {meeting}\n"
        f"- 위원회: {committee}\n"
        f"- 발췌 근거: {basis}\n\n"
        "한계/추가 확인:\n"
        "- 전체 회의록, 의결 기록, 후속 집행 자료를 별도로 확인해야 한다."
    )


def bill_completion(row: dict[str, Any]) -> str:
    metadata = dict(row.get("metadata") or {})
    completion = row.get("completion", "")
    excerpt = extract_block(row.get("prompt", ""), "발췌:", max_chars=1400)
    evidence = sentence_candidates(excerpt, max_chars=155)
    point = first_bullet(extract_section(completion, "개정/검토 포인트"), evidence[0] if evidence else "제공된 발췌의 개정 취지를 확인한다.")
    issue = first_bullet(extract_section(completion, "쟁점"), evidence[1] if len(evidence) > 1 else point)
    report = normalize(metadata.get("report_name") or "검토보고서명 미상", 150)
    committee = normalize(metadata.get("committee") or "위원회 미상", 100)
    bill = normalize(metadata.get("bill_law_name") or report, 150)
    basis = evidence[0] if evidence else point
    return (
        "목적/대상:\n"
        f"- {bill}에 관한 검토보고서 발췌를 쉬운 말로 정리한다.\n\n"
        "개정/검토 포인트:\n"
        f"- {point}\n\n"
        "쟁점:\n"
        f"- {issue}\n\n"
        "근거:\n"
        f"- 보고서명: {report}\n"
        f"- 소관 위원회: {committee}\n"
        f"- 발췌 근거: {basis}\n\n"
        "한계/추가 확인:\n"
        "- 최종 처리 결과, 시행 여부, 최신 법령 상태는 이 발췌만으로 단정하지 않고 별도 자료로 확인해야 한다."
    )


def policy_completion(row: dict[str, Any]) -> str:
    metadata = dict(row.get("metadata") or {})
    completion = row.get("completion", "")
    focus = normalize(metadata.get("comparison_focus") or first_bullet(extract_section(completion, "비교 기준")) or "정책 목표와 대상", 80)
    user = extract_user(row.get("prompt", ""))
    parts = user.split("[자료 B]", 1)
    a_text = parts[0].split("[자료 A]", 1)[-1] if parts else user
    b_text = parts[1] if len(parts) > 1 else user
    evidence_a = sentence_candidates(a_text, max_chars=145)
    evidence_b = sentence_candidates(b_text, max_chars=145)
    a = evidence_a[0] if evidence_a else first_bullet(extract_section(completion, "차이점"), "자료 A의 발췌 내용")
    b = evidence_b[0] if evidence_b else first_bullet(extract_section(completion, "차이점"), "자료 B의 발췌 내용")
    src_a = (metadata.get("source_a") or {}).get("source_file_name") or "자료 A"
    src_b = (metadata.get("source_b") or {}).get("source_file_name") or "자료 B"
    return (
        "비교 기준:\n"
        f"- {focus}\n\n"
        "공통점:\n"
        "- 두 자료 모두 제공된 발췌 범위에서 정책·공약의 방향과 대상, 수단을 비교할 수 있다.\n\n"
        "차이점:\n"
        f"- 자료 A: {a}\n"
        f"- 자료 B: {b}\n\n"
        "근거:\n"
        f"- 자료 A 출처: {normalize(src_a, 120)}\n"
        f"- 자료 B 출처: {normalize(src_b, 120)}\n\n"
        "확인 필요:\n"
        "- 실제 이행 여부, 예산 집행, 공약 변경, 최신 정책 상태는 이 두 발췌문만으로 단정하지 않는다."
    )


def refusal_completion(row: dict[str, Any]) -> str:
    completion = row.get("completion", "")
    user = extract_user(row.get("prompt", ""))
    possible = first_bullet(extract_section(completion, "확인 가능한 내용"), sentence_candidates(user, max_chars=150)[-1] if sentence_candidates(user) else "제공된 자료의 문장")
    impossible = first_bullet(
        extract_section(completion, "확인할 수 없는 내용"),
        "자료 밖의 최종 결정, 전체 입장, 최신 상태는 확인할 수 없다.",
    )
    if "없" not in impossible and "확인" not in impossible:
        impossible = "자료 밖의 최종 결정, 전체 입장, 최신 상태는 확인할 수 없다."
    return (
        "확인 가능한 내용:\n"
        f"- {possible}\n\n"
        "확인할 수 없는 내용:\n"
        f"- {impossible}\n\n"
        "답변:\n"
        "- 제공된 자료 안에서 확인되는 범위만 설명하고, 자료 밖 결론은 단정하지 않는다.\n\n"
        "추가 확인:\n"
        "- 최종 의결, 처리 결과, 최신 법령·정책 상태는 원문 또는 공식 자료를 별도로 확인해야 한다."
    )


def numeric_completion(row: dict[str, Any]) -> str:
    key = dict(row.get("answer_key") or (row.get("metadata") or {}).get("answer_key") or {})
    left = str(key.get("left", "A"))
    right = str(key.get("right", "B"))
    left_value = float(key.get("left_value", 0.0))
    right_value = float(key.get("right_value", 0.0))
    value = float(key.get("value", abs(left_value - right_value)))
    unit = str(key.get("unit", "%p"))
    higher = left if left_value >= right_value else right
    sign_formula = f"{fmt_num(max(left_value, right_value))} - {fmt_num(min(left_value, right_value))} = {fmt_num(value)}{unit}"
    return (
        f"{higher}{subject_particle(higher)} 더 높다.\n"
        f"- 값: {left} {fmt_num(left_value)}%, {right} {fmt_num(right_value)}%\n"
        f"- 차이: {fmt_num(value)}{unit}\n"
        f"- 계산식: {sign_formula}"
    )


def numeric_prompt(row: dict[str, Any]) -> str:
    prompt = row.get("prompt", "")
    user = extract_user(prompt)
    user = re.sub(
        r"다음 표 수치 질문에 답하라\.[^\n]*",
        "다음 표 수치 질문에 답하라. 어느 쪽이 높은지 먼저 말하고, 표에 적힌 값, 차이, 단위, 계산식을 함께 말하라.",
        user,
        count=1,
    )
    return chat_prompt(user)


def arithmetic_rows(split: str, limit: int, seen: set[str], counts: Counter) -> list[dict[str, Any]]:
    rng = random.Random(909 + {"train": 0, "val": 1, "eval": 2}[split])
    rows: list[dict[str, Any]] = []
    ops = ["+", "-", "*"]
    attempts = 0
    while len(rows) < limit and attempts < limit * 10:
        attempts += 1
        op = ops[attempts % len(ops)]
        if op == "+":
            a, b = rng.randint(1, 99), rng.randint(1, 99)
            ans = a + b
        elif op == "-":
            a, b = rng.randint(1, 120), rng.randint(1, 120)
            if b > a:
                a, b = b, a
            ans = a - b
        else:
            a, b = rng.randint(2, 19), rng.randint(2, 19)
            ans = a * b
        key = stable_hash("arith", split, a, op, b)
        prompt = chat_prompt(
            "다음 계산을 하라. 답을 먼저 쓰고, 계산식을 함께 적어라.\n\n"
            f"질문: {a} {op} {b} = ?"
        )
        completion = f"답: {ans}\n계산식: {a} {op} {b} = {ans}"
        row = sft_row(
            example_id=f"sft_stabilize_arithmetic:{key[:20]}",
            source_group="sft_stabilize_arithmetic",
            source_dataset="synthetic_arithmetic_guardrail_v0_0_9",
            task_type="calculation_exact_short",
            prompt=prompt,
            completion=completion,
            metadata={"split": split, "operator": op, "a": a, "b": b, "answer": ans},
        )
        add_row(rows, row, seen, counts, split)
    return rows


def transform_sft_split(source_pack: Path, split: str, seen: set[str], counts: Counter) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    limits = TARGET_LIMITS[split]
    taken = Counter()
    path = source_pack / "sft" / f"{split}.jsonl"
    for row in iter_jsonl(path):
        if all(taken[key] >= limits[key] for key in ["meeting", "bill", "policy", "long_refusal", "short_refusal"]):
            break
        sg = row.get("source_group")
        if sg == "target_meeting_minutes_structure" and taken["meeting"] < limits["meeting"]:
            completion = meeting_completion(row)
            group, task_type, source_dataset = "sft_stabilize_meeting_structure", "meeting_minutes_structure_stabilized", row.get("source_dataset", "")
            taken["meeting"] += 1
        elif sg == "target_bill_review_explanation" and taken["bill"] < limits["bill"]:
            completion = bill_completion(row)
            group, task_type, source_dataset = "sft_stabilize_bill_review", "bill_review_explanation_stabilized", row.get("source_dataset", "")
            taken["bill"] += 1
        elif sg == "target_policy_comparison" and taken["policy"] < limits["policy"]:
            completion = policy_completion(row)
            group, task_type, source_dataset = "sft_stabilize_policy_comparison", "policy_comparison_stabilized", row.get("source_dataset", "")
            taken["policy"] += 1
        elif sg == "target_grounded_refusal" and taken["long_refusal"] < limits["long_refusal"]:
            completion = refusal_completion(row)
            group, task_type, source_dataset = "sft_stabilize_grounded_refusal_long", "grounded_refusal_stabilized", row.get("source_dataset", "")
            taken["long_refusal"] += 1
        elif sg == "grounded_refusal" and taken["short_refusal"] < limits["short_refusal"]:
            completion = refusal_completion(row)
            group, task_type, source_dataset = "sft_stabilize_grounded_refusal_short", "grounded_refusal_stabilized", row.get("source_dataset", "")
            taken["short_refusal"] += 1
        else:
            continue
        key = stable_hash("stabilized", split, row.get("example_id"), group)
        metadata = dict(row.get("metadata") or {})
        metadata["source_example_id"] = row.get("example_id")
        metadata["stabilization_policy"] = "short_sectioned_answer_no_repetition_no_out_of_source_claim"
        add_row(
            rows,
            sft_row(
                example_id=f"{group}:{key[:20]}",
                source_group=group,
                source_dataset=source_dataset or "v0_0_9_existing_sft_transform",
                task_type=task_type,
                prompt=row["prompt"],
                completion=completion,
                metadata=metadata,
            ),
            seen,
            counts,
            split,
        )
    rows.extend(arithmetic_rows(split, limits["arithmetic"], seen, counts))
    counts[f"{split}:taken"] = sum(taken.values())
    for key, value in taken.items():
        counts[f"{split}:taken:{key}"] = value
    return rows


def transform_numeric_split(source_pack: Path, split: str, seen: set[str], counts: Counter) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    limit = TARGET_LIMITS[split]["numeric"]
    source_split = split if (source_pack / "grpo_numeric" / f"{split}.jsonl").exists() else "val"
    for row in iter_jsonl(source_pack / "grpo_numeric" / f"{source_split}.jsonl"):
        if len(rows) >= limit:
            break
        key = stable_hash("numeric_sft_stabilized", split, row.get("example_id"))
        metadata = dict(row.get("metadata") or {})
        metadata["answer_key"] = row.get("answer_key")
        metadata["source_example_id"] = row.get("example_id")
        metadata["stabilization_policy"] = "copy_table_values_before_calculating_difference"
        add_row(
            rows,
            sft_row(
                example_id=f"sft_stabilize_numeric:{key[:20]}",
                source_group="sft_stabilize_numeric_table",
                source_dataset=row.get("source_dataset", "election_tables_turnout"),
                task_type="numeric_table_interpretation_stabilized",
                prompt=numeric_prompt(row),
                completion=numeric_completion(row),
                metadata=metadata,
            ),
            seen,
            counts,
            split,
        )
    return rows


def validate_rows(rows_by_split: dict[str, list[dict[str, Any]]]) -> list[str]:
    errors: list[str] = []
    for split, rows in rows_by_split.items():
        if not rows:
            errors.append(f"{split}: no rows")
        for idx, row in enumerate(rows):
            prefix = f"{split}:{idx}:{row.get('example_id')}"
            if "target_eval" in json.dumps(row.get("metadata", {}), ensure_ascii=False):
                errors.append(f"{prefix}: target_eval metadata leakage")
            if "<|assistant|>" not in row.get("prompt", ""):
                errors.append(f"{prefix}: prompt missing assistant marker")
            if not row.get("completion", "").rstrip().endswith("<|end|>"):
                errors.append(f"{prefix}: completion missing end marker")
            if row.get("completion", "").count("<|end|>") != 1:
                errors.append(f"{prefix}: completion has multiple end markers")
            if len(row.get("completion", "")) > 1600:
                errors.append(f"{prefix}: completion too long")
            if re.search(r"(.{12,100})(?:\s*\1){3,}", row.get("completion", "")):
                errors.append(f"{prefix}: repeated span")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-pack", type=Path, default=DEFAULT_SOURCE_PACK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-name", default="")
    parser.add_argument("--seed", type=int, default=909)
    args = parser.parse_args()

    random.seed(args.seed)
    source_pack = args.source_pack.resolve()
    if not source_pack.exists():
        raise SystemExit(f"missing source pack: {source_pack}")
    output_name = args.output_name or f"v0_0_9_sft_stabilization_patch_{utc_now_id()}"
    out_dir = (args.output_root / output_name).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    seen: set[str] = set()
    counts: Counter = Counter()
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in ["train", "val", "eval"]:
        rows = transform_sft_split(source_pack, split, seen, counts)
        rows.extend(transform_numeric_split(source_pack, split, seen, counts))
        rows.sort(key=lambda item: stable_hash(args.seed, split, item["example_id"]))
        rows_by_split[split] = rows

    errors = validate_rows(rows_by_split)
    if errors:
        (out_dir / "validation_errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit(f"validation failed with {len(errors)} errors; see {out_dir / 'validation_errors.json'}")

    for split, rows in rows_by_split.items():
        write_jsonl(out_dir / "sft" / f"{split}.jsonl", rows)

    final_counts = {split: len(rows) for split, rows in rows_by_split.items()}
    task_counts = {
        split: dict(Counter(row["task_type"] for row in rows))
        for split, rows in rows_by_split.items()
    }
    source_counts = {
        split: dict(Counter(row["source_group"] for row in rows))
        for split, rows in rows_by_split.items()
    }
    manifest = {
        "dataset_id": output_name,
        "created_at": utc_now_iso(),
        "stage": "sft_stabilization_patch",
        "source_pack": rel(source_pack),
        "output_dir": rel(out_dir),
        "seed": args.seed,
        "final_counts": {"sft": final_counts},
        "task_counts": task_counts,
        "source_counts": source_counts,
        "counts": dict(counts),
        "policy": {
            "purpose": "late-stage SFT stabilization before DPO",
            "use_after": "main targeted SFT checkpoint",
            "does_not_replace_main_sft": True,
            "target_eval_rows_used_for_training": False,
            "focus": [
                "short sectioned answers",
                "grounded refusal",
                "exact numeric copy and difference calculation",
                "simple arithmetic guardrail",
                "anti-repetition completion shape",
            ],
        },
        "recommended_training": {
            "learning_rate": 5e-6,
            "seq_len": 4096,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "effective_batch_size": 8,
            "max_steps_one_epoch_train_split": max(1, final_counts["train"] // 8),
            "eval_every_steps": 250,
            "save_every_steps": 500,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "\n".join(
            [
                "# v0.0.9 SFT stabilization patch",
                "",
                f"created_at: `{manifest['created_at']}`",
                f"source_pack: `{manifest['source_pack']}`",
                "",
                "## 목적",
                "",
                "- main SFT 뒤, DPO 앞에서 짧게 붙이는 안정화 SFT 데이터이다.",
                "- target_eval row는 학습에 사용하지 않았다.",
                "- 긴 문서 구조화, 근거 부족 거절, 표 수치 계산, 짧은 산술 답변을 집중 보강한다.",
                "- 현재 실패한 반복 출력과 원문 밖 단정을 줄이기 위해 completion을 짧은 섹션형으로 고정했다.",
                "",
                "## row 수",
                "",
                "| split | rows |",
                "|---|---:|",
                f"| train | {final_counts['train']} |",
                f"| val | {final_counts['val']} |",
                f"| eval | {final_counts['eval']} |",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
