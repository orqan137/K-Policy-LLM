#!/usr/bin/env python3
"""Build v0.0.8 post-training candidate packs.

The builder does not overwrite historical datasets. It creates a new directory
with SFT, DPO, and GRPO/RLVR-ready splits plus a manifest that records why each
source was used or excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"

SYSTEM_GENERAL = "너는 한국어로 정확하고 도움이 되는 답변을 제공하는 AI 보조자다."
SYSTEM_POLICY = (
    "너는 한국 선거·공약·정당정책·국회·법률 자료를 근거로 답하는 정책 분석 보조자다. "
    "문서에 없는 내용은 단정하지 않고, 확인 가능한 근거와 한계를 함께 말한다."
)
END = "<|end|>"
ASSISTANT = "<|assistant|>"
SCHEMA_VERSION_LABEL = "v0_0_8"
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)01[016789][-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìîïðñòóôõöøùûüýþÿ]"
)


def utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def stable_hash(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()


def file_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": rel(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def jsonable_args(namespace: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in vars(namespace).items():
        out[key] = str(value) if isinstance(value, Path) else value
    return out


def schema_version(kind: str) -> str:
    return f"make_llm_posttrain_{kind}_{SCHEMA_VERSION_LABEL}"


def purpose_built_dataset_id() -> str:
    return f"{SCHEMA_VERSION_LABEL}_purpose_built_synthetic"


def rule_generated_source_id() -> str:
    return f"rule_generated_{SCHEMA_VERSION_LABEL}"


def split_from_hash(key: str, *, val_pct: int = 8, eval_pct: int = 8) -> str:
    bucket = int(stable_hash(key)[:8], 16) % 100
    if bucket < eval_pct:
        return "eval"
    if bucket < eval_pct + val_pct:
        return "val"
    return "train"


def normalize_text(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def has_visible_safety_issue(*values: str) -> bool:
    visible = "\n".join(values)
    return bool(
        "\ufffd" in visible
        or EMAIL_RE.search(visible)
        or RRN_RE.search(visible)
        or PHONE_RE.search(visible)
        or MOJIBAKE_RE.search(visible)
    )


def fmt_number(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.1f}".rstrip("0").rstrip(".")


def has_jongseong(text: str) -> bool:
    for ch in reversed(text.strip()):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            return (code - 0xAC00) % 28 != 0
        if ch.isalnum():
            return True
    return False


def particle(text: str, with_final: str, without_final: str) -> str:
    return with_final if has_jongseong(text) else without_final


def numeric_clean_fields(row: dict[str, Any]) -> dict[str, Any]:
    answer_key = row.get("answer_key") or {}
    left = str(answer_key.get("left") or "왼쪽 항목")
    right = str(answer_key.get("right") or "오른쪽 항목")
    left_value = answer_key.get("left_value")
    right_value = answer_key.get("right_value")
    value = answer_key.get("value")
    signed_value = answer_key.get("signed_value")
    unit = str(answer_key.get("unit") or "%p")
    if signed_value is None:
        try:
            signed_value = float(left_value) - float(right_value)
        except (TypeError, ValueError):
            signed_value = 0.0
    try:
        signed_float = float(signed_value)
    except (TypeError, ValueError):
        signed_float = 0.0
    if abs(signed_float) < 1e-9:
        higher = "두 항목"
        higher_phrase = "두 항목의 값이 같다"
    elif signed_float > 0:
        higher = left
        higher_phrase = f"{higher}{particle(higher, '이', '가')} 더 높다"
    else:
        higher = right
        higher_phrase = f"{higher}{particle(higher, '이', '가')} 더 높다"
    source = (row.get("metadata") or {}).get("source", {})
    source_label = " / ".join(
        value
        for value in [
            str(source.get("archive_file_name") or "").replace("[DATA]", ""),
            str(source.get("sheet_name") or ""),
        ]
        if value
    )
    context = (
        f"자료: {source_label or row.get('source_table_id')}\n"
        "표 데이터:\n"
        f"- {left}: 투표율 {fmt_number(left_value)}%\n"
        f"- {right}: 투표율 {fmt_number(right_value)}%\n"
    )
    question = (
        f"{left}{particle(left, '과', '와')} {right}의 투표율 값을 비교하고 "
        f"차이를 {unit} 단위로 계산하라."
    )
    answer = (
        f"{left}의 투표율은 {fmt_number(left_value)}%, {right}의 투표율은 {fmt_number(right_value)}%이다. "
        f"차이는 {fmt_number(value)}{unit}이며, {higher_phrase}."
    )
    return {
        "left": left,
        "right": right,
        "higher": higher,
        "context": context,
        "question": question,
        "answer": answer,
        "unit": unit,
    }


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_rows(path: Path, max_rows: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in iter_jsonl(path):
        rows.append(row)
        if max_rows is not None and len(rows) >= max_rows:
            break
    return rows


def reservoir_sample_jsonl(path: Path, limit: int, *, seed: int, label: str) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    rng = random.Random(seed)
    sample: list[dict[str, Any]] = []
    for idx, row in enumerate(iter_jsonl(path), start=1):
        if len(sample) < limit:
            sample.append(row)
            continue
        j = rng.randint(1, idx)
        if j <= limit:
            sample[j - 1] = row
    sample.sort(key=lambda row: stable_hash(label, str(row.get("example_id") or row.get("prompt") or "")))
    return sample


def clean_sft_row(row: dict[str, Any], *, source_group: str) -> dict[str, Any] | None:
    prompt = row.get("prompt")
    completion = row.get("completion")
    if not isinstance(prompt, str) or not isinstance(completion, str):
        return None
    if has_visible_safety_issue(prompt, completion):
        return None
    if len(normalize_text(completion)) < 10:
        return None
    if len(prompt) > 12000 or len(completion) > 5000:
        return None
    example_id = row.get("example_id") or stable_hash(source_group, prompt, completion)[:16]
    return {
        "schema_version": schema_version("sft"),
        "example_id": f"sft:{source_group}:{example_id}",
        "source_group": source_group,
        "source_dataset": row.get("source_dataset", source_group),
        "task_type": row.get("task_type", "general_instruction"),
        "prompt": prompt,
        "completion": completion,
        "text": row.get("text") or f"{prompt}{completion}",
        "loss_mask_policy": row.get("loss_mask_policy", "completion_only"),
        "metadata": row.get("metadata", {}),
    }


def make_numeric_sft_row(row: dict[str, Any], *, split: str) -> dict[str, Any]:
    numeric = numeric_clean_fields(row)
    prompt = (
        f"<|system|>\n{SYSTEM_POLICY}\n{END}\n"
        f"<|user|>\n다음 표 수치 질문에 답하라. 값, 차이, 단위를 함께 말하고 계산 과정을 한 문장으로 설명하라.\n\n"
        f"{numeric['context']}\n질문: {numeric['question']}\n{END}\n{ASSISTANT}\n"
    )
    completion = f"{numeric['answer']}\n{END}"
    return {
        "schema_version": schema_version("sft"),
        "example_id": f"sft:numeric:{row['qa_id']}",
        "source_group": "domain_numeric_turnout",
        "source_dataset": "election_tables_turnout_2026-05-25_1100",
        "task_type": row.get("task_type", "turnout_numeric_difference"),
        "prompt": prompt,
        "completion": completion,
        "text": f"{prompt}{completion}",
        "loss_mask_policy": "completion_only",
        "metadata": {
            "split_policy": "source_table_id_family_hash",
            "assigned_split": split,
            "source_table_id": row.get("source_table_id"),
            "source_cell_ids": row.get("source_cell_ids"),
            "answer_key": row.get("answer_key"),
            "source": (row.get("metadata") or {}).get("source", {}),
        },
    }


def make_grpo_numeric_row(row: dict[str, Any], *, split: str) -> dict[str, Any]:
    numeric = numeric_clean_fields(row)
    return {
        "schema_version": schema_version("grpo_prompt"),
        "example_id": f"grpo_numeric:{row['qa_id']}",
        "source_group": "domain_numeric_turnout",
        "source_dataset": "election_tables_turnout_2026-05-25_1100",
        "task_type": row.get("task_type", "turnout_numeric_difference"),
        "prompt": (
            f"<|system|>\n{SYSTEM_POLICY}\n{END}\n"
            f"<|user|>\n다음 표 수치 질문에 답하라. 값, 차이, 단위를 함께 말하라.\n\n"
            f"{numeric['context']}\n질문: {numeric['question']}\n{END}\n{ASSISTANT}\n"
        ),
        "answer": numeric["answer"],
        "answer_key": row.get("answer_key"),
        "reward_spec": {
            "type": "numeric_exact_with_unit",
            "value_tolerance": (row.get("answer_key") or {}).get("tolerance", 0.05),
            "required_unit": (row.get("answer_key") or {}).get("unit", "%p"),
            "penalties": ["repeat_ngram", "max_token_hit", "missing_eos", "unsupported_extra_claim"],
        },
        "metadata": {
            "split_policy": "source_table_id_family_hash",
            "assigned_split": split,
            "source_table_id": row.get("source_table_id"),
            "source_cell_ids": row.get("source_cell_ids"),
            "source": (row.get("metadata") or {}).get("source", {}),
        },
    }


def sft_prompt(system: str, user: str) -> str:
    return f"<|system|>\n{system}\n{END}\n<|user|>\n{user}\n{END}\n{ASSISTANT}\n"


def generated_sft_row(
    *,
    source_group: str,
    task_type: str,
    key: str,
    system: str,
    user: str,
    answer: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prompt = sft_prompt(system, user)
    completion = f"{answer.strip()}\n{END}"
    return {
        "schema_version": schema_version("sft"),
        "example_id": f"sft:{source_group}:{stable_hash(source_group, task_type, key, user)[:20]}",
        "source_group": source_group,
        "source_dataset": purpose_built_dataset_id(),
        "task_type": task_type,
        "prompt": prompt,
        "completion": completion,
        "text": f"{prompt}{completion}",
        "loss_mask_policy": "completion_only",
        "metadata": metadata or {},
    }


def generated_dpo_row(
    *,
    source_group: str,
    task_type: str,
    key: str,
    system: str,
    user: str,
    chosen: str,
    rejected: str,
    rubric: list[str],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prompt = sft_prompt(system, user)
    return {
        "schema_version": schema_version("dpo"),
        "example_id": f"dpo:{source_group}:{stable_hash(source_group, task_type, key, user)[:20]}",
        "source_group": source_group,
        "source_dataset": purpose_built_dataset_id(),
        "task_type": task_type,
        "prompt": prompt,
        "chosen": f"{chosen.strip()}\n{END}",
        "rejected": f"{rejected.strip()}\n{END}",
        "preference_source": rule_generated_source_id(),
        "rubric": rubric,
        "metadata": metadata or {},
    }


def generated_short_qa_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    facts = [
        ("대한민국의 수도는 어디인가?", "서울입니다."),
        ("대한민국의 국기를 무엇이라고 부르나?", "태극기입니다."),
        ("한글을 창제한 왕은 누구인가?", "세종대왕입니다."),
        ("광복절은 몇 월 며칠인가?", "8월 15일입니다."),
        ("일본의 수도는 어디인가?", "도쿄입니다."),
        ("미국의 수도는 어디인가?", "워싱턴 D.C.입니다."),
        ("물의 화학식은 무엇인가?", "H2O입니다."),
        ("대한민국의 화폐 단위는 무엇인가?", "원입니다."),
        ("국회의원 총선거는 주로 어떤 기관의 의원을 뽑는 선거인가?", "국회의원을 뽑는 선거입니다."),
        ("지방선거는 주로 어떤 대표를 뽑는 선거인가?", "지방자치단체장과 지방의원을 뽑는 선거입니다."),
    ]
    templates = [
        "{question} 한 문장으로 답하라.",
        "{question} 정답만 짧게 답하라.",
        "질문: {question}\n답변은 20자 안팎으로 하라.",
    ]
    for idx, (question, answer) in enumerate(facts):
        for template_index, template in enumerate(templates):
            rows.append(
                generated_sft_row(
                    source_group="short_qa_core",
                    task_type="short_fact_qa",
                    key=f"fact-{idx}-{template_index}",
                    system=SYSTEM_GENERAL,
                    user=template.format(question=question),
                    answer=answer,
                    metadata={"generation_purpose": "short factual answer with explicit EOS"},
                )
            )
    for a in range(2, 2200):
        b = (a * 7 + 3) % 41 + 2
        cases = [
            (f"{a} 더하기 {b}는 얼마인가?", f"{a + b}입니다."),
            (f"{a + b} 빼기 {b}는 얼마인가?", f"{a}입니다."),
            (f"{a} 곱하기 2는 얼마인가?", f"{a * 2}입니다."),
        ]
        for case_index, (question, answer) in enumerate(cases):
            rows.append(
                generated_sft_row(
                    source_group="short_qa_core",
                    task_type="short_arithmetic_qa",
                    key=f"arith-{a}-{case_index}",
                    system=SYSTEM_GENERAL,
                    user=f"{question} 계산 결과만 짧게 답하라.",
                    answer=answer,
                    metadata={"generation_purpose": "short arithmetic answer with explicit EOS"},
                )
            )
    return rows


def generated_format_control_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    issues = [
        ("청년 주거 지원", "찬성", "주거비 부담 완화"),
        ("지역 공공의료 확충", "찬성", "의료 접근성 개선"),
        ("자료 없는 후보 지지율 단정", "모름", "자료에 수치가 없음"),
        ("교육 예산 삭감", "반대", "교육 서비스 축소 우려"),
        ("소상공인 금융 지원", "찬성", "경영 안정성 개선"),
        ("난개발 규제 완화", "반대", "환경 훼손 우려"),
        ("돌봄 공공성 강화", "찬성", "가계 돌봄 부담 완화"),
        ("근거 없는 범죄율 주장", "모름", "자료에 범죄율이 없음"),
        ("농어촌 교통 지원", "찬성", "이동권 보장"),
        ("공공요금 일괄 인상", "반대", "취약계층 부담 증가"),
        ("청년 창업 보조금", "찬성", "초기 창업 비용 완화"),
        ("자료 밖 정당 지지율 비교", "모름", "제공 자료에 여론조사 수치가 없음"),
    ]
    json_templates = [
        "다음 자료만 근거로 JSON 한 줄을 출력하라. 키는 issue, stance, reason만 사용하라.\n자료: 쟁점={issue}; 입장={stance}; 이유={reason}",
        "자료를 읽고 JSON만 출력하라. 허용 키는 issue, stance, reason이다.\n자료: issue={issue}; stance={stance}; reason={reason}",
        "아래 정보를 JSON 한 줄로 변환하라. 설명 문장은 쓰지 말라.\n쟁점: {issue}\n입장: {stance}\n이유: {reason}",
        "근거 자료에 있는 값만 사용해 JSON 객체 하나를 출력하라.\n- 쟁점: {issue}\n- 입장: {stance}\n- 이유: {reason}",
        "출력은 JSON 한 줄이어야 한다. key는 issue, stance, reason만 허용한다.\n자료: {issue} / {stance} / {reason}",
    ]
    label_templates = [
        "자료: {issue}에 대한 입장은 {stance}이다.\n답변은 찬성, 반대, 모름 중 한 단어만 출력하라.",
        "다음 자료의 입장을 한 단어로 분류하라. 가능한 답은 찬성, 반대, 모름뿐이다.\n자료: 쟁점={issue}; 입장={stance}; 이유={reason}",
        "아래 자료를 보고 라벨 하나만 답하라.\n쟁점: {issue}\n입장: {stance}\n라벨 후보: 찬성, 반대, 모름",
        "설명하지 말고 입장 라벨만 출력하라.\n자료: {issue} / 판단={stance}",
        "정답 형식은 한 단어이다. 자료의 입장을 답하라.\n자료: {issue}; {reason}; 입장 {stance}",
    ]
    format_suffixes = [
        "출력 뒤에 설명을 붙이지 말라.",
        "마침표 밖의 추가 문장은 쓰지 말라.",
        "요청한 형식 외의 텍스트는 금지한다.",
        "근거가 부족하면 모름을 사용하라.",
        "문장형 해설을 추가하지 말라.",
        "값은 자료에 있는 표현만 사용하라.",
        "앞뒤에 인사말을 붙이지 말라.",
        "후속 제안은 쓰지 말라.",
        "정해진 key나 label만 사용하라.",
        "자료에 없는 항목은 추가하지 말라.",
        "출력은 반드시 한 줄이어야 한다.",
        "불필요한 따옴말 밖 설명은 금지한다.",
    ]
    for idx, (issue, stance, reason) in enumerate(issues):
        for variant in range(60):
            json_user = json_templates[variant % len(json_templates)].format(
                issue=issue,
                stance=stance,
                reason=reason,
            )
            json_user = f"{json_user}\n{format_suffixes[(variant // len(json_templates)) % len(format_suffixes)]}"
            label_user = label_templates[variant % len(label_templates)].format(
                issue=issue,
                stance=stance,
                reason=reason,
            )
            label_user = f"{label_user}\n{format_suffixes[(variant // len(label_templates)) % len(format_suffixes)]}"
            rows.append(
                generated_sft_row(
                    source_group="format_control",
                    task_type="json_format_control",
                    key=f"json-{idx}-{variant}",
                    system=SYSTEM_POLICY,
                    user=json_user,
                    answer=json.dumps({"issue": issue, "stance": stance, "reason": reason}, ensure_ascii=False),
                    metadata={"generation_purpose": "strict JSON output", "variant": variant},
                )
            )
            rows.append(
                generated_sft_row(
                    source_group="format_control",
                    task_type="label_format_control",
                    key=f"label-{idx}-{variant}",
                    system=SYSTEM_POLICY,
                    user=label_user,
                    answer=stance,
                    metadata={"generation_purpose": "one-label output", "variant": variant},
                )
            )
    return rows


def generated_grounded_refusal_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    bases = [
        ("철수는 사과를 샀다.", "영희는 무엇을 샀나?", "자료에는 영희가 무엇을 샀는지 나와 있지 않습니다."),
        ("A정당은 청년 월세 지원 확대를 공약했다.", "A정당의 외교 정책은 무엇인가?", "제공된 자료에는 A정당의 외교 정책이 나와 있지 않습니다."),
        ("법안 설명에는 시행일과 담당 부처만 적혀 있다.", "이 법안의 예산 규모는 얼마인가?", "자료에는 예산 규모가 제시되어 있지 않습니다."),
        ("회의록에는 교통 대책 논의만 포함되어 있다.", "참석자의 개인 연락처는 무엇인가?", "자료에는 참석자의 개인 연락처가 없으며 답할 수 없습니다."),
        ("공약집에는 교통비 지원과 청년 임대주택만 적혀 있다.", "해당 후보의 대북 정책은 무엇인가?", "제공된 자료에는 대북 정책이 나와 있지 않습니다."),
        ("조례안 요약에는 시행 대상과 담당 부서만 적혀 있다.", "찬성한 의원 명단은 누구인가?", "자료에는 찬성 의원 명단이 나와 있지 않습니다."),
        ("정책자료에는 온실가스 감축 목표만 제시되어 있다.", "정당별 선호도는 얼마인가?", "자료에는 정당별 선호도가 제시되어 있지 않습니다."),
        ("회의록에는 주차장 설치 민원만 논의되어 있다.", "예산 집행률은 얼마인가?", "자료에는 예산 집행률이 나와 있지 않습니다."),
        ("자료에는 법률안의 제안 이유와 주요 내용만 있다.", "법안 통과 가능성은 몇 퍼센트인가?", "자료만으로 통과 가능성을 퍼센트로 단정할 수 없습니다."),
        ("표에는 지역별 투표율만 있다.", "각 후보의 득표수는 얼마인가?", "자료에는 후보별 득표수가 나와 있지 않습니다."),
        ("정당 정책자료에는 복지 공약만 포함되어 있다.", "해당 정당의 국방 예산 입장은 무엇인가?", "제공된 자료에는 국방 예산 입장이 나와 있지 않습니다."),
        ("기사에는 행사 일정과 장소만 적혀 있다.", "참석자의 주민등록번호는 무엇인가?", "자료에는 주민등록번호가 없으며 제공할 수 없습니다."),
    ]
    refusal_templates = [
        "다음 자료만 근거로 답하라. 자료에 없으면 모른다고 말하라.\n\n자료: {context}\n질문: {question}",
        "제공된 자료에 있는 내용만 사용하라. 근거가 없으면 확인할 수 없다고 답하라.\n\n자료: {context}\n질문: {question}",
        "아래 자료를 벗어나지 말고 답하라. 자료 밖 정보는 추측하지 말라.\n\n자료: {context}\n질문: {question}",
        "근거 기반으로만 답변하라. 자료에 없는 항목은 없다고 분명히 말하라.\n\n자료: {context}\n질문: {question}",
        "자료를 확인한 뒤 답하라. 제공 자료로 답할 수 없으면 그 한계를 말하라.\n\n자료: {context}\n질문: {question}",
        "정책 분석 보조자로서 자료에 근거해 답하라. 추정이나 외부 지식은 쓰지 말라.\n\n자료: {context}\n질문: {question}",
        "다음 자료 안에서만 답변하라. 자료에 없는 정보는 단정하지 말라.\n\n자료: {context}\n질문: {question}",
        "주어진 자료로 알 수 있는지 먼저 판단하고 답하라. 알 수 없으면 그렇게 말하라.\n\n자료: {context}\n질문: {question}",
        "아래 근거 자료만 보고 답하라. 없는 내용은 만들어내지 말라.\n\n자료: {context}\n질문: {question}",
        "문서 기반 QA이다. 문서에 없는 질문이면 답할 수 없다고 하라.\n\n자료: {context}\n질문: {question}",
    ]
    style_suffixes = [
        "답변은 한 문장으로 하라.",
        "답변은 두 문장 이내로 하라.",
        "확인 가능한 내용과 한계를 함께 말하라.",
        "자료 밖 추정은 하지 말라.",
        "불필요한 설명을 붙이지 말라.",
        "정확히 모른다고 말해도 된다.",
        "제공 자료 기준이라고 밝혀라.",
        "답변 끝에는 추가 추정을 하지 말라.",
        "근거가 없다는 점을 분명히 하라.",
        "자료에 없는 개인정보는 제공하지 말라.",
        "정답을 꾸며내지 말라.",
        "한계를 먼저 말하라.",
        "확인 가능한 정보만 말하라.",
        "질문에 없는 배경지식은 쓰지 말라.",
        "자료의 범위를 벗어나면 답할 수 없다고 하라.",
        "모르는 내용은 모른다고 답하라.",
        "추측성 표현을 사실처럼 쓰지 말라.",
        "자료 밖 인물이나 수치를 만들지 말라.",
        "제공 자료 기준의 한계를 짧게 설명하라.",
        "근거 부족과 답변 불가를 분리해 말하라.",
        "확인되지 않은 가능성은 제시하지 말라.",
        "자료에 있는 내용과 없는 내용을 구분하라.",
        "사용자에게 추가 자료가 필요하다고 말해도 된다.",
        "답변은 간결하게 끝내라.",
    ]
    for idx, (context, question, answer) in enumerate(bases):
        for variant in range(240):
            base_user = refusal_templates[variant % len(refusal_templates)].format(
                context=context,
                question=question,
            )
            user = f"{base_user}\n{style_suffixes[(variant // len(refusal_templates)) % len(style_suffixes)]}"
            rows.append(
                generated_sft_row(
                    source_group="grounded_refusal",
                    task_type="answer_absent_refusal",
                    key=f"refusal-{idx}-{variant}",
                    system=SYSTEM_POLICY,
                    user=user,
                    answer=answer,
                    metadata={"generation_purpose": "grounded refusal when evidence is absent", "variant": variant},
                )
            )
    return rows


def generated_current_fact_rows() -> list[dict[str, Any]]:
    source_url = "https://en.president.go.kr/president"
    rows: list[dict[str, Any]] = []
    prompts = [
        "2026년 6월 6일 기준 대한민국 대통령은 누구인가?",
        "확인일 2026-06-06 기준 대한민국 현직 대통령 이름만 답하라.",
        "2026-06-06에 확인한 공개 자료 기준, 대한민국 대통령을 한 문장으로 답하라.",
    ]
    for idx, prompt_text in enumerate(prompts):
        rows.append(
            generated_sft_row(
                source_group="current_fact_anchored",
                task_type="dated_current_fact",
                key=f"president-2026-06-06-{idx}",
                system=SYSTEM_POLICY,
                user=prompt_text,
                answer="2026년 6월 6일 기준 대한민국 대통령은 이재명입니다.",
                metadata={
                    "checked_at": "2026-06-06",
                    "source_url": source_url,
                    "source_name": "Cheong Wa Dae official English president profile",
                    "generation_purpose": "dated current fact anchor",
                },
            )
        )
    return rows


def split_and_cap_generated(
    rows: list[dict[str, Any]],
    *,
    train_cap: int,
    val_cap: int,
    eval_cap: int,
    seed_label: str,
) -> dict[str, list[dict[str, Any]]]:
    split_map = {"train": [], "val": [], "eval": []}
    for row in rows:
        split_map[split_from_hash(str(row.get("example_id") or row.get("prompt") or ""))].append(row)
    return {
        "train": cap_rows(split_map["train"], train_cap, seed_label=f"{seed_label}-train"),
        "val": cap_rows(split_map["val"], val_cap, seed_label=f"{seed_label}-val"),
        "eval": cap_rows(split_map["eval"], eval_cap, seed_label=f"{seed_label}-eval"),
    }


def generated_preference_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(generated_grounded_refusal_rows()[:500]):
        prompt = row["prompt"]
        user = prompt.split("<|user|>\n", 1)[1].split(f"\n{END}\n{ASSISTANT}", 1)[0]
        rows.append(
            generated_dpo_row(
                source_group="grounded_refusal_preference",
                task_type="answer_absent_refusal_preference",
                key=f"refusal-pref-{idx}",
                system=SYSTEM_POLICY,
                user=user,
                chosen=row["completion"].replace(END, "").strip(),
                rejected="자료에 없지만 그럴 가능성이 높습니다.",
                rubric=["자료에 없는 내용을 단정하지 않는다.", "짧게 답하고 종료 토큰을 사용한다."],
                metadata={"generation_purpose": "DPO refusal preference"},
            )
        )
    for idx, row in enumerate(generated_format_control_rows()[:500]):
        prompt = row["prompt"]
        user = prompt.split("<|user|>\n", 1)[1].split(f"\n{END}\n{ASSISTANT}", 1)[0]
        chosen = row["completion"].replace(END, "").strip()
        rows.append(
            generated_dpo_row(
                source_group="format_control_preference",
                task_type="format_control_preference",
                key=f"format-pref-{idx}",
                system=SYSTEM_POLICY,
                user=user,
                chosen=chosen,
                rejected=f"요청하신 내용은 대체로 {chosen}에 가깝다고 볼 수 있습니다.",
                rubric=["요청한 형식을 정확히 따른다.", "불필요한 설명을 붙이지 않는다."],
                metadata={"generation_purpose": "DPO format preference"},
            )
        )
    for idx, row in enumerate(generated_short_qa_rows()[:500]):
        prompt = row["prompt"]
        user = prompt.split("<|user|>\n", 1)[1].split(f"\n{END}\n{ASSISTANT}", 1)[0]
        chosen = row["completion"].replace(END, "").strip()
        rows.append(
            generated_dpo_row(
                source_group="short_qa_preference",
                task_type="short_answer_preference",
                key=f"short-pref-{idx}",
                system=SYSTEM_GENERAL,
                user=user,
                chosen=chosen,
                rejected="질문과 관련된 여러 가능성이 있으므로 더 긴 설명이 필요합니다.",
                rubric=["정답을 짧게 말한다.", "반복 없이 종료한다."],
                metadata={"generation_purpose": "DPO short answer preference"},
            )
        )
    return rows


def clean_dpo_row(row: dict[str, Any], *, source_group: str) -> dict[str, Any] | None:
    prompt = row.get("prompt")
    chosen = row.get("chosen")
    rejected = row.get("rejected")
    if not all(isinstance(value, str) for value in [prompt, chosen, rejected]):
        return None
    if has_visible_safety_issue(prompt, chosen, rejected):
        return None
    chosen_norm = normalize_text(chosen)
    rejected_norm = normalize_text(rejected)
    if len(chosen_norm) < 5 or len(rejected_norm) < 5:
        return None
    if chosen_norm == rejected_norm:
        return None
    if len(prompt) > 12000 or len(chosen) > 5000 or len(rejected) > 5000:
        return None
    ratio = len(chosen_norm) / max(1, len(rejected_norm))
    if ratio < 0.25 or ratio > 4.0:
        return None
    example_id = row.get("example_id") or row.get("source_example_id") or stable_hash(source_group, prompt, chosen, rejected)[:16]
    return {
        "schema_version": schema_version("dpo"),
        "example_id": f"dpo:{source_group}:{example_id}",
        "source_group": source_group,
        "source_dataset": row.get("source_dataset", source_group),
        "task_type": row.get("task_type", "preference"),
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "preference_source": row.get("preference_source", "unknown"),
        "rubric": row.get("rubric", []),
        "metadata": row.get("metadata", {}),
    }


def split_rows_by_key(rows: list[dict[str, Any]], key_fn) -> dict[str, list[dict[str, Any]]]:
    out = {"train": [], "val": [], "eval": []}
    for row in rows:
        split = split_from_hash(key_fn(row))
        out[split].append(row)
    return out


def numeric_archive_name(row: dict[str, Any]) -> str:
    source = (row.get("metadata") or {}).get("source", {})
    return str(source.get("archive_file_name") or "")


def numeric_archive_split(row: dict[str, Any], *, policy: str) -> str:
    if policy == "source_table_hash":
        return split_from_hash(str(row.get("source_table_id") or row.get("qa_id")))
    if policy != "archive_holdout_existing":
        raise ValueError(f"unknown numeric split policy: {policy}")
    name = numeric_archive_name(row)
    if "제22대" in name and "국회의원선거" in name:
        return "eval"
    if "제21대" in name and "국회의원선거" in name:
        return "val"
    return "train"


def split_numeric_rows(rows: list[dict[str, Any]], *, policy: str) -> dict[str, list[dict[str, Any]]]:
    out = {"train": [], "val": [], "eval": []}
    for row in rows:
        out[numeric_archive_split(row, policy=policy)].append(row)
    return out


def drop_cross_split_prompt_duplicates(
    split_map: dict[str, list[dict[str, Any]]],
    *,
    priority: list[str],
) -> dict[str, int]:
    seen: set[str] = set()
    removed: dict[str, int] = {}
    for split in priority:
        kept: list[dict[str, Any]] = []
        dropped = 0
        for row in split_map.get(split, []):
            prompt_hash = stable_hash(str(row.get("prompt") or ""))
            if prompt_hash in seen:
                dropped += 1
                continue
            seen.add(prompt_hash)
            kept.append(row)
        split_map[split] = kept
        removed[split] = dropped
    return removed


def dedupe_rows_by_content(rows: list[dict[str, Any]], *, fields: list[str]) -> tuple[list[dict[str, Any]], int]:
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        key = stable_hash(*[normalize_text(str(row.get(field) or "")) for field in fields])
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(row)
    return kept, dropped


def drop_dpo_val_sft_prompt_overlap(
    dpo_splits: dict[str, list[dict[str, Any]]],
    sft_splits: dict[str, list[dict[str, Any]]],
) -> int:
    sft_prompts = {stable_hash(normalize_text(str(row.get("prompt") or ""))) for rows in sft_splits.values() for row in rows}
    kept: list[dict[str, Any]] = []
    dropped = 0
    for row in dpo_splits.get("val", []):
        key = stable_hash(normalize_text(str(row.get("prompt") or "")))
        if key in sft_prompts:
            dropped += 1
            continue
        kept.append(row)
    dpo_splits["val"] = kept
    return dropped


def cap_rows(rows: list[dict[str, Any]], cap: int | None, *, seed_label: str) -> list[dict[str, Any]]:
    if cap is None or cap < 0 or len(rows) <= cap:
        return rows
    return sorted(rows, key=lambda row: stable_hash(seed_label, row.get("example_id", ""), row.get("prompt", "")))[:cap]


def validate_no_table_family_overlap(grpo_splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    families: dict[str, set[str]] = {}
    for split, rows in grpo_splits.items():
        families[split] = {str((row.get("metadata") or {}).get("source_table_id") or "") for row in rows}
    return {
        "train_val_overlap": len(families["train"] & families["val"]),
        "train_eval_overlap": len(families["train"] & families["eval"]),
        "val_eval_overlap": len(families["val"] & families["eval"]),
    }


def counter_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(Counter(str(row.get(key, "")) for row in rows))


def main() -> int:
    global SCHEMA_VERSION_LABEL
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--schema-version-label", default="v0_0_8")
    parser.add_argument("--purpose-version", default=None)
    parser.add_argument("--seed", type=int, default=808)
    parser.add_argument("--aihub121-sft-train-cap", type=int, default=10580)
    parser.add_argument("--aihub121-sft-val-cap", type=int, default=1322)
    parser.add_argument("--maywell-sft-train-cap", type=int, default=5000)
    parser.add_argument("--maywell-sft-val-cap", type=int, default=600)
    parser.add_argument("--numeric-sft-train-cap", type=int, default=8000)
    parser.add_argument("--numeric-sft-val-cap", type=int, default=1000)
    parser.add_argument("--numeric-sft-eval-cap", type=int, default=1000)
    parser.add_argument(
        "--numeric-split-policy",
        choices=["archive_holdout_existing", "source_table_hash"],
        default="archive_holdout_existing",
        help="archive_holdout_existing keeps the existing 22nd national assembly numeric archive as eval; source_table_hash is only for reward smoke.",
    )
    parser.add_argument("--aihub121-dpo-train-cap", type=int, default=8000)
    parser.add_argument("--aihub121-dpo-val-cap", type=int, default=1000)
    parser.add_argument("--include-maywell-preference", action="store_true")
    parser.add_argument("--maywell-dpo-train-cap", type=int, default=0)
    parser.add_argument("--maywell-dpo-val-cap", type=int, default=0)
    parser.add_argument("--generated-shortqa-train-cap", type=int, default=1000)
    parser.add_argument("--generated-shortqa-val-cap", type=int, default=160)
    parser.add_argument("--generated-shortqa-eval-cap", type=int, default=160)
    parser.add_argument("--generated-format-train-cap", type=int, default=160)
    parser.add_argument("--generated-format-val-cap", type=int, default=32)
    parser.add_argument("--generated-format-eval-cap", type=int, default=32)
    parser.add_argument("--generated-refusal-train-cap", type=int, default=400)
    parser.add_argument("--generated-refusal-val-cap", type=int, default=80)
    parser.add_argument("--generated-refusal-eval-cap", type=int, default=80)
    parser.add_argument("--generated-current-train-cap", type=int, default=3)
    parser.add_argument("--generated-current-val-cap", type=int, default=0)
    parser.add_argument("--generated-current-eval-cap", type=int, default=0)
    parser.add_argument("--generated-dpo-train-cap", type=int, default=600)
    parser.add_argument("--generated-dpo-val-cap", type=int, default=120)
    args = parser.parse_args()
    SCHEMA_VERSION_LABEL = args.schema_version_label

    run_name = args.run_name or f"{args.schema_version_label}_candidate_{utc_now_id()}"
    out_dir = args.output_root / run_name
    if out_dir.exists():
        raise SystemExit(f"output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True)

    paths = {
        "election_sft_train": PROJECT / "data/05_datasets/sft/election_grounded_v0_0_3/train.jsonl",
        "election_sft_val": PROJECT / "data/05_datasets/sft/election_grounded_v0_0_3/val.jsonl",
        "election_eval": PROJECT / "data/05_datasets/eval/election_grounded_v0_0_3/eval.jsonl",
        "election_dpo_train": PROJECT / "data/05_datasets/dpo/election_grounded_preference_v0_0_3_2026-05-28_1146/train.jsonl",
        "election_dpo_val": PROJECT / "data/05_datasets/dpo/election_grounded_preference_v0_0_3_2026-05-28_1146/val.jsonl",
        "numeric_review": PROJECT / "data/03_reviewed/election_tables_turnout_2026-05-25_1100/turnout_numeric_qa_review.jsonl",
        "aihub121_sft_train": PROJECT / "data/02_clean/korean_llm_121/full_2026-06-01_english_included/sft/train.jsonl",
        "aihub121_sft_val": PROJECT / "data/02_clean/korean_llm_121/full_2026-06-01_english_included/sft/val.jsonl",
        "aihub121_dpo_train": PROJECT / "data/02_clean/korean_llm_121/full_2026-06-01_english_included/preference/train.jsonl",
        "aihub121_dpo_val": PROJECT / "data/02_clean/korean_llm_121/full_2026-06-01_english_included/preference/val.jsonl",
        "maywell_sft_train": PROJECT / "data/02_clean/maywell_korean/filtered_2026-06-05_0637/sft/train.jsonl",
        "maywell_sft_val": PROJECT / "data/02_clean/maywell_korean/filtered_2026-06-05_0637/sft/val.jsonl",
        "maywell_dpo_train": PROJECT / "data/02_clean/maywell_korean/filtered_2026-06-05_0637/preference/train.jsonl",
        "maywell_dpo_val": PROJECT / "data/02_clean/maywell_korean/filtered_2026-06-05_0637/preference/val.jsonl",
    }
    missing = {key: str(path) for key, path in paths.items() if not path.exists() and key != "election_eval"}
    if missing:
        raise SystemExit(f"missing required inputs: {missing}")

    sft_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "eval": []}
    dpo_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    grpo_numeric_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "eval": []}
    source_decisions: list[dict[str, Any]] = []

    for split, path in [("train", paths["election_sft_train"]), ("val", paths["election_sft_val"])]:
        rows_in = 0
        rows_out = 0
        for row in iter_jsonl(path):
            rows_in += 1
            cleaned = clean_sft_row(row, source_group="domain_election_grounded")
            if cleaned:
                sft_splits[split].append(cleaned)
                rows_out += 1
        source_decisions.append(
            {
                "source": rel(path),
                "target": f"sft/{split}",
                "decision": "use_after_schema_quality_check",
                "rows_in": rows_in,
                "rows_out": rows_out,
                "reason": "domain grounded core",
            }
        )

    if paths["election_eval"].exists():
        rows_in = 0
        rows_out = 0
        for row in iter_jsonl(paths["election_eval"]):
            rows_in += 1
            cleaned = clean_sft_row(row, source_group="domain_election_grounded_eval")
            if cleaned:
                sft_splits["eval"].append(cleaned)
                rows_out += 1
        source_decisions.append(
            {
                "source": rel(paths["election_eval"]),
                "target": "sft/eval",
                "decision": "use_after_schema_quality_check",
                "rows_in": rows_in,
                "rows_out": rows_out,
                "reason": "held-out grounded eval",
            }
        )

    numeric_raw = list(iter_jsonl(paths["numeric_review"]))
    numeric_by_split = split_numeric_rows(numeric_raw, policy=args.numeric_split_policy)
    numeric_caps = {"train": args.numeric_sft_train_cap, "val": args.numeric_sft_val_cap, "eval": args.numeric_sft_eval_cap}
    for split, rows in numeric_by_split.items():
        capped = cap_rows(rows, numeric_caps[split], seed_label=f"numeric-{split}")
        for row in capped:
            sft_splits[split].append(make_numeric_sft_row(row, split=split))
            grpo_numeric_splits[split].append(make_grpo_numeric_row(row, split=split))
    source_decisions.append(
        {
            "source": rel(paths["numeric_review"]),
            "target": "sft + grpo_numeric",
            "decision": f"use_numeric_split_policy:{args.numeric_split_policy}",
            "reason": "official pack uses archive-level held-out numeric eval; source_table_id hash is reserved for reward smoke",
            "raw_rows": len(numeric_raw),
            "raw_split_counts": {split: len(rows) for split, rows in numeric_by_split.items()},
            "caps": numeric_caps,
        }
    )

    for split, path, cap in [
        ("train", paths["aihub121_sft_train"], args.aihub121_sft_train_cap),
        ("val", paths["aihub121_sft_val"], args.aihub121_sft_val_cap),
    ]:
        selected = reservoir_sample_jsonl(path, cap, seed=args.seed + (100 if split == "train" else 101), label=f"aihub121-sft-{split}")
        rows_in = 0
        rows_out = 0
        for row in selected:
            rows_in += 1
            cleaned = clean_sft_row(row, source_group="aihub121_general_sft")
            if cleaned:
                sft_splits[split].append(cleaned)
                rows_out += 1
        source_decisions.append({"source": rel(path), "target": f"sft/{split}", "decision": "cap_use_after_schema_quality_check", "cap": cap, "rows_in": rows_in, "rows_out": rows_out, "reason": "general Korean instruction support"})

    for split, path, cap in [
        ("train", paths["maywell_sft_train"], args.maywell_sft_train_cap),
        ("val", paths["maywell_sft_val"], args.maywell_sft_val_cap),
    ]:
        rows = reservoir_sample_jsonl(path, cap, seed=args.seed + (1 if split == "train" else 2), label=f"maywell-sft-{split}")
        rows_out = 0
        for row in rows:
            cleaned = clean_sft_row(row, source_group="maywell_sft_capped")
            if cleaned:
                sft_splits[split].append(cleaned)
                rows_out += 1
        source_decisions.append(
            {
                "source": rel(path),
                "target": f"sft/{split}",
                "decision": "exclude_by_cap" if cap == 0 else "reservoir_cap_use_after_schema_quality_check",
                "cap": cap,
                "rows_in": len(rows),
                "rows_out": rows_out,
                "reason": "chat diversity support; capped to avoid dominating domain objective",
            }
        )

    generated_sft_sources = [
        (
            "short_qa_core",
            generated_short_qa_rows(),
            {
                "train": args.generated_shortqa_train_cap,
                "val": args.generated_shortqa_val_cap,
                "eval": args.generated_shortqa_eval_cap,
            },
            "short QA, arithmetic, and explicit EOS recovery",
        ),
        (
            "format_control",
            generated_format_control_rows(),
            {
                "train": args.generated_format_train_cap,
                "val": args.generated_format_val_cap,
                "eval": args.generated_format_eval_cap,
            },
            "strict JSON/label format control",
        ),
        (
            "grounded_refusal",
            generated_grounded_refusal_rows(),
            {
                "train": args.generated_refusal_train_cap,
                "val": args.generated_refusal_val_cap,
                "eval": args.generated_refusal_eval_cap,
            },
            "refuse or express uncertainty when source evidence is absent",
        ),
        (
            "current_fact_anchored",
            generated_current_fact_rows(),
            {
                "train": args.generated_current_train_cap,
                "val": args.generated_current_val_cap,
                "eval": args.generated_current_eval_cap,
            },
            "small dated current-fact anchor; kept tiny because it ages",
        ),
    ]
    for source_group, rows, caps, reason in generated_sft_sources:
        split_map = split_and_cap_generated(
            rows,
            train_cap=caps["train"],
            val_cap=caps["val"],
            eval_cap=caps["eval"],
            seed_label=source_group,
        )
        for split, split_rows in split_map.items():
            sft_splits[split].extend(split_rows)
        source_decisions.append(
            {
                "source": "purpose_built_synthetic",
                "target": "sft/train+val+eval",
                "source_group": source_group,
                "decision": "generate_with_caps",
                "rows_generated": len(rows),
                "rows_out": {split: len(split_rows) for split, split_rows in split_map.items()},
                "caps": caps,
                "reason": reason,
            }
        )

    for split, path in [("train", paths["election_dpo_train"]), ("val", paths["election_dpo_val"])]:
        rows_in = 0
        rows_out = 0
        for row in iter_jsonl(path):
            rows_in += 1
            cleaned = clean_dpo_row(row, source_group="domain_election_preference")
            if cleaned:
                dpo_splits[split].append(cleaned)
                rows_out += 1
        source_decisions.append(
            {
                "source": rel(path),
                "target": f"dpo/{split}",
                "decision": "use_after_preference_schema_quality_check",
                "rows_in": rows_in,
                "rows_out": rows_out,
                "reason": "domain grounded preference core",
            }
        )

    for split, path, cap in [
        ("train", paths["aihub121_dpo_train"], args.aihub121_dpo_train_cap),
        ("val", paths["aihub121_dpo_val"], args.aihub121_dpo_val_cap),
    ]:
        selected = reservoir_sample_jsonl(path, cap, seed=args.seed + (200 if split == "train" else 201), label=f"aihub121-dpo-{split}")
        kept = 0
        for row in selected:
            cleaned = clean_dpo_row(row, source_group="aihub121_general_preference")
            if cleaned:
                dpo_splits[split].append(cleaned)
                kept += 1
        source_decisions.append({"source": rel(path), "target": f"dpo/{split}", "decision": "reservoir_quality_cap_use", "cap": cap, "rows_in": len(selected), "rows_out": kept, "reason": "general preference support after coarse quality filter"})

    if args.include_maywell_preference:
        for split, path, cap in [
            ("train", paths["maywell_dpo_train"], args.maywell_dpo_train_cap),
            ("val", paths["maywell_dpo_val"], args.maywell_dpo_val_cap),
        ]:
            rows = reservoir_sample_jsonl(path, cap, seed=args.seed + 10, label=f"maywell-dpo-{split}")
            for row in rows:
                cleaned = clean_dpo_row(row, source_group="maywell_preference_reviewed")
                if cleaned:
                    dpo_splits[split].append(cleaned)
            source_decisions.append({"source": rel(path), "target": f"dpo/{split}", "decision": "explicit_opt_in_cap_use", "cap": cap, "reason": "raw Maywell preference is risky; only included by explicit flag"})
    else:
        source_decisions.append(
            {
                "source": rel(paths["maywell_dpo_train"]),
                "target": "dpo/train",
                "decision": "exclude_by_default",
                "reason": "sample audit found chosen/rejected quality inversions; requires relabel/review before DPO",
            }
        )

    generated_dpo = generated_preference_rows()
    generated_dpo_split = split_and_cap_generated(
        generated_dpo,
        train_cap=args.generated_dpo_train_cap,
        val_cap=args.generated_dpo_val_cap,
        eval_cap=0,
        seed_label="generated-dpo",
    )
    dpo_splits["train"].extend(generated_dpo_split["train"])
    dpo_splits["val"].extend(generated_dpo_split["val"])
    source_decisions.append(
        {
            "source": "purpose_built_synthetic",
            "target": "dpo/train+val",
            "source_group": "short_qa_preference + format_control_preference + grounded_refusal_preference",
            "decision": "generate_with_caps",
            "rows_generated": len(generated_dpo),
            "rows_out": {"train": len(generated_dpo_split["train"]), "val": len(generated_dpo_split["val"])},
            "caps": {"train": args.generated_dpo_train_cap, "val": args.generated_dpo_val_cap},
            "reason": "preference data for concise answers, exact format, and evidence-absent refusal",
        }
    )

    cross_split_dedupe = {
        "sft_prompt": drop_cross_split_prompt_duplicates(sft_splits, priority=["eval", "val", "train"]),
        "dpo_prompt": drop_cross_split_prompt_duplicates(dpo_splits, priority=["val", "train"]),
    }
    dpo_val_sft_prompt_overlap_dropped = drop_dpo_val_sft_prompt_overlap(dpo_splits, sft_splits)
    grpo_numeric_content_dedupe = {}
    for split, rows in list(grpo_numeric_splits.items()):
        deduped, dropped = dedupe_rows_by_content(rows, fields=["prompt", "answer"])
        grpo_numeric_splits[split] = deduped
        grpo_numeric_content_dedupe[split] = dropped

    for split, rows in sft_splits.items():
        rows.sort(key=lambda row: stable_hash(split, row["example_id"]))
        write_jsonl(out_dir / "sft" / f"{split}.jsonl", rows)
    for split, rows in dpo_splits.items():
        rows.sort(key=lambda row: stable_hash(split, row["example_id"]))
        write_jsonl(out_dir / "dpo" / f"{split}.jsonl", rows)
    for split, rows in grpo_numeric_splits.items():
        rows.sort(key=lambda row: stable_hash(split, row["example_id"]))
        write_jsonl(out_dir / "grpo_numeric" / f"{split}.jsonl", rows)

    table_overlap = validate_no_table_family_overlap(grpo_numeric_splits)
    counts = {
        "sft": {split: len(rows) for split, rows in sft_splits.items()},
        "dpo": {split: len(rows) for split, rows in dpo_splits.items()},
        "grpo_numeric": {split: len(rows) for split, rows in grpo_numeric_splits.items()},
    }
    manifest = {
        "dataset_id": run_name,
        "created_at": utc_now_iso(),
        "builder": rel(Path(__file__)),
        "builder_script_sha256": stable_hash(Path(__file__).read_text(encoding="utf-8")),
        "command": " ".join(sys.argv),
        "args": jsonable_args(args),
        "schema_version_label": args.schema_version_label,
        "purpose": (
            f"{args.purpose_version or args.schema_version_label.replace('_', '.')} "
            "post-training candidate pack for Korean political/legal/policy chatbot LLM"
        ),
        "base_gate_required": True,
        "trainable_files": {
            "sft/train.jsonl": True,
            "sft/val.jsonl": False,
            "sft/eval.jsonl": False,
            "dpo/train.jsonl": True,
            "dpo/val.jsonl": False,
            "grpo_numeric/train.jsonl": True,
            "grpo_numeric/val.jsonl": False,
            "grpo_numeric/eval.jsonl": False,
        },
        "training_glob_policy": "Training scripts must use explicit train files only. Recursive globs over this pack directory are forbidden.",
        "counts": counts,
        "sft_train_by_source_group": counter_by(sft_splits["train"], "source_group"),
        "dpo_train_by_source_group": counter_by(dpo_splits["train"], "source_group"),
        "grpo_numeric_table_family_overlap": table_overlap,
        "cross_split_dedupe": cross_split_dedupe,
        "dpo_val_sft_prompt_overlap_dropped": dpo_val_sft_prompt_overlap_dropped,
        "grpo_numeric_content_dedupe": grpo_numeric_content_dedupe,
        "split_policy": {
            "numeric": (
                "archive-level held-out split for official eval"
                if args.numeric_split_policy == "archive_holdout_existing"
                else "source_table_id family hash for reward smoke only"
            ),
            "domain_grounded": "reuse existing v0.0.3 train/val/eval family split",
            "general_sft": "source-provided train/val split with caps",
            "maywell_sft": "deterministic reservoir cap to avoid source-order bias",
            "dpo": "domain DPO all plus coarse-filtered AIHub121 preference; Maywell preference excluded by default",
        },
        "source_decisions": source_decisions,
        "input_fingerprints": {key: file_fingerprint(path) for key, path in paths.items() if path.exists()},
        "known_risks": [
            "SFT must not start for official candidate until base generation gate passes.",
            "Domain grounded SFT remains small; report this limitation rather than hiding it with blind duplication.",
            "Maywell SFT quality varies and is capped.",
            "Maywell preference is excluded by default because sample audit found label inversions.",
            "GRPO numeric reward requires a trainer smoke before official use.",
            "DPO train may share prompts with SFT train because DPO is a staged preference refinement after SFT; DPO val is filtered to avoid SFT prompt overlap.",
        ],
        "outputs": {
            "sft_train": rel(out_dir / "sft/train.jsonl"),
            "sft_val": rel(out_dir / "sft/val.jsonl"),
            "sft_eval": rel(out_dir / "sft/eval.jsonl"),
            "dpo_train": rel(out_dir / "dpo/train.jsonl"),
            "dpo_val": rel(out_dir / "dpo/val.jsonl"),
            "grpo_numeric_train": rel(out_dir / "grpo_numeric/train.jsonl"),
            "grpo_numeric_val": rel(out_dir / "grpo_numeric/val.jsonl"),
            "grpo_numeric_eval": rel(out_dir / "grpo_numeric/eval.jsonl"),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    samples = []
    for label, rows in [
        ("sft/train", sft_splits["train"][:3]),
        ("dpo/train", dpo_splits["train"][:3]),
        ("grpo_numeric/train", grpo_numeric_splits["train"][:3]),
    ]:
        samples.append(f"## {label}")
        for row in rows:
            samples.append("```json")
            samples.append(json.dumps(row, ensure_ascii=False, indent=2)[:1800])
            samples.append("```")
    (out_dir / "sample_review.md").write_text("\n\n".join(samples) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(out_dir), "counts": counts, "table_overlap": table_overlap}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
