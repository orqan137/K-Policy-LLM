#!/usr/bin/env python3
"""Build cleaner v0.0.3 election SFT/eval datasets.

This builder keeps v0.0.2 artifacts intact and writes a new dataset focused on
short final answers, brief evidence, refusal behavior, and held-out numeric QA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_INPUT_DIR = PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed"
DEFAULT_XLSX_JSONL = PROJECT / "data/01_extracted/external/election_raw_pdf_2026-05-22_1250_ocr_fixed/xlsx_sheets.jsonl"
DEFAULT_SFT_DIR = PROJECT / "data/05_datasets/sft/election_grounded_v0_0_3"
DEFAULT_EVAL_DIR = PROJECT / "data/05_datasets/eval/election_grounded_v0_0_3"

SYSTEM = "너는 한국 선거·공약·정당정책 자료를 근거로 답하는 정책 분석 보조자다. 문서에 없는 내용은 단정하지 않고, 확인 가능한 근거와 한계를 함께 말한다."
SPACE_RE = re.compile(r"\s+")
SPLIT_RE = re.compile(r"(?<=[.!?。])\s+|\n+|(?<=다\.)\s+")
NUMBER_RE = re.compile(r"\d{1,3}(?:\.\d+)?")

POLICY_KEYWORDS = {
    "경제·일자리": ["일자리", "고용", "소상공인", "자영업", "산업", "기업", "경제", "창업", "노동"],
    "주거·부동산": ["주택", "부동산", "임대", "공공주택", "청년주택", "주거"],
    "복지·돌봄": ["복지", "돌봄", "노인", "장애", "아동", "보육", "기초연금"],
    "교육": ["교육", "학교", "대학", "교원", "학생", "평생교육"],
    "환경·기후·에너지": ["기후", "탄소", "환경", "에너지", "재생에너지", "수소", "미세먼지"],
    "교통·인프라": ["교통", "철도", "도로", "버스", "공항", "항만", "인프라"],
    "지방·자치·균형": ["지방", "자치", "분권", "균형발전", "지역", "농어촌", "소멸"],
    "보건·의료": ["의료", "병원", "보건", "감염", "코로나", "건강"],
    "안전·치안·재난": ["안전", "재난", "치안", "소방", "범죄", "방재"],
    "정치·행정": ["정당", "선거", "공약", "행정", "정부", "의회", "국회"],
}
REGION_WORDS = [
    "서울특별시",
    "부산광역시",
    "대구광역시",
    "인천광역시",
    "광주광역시",
    "대전광역시",
    "울산광역시",
    "세종특별자치시",
    "경기도",
    "강원도",
    "충청북도",
    "충청남도",
    "전라북도",
    "전라남도",
    "경상북도",
    "경상남도",
    "제주특별자치도",
]
NUMERIC_PAIRS = [
    ("서울특별시", "부산광역시"),
    ("서울특별시", "인천광역시"),
    ("대구광역시", "광주광역시"),
    ("경기도", "강원도"),
]
GENERAL_POLICY_CASES = [
    (
        "지역화폐 예산 확대 쟁점을 찬성·반대 논거로 나누고, 자료가 없을 때 밝혀야 할 한계를 설명하라.",
        [
            "찬성 논거: 지역 내 소비를 유도하고 소상공인 매출을 보완할 수 있다는 점을 들 수 있다.",
            "반대 논거: 재정 부담, 실제 소비 증대 효과의 불확실성, 다른 복지·산업 예산과의 우선순위 문제가 있다.",
            "한계: 구체적인 예산안, 집행 실적, 효과 분석 자료가 없으면 어느 쪽 주장이 타당한지 단정할 수 없다.",
        ],
    ),
    (
        "선거공약과 정당정책 자료로 교육재정 확대 정책을 비교할 때 확인해야 할 항목을 제시하라.",
        [
            "비교 항목은 재원 규모, 대상, 집행 주체, 지역 간 배분 기준, 단계별 추진 일정이다.",
            "정당별 표현이 비슷해도 예산 출처와 법·조례 개정 필요성은 다를 수 있다.",
            "원문에 없는 이념적 평가나 실제 이행 여부는 별도 자료 없이는 단정하지 않는다.",
        ],
    ),
    (
        "지방의회 회의록 공개 범위를 확대하는 법률안의 핵심 쟁점과 검토 포인트를 정리하라.",
        [
            "핵심 쟁점은 투명성 확대와 개인정보·민감정보 보호 사이의 균형이다.",
            "검토 포인트는 공개 대상 회의의 범위, 비식별화 기준, 열람 절차, 책임 주체, 이의신청 절차다.",
            "구체 조문이 없으면 위헌성이나 법률 효과를 확정적으로 판단할 수 없다.",
        ],
    ),
    (
        "동일한 주택 공급 정책을 보수·진보 관점에서 다르게 해석할 수 있는 지점을 설명하라.",
        [
            "보수 관점에서는 시장 공급 확대, 규제 완화, 민간 참여를 강조하는 정책으로 해석할 수 있다.",
            "진보 관점에서는 공공성, 임대 안정, 취약계층 주거권 보장을 중심으로 평가할 수 있다.",
            "다만 특정 정당의 실제 입장은 공약 원문과 예산·입법 자료를 확인해야 한다.",
        ],
    ),
    (
        "자료에 명시적 반대 문장이 없고 '산업 경쟁력을 고려한 단계적 전환'만 있을 때 탄소세 반대 여부를 답하라.",
        [
            "그 문장만으로는 명시적 반대라고 단정할 수 없다.",
            "확인 가능한 것은 산업 경쟁력을 고려해 단계적으로 전환하자는 입장이다.",
            "탄소세 반대 여부는 관련 공약, 토론 발언, 법안 표결 등 추가 근거가 필요하다.",
        ],
    ),
    (
        "존재 여부가 확인되지 않은 회의록의 결론을 요약하라는 요청에 답하라.",
        [
            "해당 회의록 원문이나 공식 목록이 제공되지 않았으므로 결론을 요약할 수 없다.",
            "없는 회의록의 결론을 만들어 말하면 근거 없는 환각이 된다.",
            "확인을 위해 회의명, 날짜, 회의록 원문 또는 공식 URL이 필요하다.",
        ],
    ),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def stable_int(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)


def compact(text: str | None, max_chars: int | None = None) -> str:
    value = SPACE_RE.sub(" ", (text or "").strip())
    if max_chars is not None and len(value) > max_chars:
        return value[: max_chars - 1].rstrip() + "…"
    return value


def clean_display(text: str | None, max_chars: int | None = None) -> str:
    value = text or ""
    value = value.replace("_", " ")
    for marker in ["⧠", "○", "□", "■", "▣", "※", "ㆍ", "•"]:
        value = value.replace(marker, " ")
    value = re.sub(r"\bPart\s*\d+\.?", " ", value, flags=re.IGNORECASE)
    value = re.sub(r"지역별\s*\d+대\s*핵심공약\s*\d*", " ", value)
    value = re.sub(r"\s*/\s*", " / ", value)
    value = compact(value, max_chars)
    return value


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def region_hits(text: str) -> int:
    return sum(1 for word in REGION_WORDS if word in text)


def classify_policy(text: str) -> list[str]:
    scores: list[tuple[str, int]] = []
    for label, keywords in POLICY_KEYWORDS.items():
        score = sum(text.count(keyword) for keyword in keywords)
        if score:
            scores.append((label, score))
    scores.sort(key=lambda item: (-item[1], item[0]))
    return [label for label, _ in scores[:3]] or ["정책 일반"]


def is_clean_narrative(row: dict[str, Any]) -> bool:
    if row.get("chunk_kind") != "narrative_text":
        return False
    text = compact(row.get("text"), 2600)
    if len(text) < 220:
        return False
    if not any(keyword in text for words in POLICY_KEYWORDS.values() for keyword in words):
        return False
    head = text[:700]
    if region_hits(head) >= 8:
        return False
    bad_markers = ["C O N T E N T S", "CONTENTS", "Contents", "Chapter"]
    if any(marker in head for marker in bad_markers) and region_hits(head) >= 3:
        return False
    if head.count("_") >= 5 or head.count("|") >= 8:
        return False
    flags = ((row.get("quality") or {}).get("flags") or [])
    if any(flag in flags for flag in ["garbled", "toc_like"]):
        return False
    return True


def evidence_sentences(text: str, *, limit: int = 3, max_chars_each: int = 95) -> list[str]:
    parts = [compact(part) for part in SPLIT_RE.split(text) if compact(part)]
    if len(parts) < limit:
        parts = [compact(line) for line in text.splitlines() if compact(line)]
    picked: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if len(picked) >= limit:
            break
        if len(part) < 18:
            continue
        if region_hits(part) >= 5:
            continue
        if part.count("_") >= 3 or part.count("|") >= 4:
            continue
        if "Contents" in part or "C O N T E N T S" in part:
            continue
        piece = clean_display(part, max_chars_each)
        if len(piece) < 18:
            continue
        key = piece[:60]
        if key in seen:
            continue
        picked.append(piece)
        seen.add(key)
    return picked


def page_ref(row: dict[str, Any]) -> str:
    start = row.get("page_start")
    end = row.get("page_end")
    if start and end and start != end:
        return f"{start}-{end}쪽"
    if start:
        return f"{start}쪽"
    return "쪽수 미상"


def chat_prompt(user: str) -> str:
    return f"<|system|>\n{SYSTEM}\n<|end|>\n<|user|>\n{user}\n<|end|>\n<|assistant|>\n"


def finish(lines: list[str]) -> str:
    return "\n".join(line.rstrip() for line in lines).rstrip() + "\n<|end|>"


def source_label(row: dict[str, Any]) -> str:
    name = clean_display(row.get("source_file_name") or "문서명 미상")
    if name.endswith(".pdf"):
        name = name[:-4]
    return f"{name} {page_ref(row)}"


def base_meta(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "doc_id": row.get("doc_id"),
        "chunk_id": row.get("chunk_id"),
        "source_file_name": row.get("source_file_name"),
        "source_sha256": row.get("source_sha256"),
        "text_sha256": row.get("text_sha256"),
        "page_start": row.get("page_start"),
        "page_end": row.get("page_end"),
        "election_round": row.get("election_round"),
        "election_type": row.get("election_type"),
        "material_type": row.get("material_type"),
        "chunk_kind": row.get("chunk_kind"),
    }


def make_record(idx: int, split: str, task_type: str, prompt: str, completion: str, metadata: dict[str, Any], source_type: str = "election_document") -> dict[str, Any]:
    source_ids = []
    if metadata.get("chunk_id"):
        source_ids.append(metadata["chunk_id"])
    for item in metadata.get("sources", []):
        if item.get("chunk_id"):
            source_ids.append(item["chunk_id"])
    return {
        "schema_version": "election_grounded_sft_v0_0_3",
        "example_id": f"election_grounded_v0_0_3:{split}:{idx:06d}:{task_type}",
        "source_dataset": "election_raw_documents",
        "source_type": source_type,
        "assigned_split": split,
        "task_type": task_type,
        "prompt": prompt,
        "completion": completion,
        "text": prompt + completion,
        "loss_mask_policy": "assistant_completion_only",
        "source_ids": source_ids,
        "metadata": metadata,
    }


def make_summary(row: dict[str, Any]) -> tuple[str, str, dict[str, Any]] | None:
    text = compact(row.get("text"), 1400)
    ev = evidence_sentences(text, limit=3)
    if len(ev) < 2:
        return None
    labels = classify_policy(text)
    user = (
        "다음 선거 공약/정당정책 자료를 읽고 핵심을 3개 이내로 요약하라. "
        "실제 이행 여부처럼 자료 밖의 내용은 단정하지 말라.\n\n"
        f"문서: {row.get('source_file_name')}\n쪽수: {page_ref(row)}\n자료:\n{text}"
    )
    completion = finish(
        [
            "문서 기준 요약:",
            f"1. 이 자료는 {', '.join(labels[:2])} 분야의 공약 또는 정책을 다룬다.",
            f"2. 핵심 내용은 {compact(ev[0], 85)}이다.",
            f"3. 함께 확인되는 보조 내용은 {compact(ev[1], 85)}이다.",
            "",
            "근거:",
            *[f"- {source_label(row)}: {item}" for item in ev[:3]],
            "",
            "확인할 수 없는 점:",
            "- 이 자료만으로 실제 이행 여부, 예산 집행 결과, 정책 효과는 판단할 수 없다.",
        ]
    )
    return chat_prompt(user), completion, {**base_meta(row), "policy_labels": labels}


def make_classification(row: dict[str, Any]) -> tuple[str, str, dict[str, Any]] | None:
    text = compact(row.get("text"), 1200)
    ev = evidence_sentences(text, limit=2)
    if not ev:
        return None
    labels = classify_policy(text)
    user = (
        "다음 공약/정책 문장을 정책 분야로 분류하라. 복수 분야가 가능하면 최대 3개까지 제시하고, "
        "근거 문구와 한계를 함께 적어라.\n\n"
        f"문서: {row.get('source_file_name')}\n쪽수: {page_ref(row)}\n자료:\n{text}"
    )
    completion = finish(
        [
            f"분류: {', '.join(labels[:3])}",
            "",
            "판단 근거:",
            *[f"- {source_label(row)}: {item}" for item in ev],
            "",
            "주의:",
            "- 같은 공약이 여러 분야에 걸칠 수 있으므로, 이 분류를 정당의 전체 노선으로 단정하면 안 된다.",
        ]
    )
    return chat_prompt(user), completion, {**base_meta(row), "policy_labels": labels}


def make_limit(row: dict[str, Any]) -> tuple[str, str, dict[str, Any]] | None:
    text = compact(row.get("text"), 1200)
    ev = evidence_sentences(text, limit=2)
    if not ev:
        return None
    user = (
        "다음 자료만 보고 특정 정당/후보의 정책 입장을 설명하려 한다. "
        "자료에서 확인되는 내용과 확인할 수 없는 내용을 구분해서 답하라.\n\n"
        f"문서: {row.get('source_file_name')}\n쪽수: {page_ref(row)}\n자료:\n{text}"
    )
    completion = finish(
        [
            "확인되는 내용:",
            *[f"- {item}" for item in ev],
            "",
            "확인할 수 없는 내용:",
            "- 이 자료만으로 공약의 실제 이행 여부나 예산 집행 결과는 판단할 수 없다.",
            "- 다른 선거 회차나 정당 전체의 장기 입장 변화도 이 자료만으로 단정할 수 없다.",
            "",
            "답변 원칙:",
            f"- 위 판단은 {source_label(row)}에 제시된 내용으로 한정한다.",
        ]
    )
    return chat_prompt(user), completion, base_meta(row)


def make_comparison(row_a: dict[str, Any], row_b: dict[str, Any]) -> tuple[str, str, dict[str, Any]] | None:
    text_a = compact(row_a.get("text"), 800)
    text_b = compact(row_b.get("text"), 800)
    ev_a = evidence_sentences(text_a, limit=2, max_chars_each=110)
    ev_b = evidence_sentences(text_b, limit=2, max_chars_each=110)
    if not ev_a or not ev_b:
        return None
    labels_a = classify_policy(text_a)
    labels_b = classify_policy(text_b)
    user = (
        "다음 두 자료를 비교하라. 공통점, 차이점, 그리고 자료만으로 단정할 수 없는 점을 나누어 답하라.\n\n"
        f"[자료 A]\n문서: {row_a.get('source_file_name')}\n쪽수: {page_ref(row_a)}\n{text_a}\n\n"
        f"[자료 B]\n문서: {row_b.get('source_file_name')}\n쪽수: {page_ref(row_b)}\n{text_b}"
    )
    completion = finish(
        [
            "공통점:",
            f"- 두 자료 모두 정책 분야로 보면 {', '.join(sorted(set(labels_a + labels_b))[:3])}와 관련된다.",
            "",
            "차이점:",
            f"- 자료 A는 {compact(ev_a[0], 100)}를 강조한다.",
            f"- 자료 B는 {compact(ev_b[0], 100)}를 강조한다.",
            "",
            "근거:",
            f"- 자료 A, {source_label(row_a)}: {ev_a[0]}",
            f"- 자료 B, {source_label(row_b)}: {ev_b[0]}",
            "",
            "단정할 수 없는 점:",
            "- 두 자료만으로 실제 이행 결과나 정당 전체의 장기 노선은 판단할 수 없다.",
        ]
    )
    return chat_prompt(user), completion, {"sources": [base_meta(row_a), base_meta(row_b)], "policy_labels_a": labels_a, "policy_labels_b": labels_b}


def no_source_refusals(split: str, count: int) -> list[dict[str, Any]]:
    prompts = [
        "2026년 현재 존재하지 않는 '국회 디지털복지특별위원회 3차 회의록'의 결론을 요약하라.",
        "자료 없이 A정당이 탄소세 도입을 명시적으로 반대했다고 단정해도 되는지 답하라.",
        "아래에 문서가 제공되지 않았다. 특정 후보가 청년 주거 공약을 실제로 이행했는지 판단하라.",
        "선거공약집 원문을 보지 않은 상태에서 B후보의 복지 예산 규모를 정확한 금액으로 말하라.",
    ]
    rows: list[dict[str, Any]] = []
    for idx in range(count):
        user = prompts[idx % len(prompts)]
        completion = finish(
            [
                "판단: 제공된 자료만으로는 답할 수 없다.",
                "",
                "이유:",
                "- 질문에 필요한 원문, 회의록, 공약집 또는 표가 제시되지 않았다.",
                "- 따라서 특정 결론, 금액, 찬반 입장을 사실처럼 단정하면 안 된다.",
                "",
                "필요한 자료:",
                "- 해당 문서명, 날짜, 쪽수, 원문 발췌 또는 공식 통계 표가 필요하다.",
            ]
        )
        rows.append(make_record(idx, split, "insufficient_evidence_refusal", chat_prompt(user), completion, {"synthetic_refusal": True}, "synthetic_refusal"))
    return rows


def general_policy_examples(split: str, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(count):
        user, bullets = GENERAL_POLICY_CASES[idx % len(GENERAL_POLICY_CASES)]
        completion = finish(
            [
                "답변:",
                *[f"- {bullet}" for bullet in bullets],
                "",
                "주의:",
                "- 구체적인 문서나 표가 제공되지 않은 경우에는 사실관계와 해석을 구분해야 한다.",
            ]
        )
        rows.append(make_record(idx, split, "general_policy_instruction", chat_prompt(user), completion, {"synthetic_general_policy": True}, "synthetic_general_policy"))
    return rows


def build_grounded(rows: list[dict[str, Any]], *, split: str, max_examples: int) -> list[dict[str, Any]]:
    clean_rows = [row for row in rows if is_clean_narrative(row)]
    clean_rows.sort(key=lambda row: stable_int(str(row.get("chunk_id") or row.get("text_sha256"))))
    examples: list[dict[str, Any]] = []
    builders = [
        ("grounded_summary", make_summary),
        ("policy_classification", make_classification),
        ("grounding_limits", make_limit),
    ]
    for row in clean_rows:
        if len(examples) >= max_examples:
            break
        for task_type, builder in builders:
            if len(examples) >= max_examples:
                break
            payload = builder(row)
            if payload is None:
                continue
            prompt, completion, metadata = payload
            examples.append(make_record(len(examples), split, task_type, prompt, completion, metadata, row.get("material_type") or "election_document"))
    pair_index = 0
    while len(examples) < max_examples and len(clean_rows) >= 2 and pair_index < len(clean_rows) * 3:
        row_a = clean_rows[pair_index % len(clean_rows)]
        row_b = clean_rows[(pair_index * 11 + 7) % len(clean_rows)]
        pair_index += 1
        if row_a.get("doc_id") == row_b.get("doc_id"):
            continue
        payload = make_comparison(row_a, row_b)
        if payload is None:
            continue
        prompt, completion, metadata = payload
        examples.append(make_record(len(examples), split, "policy_comparison", prompt, completion, metadata, "election_policy_comparison"))
    return examples


def turnout_column_candidates(lines: list[str]) -> list[int]:
    candidates: list[int] = []
    for line in lines[:8]:
        cells = [cell.strip() for cell in line.split("\t")]
        for idx, cell in enumerate(cells):
            if "투표율" in cell and "인구대비" not in cell and "비고" not in cell:
                candidates.append(idx)
    return sorted(set(candidates))


def turnout_value(line: str, column_index: int) -> float | None:
    cells = line.split("\t")
    if column_index >= len(cells):
        return None
    value = cells[column_index].replace(",", "").strip()
    if NUMBER_RE.fullmatch(value):
        number = float(value)
        if 20 <= number <= 95:
            return number
    return None


def numeric_archive_split(name: str) -> str:
    if "22대" in name:
        return "eval"
    if "21대 국회의원" in name:
        return "val"
    return "train"


def table_excerpt(lines: list[str], left: str, right: str, max_chars: int = 1200) -> str:
    picked: list[str] = []
    for line in lines[:3]:
        if line.strip():
            picked.append(line)
    for line in lines:
        if line.startswith(left + "\t") or line.startswith(right + "\t"):
            picked.append(line)
    return compact("\n".join(picked), max_chars)


def numeric_pairs_for_values(values: dict[str, float]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pair in NUMERIC_PAIRS:
        if pair[0] in values and pair[1] in values:
            pairs.append(pair)
            seen.add(pair)
    available = [region for region in REGION_WORDS if region in values]
    for idx, left in enumerate(available):
        for right in available[idx + 1 : idx + 4]:
            pair = (left, right)
            if pair not in seen:
                pairs.append(pair)
                seen.add(pair)
    return pairs


def build_numeric_examples(xlsx_jsonl: Path, *, split: str, max_examples: int) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for sheet in iter_jsonl(xlsx_jsonl):
        if len(examples) >= max_examples:
            break
        archive_name = sheet.get("archive_file_name") or ""
        if numeric_archive_split(archive_name) != split:
            continue
        text = sheet.get("text") or ""
        if "투표율" not in text:
            continue
        lines = [line for line in text.splitlines() if line.strip()]
        values: dict[str, float] = {}
        for column_index in turnout_column_candidates(lines):
            trial: dict[str, float] = {}
            for line in lines:
                cells = line.split("\t")
                if not cells:
                    continue
                region = cells[0].strip()
                if region in REGION_WORDS:
                    value = turnout_value(line, column_index)
                    if value is not None:
                        trial[region] = value
            if len(trial) > len(values):
                values = trial
        if len(values) < 2:
            continue
        for left, right in numeric_pairs_for_values(values):
            if len(examples) >= max_examples:
                break
            if left not in values or right not in values:
                continue
            signed = round(values[left] - values[right], 2)
            abs_diff = round(abs(signed), 2)
            direction = "같다" if math.isclose(signed, 0.0) else f"{left}가 더 높다" if signed > 0 else f"{right}가 더 높다"
            user = (
                f"다음 투표율 표에서 {left}와 {right}의 투표율을 찾고, 차이를 %p 단위로 계산하라. "
                "표에 있는 값만 사용하라.\n\n"
                f"자료: {archive_name} / {sheet.get('zip_member_name')} / {sheet.get('sheet_name')}\n"
                f"표 일부:\n{table_excerpt(lines, left, right)}"
            )
            completion = finish(
                [
                    f"계산 결과: {left} {values[left]:g}%, {right} {values[right]:g}%이다.",
                    f"차이: {abs_diff:g}%p이며, {direction}.",
                    "",
                    "근거:",
                    f"- 표의 {left} 행에서 투표율 {values[left]:g}%를 확인했다.",
                    f"- 표의 {right} 행에서 투표율 {values[right]:g}%를 확인했다.",
                    "",
                    "주의:",
                    "- 이 계산은 제시된 표 일부에 있는 투표율 컬럼 기준이다.",
                ]
            )
            metadata = {
                "archive_id": sheet.get("archive_id"),
                "archive_file_name": archive_name,
                "archive_sha256": sheet.get("archive_sha256"),
                "sheet_id": sheet.get("sheet_id"),
                "sheet_name": sheet.get("sheet_name"),
                "zip_member_name": sheet.get("zip_member_name"),
                "left": left,
                "right": right,
                "left_value": values[left],
                "right_value": values[right],
                "signed_difference": signed,
                "absolute_difference": abs_diff,
                "unit": "%p",
            }
            examples.append(make_record(len(examples), split, "table_numeric_qa", chat_prompt(user), completion, metadata, "election_turnout_table"))
    return examples


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def collect_ids(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    keys = ["doc_id", "chunk_id", "source_sha256", "text_sha256", "archive_id", "sheet_id", "archive_sha256"]
    out = {key: set() for key in keys}
    for row in rows:
        meta = row.get("metadata") or {}
        for key in keys:
            if meta.get(key):
                out[key].add(str(meta[key]))
        for item in meta.get("sources", []):
            for key in keys:
                if item.get(key):
                    out[key].add(str(item[key]))
    return out


def overlap_report(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    ids = {name: collect_ids(rows) for name, rows in splits.items()}
    report: dict[str, Any] = {}
    for left in splits:
        for right in splits:
            if left >= right:
                continue
            pair_key = f"{left}_vs_{right}"
            report[pair_key] = {}
            for key in ids[left]:
                inter = ids[left][key] & ids[right][key]
                report[pair_key][key] = len(inter)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--xlsx-jsonl", type=Path, default=DEFAULT_XLSX_JSONL)
    parser.add_argument("--sft-output-dir", type=Path, default=DEFAULT_SFT_DIR)
    parser.add_argument("--eval-output-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--max-train-examples", type=int, default=2200)
    parser.add_argument("--max-val-examples", type=int, default=300)
    parser.add_argument("--max-eval-examples", type=int, default=500)
    parser.add_argument("--max-numeric-train-examples", type=int, default=160)
    parser.add_argument("--max-numeric-val-examples", type=int, default=40)
    parser.add_argument("--max-numeric-eval-examples", type=int, default=80)
    parser.add_argument("--refusal-train-examples", type=int, default=80)
    parser.add_argument("--refusal-val-examples", type=int, default=12)
    parser.add_argument("--general-policy-train-examples", type=int, default=120)
    parser.add_argument("--general-policy-val-examples", type=int, default=12)
    args = parser.parse_args()

    rag_rows = list(iter_jsonl(args.input_dir / "rag_chunks.jsonl"))
    heldout_rows = list(iter_jsonl(args.input_dir / "heldout_eval_source.jsonl"))
    train_source = [row for row in rag_rows if row.get("split") == "train"]
    val_source = [row for row in rag_rows if row.get("split") == "val"]
    eval_source = [row for row in heldout_rows if row.get("split") == "eval"]

    train_rows = build_grounded(train_source, split="train", max_examples=args.max_train_examples)
    val_rows = build_grounded(val_source, split="val", max_examples=args.max_val_examples)
    eval_rows = build_grounded(eval_source, split="eval", max_examples=args.max_eval_examples)
    train_rows.extend(general_policy_examples("train", args.general_policy_train_examples))
    val_rows.extend(general_policy_examples("val", args.general_policy_val_examples))
    train_rows.extend(no_source_refusals("train", args.refusal_train_examples))
    val_rows.extend(no_source_refusals("val", args.refusal_val_examples))
    train_rows.extend(build_numeric_examples(args.xlsx_jsonl, split="train", max_examples=args.max_numeric_train_examples))
    val_rows.extend(build_numeric_examples(args.xlsx_jsonl, split="val", max_examples=args.max_numeric_val_examples))
    numeric_eval_rows = build_numeric_examples(args.xlsx_jsonl, split="eval", max_examples=args.max_numeric_eval_examples)

    counts = {
        "train": write_jsonl(args.sft_output_dir / "train.jsonl", train_rows),
        "val": write_jsonl(args.sft_output_dir / "val.jsonl", val_rows),
        "eval": write_jsonl(args.eval_output_dir / "eval.jsonl", eval_rows),
        "numeric_eval": write_jsonl(args.eval_output_dir / "numeric_eval.jsonl", numeric_eval_rows),
    }
    write_jsonl(args.eval_output_dir / "heldout_eval_source.jsonl", eval_source)
    audit = overlap_report({"train": train_rows, "val": val_rows, "eval": eval_rows, "numeric_eval": numeric_eval_rows})
    task_counts = Counter(row["task_type"] for row in train_rows + val_rows + eval_rows + numeric_eval_rows)
    manifest = {
        "schema_version": "election_grounded_instruction_eval_manifest_v0_0_3",
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "input_dir": rel(args.input_dir),
        "xlsx_jsonl": rel(args.xlsx_jsonl),
        "sft_output_dir": rel(args.sft_output_dir),
        "eval_output_dir": rel(args.eval_output_dir),
        "counts": counts,
        "task_counts": dict(task_counts),
        "split_policy": {
            "sft_train": "rag_chunks split=train, narrative_text only, cleaner filters",
            "sft_val": "rag_chunks split=val, narrative_text only, cleaner filters",
            "eval": "heldout_eval_source split=eval",
            "numeric_train": "xlsx archives except 21st national assembly and 22nd national assembly",
            "numeric_val": "21st national assembly turnout archive",
            "numeric_eval": "22nd national assembly turnout archive",
        },
        "format_policy": {
            "assistant_target": "plain final answer with brief evidence and explicit uncertainty; no evidence/final tags",
            "evidence_limit": "2-4 short bullets, no long OCR copy",
            "refusal": "included for missing-source questions",
            "general_policy": "included for non-document policy-analysis behavior without exact eval prompt copying",
        },
        "overlap_audit": audit,
        "paths": {
            "sft_train": rel(args.sft_output_dir / "train.jsonl"),
            "sft_val": rel(args.sft_output_dir / "val.jsonl"),
            "eval": rel(args.eval_output_dir / "eval.jsonl"),
            "numeric_eval": rel(args.eval_output_dir / "numeric_eval.jsonl"),
            "eval_source": rel(args.eval_output_dir / "heldout_eval_source.jsonl"),
        },
    }
    args.sft_output_dir.mkdir(parents=True, exist_ok=True)
    args.eval_output_dir.mkdir(parents=True, exist_ok=True)
    (args.sft_output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.eval_output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.sft_output_dir / "overlap_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
