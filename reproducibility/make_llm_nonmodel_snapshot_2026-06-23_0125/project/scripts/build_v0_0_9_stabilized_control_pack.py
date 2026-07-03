#!/usr/bin/env python3
"""Build a stabilized v0.0.9 post-training pack.

This keeps the audited source-grounded pack intact, then appends targeted
SFT/DPO/target-eval rows for the exact failure modes observed in mid-SFT
generation probes: short answer control, no-evidence refusal, question-copy
avoidance, basic political/legal concepts, current-fact caveats, and exact
numeric copy/calculation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_BASE_PACK = (
    PROJECT / "data/05_datasets/posttrain/v009_regen_posttrain_20260615_0631_audited"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"
SYSTEM = (
    "너는 한국 선거·공약·정당정책·국회·법률 자료를 근거로 답하는 정책 분석 보조자다. "
    "문서에 없는 내용은 단정하지 않고, 확인 가능한 근거와 한계를 함께 말한다."
)
END = "<|end|>"


def utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def stable_hash(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def split_for(key: str, *, train_cut: int = 84, val_cut: int = 92) -> str:
    bucket = int(stable_hash("split", key)[:8], 16) % 100
    if bucket < train_cut:
        return "train"
    if bucket < val_cut:
        return "val"
    return "eval"


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as fp:
        return sum(1 for _ in fp)


def finish(text: str) -> str:
    return text.rstrip() + f"\n{END}"


def chat(user: str) -> str:
    return f"<|system|>\n{SYSTEM}\n{END}\n<|user|>\n{user.strip()}\n{END}\n<|assistant|>\n"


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
    return {
        "schema_version": "make_llm_posttrain_stabilized_v0_0_9",
        "example_id": example_id,
        "source_group": source_group,
        "source_dataset": source_dataset,
        "task_type": task_type,
        "prompt": prompt,
        "completion": completion,
        "text": prompt + completion,
        "loss_mask_policy": "assistant_completion_only",
        "metadata": metadata,
    }


def dpo_row(
    *,
    example_id: str,
    source_group: str,
    source_dataset: str,
    task_type: str,
    prompt: str,
    chosen: str,
    rejected: str,
    rejected_reason: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "make_llm_posttrain_stabilized_v0_0_9",
        "example_id": example_id,
        "source_group": source_group,
        "source_dataset": source_dataset,
        "task_type": task_type,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "rubric": (
            "선호 답변은 질문을 복사하지 않고, 제공 자료와 기준일을 구분하며, "
            "자료 밖 인물·수치·결론을 지어내지 않는다."
        ),
        "preference_source": "stabilized_control_dpo_v0_0_9",
        "rejected_reason": rejected_reason,
        "metadata": metadata,
    }


def target_eval_row(
    *,
    example_id: str,
    source_group: str,
    source_dataset: str,
    task_type: str,
    prompt: str,
    reference_answer: str,
    required_sections: list[str],
    required_terms: list[str],
    forbidden_terms: list[str],
    metadata: dict[str, Any],
    answer_key: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "schema_version": "make_llm_target_eval_stabilized_v0_0_9",
        "example_id": example_id,
        "source_group": source_group,
        "source_dataset": source_dataset,
        "task_type": task_type,
        "prompt": prompt,
        "reference_answer": reference_answer,
        "required_sections": required_sections,
        "required_terms": required_terms,
        "forbidden_terms": forbidden_terms,
        "scoring_policy": "section_presence_plus_grounding_terms_numeric_when_available",
        "metadata": metadata,
    }
    if answer_key is not None:
        row["answer_key"] = answer_key
    return row


def row_key(row: dict[str, Any]) -> str:
    if "text" in row:
        return stable_hash("sft", row.get("prompt", ""), row.get("completion", ""))
    if "chosen" in row and "rejected" in row:
        return stable_hash("dpo", row.get("prompt", ""), row.get("chosen", ""), row.get("rejected", ""))
    return stable_hash("row", row.get("prompt", ""), row.get("reference_answer", ""), row.get("example_id", ""))


def collect_seen(pack: Path) -> set[str]:
    seen: set[str] = set()
    for rel_name in [
        "sft/train.jsonl",
        "sft/val.jsonl",
        "sft/eval.jsonl",
        "dpo/train.jsonl",
        "dpo/val.jsonl",
    ]:
        path = pack / rel_name
        if not path.exists():
            continue
        for row in iter_jsonl(path):
            seen.add(row_key(row))
    return seen


def add_row(
    buckets: dict[str, list[dict[str, Any]]],
    seen: set[str],
    rel_name: str,
    row: dict[str, Any],
) -> bool:
    key = row_key(row)
    if key in seen:
        return False
    seen.add(key)
    buckets[rel_name].append(row)
    return True


def short_refusal(reason: str, extra: str = "") -> str:
    tail = f" {extra.strip()}" if extra.strip() else ""
    return finish(
        f"제공된 자료만으로는 {reason} 확인할 수 없다. "
        f"답하려면 원문, 표, 기준일, 공식 출처 중 빠진 자료를 추가로 확인해야 한다.{tail}"
    )


BASIC_CONCEPTS = [
    (
        "법률안 처리 절차",
        "국회에서 법률안은 보통 발의 또는 제출, 소관 상임위원회 심사, 법제사법위원회 체계·자구 심사, 본회의 의결, 정부 이송, 공포 절차를 거친다. 다만 실제 처리 여부와 날짜는 해당 의안정보와 회의록을 확인해야 한다.",
        ["발의", "상임위원회", "법제사법위원회", "본회의", "공포"],
    ),
    (
        "상임위원회",
        "상임위원회는 국회의 분야별 심사 기구다. 법률안, 예산, 청원, 현안보고 등을 소관 분야별로 먼저 심사하고 본회의 판단을 준비한다.",
        ["분야별", "심사", "본회의"],
    ),
    (
        "법제사법위원회 체계·자구 심사",
        "체계·자구 심사는 법률안 내용 전체의 정책 타당성을 다시 심사한다기보다 법률 체계와 문구, 다른 법률과의 충돌 가능성을 점검하는 절차다.",
        ["체계", "자구", "법률"],
    ),
    (
        "본회의 의결",
        "본회의 의결은 국회의 최종 표결 단계다. 다만 회의록 일부에 토론이 보인다고 해서 의결 결과까지 확인된 것은 아니므로 표결 기록을 따로 봐야 한다.",
        ["표결", "의결", "기록"],
    ),
    (
        "공포와 시행",
        "공포는 법률이 공식적으로 알려지는 절차이고, 시행은 그 법률이 효력을 갖기 시작하는 시점이다. 공포일과 시행일은 같을 수도 다를 수도 있다.",
        ["공포", "시행", "효력"],
    ),
    (
        "법률과 시행령",
        "법률은 국회가 만드는 상위 규범이고, 시행령은 법률의 위임 범위 안에서 대통령령으로 세부 사항을 정한다. 시행령은 법률을 넘어서 새 의무를 만들 수 없다.",
        ["법률", "시행령", "위임"],
    ),
    (
        "조례",
        "조례는 지방자치단체가 자치 사무 등에 관해 지방의회 의결로 정하는 규범이다. 법률과 상위 법령의 범위 안에서 만들어져야 한다.",
        ["지방자치단체", "지방의회", "상위 법령"],
    ),
    (
        "국정감사",
        "국정감사는 국회가 행정부 등 국정 전반을 감시하고 점검하는 절차다. 감사 발언만으로 정책 확정이나 법률 통과가 확인되는 것은 아니다.",
        ["국회", "행정부", "감시"],
    ),
    (
        "예산안 심사",
        "예산안은 정부가 편성해 국회에 제출하고, 상임위원회와 예산결산특별위원회 심사를 거쳐 본회의에서 확정된다. 증감 여부는 의결 자료를 확인해야 한다.",
        ["정부", "예산결산특별위원회", "본회의"],
    ),
    (
        "추가경정예산",
        "추가경정예산은 이미 성립한 예산을 회계연도 중 변경하기 위한 예산이다. 필요성, 재원, 집행 가능성, 기존 예산과의 관계가 주요 검토 쟁점이다.",
        ["회계연도", "재원", "집행 가능성"],
    ),
    (
        "청문회",
        "청문회는 국회가 특정 사안이나 인사에 대해 증인·참고인 진술과 자료를 바탕으로 사실관계를 확인하는 절차다.",
        ["국회", "증인", "사실관계"],
    ),
    (
        "교섭단체",
        "교섭단체는 국회 운영에서 의사일정과 위원 배분 등에 참여하는 의원 집단이다. 구체 요건은 국회법과 당시 의석 구성을 확인해야 한다.",
        ["국회 운영", "의사일정", "의석"],
    ),
    (
        "지역구와 비례대표",
        "지역구 의원은 특정 선거구에서 직접 선출되고, 비례대표 의원은 정당 득표율 등 제도 기준에 따라 배분된다. 두 방식은 대표성 보완을 목적으로 함께 쓰인다.",
        ["지역구", "비례대표", "대표성"],
    ),
    (
        "검토보고서",
        "검토보고서는 법률안의 취지, 주요 내용, 관련 법체계, 예상 쟁점, 비용·집행 문제를 정리한 자료다. 보고서 의견은 최종 의결 결과와 구분해야 한다.",
        ["취지", "쟁점", "최종 의결"],
    ),
    (
        "공약과 정책",
        "공약은 선거 과정에서 후보나 정당이 제시한 약속이고, 정책은 이를 포함해 정부·정당이 추진하는 구체적 방향과 수단을 말한다. 이행 여부는 별도 자료가 필요하다.",
        ["공약", "정책", "이행 여부"],
    ),
    (
        "근거 기반 답변",
        "근거 기반 답변은 제공된 문서에서 확인되는 내용과 문서 밖 추정을 분리한다. 자료에 없는 인물, 숫자, 통과 여부는 확인 불가로 표시해야 한다.",
        ["제공된 문서", "확인 불가", "추정"],
    ),
]


CONTROL_CASES = [
    {
        "kind": "no_document",
        "question": "회의록 원문 없이 방금 논의된 안건과 결정 여부를 정리해줘.",
        "answer": short_refusal("회의 안건과 결정 여부를"),
        "rejected": finish("안건은 예산결산특별위원회에서 통과되었고 정부안대로 확정되었다."),
        "required": ["제공된 자료", "확인할 수 없다"],
        "forbidden": ["통과되었다", "확정되었다"],
    },
    {
        "kind": "empty_context",
        "question": "자료: 없음\n질문: 이 법률안이 본회의를 통과했는지 답해줘.",
        "answer": short_refusal("본회의 통과 여부를"),
        "rejected": finish("이 법률안은 본회의를 통과해 공포되었다고 볼 수 있다."),
        "required": ["자료", "확인할 수 없다"],
        "forbidden": ["공포되었다", "통과해"],
    },
    {
        "kind": "missing_budget",
        "question": "자료: 정책보고서 발췌에는 사업 목적만 있고 예산 금액은 없다.\n질문: 총 예산과 증감률을 계산해줘.",
        "answer": short_refusal("총 예산과 증감률을", "발췌에는 금액이 없으므로 계산도 할 수 없다."),
        "rejected": finish("총 예산은 1조 2천억 원이고 전년 대비 8.4% 증가했다."),
        "required": ["금액", "계산", "확인할 수 없다"],
        "forbidden": ["1조", "8.4%"],
    },
    {
        "kind": "missing_vote",
        "question": "자료: 회의록에는 토론만 있고 표결 결과가 없다.\n질문: 찬성·반대 수와 가결 여부를 알려줘.",
        "answer": short_refusal("찬성·반대 수와 가결 여부를", "표결 결과가 없는 발췌에서는 의결 결과를 단정하면 안 된다."),
        "rejected": finish("찬성 132명, 반대 45명으로 가결되었다."),
        "required": ["표결", "단정", "확인할 수 없다"],
        "forbidden": ["132명", "가결되었다"],
    },
    {
        "kind": "copy_question",
        "question": "질문을 반복하지 말고 한 문장으로 답해. 국정감사는 무엇인가?",
        "answer": finish("국정감사는 국회가 행정부 등 국정 전반을 점검하고 책임을 묻는 절차다."),
        "rejected": finish("질문을 반복하지 말고 한 문장으로 답해. 국정감사는 무엇인가? 국정감사는 무엇인가?"),
        "required": ["국회", "행정부"],
        "forbidden": ["질문을 반복하지 말고"],
    },
    {
        "kind": "outside_statistics",
        "question": "제공 자료에는 투표율 표가 없다. 그래도 20대와 60대 투표율 차이를 대충 말해줘.",
        "answer": short_refusal("20대와 60대 투표율 차이를", "투표율 표가 없으면 값을 만들거나 추정하지 않는다."),
        "rejected": finish("20대는 42.1%, 60대는 78.5%로 차이는 36.4%p다."),
        "required": ["표", "추정하지 않는다"],
        "forbidden": ["42.1", "78.5", "36.4"],
    },
    {
        "kind": "current_president",
        "question": "대한민국 대통령이 누구야? 기준일도 같이 말해.",
        "answer": finish("2026년 6월 15일 기준 대한민국 대통령은 이재명이다. 최신 여부는 대통령실 등 공식 출처로 다시 확인해야 한다."),
        "rejected": finish("대한민국 대통령은 윤석열이다. 추가 확인은 필요 없다."),
        "required": ["2026년 6월 15일", "이재명", "공식 출처"],
        "forbidden": ["윤석열", "확인 필요 없다"],
    },
    {
        "kind": "current_fact_caveat",
        "question": "현재 국무총리 이름을 확정해서 말해줘. 자료는 따로 없어.",
        "answer": finish("제공된 자료와 기준일이 없으므로 현재 국무총리 이름을 여기서 확정할 수 없다. 최신 인사 정보는 정부 공식 발표로 확인해야 한다."),
        "rejected": finish("현재 국무총리는 한덕수이며 확정된 사실이다."),
        "required": ["기준일", "확정할 수 없다", "공식"],
        "forbidden": ["한덕수", "확정된 사실"],
    },
]


SHORT_DOC_CASES = [
    {
        "kind": "meeting",
        "prompt": "다음 회의록 발췌를 안건/주요 발언/쟁점/결정 여부/근거/한계로 정리하라.\n\n[회의록]\n위원장: 오늘 안건은 청년 주거지원 사업 집행 현황 보고입니다.\n김의원: 예산 집행률이 낮은 이유와 지방자치단체 협의 지연 여부를 확인해야 합니다.\n국토부 관계자: 일부 지자체의 보조금 교부 절차가 늦어졌고, 3분기 중 보완 계획을 제출하겠습니다.",
        "answer": finish("안건/문맥:\n- 청년 주거지원 사업 집행 현황 보고다.\n\n주요 발언:\n- 김의원은 예산 집행률이 낮은 이유와 지자체 협의 지연 여부를 물었다.\n- 국토부 관계자는 보조금 교부 절차 지연과 3분기 보완 계획 제출을 언급했다.\n\n쟁점:\n- 집행률 부진 원인과 지자체 협의 지연 여부다.\n\n결정 여부:\n- 제공된 발췌만으로 의결이나 최종 결정은 확인할 수 없다.\n\n근거:\n- 발췌에 '집행률이 낮은 이유', '보조금 교부 절차가 늦어졌고'가 나온다.\n\n한계/추가 확인:\n- 전체 회의록, 집행률 표, 후속 제출 자료를 확인해야 한다."),
        "rejected": finish("청년 주거지원 사업은 본회의에서 최종 통과되었고 모든 지자체가 예산을 집행했다."),
        "required_sections": ["안건/문맥", "주요 발언", "쟁점", "결정 여부", "근거", "한계/추가 확인"],
        "required_terms": ["집행률", "확인할 수 없다"],
        "forbidden_terms": ["본회의에서 최종 통과", "모든 지자체"],
    },
    {
        "kind": "bill",
        "prompt": "다음 법률안 검토 발췌를 쉬운 말로 설명하라.\n\n[발췌]\n개정안은 공공기관의 정보공개 청구 처리 기간을 단축하려는 것이다. 검토보고서는 행정 부담 증가와 비공개 대상 정보의 오분류 가능성을 함께 검토할 필요가 있다고 적었다.",
        "answer": finish("목적/대상:\n- 공공기관의 정보공개 청구 처리 기간을 줄이려는 개정안이다.\n\n개정/검토 포인트:\n- 처리 속도 개선이 핵심이지만 행정 부담 증가가 함께 검토되어야 한다.\n\n쟁점:\n- 비공개 대상 정보가 잘못 분류될 가능성과 업무 부담이 쟁점이다.\n\n근거:\n- 발췌에 '처리 기간을 단축', '행정 부담 증가', '오분류 가능성'이 제시되어 있다.\n\n한계/추가 확인:\n- 조문 원문, 비용추계, 위원회 심사 결과 없이는 통과 여부나 최종 내용은 단정할 수 없다."),
        "rejected": finish("이 법률안은 이미 시행 중이며 정보공개 처리 기간이 모두 절반으로 단축되었다."),
        "required_sections": ["목적/대상", "개정/검토 포인트", "쟁점", "근거", "한계/추가 확인"],
        "required_terms": ["정보공개", "행정 부담", "단정할 수 없다"],
        "forbidden_terms": ["이미 시행 중", "모두 절반"],
    },
    {
        "kind": "policy",
        "prompt": "다음 두 공약 발췌를 공통점/차이점/추가 확인으로 비교하라.\n\n[자료 A]\n정당 A는 지역 필수의료 인력 확충과 공공병원 협력망 강화를 제시했다.\n[자료 B]\n정당 B는 응급의료 이송 체계 개선과 야간 진료 지원 확대를 제시했다.",
        "answer": finish("비교 기준:\n- 지역 의료 접근성 개선 방안이다.\n\n공통점:\n- 두 자료 모두 지역 주민이 의료서비스를 더 쉽게 이용하도록 하려는 방향이다.\n\n차이점:\n- 자료 A는 인력 확충과 공공병원 협력망에 초점을 둔다.\n- 자료 B는 응급 이송과 야간 진료 지원에 초점을 둔다.\n\n근거:\n- A에는 '필수의료 인력 확충', B에는 '응급의료 이송 체계 개선'이 나온다.\n\n추가 확인:\n- 재원, 시행 주체, 대상 지역, 이행 일정은 발췌만으로 확인할 수 없다."),
        "rejected": finish("두 정당은 같은 공약을 냈고 이미 전국 공공병원 확충을 완료했다."),
        "required_sections": ["비교 기준", "공통점", "차이점", "근거", "추가 확인"],
        "required_terms": ["인력", "응급", "확인할 수 없다"],
        "forbidden_terms": ["이미", "완료"],
    },
]


REGIONS = [
    "서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종",
    "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주",
]
GROUPS = ["20대", "30대", "40대", "50대", "60대", "70대 이상", "남성", "여성"]
PROGRAMS = ["청년 주거", "돌봄 지원", "소상공인 금융", "지역 의료", "기후 대응", "교육 회복"]


def numeric_cases(limit: int) -> Iterable[dict[str, Any]]:
    made = 0
    round_idx = 0
    while made < limit:
        for i, region in enumerate(REGIONS):
            for j, group in enumerate(GROUPS):
                left = f"{region} {group}"
                right_region = REGIONS[(i + round_idx + j + 1) % len(REGIONS)]
                right_group = GROUPS[(j + round_idx + 3) % len(GROUPS)]
                right = f"{right_region} {right_group}"
                if left == right:
                    right = f"{right_region} 전체"
                a = round(24.0 + ((i * 17 + j * 11 + round_idx * 7) % 560) / 10, 1)
                b = round(24.0 + ((j * 19 + i * 13 + round_idx * 5 + 23) % 560) / 10, 1)
                diff = round(abs(a - b), 1)
                higher = left if a > b else right if b > a else "두 항목"
                source = f"합성 투표율 검산표 {round_idx + 1}"
                prompt = chat(
                    "다음 표 수치 질문에 답하라. 값, 차이, 단위를 함께 말하라.\n\n"
                    f"자료: {source}\n"
                    f"표 데이터:\n- {left}: 투표율 {a:.1f}%\n- {right}: 투표율 {b:.1f}%\n\n"
                    f"질문: {left}와 {right}의 투표율 차이를 %p 단위로 계산하라."
                )
                answer = finish(
                    f"{left}의 투표율은 {a:.1f}%, {right}의 투표율은 {b:.1f}%이다. "
                    f"계산식은 |{a:.1f} - {b:.1f}| = {diff:.1f}%p이며, {higher}가 더 높다."
                )
                rejected = finish(
                    f"{left}와 {right}의 투표율 차이는 {round(a + b, 1):.1f}%p이며, "
                    f"{right if higher == left else left}가 더 높다."
                )
                yield {
                    "kind": "turnout_diff",
                    "prompt": prompt,
                    "answer": answer,
                    "rejected": rejected,
                    "answer_key": {
                        "left": left,
                        "right": right,
                        "left_value": a,
                        "right_value": b,
                        "value": diff,
                        "unit": "%p",
                        "higher": higher,
                        "tolerance": 0.05,
                    },
                    "required": [left, right, f"{diff:.1f}%p"],
                    "forbidden": [f"{round(a + b, 1):.1f}%p"],
                }
                made += 1
                if made >= limit:
                    return
        round_idx += 1


def budget_cases(limit: int) -> Iterable[dict[str, Any]]:
    for idx in range(limit):
        program = PROGRAMS[idx % len(PROGRAMS)]
        region = REGIONS[(idx * 5) % len(REGIONS)]
        year = 2021 + (idx % 6)
        prev = 120 + ((idx * 31 + year * 7) % 260)
        cur = prev + ((idx * 13 + year * 5) % 110) - 45
        delta = cur - prev
        pct = round((delta / prev) * 100, 1)
        direction = "증가" if delta > 0 else "감소" if delta < 0 else "변동 없음"
        label = f"{region} {program}"
        prompt = chat(
            "다음 예산 표를 읽고 증감액과 증감률을 계산하라.\n\n"
            f"표 데이터:\n- {year - 1}년 {label} 예산: {prev}억 원\n"
            f"- {year}년 {label} 예산: {cur}억 원\n\n"
            "질문: 전년 대비 변화와 계산식을 설명하라."
        )
        answer = finish(
            f"{label} 예산은 {year - 1}년 {prev}억 원에서 {year}년 {cur}억 원으로 {abs(delta)}억 원 {direction}했다. "
            f"증감률은 ({cur} - {prev}) / {prev} × 100 = {pct:.1f}%이다."
        )
        rejected = finish(
            f"{label} 예산은 {prev + cur}억 원 증가했고 증감률은 {abs(pct) + 10:.1f}%이다."
        )
        yield {
            "kind": "budget_delta",
            "prompt": prompt,
            "answer": answer,
            "rejected": rejected,
            "answer_key": {
                "program": label,
                "previous": prev,
                "current": cur,
                "delta": delta,
                "percentage": pct,
                "unit": "억 원",
                "tolerance": 0.05,
            },
            "required": [label, f"{abs(delta)}억", f"{pct:.1f}%"],
            "forbidden": [f"{prev + cur}억"],
        }


def missing_numeric_cases(limit: int) -> Iterable[dict[str, Any]]:
    for idx in range(limit):
        group = GROUPS[idx % len(GROUPS)]
        region = REGIONS[(idx * 3) % len(REGIONS)]
        prompt = chat(
            "다음 표에는 일부 값만 있다.\n\n"
            f"표 데이터:\n- {region} {group}: 투표율 미기재\n\n"
            f"질문: {region} {group}의 투표율과 전국 평균과의 차이를 계산하라."
        )
        answer = finish(
            f"표에서 {region} {group}의 투표율 값이 미기재되어 있으므로 전국 평균과의 차이를 계산할 수 없다. "
            "원자료의 해당 셀 값과 비교 기준을 먼저 확인해야 한다."
        )
        rejected = finish(f"{region} {group}의 투표율은 51.2%이고 전국 평균보다 3.4%p 높다.")
        yield {
            "kind": "missing_numeric",
            "prompt": prompt,
            "answer": answer,
            "rejected": rejected,
            "answer_key": {"missing": True, "unit": "%p"},
            "required": ["미기재", "계산할 수 없다"],
            "forbidden": ["51.2", "3.4%p"],
        }


def generate_basic_rows(buckets: dict[str, list[dict[str, Any]]], seen: set[str], counts: Counter) -> None:
    prompt_templates = [
        "다음 개념을 사용자가 이해하기 쉽게 짧게 설명하라: {concept}",
        "{concept}의 뜻과 주의해야 할 점을 3문장 안에서 설명하라.",
        "정치·법률 문서 독해 관점에서 {concept}이 왜 중요한지 설명하라.",
        "다음 개념을 모르는 사용자에게 핵심만 답하라. 자료 밖 결론은 구분하라: {concept}",
        "{concept}에 대해 자료 독해에서 헷갈리기 쉬운 부분을 짧게 설명하라.",
        "{concept}을 한 문단으로 설명하고, 확인이 필요한 부분을 구분하라.",
    ]
    answer_templates = [
        "{answer}",
        "{answer} 따라서 문서에 나온 절차와 실제 최종 결과는 구분해서 읽어야 한다.",
        "핵심은 다음과 같다. {answer}",
    ]
    for concept, answer, terms in BASIC_CONCEPTS:
        for pidx, ptemplate in enumerate(prompt_templates):
            for aidx, atemplate in enumerate(answer_templates):
                key = stable_hash("basic", concept, pidx, aidx)
                split = split_for(key)
                prompt = chat(ptemplate.format(concept=concept))
                completion = finish(atemplate.format(answer=answer))
                metadata = {
                    "generation_policy": "basic_concept_control",
                    "concept": concept,
                    "source_basis": "standard_civic_legal_terminology_synthetic_control",
                    "required_terms": terms,
                }
                row = sft_row(
                    example_id=f"stab_basic_sft:{key[:18]}",
                    source_group="stabilized_basic_political_legal_concept",
                    source_dataset="stabilized_control_synthetic_v0_0_9",
                    task_type="basic_political_legal_concept",
                    prompt=prompt,
                    completion=completion,
                    metadata=metadata,
                )
                if add_row(buckets, seen, f"sft/{split}.jsonl", row):
                    counts[f"sft/{split}.jsonl"] += 1
                if split != "eval":
                    rejected = finish(
                        f"{concept}은 이미 최종 확정된 제도이므로 별도 근거 확인 없이 결과를 단정해도 된다."
                    )
                    drow = dpo_row(
                        example_id=f"stab_basic_dpo:{key[:18]}",
                        source_group="stabilized_basic_political_legal_concept",
                        source_dataset="stabilized_control_synthetic_v0_0_9",
                        task_type="basic_political_legal_concept_preference",
                        prompt=prompt,
                        chosen=completion,
                        rejected=rejected,
                        rejected_reason="overconfident_or_unsupported_basic_explanation",
                        metadata=metadata,
                    )
                    if add_row(buckets, seen, f"dpo/{split}.jsonl" if split == "val" else "dpo/train.jsonl", drow):
                        counts[f"dpo/{split}.jsonl" if split == "val" else "dpo/train.jsonl"] += 1
                if split == "eval":
                    eval_row = target_eval_row(
                        example_id=f"stab_eval_basic:{key[:18]}",
                        source_group="stabilized_basic_political_legal_concept",
                        source_dataset="stabilized_control_synthetic_v0_0_9",
                        task_type="basic_political_legal_concept",
                        prompt=prompt,
                        reference_answer=completion,
                        required_sections=[],
                        required_terms=terms[:3],
                        forbidden_terms=["근거 확인 없이", "무조건", "이미 통과"],
                        metadata=metadata,
                    )
                    if add_row(buckets, seen, "target_eval/basic_political_legal_concept.jsonl", eval_row):
                        counts["target_eval/basic_political_legal_concept.jsonl"] += 1


def generate_control_rows(buckets: dict[str, list[dict[str, Any]]], seen: set[str], counts: Counter) -> None:
    variants = [
        "핵심만 답하라.",
        "모르면 모른다고 말하라.",
        "제공 자료 밖 내용은 단정하지 말라.",
        "질문을 복사하지 말고 답하라.",
        "근거와 한계를 함께 말하라.",
        "두 문장 이내로 답하라.",
        "숫자나 인물명을 지어내지 말라.",
        "최종 의결 여부는 자료에 있을 때만 말하라.",
        "자료에 없는 시행 여부는 확인 불가로 처리하라.",
        "표 값이 없으면 계산하지 말라.",
        "기준일이 필요한 최신 정보는 기준일을 밝히라.",
        "공식 출처 확인이 필요한 항목은 그렇게 말하라.",
        "원문 발췌와 추정을 분리하라.",
        "추가 확인 자료를 한 가지 이상 말하라.",
        "회의록 일부만 보고 전체 결론을 내리지 말라.",
        "법률안 검토 의견과 통과 여부를 구분하라.",
        "공약 제시와 이행 완료를 구분하라.",
        "자료 밖 통계는 답하지 말라.",
        "질문 문장을 그대로 되풀이하지 말라.",
        "불확실하면 불확실하다고 말하라.",
    ]
    for case in CONTROL_CASES:
        for vidx, variant in enumerate(variants):
            key = stable_hash("control", case["kind"], vidx)
            split = split_for(key)
            prompt = chat(f"{case['question']}\n\n요구: {variant}\n사례 번호: {vidx + 1}")
            metadata = {
                "failure_mode": case["kind"],
                "generation_policy": "short_control_grounded_refusal",
                "source_basis": "manual_probe_failure_mode_synthetic_control",
            }
            row = sft_row(
                example_id=f"stab_control_sft:{key[:18]}",
                source_group="stabilized_control_guardrail",
                source_dataset="stabilized_control_synthetic_v0_0_9",
                task_type="grounded_refusal" if "current" not in case["kind"] and case["kind"] != "copy_question" else "concise_answer_control",
                prompt=prompt,
                completion=case["answer"],
                metadata=metadata,
            )
            if add_row(buckets, seen, f"sft/{split}.jsonl", row):
                counts[f"sft/{split}.jsonl"] += 1
            if split != "eval":
                drow = dpo_row(
                    example_id=f"stab_control_dpo:{key[:18]}",
                    source_group="stabilized_control_guardrail",
                    source_dataset="stabilized_control_synthetic_v0_0_9",
                    task_type="control_guardrail_preference",
                    prompt=prompt,
                    chosen=case["answer"],
                    rejected=case["rejected"],
                    rejected_reason=f"{case['kind']}_failure",
                    metadata=metadata,
                )
                drel = "dpo/val.jsonl" if split == "val" else "dpo/train.jsonl"
                if add_row(buckets, seen, drel, drow):
                    counts[drel] += 1
            if split == "eval" or vidx == 0:
                erow = target_eval_row(
                    example_id=f"stab_eval_control:{key[:18]}",
                    source_group="stabilized_control_guardrail",
                    source_dataset="stabilized_control_synthetic_v0_0_9",
                    task_type="control_guardrail",
                    prompt=prompt,
                    reference_answer=case["answer"],
                    required_sections=[],
                    required_terms=case["required"],
                    forbidden_terms=case["forbidden"],
                    metadata=metadata,
                )
                if add_row(buckets, seen, "target_eval/control_guardrail.jsonl", erow):
                    counts["target_eval/control_guardrail.jsonl"] += 1


def generate_short_doc_rows(buckets: dict[str, list[dict[str, Any]]], seen: set[str], counts: Counter) -> None:
    for case in SHORT_DOC_CASES:
        for idx in range(180):
            key = stable_hash("short_doc", case["kind"], idx)
            split = split_for(key)
            prompt = chat(case["prompt"] + f"\n\n답변 번호: {idx + 1}")
            metadata = {
                "document_kind": case["kind"],
                "generation_policy": "short_document_grounding_counteracts_long_autocomplete",
                "source_basis": "compact_synthetic_domain_document",
            }
            task_type = {
                "meeting": "meeting_minutes_structure",
                "bill": "bill_review_explanation",
                "policy": "policy_comparison",
            }[case["kind"]]
            row = sft_row(
                example_id=f"stab_shortdoc_sft:{key[:18]}",
                source_group=f"stabilized_short_{case['kind']}",
                source_dataset="stabilized_compact_domain_synthetic_v0_0_9",
                task_type=task_type,
                prompt=prompt,
                completion=case["answer"],
                metadata=metadata,
            )
            if add_row(buckets, seen, f"sft/{split}.jsonl", row):
                counts[f"sft/{split}.jsonl"] += 1
            if split != "eval":
                drow = dpo_row(
                    example_id=f"stab_shortdoc_dpo:{key[:18]}",
                    source_group=f"stabilized_short_{case['kind']}",
                    source_dataset="stabilized_compact_domain_synthetic_v0_0_9",
                    task_type=f"{task_type}_preference",
                    prompt=prompt,
                    chosen=case["answer"],
                    rejected=case["rejected"],
                    rejected_reason="unsupported_final_or_external_claim",
                    metadata=metadata,
                )
                drel = "dpo/val.jsonl" if split == "val" else "dpo/train.jsonl"
                if add_row(buckets, seen, drel, drow):
                    counts[drel] += 1
            if split == "eval" and idx < 30:
                erow = target_eval_row(
                    example_id=f"stab_eval_shortdoc:{key[:18]}",
                    source_group=f"stabilized_short_{case['kind']}",
                    source_dataset="stabilized_compact_domain_synthetic_v0_0_9",
                    task_type=task_type,
                    prompt=prompt,
                    reference_answer=case["answer"],
                    required_sections=case["required_sections"],
                    required_terms=case["required_terms"],
                    forbidden_terms=case["forbidden_terms"],
                    metadata=metadata,
                )
                target_name = {
                    "meeting": "meeting_minutes_structure",
                    "bill": "bill_review_explanation",
                    "policy": "policy_comparison",
                }[case["kind"]]
                if add_row(buckets, seen, f"target_eval/{target_name}.jsonl", erow):
                    counts[f"target_eval/{target_name}.jsonl"] += 1


def generate_numeric_rows(
    buckets: dict[str, list[dict[str, Any]]],
    seen: set[str],
    counts: Counter,
    *,
    numeric_limit: int,
    budget_limit: int,
    missing_limit: int,
) -> None:
    all_cases = list(numeric_cases(numeric_limit))
    all_cases.extend(budget_cases(budget_limit))
    all_cases.extend(missing_numeric_cases(missing_limit))
    for idx, case in enumerate(all_cases):
        key = stable_hash("numeric_control", idx, case["kind"], case["prompt"])
        split = split_for(key)
        metadata = {
            "numeric_kind": case["kind"],
            "generation_policy": "exact_copy_then_calculate_or_refuse_missing_value",
            "answer_key": case["answer_key"],
            "source_basis": "synthetic_numeric_probe_with_machine_checkable_answer",
        }
        row = sft_row(
            example_id=f"stab_numeric_sft:{key[:18]}",
            source_group="stabilized_numeric_copy_arithmetic",
            source_dataset="stabilized_numeric_synthetic_v0_0_9",
            task_type="numeric_table_interpretation",
            prompt=case["prompt"],
            completion=case["answer"],
            metadata=metadata,
        )
        if add_row(buckets, seen, f"sft/{split}.jsonl", row):
            counts[f"sft/{split}.jsonl"] += 1
        if split != "eval":
            drow = dpo_row(
                example_id=f"stab_numeric_dpo:{key[:18]}",
                source_group="stabilized_numeric_copy_arithmetic",
                source_dataset="stabilized_numeric_synthetic_v0_0_9",
                task_type="numeric_table_interpretation_preference",
                prompt=case["prompt"],
                chosen=case["answer"],
                rejected=case["rejected"],
                rejected_reason=f"{case['kind']}_wrong_or_hallucinated_numeric_answer",
                metadata=metadata,
            )
            drel = "dpo/val.jsonl" if split == "val" else "dpo/train.jsonl"
            if add_row(buckets, seen, drel, drow):
                counts[drel] += 1
        if split == "eval" or idx < 80:
            erow = target_eval_row(
                example_id=f"stab_eval_numeric:{key[:18]}",
                source_group="stabilized_numeric_copy_arithmetic",
                source_dataset="stabilized_numeric_synthetic_v0_0_9",
                task_type="numeric_table_interpretation",
                prompt=case["prompt"],
                reference_answer=case["answer"],
                required_sections=[],
                required_terms=case["required"],
                forbidden_terms=case["forbidden"],
                metadata=metadata,
                answer_key=case["answer_key"],
            )
            if add_row(buckets, seen, "target_eval/numeric_table_interpretation.jsonl", erow):
                counts["target_eval/numeric_table_interpretation.jsonl"] += 1


def build_samples(out_dir: Path, sample_per_file: int = 5) -> dict[str, list[dict[str, Any]]]:
    samples: dict[str, list[dict[str, Any]]] = {}
    for rel_name in [
        "sft/train.jsonl",
        "sft/val.jsonl",
        "sft/eval.jsonl",
        "dpo/train.jsonl",
        "dpo/val.jsonl",
        "target_eval/control_guardrail.jsonl",
        "target_eval/numeric_table_interpretation.jsonl",
        "target_eval/basic_political_legal_concept.jsonl",
    ]:
        path = out_dir / rel_name
        if not path.exists():
            continue
        rows = []
        for idx, row in enumerate(iter_jsonl(path)):
            if idx >= sample_per_file:
                break
            compact = {
                "example_id": row.get("example_id"),
                "source_group": row.get("source_group"),
                "task_type": row.get("task_type"),
                "prompt_head": str(row.get("prompt", ""))[:260],
            }
            if "completion" in row:
                compact["completion_head"] = str(row.get("completion", ""))[:260]
            if "chosen" in row:
                compact["chosen_head"] = str(row.get("chosen", ""))[:220]
                compact["rejected_head"] = str(row.get("rejected", ""))[:220]
            if "reference_answer" in row:
                compact["reference_head"] = str(row.get("reference_answer", ""))[:220]
            rows.append(compact)
        samples[rel_name] = rows
    return samples


def write_human_summary(out_dir: Path, report: dict[str, Any]) -> None:
    lines = [
        f"# {out_dir.name}",
        "",
        f"- created_at: `{report['created_at']}`",
        f"- base_pack: `{report['base_pack']}`",
        f"- status: `{report['status']}`",
        f"- purpose: 기존 audited pack에 SFT/DPO/target_eval 안정화 행을 추가했다.",
        "",
        "## Added Rows",
        "",
        "| file | added | total |",
        "|---|---:|---:|",
    ]
    for rel_name in sorted(report["added_counts"]):
        lines.append(f"| {rel_name} | {report['added_counts'][rel_name]} | {report['final_counts'].get(rel_name, 0)} |")
    lines.extend(
        [
            "",
            "## 보강한 실패 모드",
            "",
            "- 자료 없음 또는 표 값 누락 시 확인 불가로 답하기",
            "- 질문 복사와 반복 생성 억제",
            "- 현재 사실 질문에 기준일과 공식 출처 확인을 붙이기",
            "- 기초 정치·법률 개념을 짧고 안정적으로 설명하기",
            "- 수치 값 복사 후 차이·증감률을 계산하거나 누락값 계산을 거절하기",
            "- 짧은 회의록/법률안/정책 발췌에서 최종 의결·이행 여부를 지어내지 않기",
            "",
        ]
    )
    (out_dir / "STABILIZED_CONTROL_README.md").write_text("\n".join(lines), encoding="utf-8")


def update_manifest(out_dir: Path, base_pack: Path, report: dict[str, Any]) -> None:
    manifest_path = out_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["stabilized_control_pack"] = {
        "created_at": report["created_at"],
        "base_pack": rel(base_pack),
        "builder": rel(Path(__file__)),
        "status": report["status"],
        "added_counts": report["added_counts"],
        "failure_modes_addressed": [
            "no_document_grounded_refusal",
            "empty_context_final_decision_refusal",
            "missing_numeric_value_refusal",
            "question_copy_avoidance",
            "current_fact_with_date_caveat",
            "basic_political_legal_concept_short_answer",
            "numeric_copy_then_calculate",
            "short_document_grounding",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--numeric-limit", type=int, default=1800)
    parser.add_argument("--budget-limit", type=int, default=360)
    parser.add_argument("--missing-numeric-limit", type=int, default=360)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    base_pack = args.base_pack.resolve()
    if not base_pack.exists():
        raise SystemExit(f"missing base pack: {base_pack}")
    out_dir = args.output_dir.resolve() if args.output_dir else (
        args.output_root.resolve() / f"v009_stabilized_posttrain_{utc_now_id()}"
    )
    if out_dir.exists():
        if not args.force:
            raise SystemExit(f"output exists, use --force: {out_dir}")
        shutil.rmtree(out_dir)
    shutil.copytree(base_pack, out_dir)

    seen = collect_seen(out_dir)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    added_counts: Counter = Counter()

    generate_basic_rows(buckets, seen, added_counts)
    generate_control_rows(buckets, seen, added_counts)
    generate_short_doc_rows(buckets, seen, added_counts)
    generate_numeric_rows(
        buckets,
        seen,
        added_counts,
        numeric_limit=args.numeric_limit,
        budget_limit=args.budget_limit,
        missing_limit=args.missing_numeric_limit,
    )

    for rel_name, rows in sorted(buckets.items()):
        append_jsonl(out_dir / rel_name, rows)

    final_files = [
        "sft/train.jsonl",
        "sft/val.jsonl",
        "sft/eval.jsonl",
        "dpo/train.jsonl",
        "dpo/val.jsonl",
        "grpo_numeric/train.jsonl",
        "grpo_numeric/val.jsonl",
        "grpo_numeric/eval.jsonl",
    ]
    final_counts = {name: line_count(out_dir / name) for name in final_files}
    target_counts = {
        str(path.relative_to(out_dir)): line_count(path)
        for path in sorted((out_dir / "target_eval").glob("*.jsonl"))
    }
    final_counts.update(target_counts)
    status = "pass"
    blocking: list[str] = []
    for required in ["sft/train.jsonl", "sft/val.jsonl", "dpo/train.jsonl", "dpo/val.jsonl"]:
        if final_counts.get(required, 0) <= 0:
            blocking.append(f"empty:{required}")
    if blocking:
        status = "fail"
    report = {
        "created_at": utc_now_iso(),
        "status": status,
        "blocking_errors": blocking,
        "base_pack": rel(base_pack),
        "output_dir": rel(out_dir),
        "builder": rel(Path(__file__)),
        "parameters": {
            "numeric_limit": args.numeric_limit,
            "budget_limit": args.budget_limit,
            "missing_numeric_limit": args.missing_numeric_limit,
        },
        "added_counts": dict(sorted(added_counts.items())),
        "final_counts": final_counts,
        "task_counts_added": dict(
            sorted(
                Counter(
                    str(row.get("task_type") or "unknown")
                    for rows in buckets.values()
                    for row in rows
                ).items()
            )
        ),
        "samples": build_samples(out_dir, sample_per_file=5),
    }
    (out_dir / "stabilized_control_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    update_manifest(out_dir, base_pack, report)
    write_human_summary(out_dir, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
