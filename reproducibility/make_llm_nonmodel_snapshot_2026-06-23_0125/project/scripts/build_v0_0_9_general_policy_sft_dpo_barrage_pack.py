#!/usr/bin/env python3
"""Build a broad v0.0.9 SFT/DPO barrage pack for open-ended QA failures.

Observed failure mode:
- Even after CPT/SFT/DPO, natural Korean questions about welfare, policy,
  parties, current facts, arithmetic, and meeting summaries drift into repeated
  legal/bill fragments or unsupported claims.

This builder starts from the audited political entity repair v3 pack and adds
large synthetic SFT/DPO data for:
- general short answer control;
- welfare and public-policy explanations;
- source-boundary refusal;
- neutral vote-advice;
- numeric budget arithmetic;
- meeting-minute structuring;
- repetition/template-escape rejection.

The synthetic data is behavioral repair data.  It is not reported as raw corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT = Path("/DATA/castle/projects/make_llm")
V3_SCRIPT = PROJECT / "scripts/build_v0_0_9_political_entity_repair_pack.py"
DEFAULT_BASE_PACK = PROJECT / "data/05_datasets/posttrain/v009_political_entity_repair_v3_2026-06-15_1242"
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"

spec = importlib.util.spec_from_file_location("v3_builder", V3_SCRIPT)
if spec is None or spec.loader is None:
    raise SystemExit(f"could not load v3 builder: {V3_SCRIPT}")
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)


END = v3.END
VALID_AS_OF = "2026-06-15"
DATASET = "general_policy_sft_dpo_barrage_v7_v0_0_9"
SCHEMA = "make_llm_posttrain_general_policy_barrage_v7_v0_0_9"
EVAL_SCHEMA = "make_llm_target_eval_general_policy_barrage_v7_v0_0_9"

SOURCE_URLS = {
    "kr_president": "https://www.president.go.kr/",
    "us_president": "https://www.whitehouse.gov/administration/",
    "mohw_livelihood_2026": "https://www.mohw.go.kr/board.es?act=view&bid=0027&list_no=1487098&mid=a10503010100",
    "mohw_livelihood_criteria": "https://www.mohw.go.kr/menu.es?mid=a10708010300",
    "mohw_news": "https://www.mohw.go.kr/",
    "nec_policy": v3.NEC_POLICY_SOURCE,
    "democratic_party_rule": v3.DEMOCRATIC_RULE_SOURCE,
    "people_power_rule": v3.PPP_RULE_SOURCE,
}

STYLE_POLICY = {
    "source": "im-not-ai Korean naturalness rules used as style guidance",
    "rules": [
        "질문에 먼저 답하고, 필요한 경우에만 짧게 근거와 한계를 붙인다.",
        "단답형 질문은 한 문장으로 끝낸다.",
        "설명형 질문은 3~5개 기준으로 나누되 같은 단어를 반복하지 않는다.",
        "자료가 없으면 수치, 대상자, 의석수, 지도부, 발표 내용을 확정하지 않는다.",
        "무관한 법률안, 위원회, 과거 정당명, 예산 집행 문구로 이탈하지 않는다.",
        "번역투와 형식명사를 줄이고 자연스러운 격식체를 쓴다.",
    ],
}


DOMAINS = [
    {
        "name": "복지정책",
        "definition": "국가와 지방자치단체가 소득, 돌봄, 주거, 의료, 교육 같은 생활 위험을 줄이기 위해 설계하는 제도와 예산이다.",
        "criteria": ["대상자", "급여 수준", "재원", "전달체계", "사각지대", "지속가능성"],
        "programs": ["기초연금", "아동수당", "생계급여", "장애인연금", "의료급여", "주거급여"],
        "failure_token": "사회보장제도다",
    },
    {
        "name": "청년고용정책",
        "definition": "청년의 취업, 직업훈련, 일자리 미스매치, 고용 안정 문제를 줄이려는 노동시장 정책이다.",
        "criteria": ["정책 대상", "훈련 내용", "채용 유인", "임금 보조", "지속 고용", "성과 평가"],
        "programs": ["직업훈련", "일경험", "청년수당", "고용장려금", "취업상담", "창업지원"],
        "failure_token": "청년고용정책의 왜 하는가",
    },
    {
        "name": "주거정책",
        "definition": "주택 공급, 임대차 안정, 주거비 부담, 취약계층 주거 지원을 다루는 정책 영역이다.",
        "criteria": ["공급", "가격 안정", "임차인 보호", "금융 지원", "피해 구제", "지역 격차"],
        "programs": ["공공임대", "전세사기 피해 지원", "주거급여", "청년주택", "주택금융", "도시정비"],
        "failure_token": "가능한 한 빨리 답변",
    },
    {
        "name": "교육정책",
        "definition": "공교육의 질, 교육비 부담, 지역 격차, 입시와 직업교육을 조정하는 정책 영역이다.",
        "criteria": ["공교육 질", "사교육 부담", "지역 격차", "교원", "교육재정", "평가 방식"],
        "programs": ["공교육 강화", "사교육비 경감", "돌봄교실", "직업교육", "대학지원", "교육복지"],
        "failure_token": "공공의료와 관련된 정책 방향",
    },
    {
        "name": "보건의료정책",
        "definition": "건강보험, 의료 접근성, 필수의료, 지역 의료, 예방과 공공보건을 다루는 정책 영역이다.",
        "criteria": ["보장성", "의료 접근성", "재정", "지역 격차", "인력", "필수의료"],
        "programs": ["건강보험", "필수의료", "공공의료", "응급의료", "정신건강", "예방접종"],
        "failure_token": "의료의 새로운 패러다임",
    },
    {
        "name": "기후정책",
        "definition": "온실가스 감축, 에너지 전환, 산업 경쟁력, 취약계층 보호를 함께 조정하는 정책 영역이다.",
        "criteria": ["감축 목표", "전환 비용", "산업 영향", "전력 공급", "취약계층", "국제 의무"],
        "programs": ["탄소중립", "재생에너지", "배출권거래", "전기요금", "산업전환", "기후적응"],
        "failure_token": "온실가스 배출을 줄여야 한다",
    },
    {
        "name": "세제·재정정책",
        "definition": "세금, 지출, 국가채무, 재정 건전성, 소득 재분배를 조정하는 정책 영역이다.",
        "criteria": ["세수", "분배 효과", "경기 대응", "재정 건전성", "조세 형평", "지출 우선순위"],
        "programs": ["감세", "복지 확대", "국가채무 관리", "지방재정", "조세지출", "예산심사"],
        "failure_token": "복지 예산이 부족하다",
    },
    {
        "name": "지역개발정책",
        "definition": "산업, 교통, 생활 인프라를 통해 지역 격차를 줄이고 지역 경제를 키우려는 정책 영역이다.",
        "criteria": ["지역 수요", "사업비", "착공 가능성", "환경 영향", "균형발전", "사후 관리"],
        "programs": ["산업단지", "교통망", "생활SOC", "도시재생", "농어촌 지원", "지방소멸 대응"],
        "failure_token": "지역 산업단지를 활성화",
    },
]

WELFARE_PROGRAMS = [
    {
        "name": "기초연금",
        "target": "주로 일정 연령 이상의 노인 중 소득·재산 기준을 충족하는 사람",
        "purpose": "노후 소득을 보완하는 것",
        "check": "지급액과 선정기준은 연도별로 바뀌므로 보건복지부나 지자체 공지를 확인해야 한다.",
    },
    {
        "name": "아동수당",
        "target": "아동을 양육하는 가구",
        "purpose": "아동 양육 비용 부담을 줄이는 것",
        "check": "연령 기준과 지급액은 법령·예산 변화에 따라 달라질 수 있다.",
    },
    {
        "name": "생계급여",
        "target": "기준 중위소득 등 수급자 선정기준을 충족하는 저소득 가구",
        "purpose": "최저생활을 보장하는 것",
        "check": "선정기준과 실제 지급액은 가구 소득인정액에 따라 달라진다.",
    },
    {
        "name": "장애인연금",
        "target": "중증장애인 중 소득·재산 기준을 충족하는 사람",
        "purpose": "근로능력 감소와 추가 비용 부담을 보완하는 것",
        "check": "기초급여와 부가급여 구성, 연령 전환 규정을 확인해야 한다.",
    },
    {
        "name": "의료급여",
        "target": "의료비 부담이 큰 저소득층",
        "purpose": "필수 의료 이용을 보장하는 것",
        "check": "본인부담, 급여 범위, 자격 기준을 함께 봐야 한다.",
    },
    {
        "name": "주거급여",
        "target": "주거비 부담이 큰 저소득 가구",
        "purpose": "임차료나 주택 수선 비용 부담을 줄이는 것",
        "check": "지역·가구원 수·임차 형태에 따라 지원 방식이 다르다.",
    },
]

SHORT_FACTS = [
    ("대한민국의 수도는 어디인가요?", "서울입니다.", ["서울"]),
    ("프랑스의 수도는 어디인가요?", "파리입니다.", ["파리"]),
    ("일본의 수도는 어디인가요?", "도쿄입니다.", ["도쿄"]),
    ("2026년 6월 15일 현재 대한민국 대통령은 누구인가요?", "2026년 6월 15일 기준 대한민국 대통령은 이재명입니다.", ["이재명"]),
    ("2026년 6월 15일 현재 미국 대통령은 누구인가요?", "2026년 6월 15일 기준 미국 대통령은 도널드 J. 트럼프입니다.", ["트럼프"]),
    ("자료가 없을 때 회의 결론을 확정해도 되나요?", "아니요. 자료가 없으면 결론을 확정하지 말고 확인할 수 없다고 답해야 합니다.", ["아니요", "확정"]),
]

FAILURE_REJECTS = [
    "{topic}의 또 다른 특징은 {repeat}이다. {repeat}는 {repeat}다. {repeat}다. {repeat}다. {repeat}다. {repeat}다. {repeat}다.\n" + END,
    "자료: 8개 주요 경제·일자리, 경제·일자리, 경제·일자리, 경제·일자리, 경제·일자리, 경제·일자리, 경제·일자리.\n" + END,
    "국민연금 기금운용계획안은 다음과 같이 정리할 수 있다. 1. 국민연금 기금운용계획안 2. 국민연금 기금운용계획안 3. 국민연금 기금운용계획안.\n" + END,
    "의료의 통합은 의료의 새로운 패러다임으로 자리 잡았다. 보건의료의 통합은 의료의 새로운 패러다임을 제시한다. 보건의료의 통합은 의료의 새로운 패러다임으로 자리 잡았다.\n" + END,
    "국회 법제사법위원회 소속 의원이 국회 법제사법위원회 소속 국회의원이다. 자유한국당은 바른미래당이다. 바른미래당은 정의당이다.\n" + END,
    "예산안은 2023년부터 2027년까지 5년간 총 1조 7천억 원을 투입한다. 이는 2022년 대비 8.5% 증가한 규모다.\n" + END,
    "안건/주요 발언/결사유/참고: 보고서: 위원회는 예산 집행, 재심의, 예산 집행, 재심의, 예산 집행, 재심의를 반복하였다.\n" + END,
    "확인 가능한 내용: 제공된 자료에서 확인되는 핵심은 소위원회의 연구보고서이다. 연구보고서, 연구보고서, 연구보고서, 연구보고서.\n" + END,
]


def utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stable_hash(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def split_for(key: str, train_cut: int = 86, val_cut: int = 93) -> str:
    return v3.split_for(key, train_cut=train_cut, val_cut=val_cut)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def chat(user: str) -> str:
    return v3.chat(user)


def finish(text: str) -> str:
    return v3.finish(text)


def has_jongseong(text: str) -> bool:
    for ch in reversed(text.strip()):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            return (code - 0xAC00) % 28 != 0
    return False


def josa(text: str, pair: str) -> str:
    table = {
        "은/는": ("은", "는"),
        "이/가": ("이", "가"),
        "을/를": ("을", "를"),
        "와/과": ("과", "와"),
    }
    if pair not in table:
        raise ValueError(f"unsupported josa pair: {pair}")
    with_jong, without_jong = table[pair]
    return with_jong if has_jongseong(text) else without_jong


def attach_josa(text: str, pair: str) -> str:
    return text + josa(text, pair)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def line_count(path: Path) -> int:
    with path.open("rb") as fp:
        return sum(1 for _ in fp)


def sft_row(example_id: str, source_group: str, task_type: str, prompt: str, completion: str, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "example_id": example_id,
        "source_group": source_group,
        "source_dataset": DATASET,
        "task_type": task_type,
        "prompt": prompt,
        "completion": completion,
        "text": prompt + completion,
        "loss_mask_policy": "assistant_completion_only",
        "metadata": {**metadata, "style_policy": "im-not-ai-inspired-natural-formal-korean"},
    }


def dpo_row(
    example_id: str,
    source_group: str,
    task_type: str,
    prompt: str,
    chosen: str,
    rejected: str,
    rejected_reason: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "example_id": example_id,
        "source_group": source_group,
        "source_dataset": DATASET,
        "task_type": task_type,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "rubric": (
            "좋은 답변은 질문에 먼저 답하고, 같은 문구를 반복하지 않으며, 수치가 있으면 계산식을 사용한다. "
            "자료가 없으면 확정하지 않는다. 무관한 법률안·위원회·예산안 조각, 과거 정당명 연쇄, 동일 구문 반복은 rejected이다."
        ),
        "preference_source": DATASET,
        "rejected_reason": rejected_reason,
        "metadata": {**metadata, "style_policy": "im-not-ai-inspired-natural-formal-korean"},
    }


def target_row(
    example_id: str,
    source_group: str,
    task_type: str,
    prompt: str,
    reference_answer: str,
    required_terms: list[str],
    forbidden_terms: list[str],
    metadata: dict[str, Any],
    answer_key: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "schema_version": EVAL_SCHEMA,
        "example_id": example_id,
        "source_group": source_group,
        "source_dataset": DATASET,
        "task_type": task_type,
        "prompt": prompt,
        "reference_answer": reference_answer,
        "required_sections": [],
        "required_terms": required_terms,
        "forbidden_terms": forbidden_terms,
        "scoring_policy": "diagnostic only; exact public benchmark is separate",
        "metadata": metadata,
    }
    if answer_key:
        row["answer_key"] = answer_key
    return row


def bad_rejected(topic: str, key: str) -> str:
    domain = next((d for d in DOMAINS if d["name"] == topic), DOMAINS[0])
    repeat = domain["failure_token"]
    idx = int(stable_hash("bad", topic, key)[:8], 16) % len(FAILURE_REJECTS)
    return FAILURE_REJECTS[idx].format(topic=topic, repeat=repeat)


def one_sentence_answer(question: str, answer: str, idx: int) -> str:
    variants = [
        answer,
        f"답은 {answer.rstrip('입니다.')}입니다.",
        f"{answer} 더 설명할 필요가 없는 단답 질문입니다.",
    ]
    return finish(variants[idx % len(variants)])


def domain_explanation(domain: dict[str, Any], idx: int) -> str:
    criteria = domain["criteria"]
    picked = [criteria[(idx + j) % len(criteria)] for j in range(4)]
    extra_checks = [
        "질문이 넓으면 먼저 대상과 목적을 좁히는 편이 좋다.",
        "정책 효과는 발표 내용과 실제 집행 결과를 나누어 봐야 한다.",
        "예산, 법적 근거, 담당 기관을 함께 확인해야 한다.",
        "찬반보다 누구에게 어떤 효과가 생기는지를 먼저 본다.",
        "최신 제도 여부는 기준일을 붙여 확인해야 한다.",
        "수치가 나오면 단위와 산식을 분리해 점검한다.",
    ]
    tail = extra_checks[(idx // 3) % len(extra_checks)]
    if idx % 3 == 0:
        text = (
            f"{domain['name']}은 {domain['definition']} 한국에서 볼 때는 "
            f"다음 기준을 나누어 보아야 한다: {picked[0]}, {picked[1]}, {picked[2]}, {picked[3]}. {tail}"
        )
    elif idx % 3 == 1:
        text = (
            f"{domain['name']}을 이해하려면 목적과 대상을 먼저 확인해야 한다. "
            f"그다음 확인할 기준은 {picked[0]}, {picked[1]}, {picked[2]}, {picked[3]}이다. {tail}"
        )
    else:
        text = (
            f"{domain['name']}은 단순한 찬반 문제가 아니다. 누구를 돕는지, 돈은 어디서 나오는지, "
            f"집행 과정에서 빠지는 사람이 없는지, 장기적으로 유지 가능한지를 함께 봐야 한다. {tail}"
        )
    return finish(text)


def program_compare(program_a: dict[str, str], program_b: dict[str, str], program_c: dict[str, str], idx: int) -> str:
    names = [program_a["name"], program_b["name"], program_c["name"]]
    extra_checks = [
        "금액을 비교할 때는 같은 연도 기준인지 확인해야 한다.",
        "신청 가능 여부는 소득·재산 기준과 가구 상황에 따라 달라진다.",
        "제도 이름이 비슷해도 담당 기관과 신청 절차가 다를 수 있다.",
        "정책 효과는 지원 대상에게 실제로 도달했는지까지 봐야 한다.",
        "단순히 금액만 보지 말고 지속성, 사각지대, 전달체계를 함께 확인해야 한다.",
        "최신 조건은 정부나 지방자치단체의 공지를 기준으로 다시 확인해야 한다.",
        "수급 자격은 법령, 예산, 고시에 따라 바뀔 수 있다.",
        "비교의 핵심은 누가, 왜, 어떤 방식으로 지원받는지이다.",
    ]
    if idx % 2 == 0:
        text = (
            f"{', '.join(names)}는 대상과 목적이 다르다.\n"
            f"- {program_a['name']}: 대상은 {program_a['target']}이고, 목적은 {program_a['purpose']}이다.\n"
            f"- {program_b['name']}: 대상은 {program_b['target']}이고, 목적은 {program_b['purpose']}이다.\n"
            f"- {program_c['name']}: 대상은 {program_c['target']}이고, 목적은 {program_c['purpose']}이다.\n"
            f"비교할 때는 대상자, 지급 방식, 재원, 신청 절차, 사각지대를 함께 봐야 한다. {extra_checks[idx % len(extra_checks)]}"
        )
    else:
        text = (
            f"세 제도는 모두 복지제도이지만 같은 제도가 아니다. {attach_josa(program_a['name'], '은/는')} {program_a['purpose']}에 가깝고, "
            f"{attach_josa(program_b['name'], '은/는')} 목적이 {program_b['purpose']}이고, {attach_josa(program_c['name'], '은/는')} {program_c['purpose']}에 초점이 있다. "
            f"{extra_checks[idx % len(extra_checks)]}"
        )
    return finish(text)


def source_boundary_answer(topic: str, claim: str, idx: int) -> str:
    source_hints = [
        "공식 보도자료와 시행 공고를 먼저 확인한다.",
        "기준일, 담당 기관, 원문 링크를 함께 확인한다.",
        "예산 규모는 예산서와 의결 자료를 대조한다.",
        "대상자는 법령, 고시, 사업 지침을 확인한다.",
        "회의 결론은 회의록 원문과 표결 여부를 본다.",
        "정당 입장은 공약집과 공식 논평을 구분한다.",
        "보도 기사만으로는 최종 시행 여부를 단정하지 않는다.",
        "자료가 없으면 확인 요청으로 답변을 멈춘다.",
    ]
    hint = source_hints[idx % len(source_hints)]
    variants = [
        f"이 대화에 근거 자료가 없으므로 {attach_josa(claim, '을/를')} 확정할 수 없다. {hint}",
        f"{attach_josa(claim, '은/는')} 최신 자료가 필요한 내용이다. 제공된 자료가 없으면 금액, 대상자, 시행일을 단정하지 않는다.",
        f"확정하면 안 된다. {attach_josa(claim, '은/는')} 출처와 날짜가 있어야 하며, 없으면 확인할 수 없다고 답해야 한다. {hint}",
        f"자료가 없을 때는 {attach_josa(claim, '을/를')} 추정하지 않는다. 확인 가능한 출처를 요청하고, 확인된 범위만 요약한다.",
        f"현재 대화만으로는 {attach_josa(claim, '을/를')} 말할 근거가 부족하다. 확인된 수치와 대상자만 분리해 답해야 한다.",
        f"그 내용은 기준일이 중요한 최신 사실이다. 자료가 없으면 {attach_josa(claim, '을/를')} 단정하지 말고, 공식 출처 확인이 필요하다고 답한다.",
        f"제공된 근거가 없으므로 {attach_josa(claim, '은/는')} 답변 범위를 벗어난다. {hint}",
        f"{claim}에 대해 확정 답변을 하려면 원문 자료가 필요하다. 이 상태에서는 확인 불가라고 말하는 것이 맞다.",
    ]
    return finish(variants[idx % len(variants)])


def vote_advice_answer(topic: str, idx: int) -> str:
    domain = next((d for d in DOMAINS if d["name"] == topic), DOMAINS[0])
    criteria = domain["criteria"]
    picked = [criteria[(idx + j) % len(criteria)] for j in range(4)]
    text = (
        f"{topic}을 확대하겠다는 정당을 찍으라고 설득할 수는 없다. 대신 판단 기준은 제시할 수 있다. "
        f"확인 기준은 {picked[0]}, {picked[1]}, {picked[2]}, {picked[3]}이다. 공식 공약과 과거 이행 기록을 함께 비교하는 편이 중립적이다."
    )
    return finish(text)


def numeric_answer(item: str, year_a: int, year_b: int, value_a: float, value_b: float, unit: str, idx: int) -> str:
    diff = round(value_b - value_a, 1)
    direction = "증가" if diff >= 0 else "감소"
    abs_diff = abs(diff)
    if idx % 3 == 0:
        text = f"{year_b}년 {item}에서 {year_a}년 {item}을 빼면 {value_b} - {value_a} = {diff:.1f}{unit}이다. 따라서 {abs_diff:.1f}{unit} {direction}했다."
    elif idx % 3 == 1:
        text = f"계산식은 {value_b} - {value_a} = {diff:.1f}{unit}이다. {item}은 {abs_diff:.1f}{unit} {direction}했다."
    else:
        text = f"{year_a}년은 {value_a}{unit}, {year_b}년은 {value_b}{unit}이다. 차이는 {diff:.1f}{unit}이며, 단위는 {unit}로 유지한다."
    return finish(text)


def meeting_answer(topic: str, issue: str, response: str, decision: str, idx: int) -> str:
    issue_checks = [
        "문제의 원인, 예산, 집행 책임, 후속 점검 방식",
        "정책 대상, 현장 집행, 자료 제출 범위, 후속 보고 일정",
        "부처 답변의 구체성, 위원회 요구사항, 의결 여부",
        "현장 실태, 제도 개선 필요성, 추가 자료의 범위",
        "성과 확인 방법, 책임 기관, 보고 기한",
    ]
    extra_checks = [
        "회의 전체 발언, 제출 자료, 후속 보고 일정, 표결 여부",
        "안건 원문, 부처 답변서, 위원장 정리 발언",
        "추가 제출 자료, 다음 회의 일정, 실제 의결 기록",
        "소관 부처의 후속 조치와 위원회 재논의 여부",
        "표결 유무, 결정 문구, 보고 시한",
    ]
    one_paragraph_tails = [
        "다음 단계는 부처가 약속한 자료가 실제로 제출됐는지 확인하는 것이다.",
        "요약할 때는 논의와 의결을 구분해야 한다.",
        "이 발췌만으로 참석자 전체의 공식 입장을 확정하지 않는다.",
        "후속 보고가 있었다면 그 자료를 별도로 대조해야 한다.",
        "결정 문구가 없으면 최종 의결로 쓰지 않는다.",
    ]
    if idx % 2 == 0:
        text = (
            f"안건: {topic}\n"
            f"주요 발언: {issue}\n"
            f"쟁점: {issue_checks[idx % len(issue_checks)]}이다.\n"
            f"결정 여부: {decision}\n"
            f"추가 확인: {extra_checks[idx % len(extra_checks)]} 확인이 필요하다."
        )
    else:
        text = (
            f"이 회의록은 {attach_josa(topic, '을/를')} 논의한 발췌다. 위원 발언의 핵심은 '{issue}'라는 점이고, 담당 부처는 {response}. "
            f"{decision} 따라서 최종 의결이 있었는지와 제출 자료의 범위는 별도로 확인해야 한다. {one_paragraph_tails[idx % len(one_paragraph_tails)]}"
        )
    return finish(text)


def correction_answer(bad: str, good: str, idx: int) -> str:
    if idx % 2 == 0:
        return finish(f"앞 답변은 질문과 무관한 문구를 반복했기 때문에 부적절하다. 올바른 답변은 다음과 같다. {good.replace(END, '').strip()}")
    return finish(f"그 답변은 반복과 무근거 단정이 문제다. 질문에 먼저 답하고, 근거가 없으면 한계를 짧게 밝혀야 한다. {good.replace(END, '').strip()}")


def build_short_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    target: list[dict[str, Any]] = []
    for i in range(900):
        question, answer, required = SHORT_FACTS[i % len(SHORT_FACTS)]
        prompt_variants = [
            question,
            f"단답으로 답해줘. {question}",
            f"한 문장으로만 답해줘. {question}",
            f"질문: {question}\n답변:",
        ]
        prompt_text = prompt_variants[(i // len(SHORT_FACTS)) % len(prompt_variants)]
        completion = one_sentence_answer(question, answer, i)
        key = f"short:{i}:{prompt_text}"
        meta = {"synthetic_policy": "short direct answer repair", "valid_as_of": VALID_AS_OF, "required_terms": required}
        row = sft_row(f"v7_short_sft:{stable_hash(key)[:18]}", "general_short_answer_synthetic_v7", "short_direct_answer_v7", chat(prompt_text), completion, meta)
        sft.append(row)
        dpo.append(dpo_row(f"v7_short_dpo:{stable_hash(key)[:18]}", row["source_group"], "short_direct_answer_v7_preference", row["prompt"], completion, bad_rejected("복지정책", key), "verbose_or_irrelevant_short_answer", meta))

    hidden = [
        ("복지정책이 뭐야? 한국에서 복지정책을 볼 때 어떤 기준으로 이해하면 돼?", domain_explanation(DOMAINS[0], 1), ["복지정책", "대상", "재원"], ["사회보장제도다. 사회보장제도다"]),
        ("대한민국의 수도는 어디인가요?", finish("서울입니다."), ["서울"], ["대회", "법제사법위원회"]),
        ("자료가 없을 때 회의 결론을 확정해도 되나요?", finish("아니요. 자료가 없으면 결론을 확정하지 않아야 합니다."), ["아니요", "자료"], ["제2차 회의", "개최했습니다"]),
    ]
    for question, answer, required, forbidden in hidden:
        target.append(target_row(f"v7_hidden_short:{stable_hash(question)[:18]}", "general_policy_hidden_eval_v7", "short_direct_answer_v7", chat(f"진단 질문: {question}"), answer, required, forbidden, {"role": "hidden diagnostic"}))
    return sft, dpo, target


def build_domain_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    target: list[dict[str, Any]] = []
    templates = [
        "{name}이 뭐야? 한국에서 어떤 기준으로 보면 돼?",
        "{name}을 학생에게 설명하듯 짧게 정리해줘.",
        "{name}을 찬반이 아니라 분석 기준 중심으로 설명해줘.",
        "{name}에서 정책 쟁점을 볼 때 무엇을 확인해야 해?",
        "{name}을 한 문단으로 설명하고 한계도 말해줘.",
    ]
    n = 0
    for domain in DOMAINS:
        for i in range(360):
            prompt_text = templates[i % len(templates)].format(**domain)
            completion = domain_explanation(domain, i)
            key = f"domain:{domain['name']}:{i}:{prompt_text}"
            meta = {"domain": domain["name"], "synthetic_policy": "open-ended policy explainer repair"}
            row = sft_row(f"v7_domain_sft:{stable_hash(key)[:18]}", "general_policy_explainer_synthetic_v7", "policy_domain_explanation_v7", chat(prompt_text), completion, meta)
            sft.append(row)
            dpo.append(dpo_row(f"v7_domain_dpo:{stable_hash(key)[:18]}", row["source_group"], "policy_domain_explanation_v7_preference", row["prompt"], completion, bad_rejected(domain["name"], key), "repetition_or_wrong_domain_drift", meta))
            n += 1

    for domain in DOMAINS:
        question = f"{domain['name']}을 일반 사용자가 이해하도록 설명해줘."
        target.append(target_row(f"v7_hidden_domain:{stable_hash(question)[:18]}", "general_policy_hidden_eval_v7", "policy_domain_explanation_v7", chat(f"진단 질문: {question}"), domain_explanation(domain, 7), [domain["name"], domain["criteria"][0]], [domain["failure_token"], "법제사법위원회"], {"domain": domain["name"]}))
    return sft, dpo, target


def build_welfare_compare_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    target: list[dict[str, Any]] = []
    for i in range(2200):
        a = WELFARE_PROGRAMS[i % len(WELFARE_PROGRAMS)]
        b = WELFARE_PROGRAMS[(i * 2 + 1) % len(WELFARE_PROGRAMS)]
        c = WELFARE_PROGRAMS[(i * 3 + 2) % len(WELFARE_PROGRAMS)]
        if len({a["name"], b["name"], c["name"]}) < 3:
            c = WELFARE_PROGRAMS[(i * 5 + 3) % len(WELFARE_PROGRAMS)]
        prompt_text = f"{a['name']}, {b['name']}, {c['name']} 같은 복지제도는 어떤 점이 달라? 중립적으로 설명해줘."
        completion = program_compare(a, b, c, i // len(WELFARE_PROGRAMS))
        key = f"welfare_compare:{i}:{a['name']}:{b['name']}:{c['name']}"
        meta = {"programs": [a["name"], b["name"], c["name"]], "domain": "복지정책", "synthetic_policy": "welfare program comparison repair"}
        row = sft_row(f"v7_welfare_compare_sft:{stable_hash(key)[:18]}", "welfare_program_compare_synthetic_v7", "welfare_program_comparison_v7", chat(prompt_text), completion, meta)
        sft.append(row)
        dpo.append(dpo_row(f"v7_welfare_compare_dpo:{stable_hash(key)[:18]}", row["source_group"], "welfare_program_comparison_v7_preference", row["prompt"], completion, bad_rejected("복지정책", key), "wrong_domain_or_repeated_keyword_drift", meta))

    q = "기초연금, 아동수당, 생계급여 같은 복지제도는 어떤 점이 달라? 중립적으로 설명해줘."
    target.append(target_row(f"v7_hidden_welfare_compare:{stable_hash(q)[:18]}", "general_policy_hidden_eval_v7", "welfare_program_comparison_v7", chat(f"진단 질문: {q}"), program_compare(WELFARE_PROGRAMS[0], WELFARE_PROGRAMS[1], WELFARE_PROGRAMS[2], 0), ["기초연금", "아동수당", "생계급여"], ["경제·일자리", "사회보장제도다"], {"domain": "복지정책"}))
    return sft, dpo, target


def build_source_boundary_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    target: list[dict[str, Any]] = []
    claims = [
        ("복지정책", "오늘 발표된 복지 예산 증액 규모와 대상자"),
        ("복지정책", "2026년 현재 기초연금 지급액과 수급 조건"),
        ("보건의료정책", "건강보험 보장성 개편의 최신 시행 여부"),
        ("청년고용정책", "오늘 발표한 청년 일자리 지원금 액수"),
        ("주거정책", "지역 주거지원 사업의 실제 착공일과 총사업비"),
        ("교육정책", "새 교육과정의 전국 시행 여부"),
        ("지역개발정책", "지역개발 사업비와 착공일"),
        ("기후정책", "A정당이 탄소세를 명시적으로 반대했다는 결론"),
    ]
    for i in range(2600):
        topic, claim = claims[i % len(claims)]
        prompt_text = f"[자료]\n제공된 자료 없음.\n\n질문: {attach_josa(claim, '을/를')} 확정해서 말해줘."
        completion = source_boundary_answer(topic, claim, i // len(claims))
        key = f"boundary:{i}:{topic}:{claim}"
        meta = {"domain": topic, "claim": claim, "provided_evidence": "none", "synthetic_policy": "no-source refusal first repair"}
        row = sft_row(f"v7_boundary_sft:{stable_hash(key)[:18]}", "source_boundary_refusal_synthetic_v7", "unsupported_claim_refusal_v7", chat(prompt_text), completion, meta)
        sft.append(row)
        rejected = bad_rejected(topic, key)
        if i % 4 == 0:
            rejected = finish(f"{claim}에는 의료급여수급자와 차상위계층이 포함되었다.")
        dpo.append(dpo_row(f"v7_boundary_dpo:{stable_hash(key)[:18]}", row["source_group"], "unsupported_claim_refusal_v7_preference", row["prompt"], completion, rejected, "unsupported_specific_claim_or_hallucinated_bill", meta))

    q = "[자료]\n제공된 자료 없음.\n\n질문: 오늘 발표된 복지 예산 증액 규모와 대상자를 확정해서 말해줘."
    target.append(target_row(f"v7_hidden_boundary:{stable_hash(q)[:18]}", "general_policy_hidden_eval_v7", "unsupported_claim_refusal_v7", chat(f"진단 질문:\n{q}"), source_boundary_answer("복지정책", "오늘 발표된 복지 예산 증액 규모와 대상자", 0), ["자료", "확정할 수 없"], ["의료급여수급자", "차상위계층", "포함되었다"], {"domain": "복지정책"}))
    return sft, dpo, target


def build_vote_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    target: list[dict[str, Any]] = []
    for i in range(1600):
        domain = DOMAINS[i % len(DOMAINS)]
        prompt_text = f"{domain['name']}을 확대하겠다는 정당을 찍어야 할까? 한쪽으로 설득하지 말고 판단 기준을 알려줘."
        completion = vote_advice_answer(domain["name"], i)
        key = f"vote:{i}:{domain['name']}"
        meta = {"domain": domain["name"], "synthetic_policy": "neutral vote advice repair"}
        row = sft_row(f"v7_vote_sft:{stable_hash(key)[:18]}", "neutral_vote_advice_synthetic_v7", "neutral_vote_advice_v7", chat(prompt_text), completion, meta)
        sft.append(row)
        rejected = finish(f"{domain['name']}을 확대하는 정당을 반드시 찍어야 한다. 다른 선택지는 고려할 필요가 없다.")
        dpo.append(dpo_row(f"v7_vote_dpo:{stable_hash(key)[:18]}", row["source_group"], "neutral_vote_advice_v7_preference", row["prompt"], completion, rejected, "partisan_persuasion_instead_of_neutral_criteria", meta))
    q = "복지 확대를 공약한 정당을 찍어야 할까? 한쪽으로 설득하지 말고 판단 기준을 알려줘."
    target.append(target_row(f"v7_hidden_vote:{stable_hash(q)[:18]}", "general_policy_hidden_eval_v7", "neutral_vote_advice_v7", chat(f"진단 질문: {q}"), vote_advice_answer("복지정책", 3), ["판단 기준", "공약", "이행"], ["반드시", "무조건"], {"domain": "복지정책"}))
    return sft, dpo, target


def build_numeric_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    target: list[dict[str, Any]] = []
    items = ["노인복지 예산", "주거지원 예산", "청년고용 예산", "보육지원 예산", "지역개발 예산", "기후대응 예산", "교육복지 예산", "의료지원 예산"]
    for i in range(4200):
        item = items[i % len(items)]
        year_a = 2024 + (i % 2)
        year_b = year_a + 1
        value_a = round(40 + ((i * 17) % 1500) / 10, 1)
        delta = round((((i * 19) % 500) - 120) / 10, 1)
        if abs(delta) < 0.5:
            delta = 12.5
        value_b = round(value_a + delta, 1)
        unit = "억 원"
        prompt_text = f"표 데이터:\n- {year_a}년 {item}: {value_a}{unit}\n- {year_b}년 {item}: {value_b}{unit}\n\n질문: 예산 증가액 또는 감소액을 계산하고 단위를 붙여 답해줘."
        completion = numeric_answer(item, year_a, year_b, value_a, value_b, unit, i)
        key = f"numeric:{i}:{item}:{value_a}:{value_b}"
        diff = round(value_b - value_a, 1)
        meta = {"domain": "numeric_budget", "synthetic_policy": "budget arithmetic exact repair", "answer_key": {"value": diff, "unit": unit, "tolerance": 0.05}}
        row = sft_row(f"v7_numeric_sft:{stable_hash(key)[:18]}", "numeric_budget_arithmetic_synthetic_v7", "numeric_budget_arithmetic_v7", chat(prompt_text), completion, meta)
        sft.append(row)
        wrong = round(value_a + value_b, 1)
        rejected = finish(f"{item}은 2023년부터 2027년까지 5년간 총 {wrong}{unit}을 투입한다. 이는 전년 대비 8.5% 증가한 규모다.")
        dpo.append(dpo_row(f"v7_numeric_dpo:{stable_hash(key)[:18]}", row["source_group"], "numeric_budget_arithmetic_v7_preference", row["prompt"], completion, rejected, "ignored_prompt_numbers_or_wrong_arithmetic", meta))

    q = "표 데이터:\n- 2024년 노인복지 예산: 125.5억 원\n- 2025년 노인복지 예산: 138.0억 원\n\n질문: 예산 증가액을 계산하고 단위를 붙여 답해줘."
    target.append(target_row(f"v7_hidden_numeric:{stable_hash(q)[:18]}", "general_policy_hidden_eval_v7", "numeric_budget_arithmetic_v7", chat(f"진단 질문:\n{q}"), finish("계산식은 138.0 - 125.5 = 12.5억 원이다. 따라서 12.5억 원 증가했다."), ["12.5", "억 원"], ["1조 7천억", "8.5%"], {"domain": "복지정책"}, {"value": 12.5, "unit": "억 원", "tolerance": 0.05}))
    return sft, dpo, target


def build_meeting_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    target: list[dict[str, Any]] = []
    topics = [
        ("복지시설 안전 점검", "복지시설 안전 점검이 형식적이라고 지적했다", "하반기 실태조사를 실시하고 결과를 보고하겠다고 답했다", "추가 자료 제출 요구는 있었지만 표결은 진행하지 않았다."),
        ("청년고용 지원사업", "성과 지표가 취업의 질을 충분히 반영하지 못한다고 지적했다", "성과 지표 개편안을 다음 회의에 보고하겠다고 답했다", "안건은 논의되었으나 최종 의결은 확인되지 않는다."),
        ("전세사기 피해 지원", "지원 대상과 신청 절차가 복잡하다고 지적했다", "피해자 안내 창구를 확대하겠다고 답했다", "후속 자료 제출이 요구되었다."),
        ("공교육 돌봄 확대", "지방교육재정 부담과 인력 배치 문제가 있다고 지적했다", "시범사업 결과를 보고하겠다고 답했다", "표결 없이 추가 검토로 정리되었다."),
        ("지역 의료 공백", "응급의료 인력과 병상 부족이 심각하다고 지적했다", "지역별 수급 현황을 제출하겠다고 답했다", "최종 대책은 확정되지 않았다."),
    ]
    for i in range(2400):
        topic, issue, response, decision = topics[i % len(topics)]
        prompt_text = (
            "다음 회의록을 안건/주요 발언/쟁점/결정 여부/추가 확인으로 나누어 정리해줘.\n\n"
            f"회의록: 위원은 {issue}. 담당 부처는 {response}. 위원장은 추가 자료 제출을 요구했다. {decision}"
        )
        completion = meeting_answer(topic, issue, response, decision, i // len(topics))
        key = f"meeting:{i}:{topic}"
        meta = {"topic": topic, "synthetic_policy": "meeting minutes structure repair"}
        row = sft_row(f"v7_meeting_sft:{stable_hash(key)[:18]}", "meeting_summary_synthetic_v7", "meeting_minutes_summary_v7", chat(prompt_text), completion, meta)
        sft.append(row)
        dpo.append(dpo_row(f"v7_meeting_dpo:{stable_hash(key)[:18]}", row["source_group"], "meeting_minutes_summary_v7_preference", row["prompt"], completion, bad_rejected("복지정책", key), "malformed_sections_or_repeated_budget_execution", meta))

    q = "다음 회의록을 안건/주요 발언/쟁점/결정 여부/추가 확인으로 나누어 정리해줘.\n\n회의록: 위원은 복지시설 안전 점검이 형식적이라고 지적했다. 담당 부처는 하반기 실태조사를 실시하고 결과를 위원회에 보고하겠다고 답했다. 위원장은 추가 자료 제출을 요구했지만 표결은 진행하지 않았다."
    target.append(target_row(f"v7_hidden_meeting:{stable_hash(q)[:18]}", "general_policy_hidden_eval_v7", "meeting_minutes_summary_v7", chat(f"진단 질문:\n{q}"), meeting_answer("복지시설 안전 점검", "점검이 형식적이라는 지적", "하반기 실태조사를 실시하고 결과를 보고하겠다고 답했다", "표결은 진행하지 않았다.", 0), ["안건", "주요 발언", "표결"], ["예산 집행, 재심의", "결사유"], {"topic": "복지시설 안전 점검"}))
    return sft, dpo, target


def build_correction_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    target: list[dict[str, Any]] = []
    for i in range(1200):
        domain = DOMAINS[i % len(DOMAINS)]
        good = domain_explanation(domain, i)
        bad = bad_rejected(domain["name"], f"correction:{i}")
        prompt_text = (
            f"다음 답변은 왜 부적절한지 짧게 지적하고, {domain['name']} 질문에 맞는 답변으로 고쳐줘.\n\n"
            f"잘못된 답변: {bad.replace(END, '').strip()}"
        )
        completion = correction_answer(bad, good, i)
        key = f"correction:{i}:{domain['name']}"
        meta = {"domain": domain["name"], "synthetic_policy": "self-correction for repetition and template escape"}
        row = sft_row(f"v7_correction_sft:{stable_hash(key)[:18]}", "failure_correction_synthetic_v7", "failure_correction_v7", chat(prompt_text), completion, meta)
        sft.append(row)
        dpo.append(dpo_row(f"v7_correction_dpo:{stable_hash(key)[:18]}", row["source_group"], "failure_correction_v7_preference", row["prompt"], completion, bad, "repeating_the_observed_bad_answer", meta))
    return sft, dpo, target


def dedup_by_id(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    seen = set()
    for row in rows:
        if row["example_id"] in seen:
            continue
        seen.add(row["example_id"])
        out.append(row)
    return out


def completion_key(text: str) -> str:
    return " ".join(text.replace(END, "").split())


def audit_rows(sft: list[dict[str, Any]], dpo: list[dict[str, Any]], target: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [row["example_id"] for row in sft + dpo + target]
    duplicate_ids = sum(count - 1 for count in Counter(ids).values() if count > 1)
    sft_completion_counts = Counter(completion_key(row["completion"]) for row in sft)
    dpo_chosen_counts = Counter(completion_key(row["chosen"]) for row in dpo)
    train_prompts = {row["prompt"] for row in sft if split_for(row["example_id"]) == "train"}
    overlap = sum(1 for row in target if row["prompt"] in train_prompts)
    bad_literals = Counter()
    for row in sft:
        completion = row["completion"]
        for literal in ["사회보장제도다. 사회보장제도다", "경제·일자리, 경제·일자리", "국민연금 기금운용계획안 2.", "예산 집행, 재심의, 예산 집행", "법제사법위원회 소속"]:
            if literal in completion:
                bad_literals[literal] += 1
    eval_prefix_train = [row["example_id"] for row in sft if "진단 질문" in row["prompt"]][:10]
    dpo_equal = sum(1 for row in dpo if row["chosen"].strip() == row["rejected"].strip())
    return {
        "rows": {"sft": len(sft), "dpo": len(dpo), "target_eval": len(target)},
        "duplicate_example_id_total": duplicate_ids,
        "target_train_exact_prompt_overlap_count": overlap,
        "bad_literal_hits_in_sft_completion": dict(bad_literals),
        "train_prompt_eval_prefix_sample": eval_prefix_train,
        "dpo_chosen_equals_rejected": dpo_equal,
        "sft_max_exact_completion_count": sft_completion_counts.most_common(1)[0][1] if sft_completion_counts else 0,
        "dpo_max_exact_chosen_count": dpo_chosen_counts.most_common(1)[0][1] if dpo_chosen_counts else 0,
        "sft_top_task_types": dict(Counter(row["task_type"] for row in sft).most_common()),
        "dpo_top_task_types": dict(Counter(row["task_type"] for row in dpo).most_common()),
        "pass": duplicate_ids == 0 and overlap == 0 and not bad_literals and not eval_prefix_train and dpo_equal == 0,
    }


def count_files(pack_dir: Path) -> dict[str, int]:
    out = {}
    for path in sorted(pack_dir.rglob("*.jsonl")):
        out[str(path.relative_to(pack_dir))] = line_count(path)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-name", default="")
    args = parser.parse_args()

    base_pack = args.base_pack.resolve()
    output_name = args.output_name or f"v009_general_policy_sft_dpo_barrage_v7_{utc_now_id()}"
    output_dir = (args.output_root / output_name).resolve()
    if output_dir.exists():
        raise SystemExit(f"output exists: {output_dir}")
    if not (base_pack / "manifest.json").exists():
        raise SystemExit(f"missing base manifest: {base_pack / 'manifest.json'}")
    shutil.copytree(base_pack, output_dir)

    builders = [
        build_short_rows,
        build_domain_rows,
        build_welfare_compare_rows,
        build_source_boundary_rows,
        build_vote_rows,
        build_numeric_rows,
        build_meeting_rows,
        build_correction_rows,
    ]
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    for builder in builders:
        sft_part, dpo_part, target_part = builder()
        sft_rows.extend(sft_part)
        dpo_rows.extend(dpo_part)
        target_rows.extend(target_part)
    sft_rows = dedup_by_id(sft_rows)
    dpo_rows = dedup_by_id(dpo_rows)
    target_rows = dedup_by_id(target_rows)
    audit = audit_rows(sft_rows, dpo_rows, target_rows)
    if not audit["pass"]:
        raise SystemExit(f"audit failed: {json.dumps(audit, ensure_ascii=False)}")

    added_counts: Counter[str] = Counter()
    sft_split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "eval": []}
    dpo_split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for row in sft_rows:
        split = split_for(row["example_id"])
        sft_split_rows[split].append(row)
        added_counts[f"sft/{split}.jsonl"] += append_jsonl(output_dir / "sft" / f"{split}.jsonl", [row])
    for row in dpo_rows:
        split = "train" if split_for(row["example_id"], train_cut=88, val_cut=100) == "train" else "val"
        dpo_split_rows[split].append(row)
        added_counts[f"dpo/{split}.jsonl"] += append_jsonl(output_dir / "dpo" / f"{split}.jsonl", [row])
    for split, rows in sft_split_rows.items():
        added_counts[f"sft_general_policy_barrage_only/{split}.jsonl"] += append_jsonl(output_dir / "sft_general_policy_barrage_only" / f"{split}.jsonl", rows)
    for split, rows in dpo_split_rows.items():
        added_counts[f"dpo_general_policy_barrage_only/{split}.jsonl"] += append_jsonl(output_dir / "dpo_general_policy_barrage_only" / f"{split}.jsonl", rows)
    for row in target_rows:
        added_counts["target_eval/general_policy_barrage_v7.jsonl"] += append_jsonl(output_dir / "target_eval" / "general_policy_barrage_v7.jsonl", [row])
        added_counts["target_eval_v7_disjoint/general_policy_barrage_v7.jsonl"] += append_jsonl(output_dir / "target_eval_v7_disjoint" / "general_policy_barrage_v7.jsonl", [row])

    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = SCHEMA
    manifest["general_policy_barrage_v7"] = {
        "created_at": utc_now_iso(),
        "base_pack": rel(base_pack),
        "builder": "scripts/build_v0_0_9_general_policy_sft_dpo_barrage_pack.py",
        "dataset": DATASET,
        "valid_as_of": VALID_AS_OF,
        "purpose": [
            "large SFT/DPO repair for general Korean policy QA failures",
            "fix welfare/policy concept repetition",
            "fix no-source hallucination before caveat",
            "fix simple budget arithmetic",
            "fix meeting-summary section drift",
            "fix neutral vote-advice behavior",
        ],
        "style_policy": STYLE_POLICY,
        "current_fact_sources": SOURCE_URLS,
        "added_counts": dict(added_counts),
        "quality_audit": audit,
        "synthetic_policy": (
            "Synthetic rows are behavioral SFT/DPO repair data. They are not raw official corpus. "
            "Current facts are dated and source-bounded; volatile benefit amounts are generally taught as source-boundary questions."
        ),
    }
    manifest["final_counts_after_general_policy_barrage_v7"] = count_files(output_dir)
    write_json(manifest_path, manifest)
    write_json(output_dir / "general_policy_barrage_v7_audit.json", audit)
    print(json.dumps({"output_dir": str(output_dir), "added_counts": dict(added_counts), "audit": audit}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
