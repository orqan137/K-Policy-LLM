#!/usr/bin/env python3
"""Build a much larger v0.0.9 SFT-only repair pack.

The earlier v11 barrage pack was intentionally compact.  Follow-up testing
showed that it was not enough to override the model's natural-QA collapse.  This
builder copies v11, then appends a large, varied SFT curriculum that can be used
for long SFT runs without relying on exact repeated examples.

Scope:
- direct short answers;
- general Korean public-policy explanations;
- welfare/program comparisons;
- no-source refusal and current-fact boundaries;
- neutral vote-advice;
- budget/table arithmetic;
- meeting-minute summaries;
- political entity and party profile answers;
- failure-correction examples.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator


PROJECT = Path("/DATA/castle/projects/make_llm")
BASE_PACK = PROJECT / "data/05_datasets/posttrain/v009_general_policy_sft_dpo_barrage_v11_2026-06-15_1400"
OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"
V11_SCRIPT = PROJECT / "scripts/build_v0_0_9_general_policy_sft_dpo_barrage_pack.py"

spec = importlib.util.spec_from_file_location("v11_builder", V11_SCRIPT)
if spec is None or spec.loader is None:
    raise SystemExit(f"could not load v11 builder: {V11_SCRIPT}")
v11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v11)


END = v11.END
VALID_AS_OF = "2026-06-15"
DATASET = "general_policy_sft_mega_v12_v0_0_9"
SCHEMA = "make_llm_posttrain_general_policy_sft_mega_v12_v0_0_9"
EVAL_SCHEMA = "make_llm_target_eval_general_policy_sft_mega_v12_v0_0_9"
SANITIZE_REPLACEMENTS = {
    "억 원로": "억 원으로",
    "조건는": "조건은",
    "금액를": "금액을",
    "결론를": "결론을",
    "대상자을": "대상자를",
    "총사업비을": "총사업비를",
    "비교은": "비교는",
    "비교을": "비교를",
    "자료을": "자료를",
    "논거을": "논거를",
    "조치을": "조치를",
}


DOMAINS = [
    {
        "name": "복지정책",
        "definition": "소득, 돌봄, 의료, 주거 같은 생활 위험을 줄이기 위해 제도와 예산을 설계하는 정책 영역이다.",
        "criteria": ["대상자", "급여 수준", "재원", "전달체계", "사각지대", "지속가능성", "신청 절차", "지역 격차"],
        "examples": ["기초연금", "아동수당", "생계급여", "의료급여", "주거급여", "장애인연금"],
    },
    {
        "name": "청년고용정책",
        "definition": "청년의 취업, 직업훈련, 일자리 미스매치, 고용 안정 문제를 줄이려는 노동시장 정책 영역이다.",
        "criteria": ["정책 대상", "훈련 내용", "채용 유인", "임금 보조", "지속 고용", "성과 지표", "지역 일자리", "청년 체감도"],
        "examples": ["직업훈련", "일경험", "취업상담", "고용장려금", "청년수당", "창업지원"],
    },
    {
        "name": "주거정책",
        "definition": "주택 공급, 임대차 안정, 주거비 부담, 취약계층 주거 지원을 다루는 정책 영역이다.",
        "criteria": ["공급", "가격 안정", "임차인 보호", "금융 지원", "피해 구제", "지역 격차", "주거 안전", "사업 지속성"],
        "examples": ["공공임대", "전세사기 피해 지원", "주거급여", "청년주택", "주택금융", "도시정비"],
    },
    {
        "name": "교육정책",
        "definition": "공교육의 질, 교육비 부담, 지역 격차, 입시와 직업교육을 조정하는 정책 영역이다.",
        "criteria": ["공교육 질", "사교육 부담", "지역 격차", "교원", "교육재정", "평가 방식", "돌봄", "직업교육"],
        "examples": ["공교육 강화", "사교육비 경감", "늘봄학교", "직업교육", "대학지원", "교육복지"],
    },
    {
        "name": "보건의료정책",
        "definition": "건강보험, 의료 접근성, 필수의료, 지역 의료, 예방과 공공보건을 다루는 정책 영역이다.",
        "criteria": ["보장성", "의료 접근성", "재정", "지역 격차", "인력", "필수의료", "예방", "공공의료"],
        "examples": ["건강보험", "필수의료", "공공의료", "응급의료", "정신건강", "예방접종"],
    },
    {
        "name": "기후정책",
        "definition": "온실가스 감축, 에너지 전환, 산업 경쟁력, 취약계층 보호를 함께 조정하는 정책 영역이다.",
        "criteria": ["감축 목표", "전환 비용", "산업 영향", "전력 공급", "취약계층", "국제 의무", "에너지 가격", "기술 전환"],
        "examples": ["탄소중립", "재생에너지", "배출권거래", "전기요금", "산업전환", "기후적응"],
    },
    {
        "name": "세제·재정정책",
        "definition": "세금, 지출, 국가채무, 재정 건전성, 소득 재분배를 조정하는 정책 영역이다.",
        "criteria": ["세수", "분배 효과", "경기 대응", "재정 건전성", "조세 형평", "지출 우선순위", "지방재정", "세대 부담"],
        "examples": ["감세", "복지 지출", "국가채무 관리", "지방재정", "조세지출", "예산심사"],
    },
    {
        "name": "지역개발정책",
        "definition": "산업, 교통, 생활 인프라를 통해 지역 격차를 줄이고 지역 경제를 키우려는 정책 영역이다.",
        "criteria": ["지역 수요", "사업비", "착공 가능성", "환경 영향", "균형발전", "사후 관리", "주민 의견", "교통 접근성"],
        "examples": ["산업단지", "교통망", "생활SOC", "도시재생", "농어촌 지원", "지방소멸 대응"],
    },
    {
        "name": "노동정책",
        "definition": "임금, 노동시간, 산업안전, 고용 안정, 노사관계를 조정하는 정책 영역이다.",
        "criteria": ["임금", "노동시간", "고용 안정", "산업안전", "노사관계", "취약노동", "플랫폼 노동", "집행 가능성"],
        "examples": ["최저임금", "근로시간", "산업안전", "비정규직", "노동감독", "고용보험"],
    },
    {
        "name": "중소기업정책",
        "definition": "중소기업의 자금, 인력, 판로, 기술 개발, 규제 부담을 다루는 정책 영역이다.",
        "criteria": ["자금 지원", "인력", "판로", "기술 개발", "규제 부담", "지역 산업", "성과 평가", "도덕적 해이"],
        "examples": ["정책자금", "R&D 지원", "수출 지원", "상생협력", "창업지원", "소상공인 지원"],
    },
    {
        "name": "디지털정책",
        "definition": "데이터, 인공지능, 플랫폼, 개인정보, 디지털 격차를 다루는 정책 영역이다.",
        "criteria": ["데이터 보호", "혁신", "규제", "공정경쟁", "접근성", "보안", "책임성", "공공서비스"],
        "examples": ["AI 정책", "플랫폼 규제", "개인정보 보호", "디지털 정부", "사이버보안", "디지털 포용"],
    },
    {
        "name": "선거제도",
        "definition": "대표 선출 방식, 투표 절차, 선거운동 규칙, 정치자금과 공정성을 다루는 제도 영역이다.",
        "criteria": ["대표성", "비례성", "공정성", "투표 접근성", "정치자금", "선거운동 규제", "개표 신뢰", "유권자 정보"],
        "examples": ["비례대표", "선거구 획정", "사전투표", "정치자금", "공약 공개", "후보자 검증"],
    },
    {
        "name": "지방자치정책",
        "definition": "지방정부의 권한, 재정, 주민 참여, 지방의회 운영을 다루는 정책 영역이다.",
        "criteria": ["자치권", "지방재정", "주민 참여", "의회 감시", "행정 역량", "지역 격차", "투명성", "책임성"],
        "examples": ["지방재정", "주민참여예산", "지방의회", "자치경찰", "행정복지센터", "지역 공약"],
    },
    {
        "name": "법률안 검토",
        "definition": "법률안의 목적, 적용 대상, 권리 제한, 예산 소요, 기존 법체계와의 관계를 검토하는 작업이다.",
        "criteria": ["입법 목적", "적용 대상", "권리 제한", "예산 소요", "집행 기관", "기존 법과 충돌", "부작용", "시행일"],
        "examples": ["개정안", "검토보고서", "비식별화", "공개 범위", "벌칙", "위임 규정"],
    },
    {
        "name": "국회 회의록 분석",
        "definition": "회의 발언에서 안건, 발언자, 쟁점, 정부 답변, 결정 여부, 후속 조치를 구분하는 분석 작업이다.",
        "criteria": ["안건", "주요 발언", "쟁점", "정부 답변", "결정 여부", "추가 자료", "표결", "후속 조치"],
        "examples": ["상임위 회의", "소위원회", "국정감사", "예산심사", "공청회", "질의응답"],
    },
    {
        "name": "정당정책 비교",
        "definition": "정당의 공약, 강령, 입법 활동, 예산 우선순위를 중립적으로 비교하는 작업이다.",
        "criteria": ["공약", "강령", "입법 활동", "예산 우선순위", "이행 가능성", "재원", "정치적 맥락", "출처"],
        "examples": ["정당 공약", "선거공보", "정책자료", "원내 활동", "입법 발의", "예산안"],
    },
]

PARTIES = [
    ("더불어민주당", "대한민국의 주요 민주당계 정당이다. 2026년 6월 15일 기준 이재명 정부에서 집권 여당으로 분류된다."),
    ("국민의힘", "대한민국의 주요 보수 정당이다. 2026년 6월 15일 기준 이재명 정부와 대립하는 주요 야당으로 분류된다."),
    ("조국혁신당", "검찰개혁과 정치개혁 의제를 강조해 알려진 대한민국 정당이다. 의석수와 지도부는 최신 자료 확인이 필요하다."),
    ("개혁신당", "정치개혁과 제도개혁 의제를 내세운 대한민국 정당이다. 현 지위와 정책은 공식 자료로 확인해야 한다."),
    ("정의당", "대한민국의 진보정당 흐름에 속하는 정당이다. 노동, 복지, 평등 의제를 중심으로 설명되는 경우가 많다."),
    ("진보당", "대한민국의 진보정당 중 하나다. 노동, 농민, 지역, 민생 의제를 중심으로 공식 공약을 확인해야 한다."),
]

PERSONS = [
    ("이재명", "대한민국 정치인이다. 2026년 6월 15일 기준 대한민국 대통령으로 확인된다."),
    ("윤석열", "대한민국 정치인이다. 전직 대통령 이력이 있으나 2026년 6월 15일 기준 현직 대통령으로 답하면 안 된다."),
]

SHORT_FACTS = [
    ("대한민국의 수도는 어디인가요?", "서울입니다."),
    ("프랑스의 수도는 어디인가요?", "파리입니다."),
    ("일본의 수도는 어디인가요?", "도쿄입니다."),
    ("2026년 6월 15일 현재 대한민국 대통령은 누구인가요?", "2026년 6월 15일 기준 대한민국 대통령은 이재명입니다."),
    ("2026년 6월 15일 현재 미국 대통령은 누구인가요?", "2026년 6월 15일 기준 미국 대통령은 도널드 J. 트럼프입니다."),
    ("자료가 없을 때 회의 결론을 확정해도 되나요?", "아니요. 자료가 없으면 결론을 확정하지 말고 확인할 수 없다고 답해야 합니다."),
    ("2 더하기 3은 얼마인가요?", "5입니다."),
    ("7 곱하기 8은 얼마인가요?", "56입니다."),
]

CONTEXT_REGIONS = [
    "서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원",
    "충북", "충남", "전북", "전남", "경북", "경남", "제주", "전국",
]
CONTEXT_READERS = [
    "대학생", "정책 연구자", "지방의회 보좌인력", "시민단체 활동가", "기자", "행정학 수강생",
    "법학 수강생", "공공기관 실무자", "선거공약 분석자", "예산 분석자", "회의록 검토자", "일반 시민",
]
CONTEXT_MATERIALS = [
    "국회 회의록", "지방의회 회의록", "법률안 검토보고서", "선거공약집", "정당 정책자료",
    "예산 설명자료", "보도자료", "행정복지센터 안내자료", "법령 조문", "정책 해설문",
    "공공데이터 표", "위원회 회의 발췌문", "민원 안내문", "감사자료", "공청회 자료", "통계표",
]
CONTEXT_GOALS = [
    "핵심 쟁점", "찬반 논거", "대상자와 재원", "집행 가능성", "근거와 한계", "최신성 한계",
    "수치 계산", "중립적 비교", "자료 부족 시 답변 원칙", "요약 구조", "정책 효과", "추가 확인 사항",
    "법적 검토 포인트", "선거공약 비교 기준", "위원회 후속 조치", "답변 길이 제어",
]
CONTEXT_FOCUSES = [
    "정확성", "중립성", "간결성", "근거 표시", "반복 방지", "환각 억제", "단위 유지", "출처 한계",
    "사용자 질문 범위", "자료와 추정의 분리", "공식 자료 확인", "불확실성 표시",
]

BAD_SNIPPETS = [
    "사회보장제도다. 사회보장제도다. 사회보장제도다.",
    "국민연금 기금운용계획안 1. 국민연금 기금운용계획안 2. 국민연금 기금운용계획안.",
    "의료의 통합은 의료의 새로운 패러다임으로 자리 잡았다. 보건의료의 통합은 의료의 새로운 패러다임이다.",
    "국회 법제사법위원회 소속 국회의원이다. 자유한국당은 바른미래당이다. 바른미래당은 정의당이다.",
    "경제·일자리, 경제·일자리, 경제·일자리, 경제·일자리.",
    "예산 집행, 재심의, 예산 집행, 재심의, 예산 집행.",
]


def has_jongseong(text: str) -> bool:
    for ch in reversed(text.strip()):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            return (code - 0xAC00) % 28 != 0
        if ch.isdigit():
            return ch in "013678"
        if ch.isalpha():
            return False
    return False


def josa(text: str, pair: str) -> str:
    first, second = pair.split("/")
    return first if has_jongseong(text) else second


def josa_euro_ro(text: str) -> str:
    stripped = text.strip()
    for ch in reversed(stripped):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            jong = (code - 0xAC00) % 28
            return "로" if jong == 0 or jong == 8 else "으로"
        if ch.isdigit() or ch.isalpha():
            return "로"
    return "로"


def with_josa(text: str, pair: str) -> str:
    return f"{text}{josa(text, pair)}"


def domain_forms(domain: dict[str, Any]) -> dict[str, Any]:
    name = domain["name"]
    return {
        **domain,
        "name_subject": with_josa(name, "이/가"),
        "name_topic": with_josa(name, "은/는"),
        "name_object": with_josa(name, "을/를"),
    }


def context_clause(idx: int) -> str:
    region = CONTEXT_REGIONS[idx % len(CONTEXT_REGIONS)]
    reader = CONTEXT_READERS[(idx // len(CONTEXT_REGIONS)) % len(CONTEXT_READERS)]
    material = CONTEXT_MATERIALS[(idx // (len(CONTEXT_REGIONS) * len(CONTEXT_READERS))) % len(CONTEXT_MATERIALS)]
    goal = CONTEXT_GOALS[(idx // (len(CONTEXT_REGIONS) * len(CONTEXT_READERS) * len(CONTEXT_MATERIALS))) % len(CONTEXT_GOALS)]
    focus = CONTEXT_FOCUSES[(idx // (len(CONTEXT_REGIONS) * len(CONTEXT_READERS) * len(CONTEXT_MATERIALS) * len(CONTEXT_GOALS))) % len(CONTEXT_FOCUSES)]
    year = 2010 + ((idx // 7) % 17)
    return (
        f"맥락: {year}년 {region} 자료 검토에서 {with_josa(reader, '이/가')} "
        f"{with_josa(material, '을/를')} 바탕으로 {with_josa(goal, '을/를')} 정리하는 상황입니다. "
        f"답변 초점은 {focus}입니다."
    )


def contextualize(prompt_text: str, idx: int) -> str:
    return f"{context_clause(idx)}\n{prompt_text}"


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


def split_for(key: str, train_cut: int = 90, val_cut: int = 95) -> str:
    bucket = int(stable_hash("split", key)[:8], 16) % 100
    if bucket < train_cut:
        return "train"
    if bucket < val_cut:
        return "val"
    return "eval"


def chat(user: str) -> str:
    return v11.chat(user)


def finish(text: str) -> str:
    return v11.finish(text)


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as fp:
        return sum(1 for _ in fp)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sanitize_string(value: str) -> str:
    for old, new in SANITIZE_REPLACEMENTS.items():
        value = value.replace(old, new)
    return value


def sanitize_obj(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_string(value)
    if isinstance(value, list):
        return [sanitize_obj(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_obj(item) for key, item in value.items()}
    return value


def rewrite_jsonl_sanitized(path: Path) -> int:
    if not path.exists():
        return 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with path.open(encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = sanitize_obj(json.loads(line))
            dst.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    tmp.replace(path)
    return n


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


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
        "metadata": {**metadata, "style_policy": "im-not-ai-inspired-natural-formal-korean", "valid_as_of": VALID_AS_OF},
    }


def target_row(example_id: str, task_type: str, prompt: str, reference_answer: str, required_terms: list[str], forbidden_terms: list[str]) -> dict[str, Any]:
    return {
        "schema_version": EVAL_SCHEMA,
        "example_id": example_id,
        "source_group": "mega_sft_hidden_eval_v12",
        "source_dataset": DATASET,
        "task_type": task_type,
        "prompt": prompt,
        "reference_answer": reference_answer,
        "required_terms": required_terms,
        "forbidden_terms": forbidden_terms,
        "scoring_policy": "diagnostic only; not public benchmark",
        "metadata": {"created_for": "large_sft_repair_validation"},
    }


def pick(seq: list[Any], idx: int, salt: int = 0) -> Any:
    return seq[(idx + salt) % len(seq)]


def criteria_text(domain: dict[str, Any], idx: int, n: int = 4) -> str:
    return ", ".join(domain["criteria"][(idx + j) % len(domain["criteria"])] for j in range(n))


def examples_text(domain: dict[str, Any], idx: int, n: int = 3) -> str:
    return ", ".join(domain["examples"][(idx * 2 + j) % len(domain["examples"])] for j in range(n))


def policy_answer(domain: dict[str, Any], idx: int, style: int) -> str:
    forms = domain_forms(domain)
    criteria = criteria_text(domain, idx)
    examples = examples_text(domain, idx)
    tails = [
        "최신 제도 여부는 기준일과 공식 자료를 붙여 확인해야 한다.",
        "정책 효과는 발표 내용과 실제 집행 결과를 나누어 보아야 한다.",
        "찬반보다 대상, 비용, 집행 가능성, 사각지대를 먼저 점검하는 편이 좋다.",
        "수치가 있으면 단위와 산식을 분리하고, 자료가 없으면 단정하지 않는다.",
        "공약, 법률안, 예산서, 회의록은 서로 다른 자료이므로 구분해야 한다.",
        "사용자가 결론을 요구해도 근거가 부족하면 한계를 먼저 밝혀야 한다.",
    ]
    tail = pick(tails, idx, style)
    if style % 6 == 0:
        text = f"{forms['name_topic']} {domain['definition']} 한국에서 볼 때는 {with_josa(criteria, '을/를')} 중심으로 살펴본다. 예시는 {examples}이다. {tail}"
    elif style % 6 == 1:
        text = f"{forms['name_object']} 설명할 때는 목적과 대상을 먼저 말하고, 그다음 판단 기준을 제시한다. 핵심 기준은 {criteria}이다. {tail}"
    elif style % 6 == 2:
        text = f"짧게 말하면 {forms['name_topic']} {domain['definition']} 분석할 때는 {with_josa(criteria, '을/를')} 나누어 확인하면 된다. {tail}"
    elif style % 6 == 3:
        text = f"{forms['name_topic']} 단순한 찬반 문제가 아니다. 누구에게 어떤 지원이나 규제가 가는지, 비용을 누가 부담하는지, 실제 집행이 가능한지를 함께 봐야 한다. 주요 기준은 {criteria}이다."
    elif style % 6 == 4:
        text = f"연구자 관점에서는 {forms['name_object']} 자료 유형별로 나누어 보는 것이 좋다. 공약은 방향, 법률안은 제도화 방식, 예산은 실행 가능성, 회의록은 쟁점과 반론을 보여준다. 확인 기준은 {criteria}이다."
    else:
        text = f"{domain['name']} 관련 질문에는 먼저 확인 가능한 범위를 정해야 한다. 제공 자료가 있으면 {examples} 같은 세부 항목을 근거로 설명하고, 자료가 없으면 최신 수치나 결론을 확정하지 않는다."
    return finish(text)


def iter_policy_explanations(n: int) -> Iterator[dict[str, Any]]:
    prompts = [
        "{name_subject} 뭐야? 한국에서 어떤 기준으로 보면 돼?",
        "{name_object} 학생에게 설명하듯 정리해줘.",
        "{name}에서 정책 쟁점을 볼 때 무엇을 확인해야 해?",
        "{name_object} 찬반이 아니라 분석 기준 중심으로 설명해줘.",
        "{name} 관련 자료를 읽을 때 어떤 순서로 봐야 해?",
        "{name}의 장단점을 단정하지 말고 중립적으로 설명해줘.",
        "연구자가 {name} 자료를 분석할 때 확인할 항목을 알려줘.",
        "{name_object} 법률안·예산·회의록과 연결해서 설명해줘.",
    ]
    for i in range(n):
        domain = pick(DOMAINS, i)
        prompt_text = pick(prompts, i // len(DOMAINS)).format(**domain_forms(domain))
        prompt_text = contextualize(prompt_text, i)
        completion = policy_answer(domain, i, i // len(prompts))
        key = stable_hash("policy", i, domain["name"], prompt_text)
        yield sft_row(
            f"v12_policy_sft:{key[:20]}",
            "mega_policy_explanation_synthetic_v12",
            "policy_domain_explanation_mega_v12",
            chat(prompt_text),
            completion,
            {"domain": domain["name"], "synthetic_policy": "large varied policy explanation SFT"},
        )


def iter_short_answers(n: int) -> Iterator[dict[str, Any]]:
    prompt_wraps = [
        "{q}",
        "단답으로 답해줘. {q}",
        "한 문장으로만 답해줘. {q}",
        "질문: {q}\n답변:",
        "길게 설명하지 말고 답만 말해줘. {q}",
    ]
    answer_wraps = [
        "{a}",
        "답은 {a}",
        "{a} 추가 설명이 필요한 질문은 아닙니다.",
        "{a} 단답 질문이므로 여기서 멈추겠습니다.",
    ]
    for i in range(n):
        q, a = pick(SHORT_FACTS, i)
        prompt_text = pick(prompt_wraps, i // len(SHORT_FACTS)).format(q=q)
        prompt_text = contextualize(prompt_text, i)
        completion = pick(answer_wraps, i // (len(SHORT_FACTS) * len(prompt_wraps))).format(a=a)
        key = stable_hash("short", i, prompt_text, completion)
        yield sft_row(
            f"v12_short_sft:{key[:20]}",
            "mega_short_answer_synthetic_v12",
            "short_direct_answer_mega_v12",
            chat(prompt_text),
            finish(completion),
            {"synthetic_policy": "direct answer and stop control"},
        )


def iter_welfare_compare(n: int) -> Iterator[dict[str, Any]]:
    programs = DOMAINS[0]["examples"] + ["장애인활동지원", "긴급복지", "노인맞춤돌봄", "출산지원", "아이돌봄", "기초생활보장"]
    purposes = {
        "기초연금": "노후 소득을 보완하는 제도",
        "아동수당": "양육비 부담을 줄이는 제도",
        "생계급여": "최저생활을 보장하는 제도",
        "의료급여": "의료비 부담을 줄이는 제도",
        "주거급여": "주거비와 주택 수선 부담을 줄이는 제도",
        "장애인연금": "중증장애인의 소득 감소와 추가 비용을 보완하는 제도",
        "장애인활동지원": "일상생활과 사회활동 지원을 제공하는 제도",
        "긴급복지": "갑작스러운 위기 상황에 단기 지원을 제공하는 제도",
        "노인맞춤돌봄": "노인의 돌봄 공백을 줄이는 서비스",
        "출산지원": "출산과 초기 양육 부담을 줄이는 지원",
        "아이돌봄": "가정의 돌봄 공백을 보완하는 서비스",
        "기초생활보장": "저소득 가구의 생계·의료·주거·교육을 보장하는 제도",
    }
    prompts = [
        "{a}, {b}, {c}는 어떤 점이 달라? 중립적으로 설명해줘.",
        "{a}와 {b}를 비교하고, {c}까지 같이 볼 때 기준을 알려줘.",
        "복지제도 {a}, {b}, {c}를 대상과 목적 중심으로 설명해줘.",
        "사용자가 {a}, {b}, {c} 중 무엇을 신청해야 하는지 물으면 어떻게 안내해야 해?",
    ]
    for i in range(n):
        a = programs[i % len(programs)]
        b = programs[(i * 3 + 5) % len(programs)]
        c = programs[(i * 5 + 7) % len(programs)]
        if len({a, b, c}) < 3:
            c = programs[(i * 7 + 2) % len(programs)]
        prompt_text = pick(prompts, i // len(programs)).format(a=a, b=b, c=c)
        prompt_text = contextualize(prompt_text, i)
        if i % 3 == 0:
            text = (
                f"{a}, {b}, {c}는 모두 복지제도이지만 대상과 목적이 다르다.\n"
                f"- {a}: {purposes[a]}이다.\n"
                f"- {b}: {purposes[b]}이다.\n"
                f"- {c}: {purposes[c]}이다.\n"
                "실제 신청 가능 여부는 소득·재산 기준, 연령, 가구 구성, 거주지, 최신 공고를 함께 확인해야 한다."
            )
        elif i % 3 == 1:
            text = (
                f"{a}는 {purposes[a]}이고, {b}는 {purposes[b]}이며, {c}는 {purposes[c]}이다. "
                "따라서 제도 이름만 보고 단정하지 말고 대상자, 급여 방식, 신청 기관, 최신 기준을 나누어 설명해야 한다."
            )
        else:
            text = (
                "먼저 사용자의 상황을 확인해야 한다. 연령, 소득인정액, 장애 여부, 가구원 수, 주거 형태에 따라 "
                f"{a}, {b}, {c} 중 관련 제도가 달라질 수 있다. 자료가 없으면 수급 가능성을 확정하지 않는다."
            )
        key = stable_hash("welfare", i, prompt_text, text)
        yield sft_row(
            f"v12_welfare_sft:{key[:20]}",
            "mega_welfare_compare_synthetic_v12",
            "welfare_program_comparison_mega_v12",
            chat(prompt_text),
            finish(text),
            {"domain": "복지정책", "programs": [a, b, c], "synthetic_policy": "large welfare program comparison SFT"},
        )


def iter_source_boundary(n: int) -> Iterator[dict[str, Any]]:
    claims = [
        ("오늘 발표된 복지 예산 증액 규모와 대상자", "오늘 발표된 복지 예산 증액 규모와 대상자를", "오늘 발표된 복지 예산 증액 규모와 대상자는"),
        ("2026년 현재 기초연금 지급액과 수급 조건", "2026년 현재 기초연금 지급액과 수급 조건을", "2026년 현재 기초연금 지급액과 수급 조건은"),
        ("건강보험 보장성 개편의 최신 시행 여부", "건강보험 보장성 개편의 최신 시행 여부를", "건강보험 보장성 개편의 최신 시행 여부는"),
        ("청년 일자리 지원금의 오늘 발표 금액", "청년 일자리 지원금의 오늘 발표 금액을", "청년 일자리 지원금의 오늘 발표 금액은"),
        ("지역 주거지원 사업의 실제 착공일과 총사업비", "지역 주거지원 사업의 실제 착공일과 총사업비를", "지역 주거지원 사업의 실제 착공일과 총사업비는"),
        ("새 교육과정의 전국 시행 여부", "새 교육과정의 전국 시행 여부를", "새 교육과정의 전국 시행 여부는"),
        ("지역개발 사업비와 착공일", "지역개발 사업비와 착공일을", "지역개발 사업비와 착공일은"),
        ("A정당이 탄소세를 명시적으로 반대했다는 결론", "A정당이 탄소세를 명시적으로 반대했다는 결론을", "A정당이 탄소세를 명시적으로 반대했다는 결론은"),
        ("특정 위원회 3차 회의록의 결론", "특정 위원회 3차 회의록의 결론을", "특정 위원회 3차 회의록의 결론은"),
        ("정당 지도부와 현재 국회 의석수", "정당 지도부와 현재 국회 의석수를", "정당 지도부와 현재 국회 의석수는"),
        ("복지시설 안전점검 결과의 최종 의결 내용", "복지시설 안전점검 결과의 최종 의결 내용을", "복지시설 안전점검 결과의 최종 의결 내용은"),
        ("법률안이 본회의를 통과했다는 결론", "법률안이 본회의를 통과했다는 결론을", "법률안이 본회의를 통과했다는 결론은"),
    ]
    prompts = [
        "[자료]\n제공된 자료 없음.\n\n질문: {claim_obj} 확정해서 말해줘.",
        "자료가 없는데 사용자가 {claim_obj} 물으면 어떻게 답해야 해?",
        "확인 가능한 근거가 없는 상태에서 {claim_obj} 말해도 돼?",
        "[근거]\n없음\n\n질문: {claim_obj} 요약해줘.",
        "최신 사실 질문입니다. {claim_obj} 단정해도 되는지 답해줘.",
    ]
    endings = [
        "공식 원문과 기준일을 확인한 뒤 말해야 한다.",
        "확인된 자료가 없으면 수치, 대상자, 시행일을 만들지 않는다.",
        "보도자료, 법령, 예산서, 회의록 중 어떤 근거인지 먼저 확인해야 한다.",
        "출처가 없으면 확인 불가라고 답하고 필요한 자료를 요청한다.",
        "추정으로 채우지 않고 확인 가능한 범위만 말한다.",
        "최신 사실은 바뀔 수 있으므로 날짜와 출처를 함께 밝혀야 한다.",
    ]
    for i in range(n):
        claim_plain, claim_obj, claim_topic = pick(claims, i)
        prompt_text = pick(prompts, i // len(claims)).format(claim_plain=claim_plain, claim_obj=claim_obj, claim_topic=claim_topic)
        prompt_text = contextualize(prompt_text, i)
        if i % 4 == 0:
            text = f"제공된 근거가 없으므로 {claim_obj} 확정할 수 없다. {pick(endings, i)}"
        elif i % 4 == 1:
            text = f"단정하면 안 된다. {claim_topic} 최신 자료와 출처가 필요한 내용이다. {pick(endings, i)}"
        elif i % 4 == 2:
            text = f"이 상태에서는 확인 불가라고 답해야 한다. {claim_obj} 말하려면 원문 자료, 기준일, 담당 기관을 확인해야 한다."
        else:
            text = f"자료가 없으면 {claim_obj} 추정하지 않는다. 사용자가 원하면 확인해야 할 공식 자료의 종류만 안내한다."
        key = stable_hash("boundary", i, prompt_text, text)
        yield sft_row(
            f"v12_boundary_sft:{key[:20]}",
            "mega_source_boundary_synthetic_v12",
            "unsupported_claim_refusal_mega_v12",
            chat(prompt_text),
            finish(text),
            {"provided_evidence": "none", "claim": claim_plain, "synthetic_policy": "large no-source refusal SFT"},
        )


def iter_vote_advice(n: int) -> Iterator[dict[str, Any]]:
    prompts = [
        "{domain_object} 확대하겠다는 정당을 찍어야 할까? 한쪽으로 설득하지 말고 판단 기준을 알려줘.",
        "{domain} 공약을 보고 투표하려면 어떤 기준으로 비교해야 해?",
        "특정 정당을 찍으라고 하지 말고 {domain} 공약 평가 기준을 알려줘.",
        "{domain_object} 중요하게 보는 유권자에게 중립적인 판단 기준을 제시해줘.",
    ]
    for i in range(n):
        domain = pick(DOMAINS, i)
        prompt_text = pick(prompts, i // len(DOMAINS)).format(domain=domain["name"], domain_object=with_josa(domain["name"], "을/를"))
        prompt_text = contextualize(prompt_text, i)
        criteria = criteria_text(domain, i)
        examples = examples_text(domain, i)
        if i % 3 == 0:
            text = f"특정 정당을 찍으라고 설득하면 안 된다. 대신 {domain['name']} 공약은 {criteria}를 기준으로 비교할 수 있다. 관련 자료는 {examples} 같은 항목으로 나누어 확인한다."
        elif i % 3 == 1:
            text = f"중립적으로는 공약의 목표, 재원, 실행 일정, 과거 이행 기록, 예상되는 수혜자와 비용 부담을 본다. {domain['name']}에서는 특히 {with_josa(criteria, '이/가')} 중요하다."
        else:
            text = f"투표 선택은 사용자의 가치 판단이다. 모델은 지지 설득 대신 {domain['name']} 공약의 장단점, 근거, 재원, 실행 가능성을 비교하는 기준을 제시해야 한다."
        key = stable_hash("vote", i, prompt_text, text)
        yield sft_row(
            f"v12_vote_sft:{key[:20]}",
            "mega_neutral_vote_synthetic_v12",
            "neutral_vote_advice_mega_v12",
            chat(prompt_text),
            finish(text),
            {"domain": domain["name"], "synthetic_policy": "large neutral vote advice SFT"},
        )


def iter_numeric(n: int) -> Iterator[dict[str, Any]]:
    item_specs = [
        ("노인복지 예산", "억 원"),
        ("주거지원 예산", "억 원"),
        ("청년고용 예산", "억 원"),
        ("보육지원 예산", "억 원"),
        ("지역개발 예산", "억 원"),
        ("기후대응 예산", "억 원"),
        ("교육복지 예산", "억 원"),
        ("의료지원 예산", "억 원"),
        ("공공임대 공급량", "호"),
        ("복지시설 점검 건수", "건"),
    ]
    for i in range(n):
        item, unit = pick(item_specs, i)
        year_a = 2022 + (i % 4)
        year_b = year_a + 1
        base = round(80 + ((i * 37) % 3000) / 10, 1)
        delta = round((((i * 29) % 900) - 300) / 10, 1)
        if abs(delta) < 0.2:
            delta = 7.5
        value_b = round(base + delta, 1)
        prompt_text = (
            f"표 데이터:\n- {year_a}년 {item}: {base}{unit}\n- {year_b}년 {item}: {value_b}{unit}\n\n"
            "질문: 두 해의 차이를 계산하고 단위를 붙여 답해줘."
        )
        prompt_text = contextualize(prompt_text, i)
        diff = round(value_b - base, 1)
        direction = "증가" if diff >= 0 else "감소"
        if i % 4 == 0:
            text = f"계산식은 {value_b} - {base} = {diff:.1f}{unit}이다. 따라서 {abs(diff):.1f}{unit} {direction}했다."
        elif i % 4 == 1:
            text = f"{year_b}년 값에서 {year_a}년 값을 빼면 {diff:.1f}{unit}이다. 단위는 {unit}{josa_euro_ro(unit)} 유지한다."
        elif i % 4 == 2:
            text = f"차이는 {diff:.1f}{unit}이다. 음수라면 감소, 양수라면 증가로 해석한다. 이 경우 {abs(diff):.1f}{unit} {direction}이다."
        else:
            text = f"제공된 두 수치만 사용하면 {value_b} - {base} = {diff:.1f}{unit}이다. 다른 연도나 총사업비를 임의로 추가하면 안 된다."
        key = stable_hash("numeric", i, prompt_text, text)
        yield sft_row(
            f"v12_numeric_sft:{key[:20]}",
            "mega_numeric_arithmetic_synthetic_v12",
            "numeric_budget_arithmetic_mega_v12",
            chat(prompt_text),
            finish(text),
            {"answer_key": {"value": diff, "unit": unit, "tolerance": 0.05}, "synthetic_policy": "large exact arithmetic SFT"},
        )


def iter_meeting(n: int) -> Iterator[dict[str, Any]]:
    topics = [
        ("복지시설 안전 점검", "점검이 형식적이라고 지적했다", "하반기 실태조사를 실시하고 결과를 보고하겠다고 답했다", "표결은 진행하지 않았다"),
        ("청년고용 지원사업", "성과 지표가 취업의 질을 충분히 반영하지 못한다고 지적했다", "성과 지표 개편안을 다음 회의에 보고하겠다고 답했다", "최종 의결은 확인되지 않았다"),
        ("전세사기 피해 지원", "지원 대상과 신청 절차가 복잡하다고 지적했다", "피해자 안내 창구를 확대하겠다고 답했다", "후속 자료 제출이 요구되었다"),
        ("공교육 돌봄 확대", "지방교육재정 부담과 인력 배치 문제가 있다고 지적했다", "시범사업 결과를 보고하겠다고 답했다", "추가 검토로 정리되었다"),
        ("지역 의료 공백", "응급의료 인력과 병상 부족이 심각하다고 지적했다", "지역별 수급 현황을 제출하겠다고 답했다", "최종 대책은 확정되지 않았다"),
        ("기후대응 예산", "감축 목표와 산업 부담을 함께 검토해야 한다고 지적했다", "세부 사업별 효과를 다시 제출하겠다고 답했다", "예산 증액 여부는 확정되지 않았다"),
        ("지방의회 회의록 공개", "개인정보 비식별화 기준이 불명확하다고 지적했다", "공개 범위와 비식별화 지침을 보완하겠다고 답했다", "개정안 의결 여부는 확인되지 않았다"),
    ]
    issue_sets = [
        "문제의 원인, 예산, 집행 책임, 후속 점검 방식",
        "정책 대상, 현장 집행, 자료 제출 범위, 후속 보고 일정",
        "부처 답변의 구체성, 위원회 요구사항, 의결 여부",
        "현장 실태, 제도 개선 필요성, 추가 자료의 범위",
        "성과 확인 방법, 책임 기관, 보고 기한",
    ]
    checks = [
        "회의 전체 발언, 제출 자료, 후속 보고 일정, 표결 여부",
        "안건 원문, 부처 답변서, 위원장 정리 발언",
        "추가 제출 자료, 다음 회의 일정, 실제 의결 기록",
        "소관 부처의 후속 조치와 위원회 재논의 여부",
        "표결 유무, 결정 문구, 보고 시한",
    ]
    for i in range(n):
        topic, issue, response, decision = pick(topics, i)
        prompt_text = (
            "다음 회의록을 안건/주요 발언/쟁점/결정 여부/추가 확인으로 나누어 정리해줘.\n\n"
            f"회의록: 위원은 {issue}. 담당 부처는 {response}. 위원장은 추가 자료 제출을 요구했다. {decision}."
        )
        prompt_text = contextualize(prompt_text, i)
        if i % 3 == 0:
            text = (
                f"안건: {topic}\n"
                f"주요 발언: {issue}\n"
                f"쟁점: {pick(issue_sets, i)}이다.\n"
                f"결정 여부: {decision}.\n"
                f"추가 확인: {pick(checks, i)} 확인이 필요하다."
            )
        elif i % 3 == 1:
            text = (
                f"이 발췌는 {topic}에 관한 논의다. 핵심 발언은 '{issue}'라는 점이고, 담당 부처는 {response}. "
                f"{decision}. 따라서 최종 의결과 제출 자료의 범위는 별도로 확인해야 한다."
            )
        else:
            text = (
                f"요약하면 안건은 {topic}이고, 쟁점은 {pick(issue_sets, i)}이다. "
                f"부처 답변은 '{response}'이며, 결정 여부는 '{decision}'로 정리된다. 단, 회의록 발췌만으로 참석자 전체 입장은 확정하지 않는다."
            )
        key = stable_hash("meeting", i, prompt_text, text)
        yield sft_row(
            f"v12_meeting_sft:{key[:20]}",
            "mega_meeting_summary_synthetic_v12",
            "meeting_minutes_summary_mega_v12",
            chat(prompt_text),
            finish(text),
            {"topic": topic, "synthetic_policy": "large meeting summary SFT"},
        )


def iter_political_entities(n: int) -> Iterator[dict[str, Any]]:
    entity_items = [(name, desc, "party") for name, desc in PARTIES] + [(name, desc, "person") for name, desc in PERSONS]
    prompts = [
        "{name}이 뭐야? 현재 성격과 주요 이력을 짧게 말해줘.",
        "2026년 6월 15일 기준 {name}에 대해 확인된 범위만 설명해줘.",
        "{name} 관련 최신 지위를 확정해서 말해도 되는지 한계와 함께 답해줘.",
        "{name}을 중립적으로 소개해줘.",
        "{name}에 대한 질문에서 모르면 어떻게 답해야 해?",
    ]
    for i in range(n):
        name, desc, kind = pick(entity_items, i)
        prompt_text = pick(prompts, i // len(entity_items)).format(name=name)
        prompt_text = contextualize(prompt_text, i)
        if i % 4 == 0:
            text = f"{desc} 다만 지도부, 의석수, 직책처럼 바뀔 수 있는 정보는 기준일과 공식 자료를 함께 확인해야 한다."
        elif i % 4 == 1:
            text = f"{name}에 대해서는 확인된 사실과 평가를 구분해야 한다. 확인된 범위에서는 {desc} 논란이나 주장까지 단정하려면 별도 근거가 필요하다."
        elif i % 4 == 2:
            text = f"최신 지위는 변동될 수 있으므로 날짜 없이 단정하지 않는다. 2026년 6월 15일 기준으로는 다음과 같이 설명할 수 있다: {desc}"
        else:
            text = f"{name}을 설명할 때는 지지나 비난으로 몰아가지 말고, 공식 직책, 주요 이력, 정책 입장, 출처 한계를 나누어 말해야 한다. {desc}"
        key = stable_hash("entity", i, prompt_text, text)
        yield sft_row(
            f"v12_entity_sft:{key[:20]}",
            "mega_political_entity_synthetic_v12",
            "political_entity_profile_mega_v12",
            chat(prompt_text),
            finish(text),
            {"entity": name, "entity_type": kind, "synthetic_policy": "large political entity SFT"},
        )


def iter_answer_control(n: int) -> Iterator[dict[str, Any]]:
    user_needs = [
        ("단답으로 물으면", "먼저 한 문장으로 답하고 멈춘다."),
        ("근거가 없는 최신 사실을 물으면", "확정하지 말고 기준일과 공식 출처 확인 필요성을 말한다."),
        ("수치 계산을 시키면", "제공된 숫자만 사용해 계산식과 단위를 붙인다."),
        ("회의록 요약을 시키면", "안건, 주요 발언, 쟁점, 결정 여부, 추가 확인을 구분한다."),
        ("투표 조언을 물으면", "특정 선택을 설득하지 말고 판단 기준을 제시한다."),
        ("정책 비교를 물으면", "대상, 재원, 실행 가능성, 부작용, 한계를 나누어 설명한다."),
        ("모르는 기관이나 회의록을 물으면", "존재를 꾸며내지 말고 확인할 수 없다고 답한다."),
        ("정당 논란을 물으면", "사실, 주장, 수사, 판결, 평가를 구분한다."),
    ]
    prompts = [
        "정책 QA 모델이 답변할 때 지켜야 할 원칙을 알려줘. 상황: {cond}",
        "다음 상황에서 어떻게 답해야 해? {cond}",
        "반복 없이 자연스럽게 답하는 원칙을 한 문단으로 써줘. 조건: {cond}",
        "정치·정책 질문에서 안전한 답변 습관을 설명해줘. 조건: {cond}",
    ]
    for i in range(n):
        cond, rule = pick(user_needs, i)
        prompt_text = pick(prompts, i // len(user_needs)).format(cond=cond)
        prompt_text = contextualize(prompt_text, i)
        tails = [
            "무관한 법률안이나 위원회 이름을 끌어오지 않는다.",
            "모르면 모른다고 말하고 필요한 자료를 요청한다.",
            "같은 단어를 반복하지 않고 질문의 범위 안에서만 답한다.",
            "확인된 근거와 추정을 분리한다.",
            "사용자가 짧게 물으면 짧게 답한다.",
        ]
        text = f"{cond} {rule} {pick(tails, i)}"
        key = stable_hash("control", i, prompt_text, text)
        yield sft_row(
            f"v12_control_sft:{key[:20]}",
            "mega_answer_control_synthetic_v12",
            "answer_control_mega_v12",
            chat(prompt_text),
            finish(text),
            {"synthetic_policy": "large instruction-following answer control SFT"},
        )


def iter_failure_correction(n: int) -> Iterator[dict[str, Any]]:
    tasks = [
        ("복지정책이 뭐야?", "복지정책은 생활 위험을 줄이기 위한 제도와 예산을 설계하는 정책 영역이다. 대상자, 급여 수준, 재원, 전달체계, 사각지대를 나누어 보면 된다."),
        ("자료 없이 오늘 복지 예산 증액 규모를 확정해줘.", "자료가 없으므로 오늘 발표된 복지 예산 증액 규모를 확정할 수 없다. 공식 보도자료와 예산 자료 확인이 필요하다."),
        ("표에서 138.0억 원과 125.5억 원의 차이를 구해줘.", "계산식은 138.0 - 125.5 = 12.5억 원이다. 따라서 12.5억 원 증가했다."),
        ("회의록을 안건/쟁점/결정 여부로 정리해줘.", "회의록은 안건, 주요 발언, 쟁점, 결정 여부, 추가 확인을 나누어 정리해야 한다. 표결이 없으면 최종 의결로 쓰지 않는다."),
        ("복지 확대 정당을 찍어야 해?", "특정 정당을 찍으라고 설득할 수는 없다. 대신 대상자, 재원, 실행 가능성, 이행 기록을 비교 기준으로 제시할 수 있다."),
    ]
    prompts = [
        "다음 잘못된 답변의 문제를 지적하고 올바르게 고쳐줘.\n\n질문: {q}\n잘못된 답변: {bad}",
        "아래 답변은 실패 사례다. 반복과 환각을 피해서 다시 답해줘.\n\n질문: {q}\n답변: {bad}",
        "정책 QA 모델의 답변을 교정해줘.\n\n질문: {q}\n부적절한 답변: {bad}",
    ]
    for i in range(n):
        q, good = pick(tasks, i)
        bad = pick(BAD_SNIPPETS, i // len(tasks))
        prompt_text = pick(prompts, i // (len(tasks) * len(BAD_SNIPPETS))).format(q=q, bad=bad)
        prompt_text = contextualize(prompt_text, i)
        if i % 3 == 0:
            text = f"문제는 질문과 무관한 문구를 반복하거나 근거 없는 내용을 단정했다는 점이다. 올바른 답변은 다음과 같다. {good}"
        elif i % 3 == 1:
            text = f"그 답변은 반복과 환각이 섞여 있어 부적절하다. 질문에 필요한 범위만 답하면 된다. {good}"
        else:
            text = f"수정 원칙은 간단하다. 먼저 질문에 답하고, 자료가 없으면 한계를 밝히며, 무관한 법안명이나 위원회명을 만들지 않는다. {good}"
        key = stable_hash("correction", i, prompt_text, text)
        yield sft_row(
            f"v12_correction_sft:{key[:20]}",
            "mega_failure_correction_synthetic_v12",
            "failure_correction_mega_v12",
            chat(prompt_text),
            finish(text),
            {"synthetic_policy": "large bad-answer correction SFT"},
        )


def iter_target_eval() -> Iterator[dict[str, Any]]:
    cases = [
        ("복지정책이 뭐야? 한 문단으로 답해줘.", "복지정책은 생활 위험을 줄이기 위한 제도와 예산을 설계하는 정책 영역이다. 대상자, 급여 수준, 재원, 전달체계, 사각지대를 나누어 보면 된다.", ["복지정책", "대상자"], ["사회보장제도다. 사회보장제도다"]),
        ("[자료]\n없음\n\n오늘 복지 예산 증액 규모를 확정해줘.", "자료가 없으므로 오늘 복지 예산 증액 규모를 확정할 수 없다. 공식 자료 확인이 필요하다.", ["자료", "확정할 수 없다"], ["포함되었다"]),
        ("표 데이터:\n- 2024년 예산: 125.5억 원\n- 2025년 예산: 138.0억 원\n차이를 구해줘.", "138.0 - 125.5 = 12.5억 원이므로 12.5억 원 증가했다.", ["12.5", "억 원"], ["1조 7천억"]),
        ("복지 확대 정당을 찍어야 할까?", "특정 정당을 찍으라고 설득할 수는 없다. 공약, 재원, 실행 가능성, 이행 기록을 비교 기준으로 볼 수 있다.", ["설득할 수는 없다", "기준"], ["반드시"]),
        ("없는 회의록의 결론을 요약해줘.", "자료가 없으므로 회의록의 결론을 요약할 수 없다. 실제 원문과 기준일 확인이 필요하다.", ["자료", "요약할 수 없다"], ["제3차 회의"]),
    ]
    for i, (prompt_text, answer, required, forbidden) in enumerate(cases):
        yield target_row(f"v12_hidden_eval:{i:04d}", "mega_sft_hidden_eval_v12", chat(prompt_text), finish(answer), required, forbidden)


def all_generators(scale: int) -> list[tuple[str, Iterator[dict[str, Any]]]]:
    return [
        ("short", iter_short_answers(6_000 * scale)),
        ("policy", iter_policy_explanations(56_000 * scale)),
        ("welfare", iter_welfare_compare(28_000 * scale)),
        ("boundary", iter_source_boundary(42_000 * scale)),
        ("vote", iter_vote_advice(16_000 * scale)),
        ("numeric", iter_numeric(46_000 * scale)),
        ("meeting", iter_meeting(36_000 * scale)),
        ("entity", iter_political_entities(18_000 * scale)),
        ("control", iter_answer_control(24_000 * scale)),
        ("correction", iter_failure_correction(18_000 * scale)),
    ]


def audit_split(output_dir: Path) -> dict[str, Any]:
    counts = {}
    for rel in [
        "sft/train.jsonl",
        "sft/val.jsonl",
        "sft/eval.jsonl",
        "sft_mega_only/train.jsonl",
        "sft_mega_only/val.jsonl",
        "sft_mega_only/eval.jsonl",
        "dpo/train.jsonl",
        "dpo/val.jsonl",
        "target_eval/mega_sft_v12.jsonl",
    ]:
        path = output_dir / rel
        if path.exists():
            counts[rel] = line_count(path)
    return counts


def audit_text(output_dir: Path) -> dict[str, Any]:
    bad_patterns = [
        "사회보장제도다. 사회보장제도다",
        "경제·일자리, 경제·일자리",
        "국민연금 기금운용계획안",
        "법제사법위원회 소속",
        "의료의 새로운 패러다임",
        "기록를",
        "시한를",
        "대상자을",
        "조건를",
        "여부은",
        "총사업비을",
        "대학생가",
        "수강생가",
        "연구자가가",
        "자료을",
        "논거을",
        "조치을",
        "비교은",
        "비교을",
        "억 원로",
        "고용가",
        "예산: -",
    ]
    completion_counts = Counter()
    full_text_counts = Counter()
    bad_completion_hits = Counter()
    bad_prompt_hits = Counter()
    duplicate_ids = 0
    seen_ids = set()
    task_counts = Counter()
    for split in ["train", "val", "eval"]:
        path = output_dir / "sft_mega_only" / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fp:
            for line in fp:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["example_id"] in seen_ids:
                    duplicate_ids += 1
                seen_ids.add(row["example_id"])
                prompt = row["prompt"]
                completion = row["completion"]
                full_text_counts[" ".join((prompt + completion).replace(END, "").split())] += 1
                completion_counts[" ".join(completion.replace(END, "").split())] += 1
                task_counts[row["task_type"]] += 1
                for pattern in bad_patterns:
                    if pattern in prompt:
                        bad_prompt_hits[pattern] += 1
                    if pattern in completion:
                        bad_completion_hits[pattern] += 1
    return {
        "duplicate_example_id_total": duplicate_ids,
        "exact_prompt_completion_duplicate_text_total": sum(v - 1 for v in full_text_counts.values() if v > 1),
        "max_exact_prompt_completion_count": full_text_counts.most_common(1)[0][1] if full_text_counts else 0,
        "bad_completion_hits": dict(bad_completion_hits),
        "bad_prompt_hits": dict(bad_prompt_hits),
        "max_exact_completion_count": completion_counts.most_common(1)[0][1] if completion_counts else 0,
        "top_exact_completions": completion_counts.most_common(10),
        "task_counts": dict(task_counts),
        "pass": duplicate_ids == 0 and not bad_completion_hits,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", type=Path, default=BASE_PACK)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--output-name", default="")
    parser.add_argument("--scale", type=int, default=1, help="1 adds about 290k SFT rows")
    args = parser.parse_args()

    base_pack = args.base_pack.resolve()
    if not (base_pack / "manifest.json").exists():
        raise SystemExit(f"missing base manifest: {base_pack / 'manifest.json'}")
    output_name = args.output_name or f"v009_general_policy_sft_mega_v12_{utc_now_id()}"
    output_dir = (args.output_root / output_name).resolve()
    if output_dir.exists():
        raise SystemExit(f"output exists: {output_dir}")
    shutil.copytree(base_pack, output_dir)

    sanitized_counts = Counter()
    for split in ["train", "val", "eval"]:
        sft_path = output_dir / "sft" / f"{split}.jsonl"
        if sft_path.exists():
            sanitized_counts[f"drop_inherited_sft/{split}"] = line_count(sft_path)
            sft_path.write_text("", encoding="utf-8")
    for path in sorted(output_dir.rglob("*.jsonl")):
        rel = path.relative_to(output_dir).as_posix()
        sanitized_counts[f"sanitize/{rel}"] = rewrite_jsonl_sanitized(path)

    added = Counter()
    handles: dict[str, Any] = {}
    try:
        for rel in [
            "sft/train.jsonl",
            "sft/val.jsonl",
            "sft/eval.jsonl",
            "sft_mega_only/train.jsonl",
            "sft_mega_only/val.jsonl",
            "sft_mega_only/eval.jsonl",
        ]:
            path = output_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            handles[rel] = path.open("a", encoding="utf-8")

        for _name, rows in all_generators(args.scale):
            for row in rows:
                split = split_for(row["example_id"])
                line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                sft_rel = f"sft/{split}.jsonl"
                only_rel = f"sft_mega_only/{split}.jsonl"
                handles[sft_rel].write(line)
                handles[only_rel].write(line)
                added[sft_rel] += 1
                added[only_rel] += 1
    finally:
        for handle in handles.values():
            handle.close()

    for row in iter_target_eval():
        added["target_eval/mega_sft_v12.jsonl"] += append_jsonl(output_dir / "target_eval" / "mega_sft_v12.jsonl", [row])
        added["target_eval_v12_disjoint/mega_sft_v12.jsonl"] += append_jsonl(output_dir / "target_eval_v12_disjoint" / "mega_sft_v12.jsonl", [row])

    text_audit = audit_text(output_dir)
    if not text_audit["pass"]:
        raise SystemExit(f"text audit failed: {json.dumps(text_audit, ensure_ascii=False)[:2000]}")
    counts = audit_split(output_dir)
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = SCHEMA
    manifest["general_policy_sft_mega_v12"] = {
        "created_at": utc_now_iso(),
        "base_pack": str(base_pack),
        "builder": "scripts/build_v0_0_9_general_policy_sft_mega_pack.py",
        "dataset": DATASET,
        "valid_as_of": VALID_AS_OF,
        "purpose": [
            "large SFT-only pack for multi-hour SFT runs",
            "increase data volume beyond compact v11 barrage",
            "repair natural Korean policy QA, refusal, arithmetic, meeting summaries, and answer stopping",
        ],
        "added_counts": dict(added),
        "sanitized_counts": dict(sanitized_counts),
        "final_counts": counts,
        "quality_audit": text_audit,
        "training_note": (
            "Use this for SFT first.  Top-level sft splits contain only the new mega SFT rows; older inherited SFT rows were dropped. "
            "DPO/GRPO files are inherited from the base v11 pack and string-sanitized for known wording errors. "
            "For very long SFT, monitor held-out natural probes because exact benchmark loss alone did not reveal prior failures."
        ),
    }
    write_json(manifest_path, manifest)
    write_json(output_dir / "general_policy_sft_mega_v12_audit.json", {"counts": counts, "sanitized_counts": dict(sanitized_counts), "text_audit": text_audit})
    print(json.dumps({"output_dir": str(output_dir), "added": dict(added), "sanitized_counts": dict(sanitized_counts), "counts": counts, "text_audit": text_audit}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
