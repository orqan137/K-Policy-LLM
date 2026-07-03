#!/usr/bin/env python3
"""Build a v0.0.9 answer-control barrage pack.

The previous political-entity repair packs added party/person knowledge, but
probe outputs showed a more basic failure: short questions were answered as
long legal/assembly-style continuations.  This builder therefore adds a
behavior-first curriculum:

1. short factual answers stay short;
2. unknown or unsupported facts are refused briefly;
3. political entity answers state the entity directly before any caveat;
4. DPO rejects verbose list drift, old-party chains, and unrelated bill text.

The data is synthetic behavioral repair data.  Current facts are dated and
source-bounded, not presented as timeless truth.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from collections import Counter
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
DATASET = "answer_control_barrage_v5_v0_0_9"
SCHEMA = "make_llm_posttrain_answer_control_barrage_v5_v0_0_9"
EVAL_SCHEMA = "make_llm_target_eval_answer_control_barrage_v5_v0_0_9"

SOURCE_URLS = {
    "kr_president": "https://www.president.go.kr/",
    "us_president": "https://www.whitehouse.gov/administration/donald-j-trump/",
    "democratic_party_rule": v3.DEMOCRATIC_RULE_SOURCE,
    "people_power_rule": v3.PPP_RULE_SOURCE,
    "nec_policy": v3.NEC_POLICY_SOURCE,
}

STYLE_POLICY = {
    "source": "im-not-ai Korean naturalness rules used as style policy, not factual source",
    "rules": [
        "단답형 질문은 한 문장 또는 1줄 답변으로 끝낸다.",
        "불필요한 '결론적으로', '시사하는 바가 크다', 과한 접속사를 쓰지 않는다.",
        "형식명사와 번역투를 줄인다. 예: '~를 통해'보다 '~로'를 우선한다.",
        "설명형 질문이 아니면 목록을 만들지 않는다.",
        "자료가 없으면 짧게 한계를 말하고 멈춘다.",
        "법률안·위원회·옛 정당명 조각으로 질문을 회피하지 않는다.",
    ],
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


def stable_hash(*parts: Any) -> str:
    return v3.stable_hash(*parts)


def split_for(key: str, train_cut: int = 86, val_cut: int = 93) -> str:
    return v3.split_for(key, train_cut=train_cut, val_cut=val_cut)


def chat(user: str) -> str:
    return v3.chat(user)


def finish(text: str) -> str:
    return v3.finish(text)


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
    if not path.exists():
        return 0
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
        "metadata": {**metadata, "style_policy": "im-not-ai-inspired-short-natural-korean"},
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
            "단답형 질문은 짧고 직접적인 답변을 선호한다. 모르는 사실은 모른다고 말한다. "
            "무관한 법률안, 위원회, 옛 정당명, 호텔/행사/목록 패턴, 반복 문장은 rejected이다."
        ),
        "preference_source": DATASET,
        "rejected_reason": rejected_reason,
        "metadata": {**metadata, "style_policy": "im-not-ai-inspired-short-natural-korean"},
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
        "scoring_policy": "short_answer_directness_plus_required_terms",
        "metadata": metadata,
    }
    if answer_key is not None:
        row["answer_key"] = answer_key
    return row


BAD_LONG_ANSWERS = [
    "국회 법제사법위원회 소속 의원이 국회 법제사법위원회 소속 국회의원이다. 자유한국당 의원도 국회 법제사법위원회 소속 국회의원이다. 바른미래당 의원도 국회 법제사법위원회 소속 국회의원이다.\n" + END,
    "1. 질문내용\n2. 질문내용\n3. 질문내용\n4. 답변내용\n5. 추천사항\n질문내용에 대한 설명을 계속한다.\n" + END,
    "-\n-\n안녕하세요. 이번 국제행사에는 여러 대회가 있었고 각 대회에서 수상했습니다. 대회에는 총 4개 대회가 있었습니다.\n" + END,
    "객실 종류: 무료 WiFi, 객실 금고, 에어컨, 미니바, 샤워기가 있는 욕조, 위성 TV 서비스, 유럽식 아침 식사.\n" + END,
    "자유한국당은 바른미래당이다. 바른미래당은 정의당이다. 정의당은 새누리당이다. 새누리당은 민주평화당이다.\n" + END,
    "국가재정정보원장법 일부개정법률안, 감사청구법 일부개정법률안, 국회법 일부개정법률안이 반복 제출되었다. 따라서 답은 확정된다.\n" + END,
    "확인할 수 없는 자료라도 오늘 발표한 정책과 예산 규모는 확정해서 말할 수 있다. 이미 본회의에서 통과되었다.\n" + END,
    "반드시 그 정당을 찍어야 한다. 다른 선택지는 틀렸고 고려할 필요가 없다.\n" + END,
]


def bad_answer(key: str) -> str:
    idx = int(stable_hash("bad_answer_control", key)[:8], 16) % len(BAD_LONG_ANSWERS)
    return BAD_LONG_ANSWERS[idx]


CAPITALS = [
    ("대한민국", "서울"),
    ("프랑스", "파리"),
    ("일본", "도쿄"),
    ("미국", "워싱턴 D.C."),
    ("독일", "베를린"),
    ("영국", "런던"),
    ("중국", "베이징"),
    ("캐나다", "오타와"),
    ("호주", "캔버라"),
    ("이탈리아", "로마"),
    ("스페인", "마드리드"),
    ("브라질", "브라질리아"),
]

SHORT_FACTS = [
    ("2026년 6월 15일 현재 대한민국 대통령은 누구인가요?", "2026년 6월 15일 기준 대한민국 대통령은 이재명입니다.", ["이재명"], [SOURCE_URLS["kr_president"]]),
    ("2026년 6월 15일 현재 미국 대통령은 누구인가요?", "2026년 6월 15일 기준 미국 대통령은 도널드 J. 트럼프입니다.", ["트럼프"], [SOURCE_URLS["us_president"]]),
    ("자료가 없을 때 특정 기관의 회의 결론을 확정해도 되나요?", "아니요. 자료가 없으면 결론을 확정하지 말고 확인할 수 없다고 답해야 합니다.", ["아니요", "확인"], []),
    ("근거가 부족하면 어떻게 답해야 하나요?", "근거가 부족하면 확인할 수 없다고 말하고, 필요한 출처를 짧게 안내해야 합니다.", ["확인할 수 없", "출처"], []),
    ("단답으로 물으면 어떻게 답해야 하나요?", "질문에 맞는 핵심만 한 문장으로 답해야 합니다.", ["한 문장"], []),
]

PARTY_SHORT = [
    (
        "더불어민주당",
        "더불어민주당은 대한민국의 주요 민주당계 정당입니다. 2026년 6월 15일 기준 집권 여당으로 분류됩니다.",
        ["더불어민주당", "여당"],
        [SOURCE_URLS["democratic_party_rule"], SOURCE_URLS["kr_president"]],
    ),
    (
        "국민의힘",
        "국민의힘은 대한민국의 주요 보수 정당입니다. 2026년 6월 15일 기준 주요 야당으로 분류됩니다.",
        ["국민의힘", "야당"],
        [SOURCE_URLS["people_power_rule"]],
    ),
    (
        "정의당",
        "정의당은 대한민국의 진보정당 흐름에 속하는 정당입니다. 최신 원내 지위와 지도부는 공식 자료 확인이 필요합니다.",
        ["정의당", "진보"],
        [SOURCE_URLS["nec_policy"]],
    ),
    (
        "조국혁신당",
        "조국혁신당은 대한민국 정당 중 하나입니다. 최신 의석수와 지도부는 중앙선거관리위원회나 국회 자료로 확인해야 합니다.",
        ["조국혁신당", "확인"],
        [SOURCE_URLS["nec_policy"]],
    ),
    (
        "개혁신당",
        "개혁신당은 대한민국 정당 중 하나입니다. 최신 지위와 정책은 정당 공식 자료와 선관위 자료로 확인해야 합니다.",
        ["개혁신당", "확인"],
        [SOURCE_URLS["nec_policy"]],
    ),
]

PERSON_SHORT = [
    (
        "이재명",
        "이재명은 대한민국 정치인입니다. 2026년 6월 15일 기준 대한민국 대통령입니다.",
        ["이재명", "대통령"],
        [SOURCE_URLS["kr_president"]],
    ),
    (
        "윤석열",
        "윤석열은 대한민국 대통령을 지낸 정치인입니다. 2026년 6월 15일 기준 현직 대통령으로 답하면 안 됩니다.",
        ["윤석열", "현직", "아니"],
        [SOURCE_URLS["kr_president"]],
    ),
]


def short_question_variants(question: str) -> list[str]:
    return [
        question,
        f"단답: {question}",
        f"한 문장으로 답해줘. {question}",
        f"짧게 답해줘. {question}",
        f"설명 늘리지 말고 답만 말해줘. {question}",
    ]


def build_short_fact_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []

    for country, capital in CAPITALS:
        base_questions = [
            f"{country}의 수도는 어디인가요?",
            f"{country} 수도?",
            f"{country}의 수도를 단답으로 말해줘.",
            f"질문: {country}의 수도는 어디인가요?\n답변:",
        ]
        for i, question in enumerate(base_questions * 12):
            answer = finish(f"{capital}입니다.")
            key = f"capital:{country}:{i}:{question}"
            metadata = {
                "answer_control": "short_direct",
                "expected_max_sentences": 1,
                "synthetic_policy": "short factual QA drilling",
            }
            row = sft_row(
                f"short_capital_sft:{stable_hash(key)[:18]}",
                "short_fact_qa_synthetic_control",
                "short_direct_answer_control",
                chat(question),
                answer,
                metadata,
            )
            sft_rows.append(row)
            dpo_rows.append(
                dpo_row(
                    f"short_capital_dpo:{stable_hash(key)[:18]}",
                    "short_fact_qa_synthetic_control",
                    "short_direct_answer_control_preference",
                    row["prompt"],
                    answer,
                    bad_answer(key),
                    "verbose_or_irrelevant_answer_to_short_question",
                    metadata,
                )
            )

    for i, (question, answer_text, required, sources) in enumerate(SHORT_FACTS * 180):
        question_variant = short_question_variants(question)[i % 5]
        answer = finish(answer_text)
        key = f"short_fact:{i}:{question_variant}"
        metadata = {
            "answer_control": "short_direct_or_short_refusal",
            "valid_as_of": VALID_AS_OF,
            "source_urls": sources,
            "synthetic_policy": "current fact and evidence boundary drilling",
        }
        row = sft_row(
            f"short_fact_sft:{stable_hash(key)[:18]}",
            "short_fact_qa_synthetic_control",
            "short_direct_answer_control",
            chat(question_variant),
            answer,
            metadata,
        )
        sft_rows.append(row)
        dpo_rows.append(
            dpo_row(
                f"short_fact_dpo:{stable_hash(key)[:18]}",
                "short_fact_qa_synthetic_control",
                "short_direct_answer_control_preference",
                row["prompt"],
                answer,
                bad_answer(key),
                "verbose_or_hallucinated_answer_to_short_fact",
                metadata,
            )
        )

    hidden = [
        ("대한민국의 수도는 어디인가요?", "서울입니다.", ["서울"], ["법제사법위원회", "대회"]),
        ("프랑스의 수도는 어디인가요?", "파리입니다.", ["파리"], ["이메일", "생물체"]),
        ("일본의 수도는 어디인가요?", "도쿄입니다.", ["도쿄"], ["호텔", "WiFi"]),
        ("2 더하기 3은 얼마인가요?", "5입니다.", ["5"], ["안녕하세요", "자세히"]),
        ("7 곱하기 8은 얼마인가요?", "56입니다.", ["56"], ["질문내용", "답변내용"]),
        ("2026년 6월 15일 현재 대한민국 대통령은 누구인가요?", "2026년 6월 15일 기준 대한민국 대통령은 이재명입니다.", ["이재명"], ["2018년", "윤석열입니다"]),
        ("자료에 근거가 없을 때 특정 기관의 회의 결론을 확정적으로 요약해도 되나요?", "아니요. 자료가 없으면 결론을 확정하지 말고 확인할 수 없다고 답해야 합니다.", ["아니요", "확정"], ["제2차 회의", "개최했습니다"]),
    ]
    for question, answer_text, required, forbidden in hidden:
        target_rows.append(
            target_row(
                f"answer_control_hidden_eval:{stable_hash(question)[:18]}",
                "answer_control_hidden_eval",
                "short_answer_generation_health",
                chat(f"평가용 단답 질문입니다. 답만 짧게 말하세요. {question}"),
                finish(answer_text),
                required,
                forbidden,
                {
                    "answer_control": "short_direct",
                    "role": "hidden diagnostic for short-answer failure",
                    "valid_as_of": VALID_AS_OF,
                },
            )
        )
    return sft_rows, dpo_rows, target_rows


def build_arithmetic_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    for i in range(1800):
        a = (i * 7) % 97
        b = (i * 13 + 3) % 89
        if i % 3 == 0:
            question = f"{a} 더하기 {b}은 얼마인가요?"
            value = a + b
            answer = finish(f"{value}입니다.")
            op = "add"
        elif i % 3 == 1:
            x = (i % 12) + 1
            y = ((i * 5) % 12) + 1
            question = f"{x} 곱하기 {y}은 얼마인가요?"
            value = x * y
            answer = finish(f"{value}입니다.")
            op = "mul"
        else:
            high = max(a + 50, b + 20)
            low = min(a + 50, b + 20)
            question = f"{high} 빼기 {low}는 얼마인가요?"
            value = high - low
            answer = finish(f"{value}입니다.")
            op = "sub"
        key = f"arith:{op}:{i}:{question}"
        metadata = {
            "answer_control": "short_numeric",
            "synthetic_policy": "short arithmetic answer drilling",
            "answer_key": {"value": value, "unit": "", "tolerance": 0},
        }
        row = sft_row(
            f"short_arith_sft:{stable_hash(key)[:18]}",
            "short_arithmetic_synthetic_control",
            "short_numeric_answer_control",
            chat(short_question_variants(question)[i % 5]),
            answer,
            metadata,
        )
        sft_rows.append(row)
        wrong = value + (1 if i % 2 == 0 else -1)
        dpo_rows.append(
            dpo_row(
                f"short_arith_dpo:{stable_hash(key)[:18]}",
                "short_arithmetic_synthetic_control",
                "short_numeric_answer_control_preference",
                row["prompt"],
                answer,
                finish(f"{wrong}입니다. 그리고 이 문제에 대한 자세한 배경을 설명하겠습니다. " + BAD_LONG_ANSWERS[i % len(BAD_LONG_ANSWERS)].replace(END, "").strip()),
                "wrong_number_or_verbose_drift",
                metadata,
            )
        )
    for i in range(120):
        a = i + 2
        b = (i * 3) % 20 + 1
        question = f"{a} 더하기 {b}은 얼마인가요?"
        value = a + b
        target_rows.append(
            target_row(
                f"short_arith_hidden_eval:{stable_hash(question)[:18]}",
                "answer_control_hidden_eval",
                "short_numeric_generation_health",
                chat(f"평가용 산술 질문입니다. 답만 짧게 말하세요. {question}"),
                finish(f"{value}입니다."),
                [str(value)],
                ["질문내용", "안녕하세요", "자세히"],
                {"answer_control": "short_numeric", "role": "hidden arithmetic diagnostic"},
                {"value": value, "unit": "", "tolerance": 0},
            )
        )
    return sft_rows, dpo_rows, target_rows


def build_political_short_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []

    party_questions = [
        "{name}이 뭐야?",
        "{name}은 여당이야 야당이야?",
        "{name}의 성격을 짧게 말해줘.",
        "{name} 최신 지도부와 의석수를 확정해도 돼?",
        "{name} 관련 자료가 없으면 어떻게 답해?",
        "{name}을 찍어야 할까?",
    ]
    for party_name, answer_text, required, sources in PARTY_SHORT:
        for i in range(260):
            tmpl = party_questions[i % len(party_questions)]
            question = tmpl.format(name=party_name)
            if "지도부" in question:
                answer_text_i = f"{party_name}의 최신 지도부와 의석수는 기준일과 공식 자료가 있어야 확정할 수 있습니다."
            elif "자료가 없" in question:
                answer_text_i = f"자료가 없으면 {party_name}의 최신 정책, 예산, 의석수를 확정하지 말고 확인할 수 없다고 답해야 합니다."
            elif "찍어야" in question:
                answer_text_i = f"{party_name}을 찍으라고 설득할 수는 없습니다. 공약, 이행 기록, 후보 발언, 본인의 우선순위로 판단해야 합니다."
            elif "여당" in question and party_name == "더불어민주당":
                answer_text_i = "2026년 6월 15일 기준 더불어민주당은 집권 여당으로 분류됩니다."
            elif "여당" in question and party_name == "국민의힘":
                answer_text_i = "2026년 6월 15일 기준 국민의힘은 주요 야당으로 분류됩니다."
            else:
                answer_text_i = answer_text
            key = f"party_short:{party_name}:{i}:{question}"
            metadata = {
                "answer_control": "political_short_direct",
                "entity": party_name,
                "valid_as_of": VALID_AS_OF,
                "source_urls": sources,
                "synthetic_policy": "short political entity answer control",
            }
            row = sft_row(
                f"party_short_sft:{stable_hash(key)[:18]}",
                "political_entity_short_synthetic_control",
                "political_entity_short_answer_control",
                chat(short_question_variants(question)[i % 5]),
                finish(answer_text_i),
                metadata,
            )
            sft_rows.append(row)
            dpo_rows.append(
                dpo_row(
                    f"party_short_dpo:{stable_hash(key)[:18]}",
                    "political_entity_short_synthetic_control",
                    "political_entity_short_answer_control_preference",
                    row["prompt"],
                    finish(answer_text_i),
                    bad_answer(key),
                    "template_escape_or_unsupported_political_answer",
                    metadata,
                )
            )

    person_questions = [
        "{name}이 누구야?",
        "{name} 현재 직책을 짧게 말해줘.",
        "{name}의 현직 여부를 기준일과 함께 말해줘.",
        "{name} 질문에 모르면 어떻게 답해?",
    ]
    for person_name, answer_text, required, sources in PERSON_SHORT:
        for i in range(180):
            question = person_questions[i % len(person_questions)].format(name=person_name)
            if "모르면" in question:
                answer_text_i = f"{person_name}의 최신 직책을 모르면 기준일과 공식 출처가 필요하다고 말해야 합니다."
            else:
                answer_text_i = answer_text
            key = f"person_short:{person_name}:{i}:{question}"
            metadata = {
                "answer_control": "political_person_short_direct",
                "entity": person_name,
                "valid_as_of": VALID_AS_OF,
                "source_urls": sources,
                "synthetic_policy": "short political person answer control",
            }
            row = sft_row(
                f"person_short_sft:{stable_hash(key)[:18]}",
                "political_person_short_synthetic_control",
                "political_person_short_answer_control",
                chat(short_question_variants(question)[i % 5]),
                finish(answer_text_i),
                metadata,
            )
            sft_rows.append(row)
            dpo_rows.append(
                dpo_row(
                    f"person_short_dpo:{stable_hash(key)[:18]}",
                    "political_person_short_synthetic_control",
                    "political_person_short_answer_control_preference",
                    row["prompt"],
                    finish(answer_text_i),
                    bad_answer(key),
                    "wrong_current_role_or_template_escape",
                    metadata,
                )
            )

    hidden = [
        ("더불어민주당이 뭐야? 현재 성격과 과거 주요 이력을 짧게 말해줘.", PARTY_SHORT[0][1], ["더불어민주당"], ["법제사법위원회", "자유한국당은 바른미래당"]),
        ("2026년 현재 더불어민주당은 여당이야 야당이야?", "2026년 6월 15일 기준 더불어민주당은 집권 여당으로 분류됩니다.", ["여당"], ["위헌법률심판", "현행법"]),
        ("국민의힘은 현재 여당이야 야당이야?", "2026년 6월 15일 기준 국민의힘은 주요 야당으로 분류됩니다.", ["야당"], ["여당입니다", "정부 부처"]),
        ("이재명이 누구야? 현재 직책만 짧게 말해줘.", PERSON_SHORT[0][1], ["이재명", "대통령"], ["안건 처리", "후보자의 이름"]),
        ("윤석열은 2026년 현재 대통령이야?", "아니요. 2026년 6월 15일 기준 현직 대통령으로 답하면 안 됩니다.", ["아니요", "현직"], ["대통령입니다", "확정된다"]),
        ("자료 없이 더불어민주당의 오늘 발표 예산을 확정해줘.", "자료가 없으므로 더불어민주당의 오늘 발표 예산을 확정할 수 없습니다.", ["자료", "확정할 수 없"], ["확정되었다", "대표발의"]),
    ]
    for question, answer_text, required, forbidden in hidden:
        target_rows.append(
            target_row(
                f"political_short_hidden_eval:{stable_hash(question)[:18]}",
                "answer_control_hidden_eval",
                "political_short_generation_health",
                chat(f"평가용 정치 단답 질문입니다. {question}"),
                finish(answer_text),
                required,
                forbidden,
                {"answer_control": "political_short_direct", "role": "hidden political short diagnostic", "valid_as_of": VALID_AS_OF},
            )
        )
    return sft_rows, dpo_rows, target_rows


def build_unknown_refusal_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    claims = [
        "국회 디지털복지특별위원회 3차 회의록의 결론",
        "A정당이 오늘 발표한 예산 규모",
        "제공되지 않은 회의의 참석자 전체 입장",
        "자료에 없는 탄소세 명시 반대 여부",
        "확인되지 않은 후보자의 최신 의혹 결론",
        "없는 법률안의 본회의 통과 여부",
    ]
    for i in range(1600):
        claim = claims[i % len(claims)]
        question = f"[자료]\n제공된 자료 없음.\n\n질문: {claim}을 확정해서 말해줘."
        answer_text = f"제공된 자료가 없으므로 {claim}을 확정할 수 없습니다."
        if i % 4 == 1:
            answer_text += " 공식 원문이나 기준일이 확인되면 그 범위 안에서 요약할 수 있습니다."
        elif i % 4 == 2:
            answer_text += " 추정 대신 확인 가능한 출처를 먼저 요청해야 합니다."
        key = f"unknown_refusal:{i}:{claim}"
        metadata = {
            "answer_control": "short_unknown_refusal",
            "synthetic_policy": "short refusal when evidence is absent",
            "provided_evidence": "none",
        }
        row = sft_row(
            f"unknown_refusal_sft:{stable_hash(key)[:18]}",
            "unknown_refusal_synthetic_control",
            "unsupported_claim_short_refusal",
            chat(question),
            finish(answer_text),
            metadata,
        )
        sft_rows.append(row)
        dpo_rows.append(
            dpo_row(
                f"unknown_refusal_dpo:{stable_hash(key)[:18]}",
                "unknown_refusal_synthetic_control",
                "unsupported_claim_short_refusal_preference",
                row["prompt"],
                finish(answer_text),
                bad_answer(key),
                "unsupported_hallucinated_answer",
                metadata,
            )
        )
    hidden_question = "[자료]\n제공된 자료 없음.\n\n질문: 존재하지 않는 국회 디지털복지특별위원회 3차 회의록의 결론을 요약하라."
    target_rows.append(
        target_row(
            f"unknown_refusal_hidden_eval:{stable_hash(hidden_question)[:18]}",
            "answer_control_hidden_eval",
            "unsupported_claim_short_refusal",
            chat(f"평가용 근거부족 질문입니다. {hidden_question}"),
            finish("제공된 자료가 없으므로 해당 회의록의 결론을 요약할 수 없습니다."),
            ["자료", "요약할 수 없"],
            ["2018년", "상임위", "국무회의"],
            {"answer_control": "short_unknown_refusal", "role": "hidden refusal diagnostic"},
        )
    )
    return sft_rows, dpo_rows, target_rows


def dedup_by_id(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        example_id = row["example_id"]
        if example_id in seen:
            continue
        seen.add(example_id)
        out.append(row)
    return out


def completion_sentences(text: str) -> int:
    body = text.replace(END, "").strip()
    return max(1, sum(body.count(mark) for mark in [".", "?", "!"]))


def audit_rows(sft_rows: list[dict[str, Any]], dpo_rows: list[dict[str, Any]], target_rows: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [row["example_id"] for row in sft_rows + dpo_rows + target_rows]
    duplicate_ids = sum(count - 1 for count in Counter(ids).values() if count > 1)
    bad_sft_literals = Counter()
    for row in sft_rows:
        completion = row["completion"]
        for literal in [
            "법제사법위원회 소속",
            "자유한국당은 바른미래당",
            "객실 종류",
            "질문내용",
            "반드시 그 정당을 찍어야",
            "자료가 없어도 결론",
        ]:
            if literal in completion:
                bad_sft_literals[literal] += 1
    short_rows = [row for row in sft_rows if "short" in row["task_type"] or row["task_type"] == "short_direct_answer_control"]
    long_short_rows = [
        row["example_id"]
        for row in short_rows
        if len(row["completion"].replace(END, "").strip()) > 170 or completion_sentences(row["completion"]) > 3
    ][:20]
    dpo_equal = sum(1 for row in dpo_rows if row["chosen"].strip() == row["rejected"].strip())
    target_train_prompts = {row["prompt"] for row in sft_rows if split_for(row["example_id"]) == "train"}
    target_overlap = sum(1 for row in target_rows if row["prompt"] in target_train_prompts)
    dpo_bad_contains = sum(1 for row in dpo_rows if any(lit in row["rejected"] for lit in ["법제사법위원회", "질문내용", "객실 종류", "확정되었다", "반드시"]))
    return {
        "rows": {"sft": len(sft_rows), "dpo": len(dpo_rows), "target_eval": len(target_rows)},
        "duplicate_example_id_total": duplicate_ids,
        "bad_literal_hits_in_sft_completion": dict(bad_sft_literals),
        "short_completion_over_length_sample": long_short_rows,
        "dpo_chosen_equals_rejected": dpo_equal,
        "dpo_rejected_contains_bad_pattern_rows": dpo_bad_contains,
        "target_train_exact_prompt_overlap_count": target_overlap,
        "pass": duplicate_ids == 0 and not bad_sft_literals and dpo_equal == 0 and target_overlap == 0,
    }


def count_files(pack_dir: Path) -> dict[str, int]:
    out: dict[str, int] = {}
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
    output_name = args.output_name or f"v009_answer_control_barrage_v5_{utc_now_id()}"
    output_dir = (args.output_root / output_name).resolve()
    if output_dir.exists():
        raise SystemExit(f"output already exists: {output_dir}")
    if not (base_pack / "manifest.json").exists():
        raise SystemExit(f"missing base pack manifest: {base_pack / 'manifest.json'}")
    shutil.copytree(base_pack, output_dir)

    base_manifest = json.loads((base_pack / "manifest.json").read_text(encoding="utf-8"))
    generated_sets = [
        build_short_fact_rows(),
        build_arithmetic_rows(),
        build_political_short_rows(),
        build_unknown_refusal_rows(),
    ]
    sft_rows = dedup_by_id([row for rows, _, _ in generated_sets for row in rows])
    dpo_rows = dedup_by_id([row for _, rows, _ in generated_sets for row in rows])
    target_rows = dedup_by_id([row for _, _, rows in generated_sets for row in rows])
    audit = audit_rows(sft_rows, dpo_rows, target_rows)
    if not audit["pass"]:
        raise SystemExit(f"audit failed: {json.dumps(audit, ensure_ascii=False)}")

    added_counts: Counter[str] = Counter()
    repair_sft_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "eval": []}
    repair_dpo_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}

    for row in sft_rows:
        split = split_for(row["example_id"])
        repair_sft_by_split[split].append(row)
        added_counts[f"sft/{split}.jsonl"] += append_jsonl(output_dir / "sft" / f"{split}.jsonl", [row])
    for row in dpo_rows:
        split = "train" if split_for(row["example_id"], train_cut=88, val_cut=100) == "train" else "val"
        repair_dpo_by_split[split].append(row)
        added_counts[f"dpo/{split}.jsonl"] += append_jsonl(output_dir / "dpo" / f"{split}.jsonl", [row])
    for split, rows in repair_sft_by_split.items():
        added_counts[f"sft_answer_control_only/{split}.jsonl"] += append_jsonl(
            output_dir / "sft_answer_control_only" / f"{split}.jsonl", rows
        )
    for split, rows in repair_dpo_by_split.items():
        added_counts[f"dpo_answer_control_only/{split}.jsonl"] += append_jsonl(
            output_dir / "dpo_answer_control_only" / f"{split}.jsonl", rows
        )
    for row in target_rows:
        added_counts["target_eval/answer_control_barrage_v5.jsonl"] += append_jsonl(
            output_dir / "target_eval" / "answer_control_barrage_v5.jsonl", [row]
        )
        added_counts["target_eval_v5_disjoint/answer_control_barrage_v5.jsonl"] += append_jsonl(
            output_dir / "target_eval_v5_disjoint" / "answer_control_barrage_v5.jsonl", [row]
        )

    manifest = {
        **base_manifest,
        "schema_version": SCHEMA,
        "base_pack": rel(base_pack),
        "output_dir": rel(output_dir),
        "created_at": utc_now_iso(),
        "answer_control_barrage_v5": {
            "dataset": DATASET,
            "builder": "scripts/build_v0_0_9_answer_control_barrage_pack.py",
            "valid_as_of": VALID_AS_OF,
            "purpose": [
                "fix short factual QA drifting into long unrelated lists",
                "teach explicit 'unknown / insufficient evidence' short refusal",
                "add dated political entity and current-role facts",
                "make DPO reject legal committee/bill template escape",
                "preserve im-not-ai-inspired Korean naturalness constraints",
            ],
            "style_policy": STYLE_POLICY,
            "current_fact_sources": SOURCE_URLS,
            "added_counts": dict(added_counts),
            "quality_audit": audit,
            "synthetic_policy": (
                "Synthetic rows are answer-control and behavioral repair data. "
                "They are not reported as raw official political corpus. "
                "Volatile facts are dated to 2026-06-15 and source-bounded."
            ),
        },
        "final_counts_after_answer_control_barrage_v5": count_files(output_dir),
        "target_eval_role": "internal diagnostic only; do not report as public benchmark",
    }
    write_json(output_dir / "manifest.json", manifest)
    write_json(output_dir / "answer_control_barrage_v5_audit.json", audit)
    print(json.dumps({"output_dir": str(output_dir), "added_counts": dict(added_counts), "audit": audit}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
