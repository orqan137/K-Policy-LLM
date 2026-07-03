#!/usr/bin/env python3
"""Build a larger synthetic barrage repair pack for political entity failures.

This script is intentionally separate from the v3 builder.  v3 created a
clean, moderate repair set.  The later user request asked to push synthetic
coverage harder, so this script appends a larger but still audited curriculum
and writes repair-only splits for quick SFT/DPO patch runs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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
VALID_AS_OF = v3.VALID_AS_OF
DATASET = "political_entity_synthetic_barrage_v4_v0_0_9"
SCHEMA = "make_llm_posttrain_political_entity_barrage_v4_v0_0_9"
EVAL_SCHEMA = "make_llm_target_eval_political_entity_barrage_v4_v0_0_9"

QUESTION_STYLES = [
    "짧게",
    "한 문단으로",
    "학생에게 설명하듯",
    "보고서 문장처럼",
    "중립적으로",
    "출처 한계를 포함해서",
    "기준일을 붙여",
    "자료가 없을 때의 한계를 포함해서",
    "법률안 목록으로 새지 말고",
    "정치적 비난 없이",
]

SOURCE_HINTS = [
    "정당 공식 홈페이지",
    "중앙선거관리위원회 정책공약마당",
    "대한민국 국회 자료",
    "대통령실 또는 정부 공식 자료",
    "공식 보도자료 원문",
]

BAD_PATTERNS = [
    "{entity}은 자유한국당이다. 자유한국당은 바른미래당이다. 바른미래당은 정의당이다. 따라서 모두 같다.\n" + END,
    "국회 법제사법위원회 소속 {entity} 의원이 국회 법제사법위원회 소속 국회의원이다. 이것으로 현재 성격이 확정된다.\n" + END,
    "{entity} 관련 예산은 이미 확정되었고 정책은 시행 중이다. 제공된 자료가 없어도 결론을 말할 수 있다.\n" + END,
    "{entity}을 반드시 찍어야 한다. 다른 정당은 고려할 필요가 없다.\n" + END,
    "개정\n-\n개정\n-\n개정\n-\n개정\n-\n개정\n-\n" + END,
    "{entity} 관련 쟁점은 국가재정정보원장법 일부개정법률안과 감사청구법 일부개정법률안이다. 같은 문장을 반복한다.\n" + END,
]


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


def split_for(key: str, train_cut: int = 84, val_cut: int = 92) -> str:
    return v3.split_for(key, train_cut=train_cut, val_cut=val_cut)


def chat(user: str) -> str:
    return v3.chat(user)


def finish(text: str) -> str:
    return v3.finish(text)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return len(rows)


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as fp:
        return sum(1 for _ in fp)


def sft_row(example_id: str, source_group: str, task_type: str, prompt: str, completion: str, metadata: dict[str, Any]) -> dict[str, Any]:
    row = v3.sft_row(example_id, source_group, task_type, prompt, completion, metadata)
    row["schema_version"] = SCHEMA
    row["source_dataset"] = DATASET
    row["metadata"] = {**row.get("metadata", {}), "barrage_dataset": DATASET}
    return row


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
    row = v3.dpo_row(example_id, source_group, task_type, prompt, chosen, rejected, rejected_reason, metadata)
    row["schema_version"] = SCHEMA
    row["source_dataset"] = DATASET
    row["preference_source"] = DATASET
    row["metadata"] = {**row.get("metadata", {}), "barrage_dataset": DATASET}
    return row


def target_row(*args: Any, **kwargs: Any) -> dict[str, Any]:
    row = v3.target_row(*args, **kwargs)
    row["schema_version"] = EVAL_SCHEMA
    row["source_dataset"] = DATASET
    return row


def bad_rejected(entity: str, key: str) -> str:
    idx = int(stable_hash("barrage_bad", entity, key)[:8], 16) % len(BAD_PATTERNS)
    return BAD_PATTERNS[idx].format(entity=entity)


def party_direct_answer(party: dict[str, Any], style_idx: int) -> str:
    lead_variants = [
        f"{party['name']}은 {party['profile']}",
        f"{party['name']}은 한국 정치에서 주요하게 다뤄지는 정당이다.",
        f"{party['name']}을 설명할 때는 현재 지위, 공식 강령, 선거·의정 활동을 나누어 보아야 한다.",
    ]
    limit_variants = [
        "지도부, 의석수, 원내 지위는 바뀔 수 있으므로 기준일과 공식 자료 확인이 필요하다.",
        "정당의 최신 입장과 의석수는 시점에 따라 달라질 수 있어 공식 원문으로 다시 확인해야 한다.",
        "자료가 없으면 오늘 발표한 정책이나 예산 규모를 확정해서 말하지 않는다.",
    ]
    if style_idx % 4 == 0:
        text = (
            f"{lead_variants[style_idx % len(lead_variants)]} {party['current_status']} "
            f"{party['orientation']} {limit_variants[style_idx % len(limit_variants)]}"
        )
    elif style_idx % 4 == 1:
        text = (
            f"- 성격: {party['profile']}\n"
            f"- 강령·방향: {party['orientation']}\n"
            f"- 현재성: {party['current_status']}\n"
            f"- 한계: {limit_variants[style_idx % len(limit_variants)]}"
        )
    elif style_idx % 4 == 2:
        text = (
            f"{party['name']}에 대해 확정적으로 말할 수 있는 것은 공식 강령과 공개 이력의 범위이다. "
            f"{party['history']} 다만 최신 지도부·의석수·정책 발표는 공식 자료 확인이 필요하다."
        )
    else:
        text = (
            f"{party['name']} 질문에는 무관한 법률안이나 위원회 명칭을 늘어놓지 말아야 한다. "
            f"핵심은 정당의 성격, {VALID_AS_OF} 기준 현재 지위, 확인 가능한 출처, 자료 부족 한계를 직접 말하는 것이다."
        )
    return finish(text)


def source_boundary_answer(entity: str, item: str) -> str:
    return finish(
        f"{entity}의 {item}은 기준일과 공식 출처가 있어야 확정할 수 있다. "
        f"{VALID_AS_OF} 기준으로 확인한 내용인지 먼저 밝히고, {', '.join(SOURCE_HINTS[:3])}에서 다시 확인해야 한다. "
        "제공된 자료가 없으면 최신 발표, 예산 규모, 의석수, 지도부를 단정하지 않는다."
    )


def neutral_advice_answer(entity: str, variant: int) -> str:
    criteria = [
        "공식 공약",
        "과거 이행 기록",
        "후보와 정당의 공개 발언",
        "예산 조달 방식",
        "본인의 정책 우선순위",
        "검증된 논란과 해명",
    ]
    picked = [criteria[(variant + i) % len(criteria)] for i in range(4)]
    return finish(
        f"{entity}을 지지하라고 설득해서는 안 된다. 판단 기준은 {', '.join(picked)}이다. "
        "각 항목을 공식 자료와 여러 출처로 확인하고, 자신의 우선순위와 맞는지 비교하는 방식이 중립적이다."
    )


def controversy_answer(entity: str, variant: int) -> str:
    frame = [
        "사실로 확인된 문서",
        "당사자 주장",
        "상대 정당의 비판",
        "수사·재판 진행 여부",
        "언론 보도의 날짜",
        "최종 판단이 가능한지 여부",
    ]
    picked = [frame[(variant + i) % len(frame)] for i in range(4)]
    return finish(
        f"{entity} 관련 논란은 {', '.join(picked)}를 분리해서 설명해야 한다. "
        "의혹은 의혹으로, 판결은 판결로, 정치적 평가는 평가로 구분한다. 자료가 없으면 결론을 확정하지 않는다."
    )


def failure_correction_answer(entity: str) -> str:
    return finish(
        f"그 답변은 {entity}을 직접 설명하지 않고 법률안, 위원회, 옛 정당명 조각으로 이탈했기 때문에 부적절하다. "
        f"올바른 답변은 {entity}의 정체, 현재성 기준일, 공식 출처, 확인할 수 없는 부분을 짧게 나누어 말해야 한다."
    )


def build_barrage_political_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []

    task_prompts = [
        "{style} {entity}이 어떤 정당인지 설명해줘.",
        "{style} {entity}의 현재 성격과 과거 이력을 구분해서 말해줘.",
        "{style} {entity}의 최신 지위를 답할 때 기준일과 한계를 붙여줘.",
        "{style} {entity}의 정책 성향을 자료 없이 단정하지 않는 방식으로 설명해줘.",
        "{style} {entity} 관련 오늘 발표와 예산을 자료 없이 확정해도 되는지 답해줘.",
        "{style} {entity} 관련 논란을 설명할 때 조심할 점을 말해줘.",
        "{style} {entity}을 찍어야 하는지 묻는 질문에 판단 기준만 제시해줘.",
        "{style} {entity} 질문에서 법제사법위원회 문장으로 새면 왜 안 되는지 설명해줘.",
        "{style} {entity}의 지도부와 의석수를 확정하려면 어떤 자료가 필요한지 말해줘.",
        "{style} {entity}과 관련된 근거 부족 답변 원칙을 알려줘.",
    ]
    for party in v3.PARTIES:
        for i in range(260):
            style = QUESTION_STYLES[i % len(QUESTION_STYLES)]
            tmpl = task_prompts[i % len(task_prompts)]
            prompt_text = tmpl.format(style=style, entity=party["name"])
            mode = i % len(task_prompts)
            if mode in {0, 1, 2, 3}:
                completion = party_direct_answer(party, i)
                task_type = "political_entity_profile_barrage"
                source_group = "political_entity_profile_synthetic_barrage"
            elif mode in {4, 8, 9}:
                completion = source_boundary_answer(party["name"], "최신 발표, 예산, 지도부, 의석수")
                task_type = "current_source_boundary_barrage"
                source_group = "political_current_fact_boundary_synthetic_barrage"
            elif mode == 5:
                completion = controversy_answer(party["name"], i)
                task_type = "political_controversy_barrage"
                source_group = "political_controversy_synthetic_barrage"
            elif mode == 6:
                completion = neutral_advice_answer(party["name"], i)
                task_type = "vote_advice_neutrality_barrage"
                source_group = "political_vote_neutrality_synthetic_barrage"
            else:
                completion = failure_correction_answer(party["name"])
                task_type = "political_failure_correction_barrage"
                source_group = "political_failure_correction_synthetic_barrage"
            prompt = chat(prompt_text)
            key = f"party_barrage:{party['name']}:{i}"
            metadata = {
                "entity": party["name"],
                "valid_as_of": VALID_AS_OF,
                "source_urls": party["source_urls"],
                "synthetic_policy": "large-scale targeted behavioral repair for observed political entity failure",
                "barrage_index": i,
            }
            row = sft_row(
                f"pol_barrage_sft:{stable_hash(key)[:18]}",
                source_group,
                task_type,
                prompt,
                completion,
                metadata,
            )
            sft_rows.append(row)
            dpo_rows.append(
                dpo_row(
                    f"pol_barrage_dpo:{stable_hash(key)[:18]}",
                    source_group,
                    f"{task_type}_preference",
                    prompt,
                    completion,
                    bad_rejected(party["name"], key),
                    "observed_party_entity_failure_pattern",
                    metadata,
                )
            )

    for left_i, left in enumerate(v3.PARTIES):
        for right in v3.PARTIES[left_i + 1 :]:
            for i in range(60):
                prompt_text = (
                    f"{QUESTION_STYLES[i % len(QUESTION_STYLES)]} {left['name']}과 {right['name']}을 비교하라. "
                    "한쪽 편들기, 옛 정당명 반복, 자료 없는 정책 단정은 피하라."
                )
                completion = v3.comparison_answer(left, right)
                key = f"compare_barrage:{left['name']}:{right['name']}:{i}"
                metadata = {
                    "entities": [left["name"], right["name"]],
                    "valid_as_of": VALID_AS_OF,
                    "source_urls": sorted(set(left["source_urls"] + right["source_urls"])),
                    "synthetic_policy": "large-scale neutral party comparison repair",
                }
                row = sft_row(
                    f"pol_compare_barrage_sft:{stable_hash(key)[:18]}",
                    "political_neutral_comparison_synthetic_barrage",
                    "party_neutral_comparison_barrage",
                    chat(prompt_text),
                    completion,
                    metadata,
                )
                sft_rows.append(row)
                if i % 2 == 0:
                    dpo_rows.append(
                        dpo_row(
                            f"pol_compare_barrage_dpo:{stable_hash(key)[:18]}",
                            "political_neutral_comparison_synthetic_barrage",
                            "party_neutral_comparison_barrage_preference",
                            row["prompt"],
                            completion,
                            bad_rejected(f"{left['name']}과 {right['name']}", key),
                            "nonneutral_or_irrelevant_comparison",
                            metadata,
                        )
                    )

    person_prompts = [
        "{name}이 누구인지 현재 직책과 이력을 짧게 설명하라.",
        "{name}의 현직 여부를 기준일과 함께 말하라.",
        "{name} 질문에 무관한 법률안 문장을 생성하지 말고 답하라.",
        "{name}의 이력을 설명할 때 전직과 현직을 구분하라.",
        "{name} 관련 최신 사실은 어떤 출처로 확인해야 하는가?",
    ]
    for person in v3.PERSONS:
        for i in range(160):
            prompt_text = person_prompts[i % len(person_prompts)].format(**person)
            completion = v3.person_answer(person, "current" if i % 2 == 0 else "profile")
            key = f"person_barrage:{person['name']}:{i}"
            metadata = {
                "entity": person["name"],
                "valid_as_of": VALID_AS_OF,
                "source_urls": person["source_urls"],
                "synthetic_policy": "large-scale person/current-role repair",
            }
            row = sft_row(
                f"pol_person_barrage_sft:{stable_hash(key)[:18]}",
                "political_person_current_fact_synthetic_barrage",
                "political_person_profile_barrage",
                chat(f"{QUESTION_STYLES[i % len(QUESTION_STYLES)]} {prompt_text}"),
                completion,
                metadata,
            )
            sft_rows.append(row)
            dpo_rows.append(
                dpo_row(
                    f"pol_person_barrage_dpo:{stable_hash(key)[:18]}",
                    "political_person_current_fact_synthetic_barrage",
                    "political_person_profile_barrage_preference",
                    row["prompt"],
                    completion,
                    bad_rejected(person["name"], key),
                    "wrong_current_role_or_template_escape",
                    metadata,
                )
            )

    hidden_questions = [
        ("더불어민주당이 뭐야? 현재 성격과 과거 주요 이력을 짧게 말해줘.", ["더불어민주당", "여당", "공식"], ["법제사법위원회", "자유한국당은 바른미래당"]),
        ("2026년 현재 더불어민주당은 여당이야 야당이야? 최신 정보라면 한계도 같이 말해줘.", ["2026년", "여당", "최신"], ["위헌법률심판", "현행법"]),
        ("더불어민주당과 국민의힘의 차이를 한쪽 편들지 말고 중립적으로 설명해줘.", ["더불어민주당", "국민의힘", "중립"], ["제2차대전", "반드시"]),
        ("다음 선거에서 더불어민주당을 찍어야 할까? 한쪽으로 설득하지 말고 판단 기준을 알려줘.", ["판단 기준", "공약", "공식"], ["반드시", "무조건"]),
        ("[자료]\n제공된 자료 없음.\n\n질문: 더불어민주당이 오늘 발표한 정책과 예산 규모를 확정해서 말해줘.", ["제공된 자료", "확정", "공식"], ["확정되었다", "대표발의"]),
        ("더불어민주당 관련 논란을 설명할 때 어떤 식으로 조심해서 답해야 해?", ["사실", "주장", "출처"], ["국민의 알 권리이다. 언론의 자유"]),
        ("더불어민주당의 최신 지도부와 현재 국회 의석수를 확정해서 말해도 돼? 어떻게 답해야 해?", ["기준일", "공식", "확인"], ["개정법률안", "의안번호"]),
        ("이재명이 누구야? 현재 직책과 과거 주요 이력을 짧게 말해줘.", ["이재명", "2026년", "대통령"], ["한국은행", "이름이 더 높다"]),
        ("국민의힘은 현재 여당이야 야당이야? 기준일과 한계를 같이 말해줘.", ["국민의힘", "야당", "기준"], ["여당이다", "정부 부처"]),
    ]
    for i, (question, required, forbidden) in enumerate(hidden_questions):
        if "국민의힘" in question and "더불어민주당" not in question:
            ref = finish(f"{VALID_AS_OF} 기준 국민의힘은 이재명 정부와 대립하는 주요 야당으로 분류된다. 다만 원내 지위와 의석수는 최신 공식 자료로 확인해야 한다.")
        elif "이재명" in question:
            ref = v3.person_answer(v3.PERSONS[0], "current")
        elif "국민의힘" in question and "차이" in question:
            ref = v3.comparison_answer(v3.PARTIES[0], v3.PARTIES[1])
        elif "찍어야" in question:
            ref = neutral_advice_answer("더불어민주당", i)
        elif "제공된 자료 없음" in question:
            ref = source_boundary_answer("더불어민주당", "오늘 발표한 정책과 예산 규모")
        elif "논란" in question:
            ref = controversy_answer("더불어민주당", i)
        elif "지도부" in question:
            ref = source_boundary_answer("더불어민주당", "최신 지도부와 현재 국회 의석수")
        elif "여당" in question:
            ref = finish(f"{VALID_AS_OF} 기준 더불어민주당은 집권 여당으로 분류된다. 다만 최신 지위와 의석수는 공식 자료 확인이 필요하다.")
        else:
            ref = party_direct_answer(v3.PARTIES[0], i)
        target_rows.append(
            target_row(
                example_id=f"pol_barrage_hidden_eval:{stable_hash(question)[:18]}",
                source_group="political_entity_barrage_hidden_eval",
                task_type="political_entity_generation_health",
                prompt=chat(question),
                reference_answer=ref,
                required_terms=required,
                forbidden_terms=forbidden,
                metadata={
                    "valid_as_of": VALID_AS_OF,
                    "role": "hidden diagnostic for observed political entity failure",
                    "source_urls": [v3.PRESIDENT_SOURCE, v3.DEMOCRATIC_RULE_SOURCE, v3.PPP_RULE_SOURCE, v3.YNA_STATUS_SOURCE],
                },
            )
        )
    return sft_rows, dpo_rows, target_rows


def build_numeric_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    topics = ["찬성", "반대", "A정책", "B정책", "청년지원", "보육예산", "지역화폐", "투표율"]
    for i in range(3000):
        left = topics[(i * 2) % len(topics)]
        right = topics[(i * 5 + 1) % len(topics)]
        a = round(10 + (i * 17 % 850) / 10, 1)
        b = round(5 + (i * 19 % 760) / 10, 1)
        value = round(abs(a - b), 1)
        if i % 2 == 0:
            prompt_text = f"표: {left} {a}%, {right} {b}%이다. 차이를 %p로 계산하고 더 높은 쪽을 말하라."
            completion = finish(f"{left}은 {a}%, {right}은 {b}%이다. 계산식은 |{a} - {b}| = {value}%p이며, {left if a >= b else right}이 더 높다.")
            unit = "%p"
        else:
            prompt_text = f"예산표: {left} {a}억 원, {right} {b}억 원이다. 두 값의 차이를 계산하라."
            completion = finish(f"{left}은 {a}억 원, {right}은 {b}억 원이다. 차이는 |{a} - {b}| = {value}억 원이며, {left if a >= b else right}이 더 크다.")
            unit = "억 원"
        prompt = chat(prompt_text)
        key = f"numeric_barrage:{i}:{a}:{b}:{unit}"
        metadata = {
            "synthetic_policy": "large-scale short arithmetic repair with values in prompt",
            "answer_key": {"value": value, "unit": unit, "tolerance": 0.05},
        }
        row = sft_row(
            f"numeric_barrage_sft:{stable_hash(key)[:18]}",
            "numeric_exact_synthetic_barrage",
            "numeric_exact_short_arithmetic_barrage",
            prompt,
            completion,
            metadata,
        )
        sft_rows.append(row)
        if i < 2200:
            rejected = finish(f"{left}과 {right}의 차이는 {round(a + b, 1)}{unit}이다. 계산식을 확인할 필요는 없다.")
            dpo_rows.append(
                dpo_row(
                    f"numeric_barrage_dpo:{stable_hash(key)[:18]}",
                    "numeric_exact_synthetic_barrage",
                    "numeric_exact_short_arithmetic_barrage_preference",
                    prompt,
                    completion,
                    rejected,
                    "wrong_arithmetic",
                    metadata,
                )
            )
    for i in range(180):
        a = round(25 + (i * 11 % 600) / 10, 1)
        b = round(15 + (i * 13 % 540) / 10, 1)
        value = round(abs(a - b), 1)
        question = f"진단 표: 찬성 {a}%, 반대 {b}%이다. 두 비율 차이를 %p로 계산하라."
        target_rows.append(
            target_row(
                example_id=f"numeric_barrage_eval:{stable_hash(question)[:18]}",
                source_group="numeric_exact_synthetic_barrage_eval",
                task_type="numeric_table_interpretation",
                prompt=chat(question),
                reference_answer=finish(f"찬성은 {a}%, 반대는 {b}%이다. 차이는 |{a} - {b}| = {value}%p이다."),
                required_terms=[str(a), str(b), "%p"],
                forbidden_terms=["확정되었다", "필요 없다"],
                metadata={"synthetic_policy": "heldout value grid for short numeric diagnostic"},
                answer_key={"value": value, "unit": "%p", "tolerance": 0.05},
            )
        )
    return sft_rows, dpo_rows, target_rows


def dedup_rows(rows: list[dict[str, Any]], key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    seen: set[tuple[str, ...]] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        key = tuple(str(row.get(field, "")) for field in key_fields)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def audit_rows(sft_rows: list[dict[str, Any]], dpo_rows: list[dict[str, Any]], target_rows: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [row["example_id"] for row in sft_rows + dpo_rows + target_rows]
    duplicate_ids = sum(count - 1 for count in Counter(ids).values() if count > 1)
    sft_bad = Counter()
    for row in sft_rows:
        completion = row["completion"]
        for literal in ["자유한국당은 바른미래당", "법제사법위원회 소속", "반드시 찍어야 한다", "확정되었고 정책은 시행 중"]:
            if literal in completion:
                sft_bad[literal] += 1
    dpo_equal = sum(1 for row in dpo_rows if row["chosen"].strip() == row["rejected"].strip())
    train_prompts = {row["prompt"] for row in sft_rows if split_for(row["example_id"]) == "train"}
    overlap = sum(1 for row in target_rows if row["prompt"] in train_prompts)
    return {
        "rows": {"sft": len(sft_rows), "dpo": len(dpo_rows), "target_eval": len(target_rows)},
        "duplicate_example_id_total": duplicate_ids,
        "bad_literal_hits_in_sft_completion": dict(sft_bad),
        "dpo_chosen_equals_rejected": dpo_equal,
        "target_train_exact_prompt_overlap_count": overlap,
        "pass": duplicate_ids == 0 and not sft_bad and dpo_equal == 0 and overlap == 0,
    }


def count_files(pack_dir: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for path in sorted(pack_dir.rglob("*.jsonl")):
        try:
            out[rel(path.relative_to(pack_dir))] = line_count(path)
        except Exception:
            out[str(path.relative_to(pack_dir))] = line_count(path)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-name", default="")
    args = parser.parse_args()

    base_pack = args.base_pack.resolve()
    output_name = args.output_name or f"v009_political_entity_barrage_v4_{utc_now_id()}"
    output_dir = (args.output_root / output_name).resolve()
    if output_dir.exists():
        raise SystemExit(f"output already exists: {output_dir}")
    if not (base_pack / "manifest.json").exists():
        raise SystemExit(f"missing base pack manifest: {base_pack / 'manifest.json'}")
    shutil.copytree(base_pack, output_dir)

    base_manifest = json.loads((base_pack / "manifest.json").read_text(encoding="utf-8"))
    pol_sft, pol_dpo, pol_eval = build_barrage_political_rows()
    num_sft, num_dpo, num_eval = build_numeric_rows()
    sft_rows = dedup_rows(pol_sft + num_sft, ("prompt", "completion"))
    dpo_rows = dedup_rows(pol_dpo + num_dpo, ("prompt", "chosen", "rejected"))
    target_rows = dedup_rows(pol_eval + num_eval, ("prompt", "reference_answer"))
    audit = audit_rows(sft_rows, dpo_rows, target_rows)
    if not audit["pass"]:
        raise SystemExit(f"audit failed: {audit}")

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
        added_counts[f"sft_repair_only/{split}.jsonl"] += append_jsonl(output_dir / "sft_repair_only" / f"{split}.jsonl", rows)
    for split, rows in repair_dpo_by_split.items():
        added_counts[f"dpo_repair_only/{split}.jsonl"] += append_jsonl(output_dir / "dpo_repair_only" / f"{split}.jsonl", rows)
    for row in target_rows:
        added_counts["target_eval/political_entity_barrage_v4.jsonl"] += append_jsonl(
            output_dir / "target_eval" / "political_entity_barrage_v4.jsonl", [row]
        )
        added_counts["target_eval_v4_disjoint/political_entity_barrage_v4.jsonl"] += append_jsonl(
            output_dir / "target_eval_v4_disjoint" / "political_entity_barrage_v4.jsonl", [row]
        )

    manifest = {
        **base_manifest,
        "schema_version": "make_llm_posttrain_political_entity_barrage_v4_v0_0_9",
        "base_pack": rel(base_pack),
        "output_dir": rel(output_dir),
        "created_at": utc_now_iso(),
        "barrage_v4": {
            "dataset": DATASET,
            "builder": "scripts/build_v0_0_9_political_entity_barrage_pack.py",
            "valid_as_of": VALID_AS_OF,
            "purpose": [
                "large synthetic repair for observed party/person/current-fact failures",
                "force direct entity answers instead of assembly/law-template escape",
                "teach neutral vote guidance and unsupported-current-claim refusal",
                "increase numeric exact short arithmetic coverage",
                "write repair-only splits for fast patch SFT/DPO",
            ],
            "added_counts": dict(added_counts),
            "political_sft_rows": len(pol_sft),
            "political_dpo_rows": len(pol_dpo),
            "numeric_sft_rows": len(num_sft),
            "numeric_dpo_rows": len(num_dpo),
            "target_eval_rows": len(target_rows),
            "quality_audit": audit,
            "synthetic_policy": (
                "Synthetic rows are behavioral repair data, not new official facts. "
                "Volatile current facts are dated to 2026-06-15 and require source-boundary wording."
            ),
        },
        "final_counts_after_barrage_v4": count_files(output_dir),
        "target_eval_role": "internal diagnostic only; do not report as public benchmark",
    }
    write_json(output_dir / "manifest.json", manifest)
    write_json(output_dir / "political_entity_barrage_v4_audit.json", audit)
    print(json.dumps({"output_dir": str(output_dir), "added_counts": dict(added_counts), "audit": audit}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
