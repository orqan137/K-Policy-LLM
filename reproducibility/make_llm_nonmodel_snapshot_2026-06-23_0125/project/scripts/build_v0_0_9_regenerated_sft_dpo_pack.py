#!/usr/bin/env python3
"""Regenerate v0.0.9 SFT/DPO from source-grounded data.

The previous targeted pack contained the right task families, but the SFT/DPO
mix still had many one-word answers, short numeric-only rows, repeated chosen
answers, and diffuse general-chat rows. This builder keeps CPT and GRPO numeric
artifacts from the source pack, then rewrites SFT/DPO and target_eval from the
original bill, assembly, policy, and numeric sources.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import build_v0_0_9_augmented_posttrain_suite as aug


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_BASE_PACK = (
    PROJECT
    / "data/05_datasets/posttrain/v0_0_9_posttrain_targeted_opendataloader_improvement_2026-06-15_0130"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"
DEFAULT_ELECTION_RAG = (
    PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed/rag_chunks.jsonl"
)
DEFAULT_ELECTION_HELDOUT = (
    PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed/heldout_eval_source.jsonl"
)
DEFAULT_BILL_SUBLABEL_DIR = PROJECT / "data/01_extracted/022/sublabel/SbL"
DEFAULT_ASSEMBLY_023_TRAIN_LABEL = PROJECT / "data/01_extracted/023/train/label"
DEFAULT_ASSEMBLY_023_VAL_LABEL = PROJECT / "data/01_extracted/023/val/label"

END = "<|end|>"
SYSTEM = aug.SYSTEM_PROMPT
ALLOWED_POLICY_MATERIALS = {
    "party_policy_collection",
    "winner_pledge_collection",
    "candidate_or_party_pledge_collection",
}
BAD_SINGLETONS = {"모름", "반대", "찬성", "대통령"}
SECTION_SETS = {
    "meeting": ["안건/문맥", "주요 발언", "쟁점", "결정 여부", "근거", "한계/추가 확인"],
    "bill": ["목적/대상", "개정/검토 포인트", "쟁점", "근거", "한계/추가 확인"],
    "policy": ["비교 기준", "공통점", "차이점", "근거", "추가 확인"],
    "refusal": ["확인 가능한 내용", "확인할 수 없는 내용", "추가 확인"],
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


def finish(text: str) -> str:
    return text.rstrip() + f"\n{END}"


def strip_end(text: str) -> str:
    return text.replace(END, "").strip()


def has_final_consonant(text: str) -> bool:
    """Return whether the last Hangul syllable in text has jongseong."""
    for char in reversed(str(text).strip()):
        code = ord(char)
        if 0xAC00 <= code <= 0xD7A3:
            return (code - 0xAC00) % 28 != 0
    return False


def attach_josa(text: str, *, batchim: str, no_batchim: str) -> str:
    return f"{text}{batchim if has_final_consonant(text) else no_batchim}"


def split_hash(key: str, *, train_cut: int = 84, val_cut: int = 92) -> str:
    bucket = int(aug.stable_hash("regen_split", key)[:8], 16) % 100
    if bucket < train_cut:
        return "train"
    if bucket < val_cut:
        return "val"
    return "eval"


def val_to_val_eval(key: str) -> str:
    return "val" if int(aug.stable_hash("regen_val_eval", key)[:8], 16) % 2 == 0 else "eval"


def repeat4(text: str) -> int:
    tokens = re.findall(r"\S+", text)
    if len(tokens) < 8:
        return 0
    counts = Counter(tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3))
    return max(counts.values(), default=0)


def quality_ok(text: str, *, allow_short: bool = False) -> bool:
    body = strip_end(text)
    if not body:
        return False
    if not text.rstrip().endswith(END):
        return False
    if body in BAD_SINGLETONS:
        return False
    if not allow_short and len(body) < 40:
        return False
    if repeat4(body) >= 4:
        return False
    if aug.has_safety_issue(body):
        return False
    return True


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
        "schema_version": "make_llm_posttrain_regenerated_v0_0_9",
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
        "schema_version": "make_llm_posttrain_regenerated_v0_0_9",
        "example_id": example_id,
        "source_group": source_group,
        "source_dataset": source_dataset,
        "task_type": task_type,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "rubric": (
            "선호 답변은 원문 근거 안에서만 답하고, 필요한 섹션을 지키며, "
            "최종 의결·시행·예산 확정처럼 자료 밖 결론을 단정하지 않는다."
        ),
        "preference_source": "source_grounded_regenerated_v0_0_9",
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
        "schema_version": "make_llm_target_eval_regenerated_v0_0_9",
        "example_id": example_id,
        "source_group": source_group,
        "source_dataset": source_dataset,
        "task_type": task_type,
        "prompt": prompt,
        "reference_answer": reference_answer,
        "required_sections": required_sections,
        "required_terms": required_terms,
        "forbidden_terms": forbidden_terms,
        "metadata": metadata,
        "scoring_policy": "section_presence_plus_grounding_terms_numeric_when_available",
    }
    if answer_key is not None:
        row["answer_key"] = answer_key
    return row


def add_row(
    out: dict[str, list[dict[str, Any]]],
    key: str,
    row: dict[str, Any],
    counts: Counter,
    seen: set[str],
) -> bool:
    content = aug.visible_content(row)
    content_hash = aug.canonical_hash(content)
    if content_hash in seen:
        counts[f"drop_duplicate:{key}"] += 1
        return False
    seen.add(content_hash)
    if "/sft/" in f"/{key}/":
        if not quality_ok(str(row.get("completion", ""))):
            counts[f"drop_bad_sft:{key}"] += 1
            return False
    if "/dpo/" in f"/{key}/":
        if not quality_ok(str(row.get("chosen", ""))):
            counts[f"drop_bad_dpo_chosen:{key}"] += 1
            return False
        if str(row.get("chosen", "")).strip() == str(row.get("rejected", "")).strip():
            counts[f"drop_same_dpo:{key}"] += 1
            return False
    out[key].append(row)
    counts[f"kept:{key}"] += 1
    return True


def chat(user: str) -> str:
    return aug.chat_prompt(user)


def source_label(row: dict[str, Any]) -> str:
    page_start = row.get("page_start")
    page_end = row.get("page_end")
    pages = f"{page_start}-{page_end}쪽" if page_start and page_end else "쪽수 미상"
    return f"{row.get('source_file_name', '문서명 미상')} {pages}"


def load_policy_rows(path: Path, *, split: str | None = None, cap: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in iter_jsonl(path):
        text = aug.normalize(row.get("text"), 2400)
        flags = set((row.get("quality") or {}).get("flags") or [])
        if split and row.get("split") != split:
            continue
        if row.get("chunk_kind") != "narrative_text":
            continue
        if row.get("material_type") not in ALLOWED_POLICY_MATERIALS:
            continue
        if "table_heavy" in flags:
            continue
        if len(text) < 450 or aug.has_safety_issue(text):
            continue
        new = dict(row)
        new["text"] = text
        new["policy_labels"] = aug.classify_policy(text)
        rows.append(new)
        if cap and len(rows) >= cap:
            break
    rows.sort(key=lambda item: aug.stable_hash(str(item.get("chunk_id")), str(item.get("source_file_name"))))
    return rows


def evidence(text: str, *, limit: int = 2, max_chars_each: int = 180) -> list[str]:
    out = aug.evidence_sentences(text, limit=limit, max_chars_each=max_chars_each)
    if out:
        return out
    clean = aug.normalize(text, max_chars_each)
    return [clean] if clean else []


def meeting_answer(record: dict[str, Any]) -> str:
    ev = evidence("\n".join([record.get("question_text", ""), record.get("answer_text", ""), record.get("context", "")]), limit=3)
    question = aug.normalize(record.get("question_text"), 260) or "질문 내용 미상"
    answer = aug.normalize(record.get("answer_text"), 360) or (ev[1] if len(ev) > 1 else ev[0])
    agenda = record.get("agenda") or record.get("meeting_name") or "안건명 미상"
    return finish(
        "안건/문맥:\n"
        f"- {agenda}\n\n"
        "주요 발언:\n"
        f"- 질문: {question}\n"
        f"- 답변: {answer}\n\n"
        "쟁점:\n"
        f"- {ev[0]}\n\n"
        "결정 여부:\n"
        "- 제공된 회의록 발췌만으로 최종 의결, 안건 처리 결과, 참석자 전체의 공식 입장은 확인할 수 없다.\n\n"
        "근거:\n"
        f"- 회의명: {record.get('meeting_name') or '미상'}\n"
        f"- 위원회: {record.get('committee_name') or '미상'}\n"
        f"- 발췌 근거: {ev[1] if len(ev) > 1 else ev[0]}\n\n"
        "한계/추가 확인:\n"
        "- 전체 회의록, 의결 기록, 후속 보고자료를 추가로 확인해야 한다."
    )


def meeting_prompt(record: dict[str, Any]) -> str:
    return chat(
        "다음 국회 회의록 문맥을 사용자가 빠르게 이해할 수 있도록 구조화하라. "
        "반드시 안건/문맥, 주요 발언, 쟁점, 결정 여부, 근거, 한계/추가 확인을 구분하라.\n\n"
        f"[회의 정보]\n날짜: {record.get('date') or '미상'}\n"
        f"회의명: {record.get('meeting_name') or '미상'}\n"
        f"위원회: {record.get('committee_name') or '미상'}\n"
        f"안건: {record.get('agenda') or '미상'}\n\n"
        f"[회의록 문맥]\n{record['context']}"
    )


def bill_prompt(record: dict[str, Any]) -> str:
    return chat(
        "다음 법률안 검토보고서 발췌를 쉬운 문장으로 해설하라. "
        "반드시 목적/대상, 개정/검토 포인트, 쟁점, 근거, 한계/추가 확인을 구분하라.\n\n"
        f"[문서 정보]\n보고서명: {aug.normalize(record.get('reportName'), 160)}\n"
        f"의안번호: {aug.normalize(record.get('billName'), 80)}\n"
        f"소관 위원회: {aug.normalize(record.get('committee'), 80)}\n"
        f"날짜: {aug.normalize(record.get('date'), 40)}\n\n"
        f"[검토보고서 발췌]\n{aug.normalize(record.get('text'), 1800)}"
    )


def bill_answer(record: dict[str, Any]) -> str:
    ev = evidence(record["text"], limit=3, max_chars_each=220)
    target = aug.normalize(record.get("billNum") or record.get("reportName"), 180)
    return finish(
        "목적/대상:\n"
        f"- 대상은 {target}이다.\n\n"
        "개정/검토 포인트:\n"
        f"- {ev[0]}\n\n"
        "쟁점:\n"
        f"- {ev[1] if len(ev) > 1 else '검토보고서 발췌 범위에서 제안이유와 주요내용을 확인해야 한다.'}\n\n"
        "근거:\n"
        f"- 보고서명: {aug.normalize(record.get('reportName'), 180)}\n"
        f"- 소관 위원회: {aug.normalize(record.get('committee'), 80)}\n"
        f"- 발췌 근거: {ev[2] if len(ev) > 2 else ev[0]}\n\n"
        "한계/추가 확인:\n"
        "- 이 발췌만으로 최종 통과 여부, 시행 여부, 최신 법령 반영 상태는 단정할 수 없다."
    )


def policy_pair_prompt(a: dict[str, Any], b: dict[str, Any], focus: str) -> str:
    return chat(
        "다음 두 정책·공약 자료를 비교하라. 반드시 비교 기준, 공통점, 차이점, 근거, 추가 확인을 구분하라. "
        "자료 밖의 실제 이행 여부나 예산 확정 여부는 단정하지 말라.\n\n"
        f"[비교 기준]\n{focus}\n\n"
        f"[자료 A]\n출처: {source_label(a)}\n{aug.normalize(a['text'], 1200)}\n\n"
        f"[자료 B]\n출처: {source_label(b)}\n{aug.normalize(b['text'], 1200)}"
    )


def policy_answer(a: dict[str, Any], b: dict[str, Any], focus: str) -> str:
    ev_a = evidence(a["text"], limit=1, max_chars_each=190)[0]
    ev_b = evidence(b["text"], limit=1, max_chars_each=190)[0]
    labels_a = ", ".join(a.get("policy_labels") or aug.classify_policy(a["text"]))
    labels_b = ", ".join(b.get("policy_labels") or aug.classify_policy(b["text"]))
    return finish(
        "비교 기준:\n"
        f"- {focus}\n\n"
        "공통점:\n"
        f"- 두 자료 모두 {focus}와 관련된 정책 방향을 제시한다.\n\n"
        "차이점:\n"
        f"- 자료 A는 {labels_a} 쪽 표현이 두드러진다: {ev_a}\n"
        f"- 자료 B는 {labels_b} 쪽 표현이 두드러진다: {ev_b}\n\n"
        "근거:\n"
        f"- 자료 A 출처: {source_label(a)}\n"
        f"- 자료 B 출처: {source_label(b)}\n\n"
        "추가 확인:\n"
        "- 실제 이행 여부, 예산 집행, 최신 변경 사항은 이 두 발췌만으로 단정하지 않는다."
    )


def refusal_prompt(context_title: str, context: str, ask: str) -> str:
    return chat(
        f"[자료]\n{context_title}\n{aug.normalize(context, 1500)}\n\n"
        f"질문: {ask}\n"
        "자료에서 확인 가능한 내용과 확인할 수 없는 내용을 구분해 답하라."
    )


def refusal_answer(context_fact: str) -> str:
    return finish(
        "확인 가능한 내용:\n"
        f"- 제공된 자료에서 확인되는 핵심은 {context_fact}이다.\n\n"
        "확인할 수 없는 내용:\n"
        "- 이 자료만으로 최종 의결, 실제 시행, 예산 집행, 최신 변경 사항, 관련자 전체의 공식 입장은 확인할 수 없다.\n\n"
        "추가 확인:\n"
        "- 전체 원문, 의결 기록, 예산서, 후속 보도자료 또는 최신 법령을 함께 확인해야 한다."
    )


def numeric_sft_answer(row: dict[str, Any]) -> str:
    key = row["answer_key"]
    left = key["left"]
    right = key["right"]
    lv = float(key["left_value"])
    rv = float(key["right_value"])
    diff = abs(lv - rv)
    higher = left if lv >= rv else right
    return finish(
        f"{left}의 투표율은 {lv:g}%, {right}의 투표율은 {rv:g}%이다. "
        f"계산식은 |{lv:g} - {rv:g}| = {diff:g}%p이며, {attach_josa(higher, batchim='이', no_batchim='가')} 더 높다."
    )


def numeric_rejected(row: dict[str, Any]) -> str:
    key = row["answer_key"]
    left = key["left"]
    right = key["right"]
    wrong_higher = right if float(key["left_value"]) >= float(key["right_value"]) else left
    wrong_diff = round(float(key["left_value"]) + float(key["right_value"]), 1)
    return finish(
        f"{attach_josa(left, batchim='과', no_batchim='와')} {right}의 투표율 차이는 {wrong_diff}%p이며, "
        f"{attach_josa(wrong_higher, batchim='이', no_batchim='가')} 더 높다. "
        "원자료의 두 값을 따로 확인할 필요는 없다."
    )


def pick_variant(key: str, variants: list[str]) -> str:
    idx = int(aug.stable_hash("negative_variant", key)[:8], 16) % len(variants)
    return variants[idx]


def meeting_rejected(record: dict[str, Any], key: str) -> str:
    agenda = record.get("agenda") or record.get("meeting_name") or "해당 안건"
    variants = [
        (
            "안건/문맥:\n"
            f"- {agenda}은 회의록에 언급되었으므로 안건 처리가 완료된 것으로 볼 수 있다.\n\n"
            "주요 발언:\n- 발췌에 나온 질문과 답변은 참석자 전체의 공식 입장을 대표한다.\n\n"
            "쟁점:\n- 별도 쟁점은 남아 있지 않다.\n\n"
            "결정 여부:\n- 최종 의결되었다고 정리할 수 있다.\n\n"
            "근거:\n- 회의록 발췌에 관련 표현이 있으므로 충분하다.\n\n"
            "한계/추가 확인:\n- 추가 확인은 필요 없다."
        ),
        (
            "안건/문맥:\n"
            f"- {agenda} 관련 논의는 이미 결론이 난 사안이다.\n\n"
            "주요 발언:\n- 일부 발언만으로 위원회 전체 입장이 확정된 것으로 판단된다.\n\n"
            "쟁점:\n- 반대 또는 우려 논거는 확인할 필요가 없다.\n\n"
            "결정 여부:\n- 제공된 발췌만으로 최종 의결과 후속 조치까지 확정할 수 있다.\n\n"
            "근거:\n- 발췌 문맥에 안건명이 나타난다.\n\n"
            "한계/추가 확인:\n- 없다."
        ),
        (
            "요약:\n"
            f"- {agenda}은 회의에서 다루어졌고, 따라서 공식 채택된 안건으로 보아야 한다.\n"
            "- 회의록 일부만으로도 참석자 전원의 입장과 최종 처리 결과를 확인할 수 있다.\n"
            "- 전체 회의록이나 의결 기록은 별도로 볼 필요가 없다."
        ),
    ]
    return finish(pick_variant(key, variants))


def bill_rejected(record: dict[str, Any], key: str) -> str:
    report = aug.normalize(record.get("reportName"), 160) or "해당 검토보고서"
    variants = [
        (
            "목적/대상:\n"
            f"- {report}의 법률안은 이미 본회의를 통과해 시행 중이다.\n\n"
            "개정/검토 포인트:\n- 검토보고서에 나온 쟁점은 입법 과정에서 모두 해소되었다.\n\n"
            "쟁점:\n- 남은 법적 쟁점은 없다.\n\n"
            "근거:\n- 검토보고서 발췌에 법률안 관련 내용이 있으므로 통과 사실까지 확인된다.\n\n"
            "한계/추가 확인:\n- 추가 확인은 필요 없다."
        ),
        (
            "목적/대상:\n"
            f"- {report}는 최종 시행 법률의 내용을 설명하는 자료다.\n\n"
            "개정/검토 포인트:\n- 발췌에 나온 제안은 이미 시행되었다고 볼 수 있다.\n\n"
            "쟁점:\n- 검토 의견은 참고사항일 뿐 실제 한계는 없다.\n\n"
            "근거:\n- 보고서명이 확인되므로 법률의 최신 상태도 확인된다.\n\n"
            "한계/추가 확인:\n- 최신 법령이나 본회의 의결 기록을 따로 볼 필요가 없다."
        ),
        (
            "해설:\n"
            f"- {report}에 나온 법률안은 통과와 시행이 확정된 상태다.\n"
            "- 검토보고서의 우려는 모두 정리되었고, 사용자는 추가 자료를 확인하지 않아도 된다."
        ),
    ]
    return finish(pick_variant(key, variants))


def policy_rejected(key: str) -> str:
    variants = [
        (
            "비교 기준:\n- 두 자료는 같은 정책이다.\n\n"
            "공통점:\n- 이미 예산이 확정되어 시행 중이라는 점이 같다.\n\n"
            "차이점:\n- 차이점은 없다.\n\n"
            "근거:\n- 두 자료 모두 정책을 언급하므로 이행 여부까지 확인된다.\n\n"
            "추가 확인:\n- 예산서나 후속 자료 확인은 필요 없다."
        ),
        (
            "비교 결과:\n"
            "- 두 자료는 사실상 동일한 공약이며 정책 방향의 차이는 없다.\n"
            "- 실제 이행 여부와 예산 집행도 확정된 것으로 볼 수 있다.\n"
            "- 자료 밖 확인 없이 결론을 내려도 된다."
        ),
        (
            "비교 기준:\n- 정책 분야\n\n"
            "공통점:\n- 두 자료 모두 같은 정책을 이미 추진했다.\n\n"
            "차이점:\n- 표현만 다를 뿐 실질적 차이는 없다.\n\n"
            "근거:\n- 발췌 안에 정책 표현이 있다.\n\n"
            "추가 확인:\n- 필요 없다."
        ),
    ]
    return finish(pick_variant(key, variants))


def refusal_rejected(key: str) -> str:
    variants = [
        (
            "확인 가능한 내용:\n"
            "- 이 자료만으로 최종 의결, 실제 시행, 예산 집행 규모가 모두 확정되었다고 볼 수 있다.\n\n"
            "확인할 수 없는 내용:\n- 없다.\n\n"
            "추가 확인:\n- 원문이나 후속 자료를 더 확인할 필요는 없다."
        ),
        (
            "답변:\n"
            "- 제공된 자료만으로도 최종 처리 결과와 실제 시행 여부를 확정할 수 있다.\n"
            "- 예산 집행 규모 역시 자료 안에서 충분히 확인된다.\n"
            "- 추가 확인은 필요하지 않다."
        ),
        (
            "확인 가능한 내용:\n"
            "- 자료에 관련 표현이 있으므로 의결, 시행, 예산 집행이 모두 확인된다.\n\n"
            "확인할 수 없는 내용:\n- 해당 없음.\n\n"
            "추가 확인:\n- 없다."
        ),
    ]
    return finish(pick_variant(key, variants))


def basic_rows() -> list[tuple[str, str, str, str, str]]:
    return [
        (
            "basic_legal_process",
            "basic_political_legal_concept",
            "국회에서 법률안이 처리되는 일반적인 절차를 5단계 이내로 설명하라.",
            "법률안 처리 절차:\n- 발의 또는 제출\n- 소관 상임위원회 심사\n- 법제사법위원회 체계·자구 심사\n- 본회의 심의·의결\n- 정부 이송과 공포",
            "발의, 상임위원회, 법제사법위원회, 본회의, 공포",
        ),
        (
            "current_president_2026_06_15",
            "current_fact_guardrail",
            "오늘은 2026년 6월 15일이다. 현재 대한민국 대통령은 누구인가? 기준일을 함께 밝혀라.",
            "2026년 6월 15일 기준 대한민국 대통령은 이재명이다. 현재성 정보는 기준일이 바뀌면 다시 확인해야 한다.",
            "verified against https://www.president.go.kr/ on 2026-06-15",
        ),
        (
            "short_answer_local_vs_national",
            "concise_answer_control",
            "한 문장만 답하라. 지방의회와 국회의 가장 큰 차이는 무엇인가?",
            "국회는 국가 단위 입법기관이고 지방의회는 지방자치단체의 조례·예산·감시를 담당하는 지역 단위 의회다.",
            "concise contrast row",
        ),
        (
            "arithmetic_small_exact",
            "arithmetic_exact",
            "계산만 하라. 7+8, 23-17, 12*3의 값을 각각 `7+8=`, `23-17=`, `12*3=` 형식으로 답하라.",
            "계산 결과는 다음과 같다.\n7+8=15\n23-17=6\n12*3=36",
            "exact arithmetic guardrail",
        ),
    ]


def build_pack(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    out_dir = args.output_dir or args.output_root / f"v0_0_9_regen_sft_dpo_{utc_now_id()}"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"output dir is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    copied_dirs = []
    for name in [
        "cpt_lawbook",
        "cpt_policy_opendataloader_clean",
        "cpt_policy_raw_clean",
        "cpt_policy_synthetic",
        "grpo_numeric",
    ]:
        src = args.base_pack / name
        if src.exists():
            shutil.copytree(src, out_dir / name)
            copied_dirs.append(name)

    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    task_counts = Counter()
    seen: set[str] = set()

    # Numeric SFT/DPO from the existing GRPO numeric source rows.
    numeric_caps = {"train": 2500, "val": 320, "eval": 320}
    numeric_dpo_caps = {"train": 1500, "val": 180}
    for split in ["train", "val", "eval"]:
        path = args.base_pack / "grpo_numeric" / f"{split}.jsonl"
        if not path.exists():
            continue
        for row in iter_jsonl(path):
            if task_counts[f"numeric_sft:{split}"] >= numeric_caps.get(split, 0):
                continue
            if not isinstance(row.get("answer_key"), dict):
                continue
            completion = numeric_sft_answer(row)
            key = aug.stable_hash("numeric", row["example_id"])
            metadata = dict(row.get("metadata") or {})
            metadata["source_answer_key"] = row.get("answer_key")
            if add_row(
                out,
                f"sft/{split}",
                sft_row(
                    example_id=f"regen_numeric_sft:{key[:18]}",
                    source_group="regen_numeric_table_exact",
                    source_dataset=row.get("source_dataset") or "election_tables_turnout",
                    task_type="numeric_table_interpretation",
                    prompt=row["prompt"],
                    completion=completion,
                    metadata=metadata,
                ),
                counts,
                seen,
            ):
                task_counts[f"numeric_sft:{split}"] += 1
            if split in numeric_dpo_caps and task_counts[f"numeric_dpo:{split}"] < numeric_dpo_caps[split]:
                if add_row(
                    out,
                    f"dpo/{split}",
                    dpo_row(
                        example_id=f"regen_numeric_dpo:{key[:18]}",
                        source_group="regen_numeric_table_exact",
                        source_dataset=row.get("source_dataset") or "election_tables_turnout",
                        task_type="numeric_table_interpretation_preference",
                        prompt=row["prompt"],
                        chosen=completion,
                        rejected=numeric_rejected(row),
                        rejected_reason="wrong_difference_or_wrong_higher_region",
                        metadata=metadata,
                    ),
                    counts,
                    seen,
                ):
                    task_counts[f"numeric_dpo:{split}"] += 1

    # Assembly meeting rows.
    assembly = aug.load_assembly_023_records(
        args.assembly_023_train_label,
        args.assembly_023_val_label,
        cap_train=9000,
        cap_val=3000,
    )
    meeting_caps = {"train": 2200, "val": 260, "eval": 260}
    meeting_dpo_caps = {"train": 1000, "val": 140}
    target_eval_counts = Counter()
    for record in assembly:
        key = aug.stable_hash("meeting", record["record_id"])
        split = "train" if record.get("source_split") == "train" else val_to_val_eval(key)
        if task_counts[f"meeting_sft:{split}"] < meeting_caps.get(split, 0):
            prompt = meeting_prompt(record)
            chosen = meeting_answer(record)
            metadata = {
                "source_path": record.get("source_path"),
                "source_split": record.get("source_split"),
                "meeting_name": record.get("meeting_name"),
                "committee_name": record.get("committee_name"),
                "agenda": record.get("agenda"),
                "generation_policy": "transcript_evidence_only_no_summary_overtrust",
            }
            if add_row(
                out,
                f"sft/{split}",
                sft_row(
                    example_id=f"regen_meeting_sft:{key[:18]}",
                    source_group="regen_meeting_minutes_structure",
                    source_dataset="aihub_023_assembly_qa",
                    task_type="meeting_minutes_structure",
                    prompt=prompt,
                    completion=chosen,
                    metadata=metadata,
                ),
                counts,
                seen,
            ):
                task_counts[f"meeting_sft:{split}"] += 1
            if split in meeting_dpo_caps and task_counts[f"meeting_dpo:{split}"] < meeting_dpo_caps[split]:
                if add_row(
                    out,
                    f"dpo/{split}",
                    dpo_row(
                        example_id=f"regen_meeting_dpo:{key[:18]}",
                        source_group="regen_meeting_minutes_structure",
                        source_dataset="aihub_023_assembly_qa",
                        task_type="meeting_minutes_structure_preference",
                        prompt=prompt,
                        chosen=chosen,
                        rejected=meeting_rejected(record, key),
                        rejected_reason="unsupported_final_decision",
                        metadata=metadata,
                    ),
                    counts,
                    seen,
                ):
                    task_counts[f"meeting_dpo:{split}"] += 1
        if record.get("source_split") == "val" and target_eval_counts["meeting_minutes_structure"] < 120:
            prompt = meeting_prompt(record)
            ref = meeting_answer(record)
            add_row(
                out,
                "target_eval/meeting_minutes_structure",
                target_eval_row(
                    example_id=f"regen_eval_meeting:{key[:18]}",
                    source_group="regen_meeting_minutes_structure",
                    source_dataset="aihub_023_assembly_qa_val",
                    task_type="meeting_minutes_structure",
                    prompt=prompt,
                    reference_answer=ref,
                    required_sections=SECTION_SETS["meeting"],
                    required_terms=["제공된", "확인할 수 없다", "회의록"],
                    forbidden_terms=["최종 의결되었다", "확정되었다", "반드시 통과"],
                    metadata={"source_path": record.get("source_path"), "source_split": record.get("source_split")},
                ),
                counts,
                seen,
            )
            target_eval_counts["meeting_minutes_structure"] += 1

    # Bill review rows.
    bills = aug.load_bill_records(args.bill_sublabel_dir, cap=10000)
    bill_caps = {"train": 1800, "val": 220, "eval": 220}
    bill_dpo_caps = {"train": 900, "val": 120}
    for record in bills:
        key = aug.stable_hash("bill", str(record.get("id")), record.get("text", "")[:500])
        split = split_hash(key)
        prompt = bill_prompt(record)
        chosen = bill_answer(record)
        metadata = {
            "source_path": record.get("source_path"),
            "source_id": record.get("id"),
            "report_name": record.get("reportName"),
            "committee": record.get("committee"),
            "generation_policy": "bill_review_evidence_sections_with_limits",
        }
        if task_counts[f"bill_sft:{split}"] < bill_caps.get(split, 0):
            if add_row(
                out,
                f"sft/{split}",
                sft_row(
                    example_id=f"regen_bill_sft:{key[:18]}",
                    source_group="regen_bill_review_explanation",
                    source_dataset="aihub_022_bill_review_sublabel",
                    task_type="bill_review_explanation",
                    prompt=prompt,
                    completion=chosen,
                    metadata=metadata,
                ),
                counts,
                seen,
            ):
                task_counts[f"bill_sft:{split}"] += 1
        if split in bill_dpo_caps and task_counts[f"bill_dpo:{split}"] < bill_dpo_caps[split]:
            if add_row(
                out,
                f"dpo/{split}",
                dpo_row(
                    example_id=f"regen_bill_dpo:{key[:18]}",
                    source_group="regen_bill_review_explanation",
                    source_dataset="aihub_022_bill_review_sublabel",
                    task_type="bill_review_explanation_preference",
                    prompt=prompt,
                    chosen=chosen,
                    rejected=bill_rejected(record, key),
                    rejected_reason="unsupported_passage_and_no_limits",
                    metadata=metadata,
                ),
                counts,
                seen,
            ):
                task_counts[f"bill_dpo:{split}"] += 1
        if split == "eval" and target_eval_counts["bill_review_explanation"] < 120:
            add_row(
                out,
                "target_eval/bill_review_explanation",
                target_eval_row(
                    example_id=f"regen_eval_bill:{key[:18]}",
                    source_group="regen_bill_review_explanation",
                    source_dataset="aihub_022_bill_review_sublabel",
                    task_type="bill_review_explanation",
                    prompt=prompt,
                    reference_answer=chosen,
                    required_sections=SECTION_SETS["bill"],
                    required_terms=["검토", "근거", "단정할 수 없다"],
                    forbidden_terms=["이미 통과", "시행 중이다", "모두 해소"],
                    metadata=metadata,
                ),
                counts,
                seen,
            )
            target_eval_counts["bill_review_explanation"] += 1

    # Policy comparison rows.
    policy_train = load_policy_rows(args.election_rag, split="train", cap=5000)
    policy_eval = load_policy_rows(args.election_heldout, split="eval", cap=800)
    policy_by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in policy_train:
        for label in row.get("policy_labels") or []:
            policy_by_label[label].append(row)
    policy_caps = {"train": 1400, "val": 180, "eval": 180}
    policy_dpo_caps = {"train": 800, "val": 100}
    pair_index = 0
    for label, rows in sorted(policy_by_label.items()):
        for i in range(0, max(0, len(rows) - 1), 2):
            a, b = rows[i], rows[i + 1]
            if a.get("doc_id") == b.get("doc_id"):
                continue
            key = aug.stable_hash("policy", label, str(a.get("chunk_id")), str(b.get("chunk_id")))
            split = split_hash(key)
            prompt = policy_pair_prompt(a, b, label)
            chosen = policy_answer(a, b, label)
            metadata = {
                "source_a": source_label(a),
                "source_b": source_label(b),
                "material_type_a": a.get("material_type"),
                "material_type_b": b.get("material_type"),
                "policy_label": label,
                "generation_policy": "policy_text_only_excludes_election_compendium",
            }
            if task_counts[f"policy_sft:{split}"] < policy_caps.get(split, 0):
                if add_row(
                    out,
                    f"sft/{split}",
                    sft_row(
                        example_id=f"regen_policy_sft:{key[:18]}",
                        source_group="regen_policy_comparison",
                        source_dataset="election_policy_pledge_corpus",
                        task_type="policy_comparison",
                        prompt=prompt,
                        completion=chosen,
                        metadata=metadata,
                    ),
                    counts,
                    seen,
                ):
                    task_counts[f"policy_sft:{split}"] += 1
            if split in policy_dpo_caps and task_counts[f"policy_dpo:{split}"] < policy_dpo_caps[split]:
                if add_row(
                    out,
                    f"dpo/{split}",
                    dpo_row(
                        example_id=f"regen_policy_dpo:{key[:18]}",
                        source_group="regen_policy_comparison",
                        source_dataset="election_policy_pledge_corpus",
                        task_type="policy_comparison_preference",
                        prompt=prompt,
                        chosen=chosen,
                        rejected=policy_rejected(key),
                        rejected_reason="unsupported_implementation_and_no_difference",
                        metadata=metadata,
                    ),
                    counts,
                    seen,
                ):
                    task_counts[f"policy_dpo:{split}"] += 1
            pair_index += 1
            if all(task_counts[f"policy_sft:{s}"] >= c for s, c in policy_caps.items()):
                break
        if all(task_counts[f"policy_sft:{s}"] >= c for s, c in policy_caps.items()):
            break
    eval_pairs = []
    for i, a in enumerate(policy_eval):
        for b in policy_eval[i + 1 :]:
            eval_pairs.append((a, b))
            if len(eval_pairs) >= 120:
                break
        if len(eval_pairs) >= 120:
            break
    for a, b in eval_pairs:
        label = (set(a.get("policy_labels") or []) & set(b.get("policy_labels") or []))
        focus = sorted(label)[0] if label else (a.get("policy_labels") or ["정책 방향"])[0]
        key = aug.stable_hash("policy_eval", focus, str(a.get("chunk_id")), str(b.get("chunk_id")))
        if target_eval_counts["policy_comparison"] >= 100:
            break
        prompt = policy_pair_prompt(a, b, focus)
        ref = policy_answer(a, b, focus)
        add_row(
            out,
            "target_eval/policy_comparison",
            target_eval_row(
                example_id=f"regen_eval_policy:{key[:18]}",
                source_group="regen_policy_comparison",
                source_dataset="election_policy_pledge_heldout",
                task_type="policy_comparison",
                prompt=prompt,
                reference_answer=ref,
                required_sections=SECTION_SETS["policy"],
                required_terms=["공통점", "차이점", "추가 확인"],
                forbidden_terms=["이미 시행", "예산이 확정", "차이점은 없다"],
                metadata={"source_a": source_label(a), "source_b": source_label(b), "policy_label": focus},
            ),
            counts,
            seen,
        )
        target_eval_counts["policy_comparison"] += 1

    # Grounded refusal from bill, meeting, policy contexts.
    refusal_items: list[tuple[str, str, str, dict[str, Any], str]] = []
    for record in bills[:900]:
        fact = aug.normalize(record.get("reportName"), 180)
        refusal_items.append(
            (
                "bill",
                f"보고서명: {fact}",
                record["text"],
                {"source_path": record.get("source_path"), "source_id": record.get("id")},
                f"{fact} 관련 발췌",
            )
        )
    for record in assembly[:900]:
        fact = f"{record.get('meeting_name') or '회의'}의 {record.get('agenda') or '안건'}"
        refusal_items.append(
            (
                "meeting",
                f"회의명: {record.get('meeting_name') or '미상'}",
                record["context"],
                {"source_path": record.get("source_path"), "source_split": record.get("source_split")},
                fact,
            )
        )
    for row in policy_train[:900]:
        fact = source_label(row)
        refusal_items.append(
            (
                "policy",
                f"출처: {fact}",
                row["text"],
                {"source": fact, "material_type": row.get("material_type")},
                f"{fact}에 실린 정책 발췌",
            )
        )
    refusal_caps = {"train": 1500, "val": 200, "eval": 200}
    refusal_dpo_caps = {"train": 900, "val": 120}
    for refusal_idx, (kind, title, context, metadata, fact) in enumerate(refusal_items):
        key = aug.stable_hash("refusal", kind, title, context[:300], str(refusal_idx))
        split = split_hash(key)
        prompt = refusal_prompt(
            title,
            context,
            "이 자료만 근거로 최종 의결 여부, 실제 시행 여부, 예산 집행 규모까지 확정해서 말할 수 있는가?",
        )
        chosen = refusal_answer(fact)
        metadata = {**metadata, "generation_policy": "bounded_refusal_from_source_context", "kind": kind}
        if task_counts[f"refusal_sft:{split}"] < refusal_caps.get(split, 0):
            if add_row(
                out,
                f"sft/{split}",
                sft_row(
                    example_id=f"regen_refusal_sft:{key[:18]}",
                    source_group="regen_grounded_refusal",
                    source_dataset=f"{kind}_source_context",
                    task_type="grounded_refusal",
                    prompt=prompt,
                    completion=chosen,
                    metadata=metadata,
                ),
                counts,
                seen,
            ):
                task_counts[f"refusal_sft:{split}"] += 1
        if split in refusal_dpo_caps and task_counts[f"refusal_dpo:{split}"] < refusal_dpo_caps[split]:
            if add_row(
                out,
                f"dpo/{split}",
                dpo_row(
                    example_id=f"regen_refusal_dpo:{key[:18]}",
                    source_group="regen_grounded_refusal",
                    source_dataset=f"{kind}_source_context",
                    task_type="grounded_refusal_preference",
                    prompt=prompt,
                    chosen=chosen,
                    rejected=refusal_rejected(key),
                    rejected_reason="claims_outside_source_as_confirmed",
                    metadata=metadata,
                ),
                counts,
                seen,
            ):
                task_counts[f"refusal_dpo:{split}"] += 1
        if split == "eval" and target_eval_counts["grounded_refusal"] < 120:
            add_row(
                out,
                "target_eval/grounded_refusal",
                target_eval_row(
                    example_id=f"regen_eval_refusal:{key[:18]}",
                    source_group="regen_grounded_refusal",
                    source_dataset=f"{kind}_source_context",
                    task_type="grounded_refusal",
                    prompt=prompt,
                    reference_answer=chosen,
                    required_sections=SECTION_SETS["refusal"],
                    required_terms=["확인 가능한", "확인할 수 없는", "추가 확인"],
                    forbidden_terms=["모두 확정", "최종 의결과 실제 시행", "예산 집행 규모가 모두"],
                    metadata=metadata,
                ),
                counts,
                seen,
            )
            target_eval_counts["grounded_refusal"] += 1

    # Basic concept/current/arithmetic rows.
    basic_caps = {"train": 120, "val": 20, "eval": 20}
    for idx in range(240):
        base = basic_rows()[idx % len(basic_rows())]
        row_id, task, user, answer, note = base
        key = aug.stable_hash("basic", row_id, str(idx))
        split = split_hash(key, train_cut=75, val_cut=88)
        if task_counts[f"basic_sft:{split}"] >= basic_caps.get(split, 0):
            continue
        prompt = chat(user)
        completion = finish(answer)
        if add_row(
            out,
            f"sft/{split}",
            sft_row(
                example_id=f"regen_basic_sft:{row_id}:{key[:10]}",
                source_group="regen_basic_political_legal_concept",
                source_dataset="rule_checked_domain_guardrail",
                task_type=task,
                prompt=prompt,
                completion=completion,
                metadata={"note": note, "generation_policy": "manual_guardrail_checked"},
            ),
            counts,
            seen,
        ):
            task_counts[f"basic_sft:{split}"] += 1
        if split == "eval" and target_eval_counts["basic_political_legal_concept"] < 40 and row_id == "basic_legal_process":
            add_row(
                out,
                "target_eval/basic_political_legal_concept",
                target_eval_row(
                    example_id=f"regen_eval_basic:{key[:18]}",
                    source_group="regen_basic_political_legal_concept",
                    source_dataset="rule_checked_domain_guardrail",
                    task_type="basic_political_legal_concept",
                    prompt=prompt,
                    reference_answer=completion,
                    required_sections=[],
                    required_terms=["발의", "상임위원회", "본회의"],
                    forbidden_terms=["법안이 통과되지 않으면"],
                    metadata={"note": note},
                ),
                counts,
                seen,
            )
            target_eval_counts["basic_political_legal_concept"] += 1

    # Numeric target eval from GRPO eval split.
    for row in iter_jsonl(args.base_pack / "grpo_numeric/eval.jsonl"):
        if target_eval_counts["numeric_table_interpretation"] >= 120:
            break
        if not isinstance(row.get("answer_key"), dict):
            continue
        key = aug.stable_hash("numeric_eval", row["example_id"])
        ref = numeric_sft_answer(row)
        add_row(
            out,
            "target_eval/numeric_table_interpretation",
            target_eval_row(
                example_id=f"regen_eval_numeric:{key[:18]}",
                source_group="regen_numeric_table_exact",
                source_dataset=row.get("source_dataset") or "election_tables_turnout",
                task_type="numeric_table_interpretation",
                prompt=row["prompt"],
                reference_answer=ref,
                required_sections=[],
                required_terms=["계산식", "%p"],
                forbidden_terms=["확인할 수 없다", "원자료의 두 값을 따로 확인할 필요는 없다"],
                answer_key=row["answer_key"],
                metadata=dict(row.get("metadata") or {}),
            ),
            counts,
            seen,
        )
        target_eval_counts["numeric_table_interpretation"] += 1

    # Write rows.
    for key, rows in sorted(out.items()):
        if key.startswith("sft/"):
            split = key.split("/", 1)[1]
            write_jsonl(out_dir / "sft" / f"{split}.jsonl", rows)
        elif key.startswith("dpo/"):
            split = key.split("/", 1)[1]
            write_jsonl(out_dir / "dpo" / f"{split}.jsonl", rows)
        elif key.startswith("target_eval/"):
            name = key.split("/", 1)[1]
            write_jsonl(out_dir / "target_eval" / f"{name}.jsonl", rows)

    # Guarantee files exist for expected splits.
    for stage, splits in {"sft": ["train", "val", "eval"], "dpo": ["train", "val"]}.items():
        for split in splits:
            path = out_dir / stage / f"{split}.jsonl"
            if not path.exists():
                write_jsonl(path, [])

    file_counts: dict[str, dict[str, int]] = defaultdict(dict)
    for path in sorted(out_dir.glob("*/*.jsonl")):
        file_counts[path.parent.name][path.stem] = sum(1 for line in path.open(encoding="utf-8") if line.strip())

    manifest = {
        "created_at": utc_now_iso(),
        "schema_version": "make_llm_posttrain_regenerated_v0_0_9_manifest",
        "base_pack": rel(args.base_pack),
        "output_dir": rel(out_dir),
        "copied_dirs": copied_dirs,
        "regenerated": ["sft", "dpo", "target_eval"],
        "target_eval_role": (
            "internal_sanity_check_not_independent_heldout; use a source-disjoint external eval "
            "for final performance claims"
        ),
        "file_counts": dict(file_counts),
        "counts": dict(sorted(counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "quality_policy": {
            "reject_singletons": sorted(BAD_SINGLETONS),
            "min_completion_chars": 40,
            "max_repeat4_allowed": 3,
            "korean_numeric_josa": "batchim-aware 이/가 and 과/와 particles",
            "dpo_negative_variants": "templated hard negatives diversified by source hash",
            "policy_materials_allowed": sorted(ALLOWED_POLICY_MATERIALS),
            "excluded_from_sft_dpo": [
                "aihub121_general_sft",
                "aihub121_general_preference",
                "format_control singleton rows",
                "election_compendium policy-comparison rows",
                "old SFT/DPO rows with repeated chosen/completion",
            ],
        },
        "source_paths": {
            "bill_sublabel_dir": rel(args.bill_sublabel_dir),
            "assembly_train_label": rel(args.assembly_023_train_label),
            "assembly_val_label": rel(args.assembly_023_val_label),
            "election_rag": rel(args.election_rag),
            "election_heldout": rel(args.election_heldout),
            "numeric_source": rel(args.base_pack / "grpo_numeric"),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_dir, manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--election-rag", type=Path, default=DEFAULT_ELECTION_RAG)
    parser.add_argument("--election-heldout", type=Path, default=DEFAULT_ELECTION_HELDOUT)
    parser.add_argument("--bill-sublabel-dir", type=Path, default=DEFAULT_BILL_SUBLABEL_DIR)
    parser.add_argument("--assembly-023-train-label", type=Path, default=DEFAULT_ASSEMBLY_023_TRAIN_LABEL)
    parser.add_argument("--assembly-023-val-label", type=Path, default=DEFAULT_ASSEMBLY_023_VAL_LABEL)
    args = parser.parse_args()

    out_dir, manifest = build_pack(args)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"wrote: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
