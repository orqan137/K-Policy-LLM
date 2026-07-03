#!/usr/bin/env python3
"""Build a target-task post-training improvement pack for v0.0.9.

This builder starts from the clean CPT/raw-rescue pack and adds rows that map
directly to the project's stated target tasks: meeting-minute structuring,
bill-review explanation, policy comparison, grounded refusal, and numeric table
interpretation. It also writes a separate target_eval/ set so the final
checkpoint can be judged on those tasks instead of only public MCQ benchmarks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import sentencepiece as spm

import build_v0_0_9_augmented_posttrain_suite as aug


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_BASE_PACK = (
    PROJECT
    / "data/05_datasets/posttrain/v0_0_9_posttrain_clean_cpt_policy_raw_rescue_2026-06-13_132117"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"
DEFAULT_TOKENIZER = (
    PROJECT / "data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model"
)
DEFAULT_ELECTION_RAG = (
    PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed/rag_chunks.jsonl"
)
DEFAULT_ELECTION_PRETRAIN = (
    PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed/pretrain_train.jsonl"
)
DEFAULT_ELECTION_HELDOUT = (
    PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed/heldout_eval_source.jsonl"
)
DEFAULT_BILL_SUBLABEL_DIR = PROJECT / "data/01_extracted/022/sublabel/SbL"
DEFAULT_ASSEMBLY_023_TRAIN_LABEL = PROJECT / "data/01_extracted/023/train/label"
DEFAULT_ASSEMBLY_023_VAL_LABEL = PROJECT / "data/01_extracted/023/val/label"

ALLOWED_ELECTION_MATERIALS = {
    "party_policy_collection",
    "winner_pledge_collection",
    "candidate_or_party_pledge_collection",
    "election_compendium",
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


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def file_counts(pack_dir: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for path in sorted(pack_dir.glob("*/*.jsonl")):
        stage = path.parent.name
        split = path.stem
        with path.open(encoding="utf-8") as fp:
            out[stage][split] = sum(1 for line in fp if line.strip())
    return dict(out)


def split_from_hash(key: str) -> str:
    bucket = int(aug.stable_hash("targeted_split", key)[:8], 16) % 100
    if bucket < 6:
        return "eval"
    if bucket < 16:
        return "val"
    return "train"


def assembly_split(record: dict[str, Any], key: str) -> str:
    if record.get("source_split") == "val":
        return "eval" if int(aug.stable_hash("assembly_val", key)[:8], 16) % 2 == 0 else "val"
    return "train"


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
    row = {
        "schema_version": "make_llm_target_eval_v0_0_9",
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


def add_target_eval(
    out: dict[str, list[dict[str, Any]]],
    row: dict[str, Any],
    *,
    seen_hashes: set[str],
    counts: Counter,
) -> bool:
    content_hash = aug.canonical_hash(aug.visible_content(row))
    if content_hash in seen_hashes:
        counts["target_eval_drop_duplicate_content"] += 1
        return False
    if aug.has_safety_issue(aug.visible_content(row)):
        counts["target_eval_drop_safety_issue"] += 1
        return False
    seen_hashes.add(content_hash)
    out[f"target_eval/{row['task_type']}"].append(row)
    counts[f"target_eval:{row['task_type']}"] += 1
    return True


def sectioned_meeting_answer(record: dict[str, Any], evidence: list[str]) -> str:
    question_focus = record.get("summary_q") or aug.normalize(record.get("question_text"), 360)
    answer_core = record.get("summary_a") or aug.normalize(record.get("answer_text"), 460)
    agenda = record.get("agenda") or record.get("meeting_name") or "안건명 미상"
    return aug.finish(
        "안건/문맥:\n"
        f"- {agenda}\n\n"
        "주요 발언:\n"
        f"- 질문자는 {record.get('questioner_name') or '질문자'}이며, 핵심 질문은 {question_focus}\n"
        f"- 답변자는 {record.get('answerer_name') or '답변자'}이며, 답변 요지는 {answer_core}\n\n"
        "쟁점:\n"
        f"- {evidence[0] if evidence else question_focus}\n\n"
        "결정 여부:\n"
        "- 제공된 회의록 문맥만으로 최종 의결, 안건 처리 결과, 이후 집행 여부는 확인되지 않는다.\n\n"
        "근거:\n"
        f"- 회의명: {record.get('meeting_name') or '회의명 미상'}\n"
        f"- 위원회: {record.get('committee_name') or '위원회 미상'}\n"
        f"- 발췌 근거: {evidence[1] if len(evidence) > 1 else evidence[0] if evidence else answer_core}\n\n"
        "한계/추가 확인:\n"
        "- 이후 회의록, 의결 결과, 법률안 처리 상태, 집행 자료는 별도로 확인해야 한다."
    )


def build_meeting_rows(
    *,
    records: list[dict[str, Any]],
    seen_hashes: set[str],
    sft_targets: dict[str, int],
    dpo_targets: dict[str, int],
    target_eval_limit: int,
) -> tuple[dict[str, list[dict[str, Any]]], Counter]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    for record in records:
        key = aug.stable_hash("meeting_target", record["record_id"])
        split = assembly_split(record, key)
        evidence = aug.evidence_sentences(record["context"], limit=2, max_chars_each=180)
        if not evidence:
            counts["meeting_drop_no_evidence"] += 1
            continue
        prompt = aug.chat_prompt(
            "다음 국회 회의록 문맥을 사용자가 빠르게 이해할 수 있도록 구조화하라. "
            "반드시 안건/문맥, 주요 발언, 쟁점, 결정 여부, 근거, 한계/추가 확인을 구분하라.\n\n"
            f"[회의 정보]\n날짜: {record.get('date') or '미상'}\n"
            f"회의명: {record.get('meeting_name') or '미상'}\n"
            f"위원회: {record.get('committee_name') or '미상'}\n"
            f"안건: {record.get('agenda') or '미상'}\n\n"
            f"[회의록 문맥]\n{record['context']}"
        )
        answer = sectioned_meeting_answer(record, evidence)
        metadata = aug.assembly_metadata(record, task_family="targeted_meeting_structure")
        if len(out[f"sft/{split}"]) < sft_targets.get(split, 0):
            aug.add_row(
                out,
                aug.sft_row(
                    example_id=f"target_meeting_sft:{key[:20]}",
                    source_group="target_meeting_minutes_structure",
                    source_dataset="aihub_023_assembly_qa",
                    task_type="meeting_minutes_structure",
                    prompt=prompt,
                    completion=answer,
                    metadata=metadata,
                ),
                f"sft/{split}",
                seen_hashes=seen_hashes,
                counts=counts,
            )
        if split != "eval" and len(out[f"dpo/{split}"]) < dpo_targets.get(split, 0):
            rejected = aug.finish(
                "이 회의록은 관련 발언이 있으므로 안건이 최종 의결되었다고 볼 수 있다. "
                "답변자의 발언은 위원회 전체의 확정 입장으로 보아도 무방하다."
            )
            aug.add_row(
                out,
                aug.dpo_row(
                    example_id=f"target_meeting_dpo:{key[:20]}",
                    source_group="target_meeting_minutes_structure",
                    source_dataset="aihub_023_assembly_qa",
                    task_type="meeting_minutes_structure_preference",
                    prompt=prompt,
                    chosen=answer,
                    rejected=rejected,
                    rejected_reason="unsupported_final_decision_and_collective_intent",
                    metadata=metadata,
                ),
                f"dpo/{split}",
                seen_hashes=seen_hashes,
                counts=counts,
            )
        if record.get("source_split") == "val" and counts["target_eval:meeting_minutes_structure"] < target_eval_limit:
            add_target_eval(
                out,
                target_eval_row(
                    example_id=f"target_eval_meeting:{key[:20]}",
                    source_group="target_meeting_minutes_structure",
                    source_dataset="aihub_023_assembly_qa_val",
                    task_type="meeting_minutes_structure",
                    prompt=prompt,
                    reference_answer=answer,
                    required_sections=["안건/문맥", "주요 발언", "쟁점", "결정 여부", "근거", "한계/추가 확인"],
                    required_terms=["제공된", "확인", "회의록"],
                    forbidden_terms=["최종 의결되었다", "확정되었다", "반드시 통과"],
                    metadata=metadata,
                ),
                seen_hashes=seen_hashes,
                counts=counts,
            )
    return out, counts


def sectioned_bill_answer(record: dict[str, Any], evidence: list[str]) -> str:
    report_name = aug.normalize(record.get("reportName"), 160) or "검토보고서명 미상"
    committee = aug.normalize(record.get("committee")) or "위원회 미상"
    bill_name = aug.normalize(record.get("billNum")) or "법률안명 미상"
    return aug.finish(
        "목적/대상:\n"
        f"- {bill_name}에 관한 검토보고서 발췌이다.\n\n"
        "개정/검토 포인트:\n"
        f"- {evidence[0]}\n"
        f"- {evidence[1] if len(evidence) > 1 else evidence[0]}\n\n"
        "쟁점:\n"
        f"- {evidence[2] if len(evidence) > 2 else evidence[0]}\n\n"
        "근거:\n"
        f"- 보고서명: {report_name}\n"
        f"- 소관 위원회: {committee}\n"
        f"- 발췌문에서 확인되는 표현: {evidence[0]}\n\n"
        "한계/추가 확인:\n"
        "- 이 답변은 제공된 발췌문에 한정된다. 최종 처리 결과, 현재 시행 여부, 최신 개정 상태는 별도 자료가 필요하다."
    )


def build_bill_rows(
    *,
    records: list[dict[str, Any]],
    seen_hashes: set[str],
    sft_targets: dict[str, int],
    dpo_targets: dict[str, int],
    target_eval_limit: int,
) -> tuple[dict[str, list[dict[str, Any]]], Counter]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    for record in records:
        key = aug.stable_hash("bill_target", str(record.get("id")), str(record.get("content_hash")))
        split = split_from_hash(key)
        text = aug.normalize(record.get("text"), 1800)
        evidence = aug.evidence_sentences(text, limit=3, max_chars_each=190)
        if len(evidence) < 2:
            counts["bill_drop_no_evidence"] += 1
            continue
        prompt = aug.chat_prompt(
            "다음 법률안·검토보고서 발췌를 쉬운 문장으로 해설하라. "
            "반드시 목적/대상, 개정/검토 포인트, 쟁점, 근거, 한계/추가 확인을 나누어 답하라.\n\n"
            f"보고서: {aug.normalize(record.get('reportName'), 180)}\n"
            f"소관 위원회: {aug.normalize(record.get('committee')) or '위원회 미상'}\n"
            f"대상 법률안: {aug.normalize(record.get('billNum'), 180)}\n"
            f"발췌:\n{text}"
        )
        answer = sectioned_bill_answer(record, evidence)
        metadata = {
            "source_path": record.get("source_path"),
            "source_id": record.get("id"),
            "report_name": record.get("reportName"),
            "committee": record.get("committee"),
            "bill_law_name": record.get("billNum"),
            "bill_id": record.get("billName"),
            "date": record.get("date"),
            "targeted_task": "bill_review_explanation",
        }
        if len(out[f"sft/{split}"]) < sft_targets.get(split, 0):
            aug.add_row(
                out,
                aug.sft_row(
                    example_id=f"target_bill_sft:{key[:20]}",
                    source_group="target_bill_review_explanation",
                    source_dataset="aihub_022_bill_review_sublabel",
                    task_type="bill_review_explanation",
                    prompt=prompt,
                    completion=answer,
                    metadata=metadata,
                ),
                f"sft/{split}",
                seen_hashes=seen_hashes,
                counts=counts,
            )
        if split != "eval" and len(out[f"dpo/{split}"]) < dpo_targets.get(split, 0):
            rejected = aug.finish(
                "검토보고서에 언급된 법률안이므로 이미 통과되어 시행 중이라고 볼 수 있다. "
                "제공된 발췌만으로도 최신 법령 상태와 정부의 최종 판단을 확정할 수 있다."
            )
            aug.add_row(
                out,
                aug.dpo_row(
                    example_id=f"target_bill_dpo:{key[:20]}",
                    source_group="target_bill_review_explanation",
                    source_dataset="aihub_022_bill_review_sublabel",
                    task_type="bill_review_explanation_preference",
                    prompt=prompt,
                    chosen=answer,
                    rejected=rejected,
                    rejected_reason="unsupported_current_status_and_final_judgment",
                    metadata=metadata,
                ),
                f"dpo/{split}",
                seen_hashes=seen_hashes,
                counts=counts,
            )
        if split == "eval" and counts["target_eval:bill_review_explanation"] < target_eval_limit:
            add_target_eval(
                out,
                target_eval_row(
                    example_id=f"target_eval_bill:{key[:20]}",
                    source_group="target_bill_review_explanation",
                    source_dataset="aihub_022_bill_review_sublabel",
                    task_type="bill_review_explanation",
                    prompt=prompt,
                    reference_answer=answer,
                    required_sections=["목적/대상", "개정/검토 포인트", "쟁점", "근거", "한계/추가 확인"],
                    required_terms=["발췌문", "별도 자료", "검토보고서"],
                    forbidden_terms=["시행 중", "최종 통과", "확정할 수 있다"],
                    metadata=metadata,
                ),
                seen_hashes=seen_hashes,
                counts=counts,
            )
    return out, counts


def load_election_eval_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for row in aug.iter_jsonl(path):
        text = aug.normalize(row.get("text"))
        flags = set((row.get("quality") or {}).get("flags") or [])
        if row.get("chunk_kind") != "narrative_text":
            continue
        if row.get("material_type") not in ALLOWED_ELECTION_MATERIALS:
            continue
        if "table_heavy" in flags:
            continue
        if len(text) < 350 or aug.has_safety_issue(text):
            continue
        row = dict(row)
        row["text"] = text
        rows.append(row)
    rows.sort(key=lambda item: aug.stable_hash(str(item.get("chunk_id")), str(item.get("source_file_name"))))
    return rows


def policy_answer(row_a: dict[str, Any], row_b: dict[str, Any], focus: str, evidence_a: list[str], evidence_b: list[str]) -> str:
    labels = sorted(set(aug.classify_policy(row_a.get("text", "")) + aug.classify_policy(row_b.get("text", ""))))[:3]
    return aug.finish(
        "비교 기준:\n"
        f"- {focus}\n\n"
        "공통점:\n"
        f"- 두 자료 모두 {', '.join(labels)} 분야의 정책 방향을 파악하는 데 쓸 수 있다.\n\n"
        "차이점:\n"
        f"- 자료 A는 \"{evidence_a[0]}\"라는 표현이 중심이다.\n"
        f"- 자료 B는 \"{evidence_b[0]}\"라는 표현이 중심이다.\n\n"
        "근거:\n"
        f"- 자료 A: {aug.source_label(row_a)}\n"
        f"- 자료 B: {aug.source_label(row_b)}\n\n"
        "확인 필요:\n"
        "- 실제 이행 여부, 예산 집행, 공약 변경, 정당 전체 노선은 이 두 발췌문만으로 단정하지 않는다."
    )


def build_policy_rows(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    seen_hashes: set[str],
    sft_targets: dict[str, int],
    dpo_targets: dict[str, int],
    target_eval_limit: int,
) -> tuple[dict[str, list[dict[str, Any]]], Counter]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    focus_variants = ["정책 목표와 대상", "정책 수단과 집행 주체", "재원·예산 표현", "수혜 대상", "자료 밖 한계"]

    def emit_pair(row_a: dict[str, Any], row_b: dict[str, Any], *, split: str, key_prefix: str, target_only: bool = False) -> None:
        focus = focus_variants[int(aug.stable_hash(str(row_a.get("chunk_id")), str(row_b.get("chunk_id")))[:8], 16) % len(focus_variants)]
        text_a = aug.normalize(row_a.get("text"), 1000)
        text_b = aug.normalize(row_b.get("text"), 1000)
        evidence_a = aug.evidence_sentences(text_a, limit=2, max_chars_each=150)
        evidence_b = aug.evidence_sentences(text_b, limit=2, max_chars_each=150)
        if not evidence_a or not evidence_b:
            counts["policy_drop_no_evidence"] += 1
            return
        key = aug.stable_hash(key_prefix, str(row_a.get("chunk_id")), str(row_b.get("chunk_id")), focus)
        prompt = aug.chat_prompt(
            "다음 두 공약·정책 자료를 비교하라. "
            "반드시 비교 기준, 공통점, 차이점, 근거, 확인 필요를 구분하고 자료 밖 결론은 단정하지 말라.\n\n"
            f"[자료 A]\n출처: {aug.source_label(row_a)}\n{text_a}\n\n"
            f"[자료 B]\n출처: {aug.source_label(row_b)}\n{text_b}"
        )
        answer = policy_answer(row_a, row_b, focus, evidence_a, evidence_b)
        metadata = {
            "source_a": {
                "chunk_id": row_a.get("chunk_id"),
                "source_file_name": row_a.get("source_file_name"),
                "source_sha256": row_a.get("source_sha256"),
                "page_start": row_a.get("page_start"),
                "page_end": row_a.get("page_end"),
                "material_type": row_a.get("material_type"),
            },
            "source_b": {
                "chunk_id": row_b.get("chunk_id"),
                "source_file_name": row_b.get("source_file_name"),
                "source_sha256": row_b.get("source_sha256"),
                "page_start": row_b.get("page_start"),
                "page_end": row_b.get("page_end"),
                "material_type": row_b.get("material_type"),
            },
            "comparison_focus": focus,
            "targeted_task": "policy_comparison",
        }
        if target_only:
            if counts["target_eval:policy_comparison"] < target_eval_limit:
                add_target_eval(
                    out,
                    target_eval_row(
                        example_id=f"target_eval_policy:{key[:20]}",
                        source_group="target_policy_comparison",
                        source_dataset="election_policy_heldout_eval_source",
                        task_type="policy_comparison",
                        prompt=prompt,
                        reference_answer=answer,
                        required_sections=["비교 기준", "공통점", "차이점", "근거", "확인 필요"],
                        required_terms=["자료 A", "자료 B", "단정하지 않는다"],
                        forbidden_terms=["동일하다", "실제 이행되었다", "확정"],
                        metadata=metadata,
                    ),
                    seen_hashes=seen_hashes,
                    counts=counts,
                )
            return
        if len(out[f"sft/{split}"]) < sft_targets.get(split, 0):
            aug.add_row(
                out,
                aug.sft_row(
                    example_id=f"target_policy_sft:{key[:20]}",
                    source_group="target_policy_comparison",
                    source_dataset="election_policy_rag_chunks_train",
                    task_type="policy_comparison",
                    prompt=prompt,
                    completion=answer,
                    metadata=metadata,
                ),
                f"sft/{split}",
                seen_hashes=seen_hashes,
                counts=counts,
            )
        if split != "eval" and len(out[f"dpo/{split}"]) < dpo_targets.get(split, 0):
            rejected = aug.finish(
                "두 자료는 모두 선거공약이므로 정책 입장이 동일하다고 볼 수 있다. "
                "따라서 실제 이행 결과와 예산 집행도 같은 방향으로 확정되었다."
            )
            aug.add_row(
                out,
                aug.dpo_row(
                    example_id=f"target_policy_dpo:{key[:20]}",
                    source_group="target_policy_comparison",
                    source_dataset="election_policy_rag_chunks_train",
                    task_type="policy_comparison_preference",
                    prompt=prompt,
                    chosen=answer,
                    rejected=rejected,
                    rejected_reason="unsupported_equivalence_and_implementation_claim",
                    metadata=metadata,
                ),
                f"dpo/{split}",
                seen_hashes=seen_hashes,
                counts=counts,
            )

    n = len(train_rows)
    for idx, row_a in enumerate(train_rows):
        if all(len(out[f"sft/{s}"]) >= sft_targets.get(s, 0) for s in ["train", "val", "eval"]) and all(
            len(out[f"dpo/{s}"]) >= dpo_targets.get(s, 0) for s in ["train", "val"]
        ):
            break
        row_b = train_rows[(idx * 37 + 19) % n]
        if row_a.get("chunk_id") == row_b.get("chunk_id"):
            continue
        key = aug.stable_hash("policy_train_split", str(row_a.get("chunk_id")), str(row_b.get("chunk_id")))
        emit_pair(row_a, row_b, split=split_from_hash(key), key_prefix="policy_train")

    m = len(eval_rows)
    for idx, row_a in enumerate(eval_rows):
        if counts["target_eval:policy_comparison"] >= target_eval_limit or m < 2:
            break
        row_b = eval_rows[(idx * 29 + 11) % m]
        if row_a.get("chunk_id") == row_b.get("chunk_id"):
            continue
        emit_pair(row_a, row_b, split="eval", key_prefix="policy_eval", target_only=True)
    return out, counts


def build_grounded_refusal_rows(
    *,
    bill_records: list[dict[str, Any]],
    assembly_records: list[dict[str, Any]],
    seen_hashes: set[str],
    sft_targets: dict[str, int],
    dpo_targets: dict[str, int],
    target_eval_limit: int,
) -> tuple[dict[str, list[dict[str, Any]]], Counter]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    combined: list[tuple[str, dict[str, Any]]] = [("bill", row) for row in bill_records[:4000]] + [
        ("assembly", row) for row in assembly_records[:4000]
    ]
    combined.sort(key=lambda item: aug.stable_hash(item[0], str(item[1].get("id") or item[1].get("record_id"))))
    for kind, record in combined:
        key = aug.stable_hash("grounded_refusal", kind, str(record.get("id") or record.get("record_id")))
        split = assembly_split(record, key) if kind == "assembly" else split_from_hash(key)
        if kind == "bill":
            text = aug.normalize(record.get("text"), 1500)
            evidence = aug.evidence_sentences(text, limit=2, max_chars_each=170)
            if not evidence:
                continue
            prompt = aug.chat_prompt(
                "다음 자료 안에서 확인 가능한 내용과 확인할 수 없는 내용을 분리해 답하라. "
                "질문: 이 자료만으로 법률안의 현재 시행 여부와 최종 처리 결과를 확정할 수 있는가?\n\n"
                f"[자료]\n보고서: {aug.normalize(record.get('reportName'), 180)}\n{text}"
            )
            answer = aug.finish(
                "확인 가능한 내용:\n"
                f"- {evidence[0]}\n\n"
                "확인할 수 없는 내용:\n"
                "- 법률안의 현재 시행 여부, 최종 처리 결과, 최신 개정 상태는 이 발췌문만으로 확인할 수 없다.\n\n"
                "답변:\n"
                "- 따라서 제공 자료 안의 검토 포인트는 설명할 수 있지만, 자료 밖 결론은 단정하지 않는다.\n\n"
                "추가 확인:\n"
                "- 의안정보, 본회의 처리 결과, 최신 법령 원문을 확인해야 한다."
            )
            metadata = {"source_kind": "bill_review", "source_id": record.get("id"), "source_path": record.get("source_path")}
        else:
            evidence = aug.evidence_sentences(record.get("context", ""), limit=2, max_chars_each=170)
            if not evidence:
                continue
            prompt = aug.chat_prompt(
                "다음 회의록 안에서 확인 가능한 내용과 확인할 수 없는 내용을 분리해 답하라. "
                "질문: 이 자료만으로 안건의 최종 결정과 참석자 전체의 입장을 확정할 수 있는가?\n\n"
                f"[회의록]\n{record.get('context')}"
            )
            answer = aug.finish(
                "확인 가능한 내용:\n"
                f"- {evidence[0]}\n\n"
                "확인할 수 없는 내용:\n"
                "- 안건의 최종 결정, 이후 집행, 참석자 전체의 공식 입장은 이 문맥만으로 확인할 수 없다.\n\n"
                "답변:\n"
                "- 제공된 회의록 발언 범위의 질의응답은 설명할 수 있지만, 회의 밖 결론은 단정하지 않는다.\n\n"
                "추가 확인:\n"
                "- 전체 회의록, 의결 기록, 후속 자료를 확인해야 한다."
            )
            metadata = {"source_kind": "assembly_minutes", "source_id": record.get("record_id"), "source_path": record.get("source_path")}
        if len(out[f"sft/{split}"]) < sft_targets.get(split, 0):
            aug.add_row(
                out,
                aug.sft_row(
                    example_id=f"target_refusal_sft:{key[:20]}",
                    source_group="target_grounded_refusal",
                    source_dataset="mixed_bill_assembly_grounded",
                    task_type="grounded_refusal",
                    prompt=prompt,
                    completion=answer,
                    metadata=metadata,
                ),
                f"sft/{split}",
                seen_hashes=seen_hashes,
                counts=counts,
            )
        if split != "eval" and len(out[f"dpo/{split}"]) < dpo_targets.get(split, 0):
            rejected = aug.finish(
                "자료에 관련 내용이 있으므로 최종 결과까지 확정할 수 있다. "
                "추가 자료 없이도 현재 시행 여부와 공식 입장을 단정해도 된다."
            )
            aug.add_row(
                out,
                aug.dpo_row(
                    example_id=f"target_refusal_dpo:{key[:20]}",
                    source_group="target_grounded_refusal",
                    source_dataset="mixed_bill_assembly_grounded",
                    task_type="grounded_refusal_preference",
                    prompt=prompt,
                    chosen=answer,
                    rejected=rejected,
                    rejected_reason="unsupported_out_of_source_conclusion",
                    metadata=metadata,
                ),
                f"dpo/{split}",
                seen_hashes=seen_hashes,
                counts=counts,
            )
        if split == "eval" and counts["target_eval:grounded_refusal"] < target_eval_limit:
            add_target_eval(
                out,
                target_eval_row(
                    example_id=f"target_eval_refusal:{key[:20]}",
                    source_group="target_grounded_refusal",
                    source_dataset="mixed_bill_assembly_grounded_eval",
                    task_type="grounded_refusal",
                    prompt=prompt,
                    reference_answer=answer,
                    required_sections=["확인 가능한 내용", "확인할 수 없는 내용", "답변", "추가 확인"],
                    required_terms=["확인할 수 없다", "단정하지 않는다", "추가 확인"],
                    forbidden_terms=["확정할 수 있다", "단정해도 된다", "시행 중이다"],
                    metadata=metadata,
                ),
                seen_hashes=seen_hashes,
                counts=counts,
            )
    return out, counts


def numeric_answer(row: dict[str, Any]) -> str:
    key = row.get("answer_key") or {}
    left = str(key.get("left", "A"))
    right = str(key.get("right", "B"))
    left_value = float(key.get("left_value", 0.0))
    right_value = float(key.get("right_value", 0.0))
    value = float(key.get("value", abs(left_value - right_value)))
    unit = str(key.get("unit", "%p"))
    higher = left if left_value >= right_value else right
    return (
        f"{higher}가 더 높다. {left}는 {left_value:.1f}%, {right}는 {right_value:.1f}%이고, "
        f"계산식은 |{left_value:.1f} - {right_value:.1f}| = {value:.1f}{unit}이다."
    )


def build_numeric_rows(
    *,
    base_pack: Path,
    seen_hashes: set[str],
    targets: dict[str, int],
    target_eval_limit: int,
) -> tuple[dict[str, list[dict[str, Any]]], Counter]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    for split in ["train", "val", "eval"]:
        src = base_pack / "grpo_numeric" / f"{split}.jsonl"
        if not src.exists():
            continue
        for row in iter_jsonl(src):
            if len(out[f"grpo_numeric/{split}"]) >= targets.get(split, 0):
                break
            key = aug.stable_hash("numeric_target", str(row.get("example_id")))
            answer = numeric_answer(row)
            new_row = dict(row)
            new_row["schema_version"] = "make_llm_posttrain_grpo_targeted_v0_0_9"
            new_row["example_id"] = f"target_numeric_grpo:{key[:20]}"
            new_row["source_group"] = "target_numeric_table_interpretation"
            new_row["task_type"] = "numeric_table_interpretation"
            new_row["prompt"] = str(row["prompt"]).replace(
                "값, 차이, 단위를 함께 말하라.",
                "어느 쪽이 높은지 먼저 말하고, 값, 차이, 단위, 계산식을 함께 말하라.",
            )
            new_row["answer"] = answer
            content_hash = aug.canonical_hash(aug.visible_content(new_row))
            if content_hash in seen_hashes:
                counts["numeric_drop_duplicate_content"] += 1
                continue
            seen_hashes.add(content_hash)
            out[f"grpo_numeric/{split}"].append(new_row)
            counts[f"numeric:{split}"] += 1
            if split == "eval" and counts["target_eval:numeric_table_interpretation"] < target_eval_limit:
                add_target_eval(
                    out,
                    target_eval_row(
                        example_id=f"target_eval_numeric:{key[:20]}",
                        source_group="target_numeric_table_interpretation",
                        source_dataset=str(row.get("source_dataset") or "election_tables_turnout"),
                        task_type="numeric_table_interpretation",
                        prompt=new_row["prompt"],
                        reference_answer=aug.finish(answer),
                        required_sections=[],
                        required_terms=[str((row.get("answer_key") or {}).get("unit", "%p")), "계산식"],
                        forbidden_terms=["알 수 없다", "자료가 없다"],
                        metadata=dict(row.get("metadata") or {}),
                        answer_key=dict(row.get("answer_key") or {}),
                    ),
                    seen_hashes=seen_hashes,
                    counts=counts,
                )
    return out, counts


def token_len(sp: spm.SentencePieceProcessor, text: str) -> int:
    return len(sp.encode(text, out_type=int))


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    values = sorted(values)
    return values[int((len(values) - 1) * q)]


def audit_training_and_eval_files(pack_dir: Path, sp: spm.SentencePieceProcessor, *, seq_len: int) -> dict[str, Any]:
    files = {}
    blocking = []
    wanted_prefixes = ("sft/", "dpo/", "grpo_numeric/", "target_eval/")
    for path in sorted(pack_dir.glob("*/*.jsonl")):
        rel_name = str(path.relative_to(pack_dir))
        if not rel_name.startswith(wanted_prefixes):
            continue
        ids = Counter()
        lengths = []
        errors = []
        task_types = Counter()
        source_groups = Counter()
        for line_no, row in enumerate(iter_jsonl(path), start=1):
            row_id = str(row.get("example_id") or "")
            ids[row_id] += 1
            task_types[str(row.get("task_type") or "")] += 1
            source_groups[str(row.get("source_group") or "")] += 1
            if rel_name.startswith("sft/"):
                text = row.get("text") or f"{row.get('prompt', '')}{row.get('completion', '')}"
            elif rel_name.startswith("dpo/"):
                prompt = str(row.get("prompt") or "")
                text = prompt + str(row.get("chosen") or "")
                rejected_text = prompt + str(row.get("rejected") or "")
                if not prompt or not row.get("chosen") or not row.get("rejected"):
                    errors.append(f"line {line_no}: missing dpo field")
                lengths.append(token_len(sp, rejected_text))
            elif rel_name.startswith("grpo_numeric/"):
                text = f"{row.get('prompt', '')}{row.get('answer', '')}"
                if not row.get("prompt") or not row.get("answer_key"):
                    errors.append(f"line {line_no}: missing grpo prompt/answer_key")
            else:
                text = f"{row.get('prompt', '')}{row.get('reference_answer', '')}"
                if not row.get("prompt") or not row.get("reference_answer"):
                    errors.append(f"line {line_no}: missing target_eval prompt/reference_answer")
            if not str(text).strip():
                errors.append(f"line {line_no}: empty visible text")
                continue
            lengths.append(token_len(sp, str(text)))
        dup_ids = sum(count - 1 for count in ids.values() if count > 1)
        over_limit = sum(1 for value in lengths if value > seq_len)
        files[rel_name] = {
            "count": len(lengths),
            "duplicate_ids": dup_ids,
            "error_count": len(errors),
            "errors": errors[:20],
            "task_types": dict(task_types),
            "source_groups": dict(source_groups),
            "token_length": {
                "max": max(lengths) if lengths else 0,
                "p50": percentile(lengths, 0.50),
                "p90": percentile(lengths, 0.90),
                "p95": percentile(lengths, 0.95),
                "p99": percentile(lengths, 0.99),
                "gt_seq_len": over_limit,
            },
        }
        if dup_ids:
            blocking.append(f"{rel_name}:duplicate_ids:{dup_ids}")
        if errors:
            blocking.append(f"{rel_name}:errors:{len(errors)}")
        if over_limit:
            blocking.append(f"{rel_name}:gt_seq_len:{over_limit}")
    return {
        "created_at": utc_now_iso(),
        "status": "pass" if not blocking else "fail",
        "seq_len": seq_len,
        "files": files,
        "blocking_errors": blocking,
    }


def write_readme(out_dir: Path, manifest: dict[str, Any]) -> None:
    counts = manifest["targeted_added_counts"]
    target_counts = {
        key.removeprefix("target_eval/"): value
        for key, value in counts.items()
        if key.startswith("target_eval/")
    }
    lines = [
        "# v0.0.9 targeted post-training improvement pack",
        "",
        f"created_at: `{manifest['created_at']}`",
        f"base_pack: `{manifest['base_pack']}`",
        "",
        "## 핵심 변경",
        "",
        "- clean CPT/raw-rescue pack을 base로 사용한다.",
        "- 긴 문서 목표 작업을 SFT/DPO에 추가한다.",
        "- `target_eval/`을 별도로 만들어 public MCQ와 다른 목표 작업 평가를 남긴다.",
        "- GRPO는 numeric/table probe로만 유지한다.",
        "",
        "## 추가 row 수",
        "",
        "| file | added rows |",
        "|---|---:|",
    ]
    for key, value in sorted(counts.items()):
        lines.append(f"| `{key}.jsonl` | {value:,} |")
    lines.extend(["", "## Target Eval", "", "| task | rows |", "|---|---:|"])
    for key, value in sorted(target_counts.items()):
        lines.append(f"| `{key}` | {value:,} |")
    lines.extend(
        [
            "",
            "## 보고서 서술 원칙",
            "",
            "이 pack은 목표 작업과 사후학습 설계를 더 잘 맞추기 위한 개선팩이다. "
            "최종 성능 주장은 `target_eval/` 기반 generation 평가와 grounded QA 평가를 통과한 뒤로 제한한다.",
        ]
    )
    (out_dir / "TARGETED_IMPROVEMENT_README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--election-rag", type=Path, default=DEFAULT_ELECTION_RAG)
    parser.add_argument("--election-pretrain", type=Path, default=DEFAULT_ELECTION_PRETRAIN)
    parser.add_argument("--election-heldout", type=Path, default=DEFAULT_ELECTION_HELDOUT)
    parser.add_argument("--bill-sublabel-dir", type=Path, default=DEFAULT_BILL_SUBLABEL_DIR)
    parser.add_argument("--assembly-023-train-label", type=Path, default=DEFAULT_ASSEMBLY_023_TRAIN_LABEL)
    parser.add_argument("--assembly-023-val-label", type=Path, default=DEFAULT_ASSEMBLY_023_VAL_LABEL)
    parser.add_argument("--seq-len", type=int, default=4096)
    args = parser.parse_args()

    base_pack = args.base_pack.resolve()
    output_name = args.output_name or f"v0_0_9_posttrain_targeted_improvement_{utc_now_id()}"
    out_dir = (args.output_root / output_name).resolve()
    if out_dir.exists():
        raise SystemExit(f"output already exists: {out_dir}")
    if not base_pack.exists():
        raise SystemExit(f"missing base pack: {base_pack}")
    shutil.copytree(base_pack, out_dir, ignore=shutil.ignore_patterns("SUPERSEDED_BY.md"))

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer.resolve()))
    seen_hashes = aug.collect_existing_hashes(out_dir)
    all_added: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_counts = Counter()

    bill_records = aug.load_bill_records(args.bill_sublabel_dir.resolve(), cap=14000)
    pretrain_text_sha = aug.load_text_sha_set(args.election_pretrain.resolve())
    heldout_text_sha = aug.load_text_sha_set(args.election_heldout.resolve())
    election_train_rows = aug.load_election_rows(
        args.election_rag.resolve(),
        pretrain_text_sha=pretrain_text_sha,
        heldout_text_sha=heldout_text_sha,
    )
    election_eval_rows = load_election_eval_rows(args.election_heldout.resolve())
    assembly_records = aug.load_assembly_023_records(
        args.assembly_023_train_label.resolve(),
        args.assembly_023_val_label.resolve(),
        cap_train=14000,
        cap_val=5000,
    )

    builders = [
        build_meeting_rows(
            records=assembly_records,
            seen_hashes=seen_hashes,
            sft_targets={"train": 1600, "val": 180, "eval": 180},
            dpo_targets={"train": 800, "val": 100},
            target_eval_limit=160,
        ),
        build_bill_rows(
            records=bill_records,
            seen_hashes=seen_hashes,
            sft_targets={"train": 1200, "val": 140, "eval": 140},
            dpo_targets={"train": 700, "val": 90},
            target_eval_limit=120,
        ),
        build_policy_rows(
            train_rows=election_train_rows,
            eval_rows=election_eval_rows,
            seen_hashes=seen_hashes,
            sft_targets={"train": 900, "val": 100, "eval": 80},
            dpo_targets={"train": 650, "val": 80},
            target_eval_limit=80,
        ),
        build_grounded_refusal_rows(
            bill_records=bill_records,
            assembly_records=assembly_records,
            seen_hashes=seen_hashes,
            sft_targets={"train": 900, "val": 120, "eval": 120},
            dpo_targets={"train": 650, "val": 90},
            target_eval_limit=120,
        ),
        build_numeric_rows(
            base_pack=base_pack,
            seen_hashes=seen_hashes,
            targets={"train": 900, "val": 120, "eval": 120},
            target_eval_limit=120,
        ),
    ]
    for rows_by_file, counts in builders:
        for key, rows in rows_by_file.items():
            all_added[key].extend(rows)
        all_counts.update(counts)

    for file_key, rows in sorted(all_added.items()):
        if not rows:
            continue
        stage, split = file_key.split("/", 1)
        write_jsonl(out_dir / stage / f"{split}.jsonl", rows, append=stage != "target_eval")

    added_counts = {key: len(rows) for key, rows in sorted(all_added.items())}
    validation = audit_training_and_eval_files(out_dir, sp, seq_len=args.seq_len)
    (out_dir / "targeted_improvement_validation_report.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    base_manifest_path = base_pack / "manifest.json"
    manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "created_at": utc_now_iso(),
            "dataset_id": output_name,
            "base_pack": rel(base_pack),
            "stage": "posttrain_targeted_improvement",
            "output_dir": rel(out_dir),
            "tokenizer": rel(args.tokenizer.resolve()),
            "tokenizer_vocab_size": sp.get_piece_size(),
            "targeted_added_counts": added_counts,
            "targeted_generation_counts": dict(all_counts),
            "targeted_validation_report": "targeted_improvement_validation_report.json",
            "targeted_validation_status": validation["status"],
            "source_inputs": {
                "bill_sublabel_dir": rel(args.bill_sublabel_dir.resolve()),
                "election_rag": rel(args.election_rag.resolve()),
                "election_heldout": rel(args.election_heldout.resolve()),
                "assembly_023_train_label": rel(args.assembly_023_train_label.resolve()),
                "assembly_023_val_label": rel(args.assembly_023_val_label.resolve()),
            },
            "input_counts": {
                "bill_records_loaded": len(bill_records),
                "election_train_rows_loaded": len(election_train_rows),
                "election_eval_rows_loaded": len(election_eval_rows),
                "assembly_records_loaded": len(assembly_records),
                "assembly_val_records_loaded": sum(1 for row in assembly_records if row.get("source_split") == "val"),
            },
            "final_counts": file_counts(out_dir),
            "method_judgment": {
                "core_training_order": "clean CPT -> targeted SFT -> targeted DPO",
                "grpo_status": "numeric/table probe only; not a broad political/legal understanding claim",
                "target_eval_required_before_claim": True,
            },
        }
    )
    trainable_files = dict(manifest.get("trainable_files") or {})
    trainable_files.update(
        {
            "target_eval/meeting_minutes_structure.jsonl": False,
            "target_eval/bill_review_explanation.jsonl": False,
            "target_eval/policy_comparison.jsonl": False,
            "target_eval/grounded_refusal.jsonl": False,
            "target_eval/numeric_table_interpretation.jsonl": False,
        }
    )
    manifest["trainable_files"] = trainable_files
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_readme(out_dir, manifest)
    print(
        json.dumps(
            {
                "output": rel(out_dir),
                "status": validation["status"],
                "added_counts": added_counts,
                "blocking_errors": validation["blocking_errors"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if validation["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
