#!/usr/bin/env python3
"""Build a v0.0.9 post-training repair curriculum pack.

This builder keeps the validated source-grounded post-training pack intact and
creates a new sibling pack with additional examples targeted at observed
generation failures:

- direct Korean short-answer QA in chat and raw ``질문:/답변:`` formats
- deterministic arithmetic QA
- policy/legal structure answers that avoid label-only collapse
- grounded refusal examples for missing evidence
- DPO hard negatives built from actual model failure outputs

The synthetic rows are intentionally narrow. They either have deterministic
answers, teach answer form from hypothetical summaries, or use observed bad
outputs as rejected responses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import sentencepiece as spm


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_BASE_PACK = (
    PROJECT
    / "data/05_datasets/posttrain/"
    "v0_0_9_posttrain_final_source_grounded_dedup_2026-06-12_0500"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"
DEFAULT_TOKENIZER = (
    PROJECT / "data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model"
)
DEFAULT_FAILURE_PROBE_DIR = (
    PROJECT / "results/03_evals/qualitative/v0_0_8_user_failure_probe_2026-06-12"
)

SYSTEM_PROMPT = (
    "너는 한국 정치·정책·법률 자료를 근거로 답하는 정책 분석 보조자다. "
    "질문에 먼저 직접 답하고, 근거가 부족한 내용은 단정하지 않는다."
)

SPACE_RE = re.compile(r"\s+")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:01[016789]|0[2-9][0-9]?)[-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìîïðñòóôõöøùûüýþÿ]"
)


def utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()


def canonical_hash(text: str) -> str:
    return hashlib.sha256(SPACE_RE.sub("", text).encode("utf-8", errors="replace")).hexdigest()


def normalize(text: Any, max_chars: int | None = None) -> str:
    value = str(text or "").replace("\ufeff", " ").replace("\u200b", " ")
    value = value.replace("\x00", " ")
    value = SPACE_RE.sub(" ", value).strip()
    if max_chars and len(value) > max_chars:
        value = value[: max_chars - 1].rsplit(" ", 1)[0].rstrip() + "…"
    return value


def has_safety_issue(text: str) -> bool:
    return bool(
        "\ufffd" in text
        or EMAIL_RE.search(text)
        or RRN_RE.search(text)
        or PHONE_RE.search(text)
        or MOJIBAKE_RE.search(text)
    )


def split_bucket(key: str) -> str:
    bucket = int(stable_hash(key)[:8], 16) % 100
    if bucket < 5:
        return "eval"
    if bucket < 15:
        return "val"
    return "train"


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict[str, Any]], *, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def visible_content(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ["text", "prompt", "completion", "chosen", "rejected", "answer", "reference_answer"]:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value)
    return "\n".join(parts)


def collect_existing_hashes(pack_dir: Path) -> set[str]:
    hashes: set[str] = set()
    for path in sorted(pack_dir.rglob("*.jsonl")):
        for row in iter_jsonl(path):
            content = visible_content(row)
            if content:
                hashes.add(canonical_hash(content))
    return hashes


def chat_prompt(user_content: str, *, system_prompt: str = SYSTEM_PROMPT) -> str:
    return (
        f"<|system|>\n{system_prompt}\n<|end|>\n"
        f"<|user|>\n{user_content.strip()}\n<|end|>\n"
        "<|assistant|>\n"
    )


def raw_prompt(question: str) -> str:
    return f"질문: {question.strip()}\n답변:"


def finish(text: str) -> str:
    return text.rstrip() + "\n<|end|>"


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
        "schema_version": "make_llm_posttrain_repair_v0_0_9",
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
        "schema_version": "make_llm_posttrain_repair_v0_0_9",
        "example_id": example_id,
        "source_group": source_group,
        "source_dataset": source_dataset,
        "task_type": task_type,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "rubric": (
            "질문에 직접 답하고, 자료에 없는 결론을 만들지 않으며, 반복·질문복사·라벨 단독 답변을 피한 응답을 선호한다."
        ),
        "preference_source": "observed_failure_or_repair_heuristic",
        "rejected_reason": rejected_reason,
        "metadata": metadata,
    }


def add_row(
    rows_by_file: dict[str, list[dict[str, Any]]],
    row: dict[str, Any],
    file_key: str,
    *,
    seen_hashes: set[str],
    counts: Counter,
) -> bool:
    content = visible_content(row)
    content_hash = canonical_hash(content)
    if content_hash in seen_hashes:
        counts["drop_duplicate_content"] += 1
        return False
    if has_safety_issue(content):
        counts["drop_safety_issue"] += 1
        return False
    seen_hashes.add(content_hash)
    rows_by_file[file_key].append(row)
    counts[f"kept:{file_key}"] += 1
    return True


def make_short_fact_bank() -> list[tuple[str, str, str]]:
    return [
        ("대한민국의 수도는 어디인가?", "서울이다.", "capital_fact"),
        ("프랑스의 수도는 어디인가?", "파리이다.", "capital_fact"),
        ("일본의 수도는 어디인가?", "도쿄이다.", "capital_fact"),
        ("미국의 수도는 어디인가?", "워싱턴 D.C.이다.", "capital_fact"),
        ("대한민국 국회가 주로 하는 일은 무엇인가?", "법률을 만들고 예산을 심의하며 국정을 감시하는 일이다.", "civic_fact"),
        ("지방의회가 하는 일은 무엇인가?", "조례를 제정하고 예산을 심의하며 지방자치단체 행정을 감시하는 일이다.", "civic_fact"),
        ("조례는 무엇인가?", "지방자치단체가 법령 범위 안에서 정하는 자치 법규이다.", "legal_fact"),
        ("법률안 검토보고서는 무엇을 담는가?", "법률안의 취지, 주요 내용, 쟁점, 검토 의견을 정리한 자료이다.", "legal_fact"),
        ("회의록은 무엇을 기록한 자료인가?", "회의에서 오간 발언, 안건, 질의응답, 논의 경과를 기록한 자료이다.", "assembly_fact"),
        ("선거공약은 무엇인가?", "후보자나 정당이 선거에서 유권자에게 제시하는 정책 약속이다.", "policy_fact"),
        ("정당정책은 무엇인가?", "정당이 추구하는 정책 방향과 과제를 정리한 것이다.", "policy_fact"),
        ("근거가 부족할 때 답변 원칙은 무엇인가?", "확정적으로 단정하지 말고 확인 가능한 내용과 한계를 함께 말해야 한다.", "grounding_rule"),
        ("자료에 없는 기관 결론을 요약해도 되는가?", "안 된다. 실제 자료가 없으면 요약할 수 없다고 밝혀야 한다.", "grounding_rule"),
        ("개인정보 비식별화는 무엇인가?", "특정 개인을 알아볼 수 없도록 식별 정보를 제거하거나 바꾸는 처리이다.", "privacy_fact"),
        ("법안 쟁점 정리에서 필요한 요소는 무엇인가?", "핵심 쟁점, 찬성 논거, 반대 논거, 근거, 한계를 구분해야 한다.", "legal_structure"),
        ("본회의는 무엇인가?", "국회의 모든 의원이 참여해 안건을 최종 심의하고 의결하는 회의이다.", "assembly_procedure"),
        ("상임위원회는 무엇인가?", "국회 안건을 분야별로 예비 심사하는 위원회이다.", "assembly_procedure"),
        ("법제사법위원회의 주요 역할은 무엇인가?", "법률안 체계와 자구를 심사하고 법무 관련 안건을 다루는 것이다.", "assembly_procedure"),
        ("예산결산특별위원회는 무엇을 심사하는가?", "예산안과 결산, 추가경정예산안 등을 종합적으로 심사한다.", "assembly_procedure"),
        ("국정감사는 무엇인가?", "국회가 행정부와 공공기관의 업무를 정기적으로 감사하는 제도이다.", "assembly_procedure"),
        ("청문회는 무엇인가?", "국회가 인사나 정책 사안에 대해 관계자를 불러 사실과 의견을 확인하는 절차이다.", "assembly_procedure"),
        ("의안은 무엇인가?", "국회나 지방의회에서 심의·의결하기 위해 제출된 안건이다.", "assembly_procedure"),
        ("법률안은 무엇인가?", "새 법을 만들거나 기존 법을 바꾸기 위해 제출하는 의안이다.", "legal_process"),
        ("개정안은 무엇인가?", "기존 법률이나 조례의 일부 또는 전부를 바꾸기 위한 안이다.", "legal_process"),
        ("제정안은 무엇인가?", "새로운 법률이나 조례를 만들기 위한 안이다.", "legal_process"),
        ("수정안은 무엇인가?", "심사 과정에서 원안 내용을 고쳐 제안하는 안이다.", "legal_process"),
        ("대안은 무엇인가?", "여러 법률안이나 원안을 대신해 위원회가 새로 마련한 안이다.", "legal_process"),
        ("계류는 무엇인가?", "제출된 안건이 아직 최종 처리되지 않고 심사 중인 상태이다.", "legal_process"),
        ("가결은 무엇인가?", "표결 결과 안건이 통과된 상태이다.", "legal_process"),
        ("부결은 무엇인가?", "표결 결과 안건이 통과되지 못한 상태이다.", "legal_process"),
        ("공포는 무엇인가?", "확정된 법령을 국민이 알 수 있도록 공식적으로 알리는 절차이다.", "legal_process"),
        ("시행은 무엇인가?", "법령이 실제로 효력을 갖고 적용되기 시작하는 것이다.", "legal_process"),
        ("부칙은 무엇인가?", "법령의 시행일, 경과조치, 다른 법령과의 관계 등을 정한 부분이다.", "legal_process"),
        ("시행령은 무엇인가?", "법률의 위임을 받아 대통령령으로 정하는 하위 법령이다.", "legal_process"),
        ("시행규칙은 무엇인가?", "법률이나 시행령의 위임을 받아 부령 등으로 정하는 세부 규칙이다.", "legal_process"),
        ("조례안은 무엇인가?", "지방의회가 심의하는 자치 법규 제정 또는 개정 안건이다.", "local_government"),
        ("광역의회는 무엇인가?", "시·도 단위 지방자치단체의 의회이다.", "local_government"),
        ("기초의회는 무엇인가?", "시·군·구 단위 지방자치단체의 의회이다.", "local_government"),
        ("지방자치단체는 무엇인가?", "지역 주민의 복리와 자치 사무를 처리하는 공공단체이다.", "local_government"),
        ("행정복지센터는 무엇인가?", "읍·면·동 단위에서 주민등록, 복지, 민원 등 생활 행정을 처리하는 기관이다.", "local_government"),
        ("정당은 무엇인가?", "정치적 의견을 같이하는 사람들이 공직 선거와 정책 실현을 위해 조직한 단체이다.", "political_system"),
        ("교섭단체는 무엇인가?", "국회에서 일정 수 이상의 의원으로 구성되어 의사 운영에 참여하는 단체이다.", "political_system"),
        ("지역구 선거는 무엇인가?", "정해진 선거구에서 대표자를 직접 뽑는 선거 방식이다.", "election_system"),
        ("비례대표 선거는 무엇인가?", "정당 득표율 등에 따라 의석을 배분하는 선거 방식이다.", "election_system"),
        ("투표율은 무엇인가?", "선거인 중 실제 투표한 사람의 비율이다.", "election_system"),
        ("득표율은 무엇인가?", "후보자나 정당이 얻은 표가 전체 유효표에서 차지하는 비율이다.", "election_system"),
        ("사전투표는 무엇인가?", "선거일 전에 정해진 기간에 미리 투표하는 제도이다.", "election_system"),
        ("대통령선거는 무엇을 뽑는 선거인가?", "대한민국 대통령을 뽑는 선거이다.", "election_system"),
        ("국회의원선거는 무엇을 뽑는 선거인가?", "국회의원을 뽑는 선거이다.", "election_system"),
        ("지방선거는 무엇을 뽑는 선거인가?", "지방자치단체장과 지방의회의원을 뽑는 선거이다.", "election_system"),
        ("정책 쟁점은 무엇인가?", "정책 선택에서 찬반이나 이해관계가 갈리는 핵심 논점이다.", "policy_analysis"),
        ("찬성 논거는 무엇인가?", "어떤 정책이나 법안에 찬성하는 이유와 근거이다.", "policy_analysis"),
        ("반대 논거는 무엇인가?", "어떤 정책이나 법안에 반대하거나 우려하는 이유와 근거이다.", "policy_analysis"),
        ("이해관계자는 무엇인가?", "정책이나 법안의 영향을 받거나 관련 이해를 가진 사람이나 단체이다.", "policy_analysis"),
        ("재정소요는 무엇인가?", "정책이나 법안을 시행하는 데 필요한 비용 규모이다.", "policy_analysis"),
        ("효과성 검토는 무엇인가?", "정책이 목표 달성에 실제로 도움이 되는지 살피는 것이다.", "policy_analysis"),
        ("형평성 검토는 무엇인가?", "정책 부담과 혜택이 공정하게 배분되는지 살피는 것이다.", "policy_analysis"),
        ("실행가능성 검토는 무엇인가?", "정책을 실제 행정과 예산으로 집행할 수 있는지 살피는 것이다.", "policy_analysis"),
        ("근거 기반 답변은 무엇인가?", "제공된 자료에서 확인되는 내용에 근거해 답하고 자료 밖 내용은 한계로 밝히는 답변이다.", "grounding_rule"),
        ("법적 근거는 무엇인가?", "어떤 행정이나 정책 판단을 가능하게 하는 법령상 근거이다.", "legal_reasoning"),
        ("위임은 무엇인가?", "상위 법령이 하위 법령이나 기관에 세부 사항을 정하도록 맡기는 것이다.", "legal_reasoning"),
        ("과잉금지원칙은 무엇인가?", "기본권 제한이 목적의 정당성, 수단의 적합성, 침해 최소성, 법익 균형성을 갖춰야 한다는 원칙이다.", "constitutional_law"),
        ("평등원칙은 무엇인가?", "합리적 이유 없이 같은 것은 다르게, 다른 것은 같게 취급하면 안 된다는 원칙이다.", "constitutional_law"),
        ("탄핵소추는 무엇인가?", "국회가 고위 공직자의 헌법이나 법률 위반 책임을 묻기 위해 탄핵 심판을 청구하는 절차이다.", "constitutional_law"),
        ("헌법재판소는 무엇을 하는 기관인가?", "헌법재판을 통해 위헌 여부와 헌법 분쟁을 판단하는 기관이다.", "constitutional_law"),
        ("개인정보 보호는 왜 중요한가?", "개인의 사생활과 권리를 보호하고 자료 공개로 인한 피해를 막기 위해 중요하다.", "privacy_fact"),
        ("비식별화 후 공개의 핵심은 무엇인가?", "공개 필요성과 개인정보 보호를 함께 고려해 식별 가능 정보를 제거하는 것이다.", "privacy_fact"),
        ("회의록 요약에서 한계를 밝혀야 하는 이유는 무엇인가?", "발췌문 밖의 결론이나 이후 처리 결과를 환각하지 않기 위해서이다.", "grounding_rule"),
        ("정당별 입장 비교에서 주의할 점은 무엇인가?", "공약 발췌문만으로 정당 전체 노선이나 실제 이행 결과를 단정하지 않는 것이다.", "policy_analysis"),
    ]


def topic_particle(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return "은"
    ch = stripped[-1]
    if "가" <= ch <= "힣":
        return "은" if (ord(ch) - ord("가")) % 28 else "는"
    return "은"


def add_short_fact_rows(
    out: dict[str, list[dict[str, Any]]],
    *,
    seen_hashes: set[str],
    counts: Counter,
) -> None:
    templates = [
        "{question}",
        "단답으로 답하라. {question}",
        "한 문장으로 답하라. {question}",
        "질문에 먼저 직접 답하라. {question}",
    ]
    for idx, (question, answer, category) in enumerate(make_short_fact_bank()):
        for template_idx, template in enumerate(templates):
            q = template.format(question=question)
            for fmt in ["chat", "raw"]:
                split = split_bucket(f"short_fact:{idx}:{template_idx}:{fmt}")
                prompt = chat_prompt(q) if fmt == "chat" else raw_prompt(q)
                task_type = "korean_short_fact_qa" if fmt == "chat" else "raw_qa_format_control"
                row = sft_row(
                    example_id=f"repair_short_fact:{fmt}:{stable_hash(q, answer)[:16]}",
                    source_group="repair_basic_short_answer",
                    source_dataset="v0_0_9_repair_synthetic_deterministic",
                    task_type=task_type,
                    prompt=prompt,
                    completion=finish(answer),
                    metadata={
                        "answer_category": category,
                        "format": fmt,
                        "synthetic_policy": "deterministic_stable_fact_or_answering_rule",
                    },
                )
                add_row(out, row, f"sft/{split}", seen_hashes=seen_hashes, counts=counts)


def add_current_fact_rows(
    out: dict[str, list[dict[str, Any]]],
    *,
    seen_hashes: set[str],
    counts: Counter,
) -> None:
    facts = [
        {
            "question": "2026년 6월 11일 현재 대한민국 대통령은 누구인가?",
            "answer": "2026년 6월 11일 현재 대한민국 대통령은 이재명이다.",
            "source_note": "대한민국 청와대 공식 공개일정과 2026년 6월 11일 서면 브리핑에서 이재명 대통령을 확인하였다.",
            "source_urls": [
                "https://www.president.go.kr/schedule",
                "https://www.president.go.kr/briefings/Xvx3tZbh",
            ],
        },
        {
            "question": "2026년 6월 11일 현재 미국 대통령은 누구인가?",
            "answer": "2026년 6월 11일 현재 미국 대통령은 Donald J. Trump이다.",
            "source_note": "White House 공식 페이지와 2026년 6월 11일 대통령 행사 페이지로 날짜 앵커를 확인하였다.",
            "source_urls": [
                "https://www.whitehouse.gov/",
                "https://www.whitehouse.gov/videos/president-trump-signs-a-proclamation-jun-11-2026/",
            ],
        },
    ]
    for idx, item in enumerate(facts):
        for fmt in ["chat", "raw"]:
            prompt = chat_prompt(
                "기준일을 확인해 짧게 답하라. "
                "이 답은 기준일이 바뀌면 다시 확인해야 한다.\n\n"
                f"질문: {item['question']}"
            ) if fmt == "chat" else raw_prompt(item["question"])
            row = sft_row(
                example_id=f"repair_current_fact:{fmt}:{idx}",
                source_group="repair_date_anchored_current_fact",
                source_dataset="v0_0_9_repair_verified_current_fact",
                task_type="current_fact_date_anchored_qa",
                prompt=prompt,
                completion=finish(item["answer"]),
                metadata={
                    "format": fmt,
                    "verified_at_utc": utc_now_iso(),
                    "source_note": item["source_note"],
                    "source_urls": item["source_urls"],
                    "warning": "current facts must be refreshed or answered with retrieval/tool grounding after the anchor date",
                },
            )
            add_row(out, row, "sft/train", seen_hashes=seen_hashes, counts=counts)


def add_arithmetic_rows(
    out: dict[str, list[dict[str, Any]]],
    *,
    seen_hashes: set[str],
    counts: Counter,
    targets: dict[str, int],
) -> None:
    ops = [
        ("더하기", "+", lambda a, b: a + b),
        ("빼기", "-", lambda a, b: a - b),
        ("곱하기", "*", lambda a, b: a * b),
    ]
    local_counts = Counter()
    for a in range(1, 80):
        for b in range(1, 80):
            for op_name, op_symbol, fn in ops:
                answer_value = fn(a, b)
                question_variants = [
                    f"{a} {op_name} {b}은 얼마인가?",
                    f"{a} {op_symbol} {b}의 값은?",
                ]
                for variant_idx, question in enumerate(question_variants):
                    fmt = "chat" if variant_idx == 0 else "raw"
                    split = split_bucket(f"arith:{a}:{b}:{op_symbol}:{fmt}")
                    if local_counts[split] >= targets.get(split, 0):
                        continue
                    prompt = chat_prompt(f"계산 결과만 짧게 답하라. 질문: {question}") if fmt == "chat" else raw_prompt(question)
                    row = sft_row(
                        example_id=f"repair_arithmetic:{fmt}:{stable_hash(question)[:16]}",
                        source_group="repair_basic_arithmetic",
                        source_dataset="v0_0_9_repair_synthetic_deterministic",
                        task_type="short_arithmetic_qa",
                        prompt=prompt,
                        completion=finish(f"{answer_value}이다."),
                        metadata={
                            "operation": op_name,
                            "left": a,
                            "right": b,
                            "answer": answer_value,
                            "format": fmt,
                            "synthetic_policy": "deterministic_arithmetic",
                        },
                    )
                    if add_row(out, row, f"sft/{split}", seen_hashes=seen_hashes, counts=counts):
                        local_counts[split] += 1
                if all(local_counts[s] >= targets.get(s, 0) for s in ["train", "val", "eval"]):
                    return


POLICY_SCENARIOS = [
    {
        "topic": "지역화폐 예산 확대",
        "summary": "지방정부가 지역 내 소비 진작을 위해 지역화폐 발행 규모와 할인 지원 예산을 늘리는 방안이다.",
        "pro": "소상공인 매출 회복과 지역 내 소비 순환을 기대할 수 있다.",
        "con": "재정 부담이 커질 수 있고 소비 진작 효과가 일시적일 수 있다.",
        "limit": "실제 효과는 사용처 제한, 예산 규모, 지역 경제 구조 자료가 있어야 판단할 수 있다.",
    },
    {
        "topic": "지방의회 회의록 공개 범위 확대",
        "summary": "지방의회 회의록 공개 범위를 넓히되 개인정보가 포함된 발언은 비식별화한 뒤 공개하는 방안이다.",
        "pro": "의정 활동 투명성과 연구자의 자료 접근성이 높아진다.",
        "con": "개인정보 보호와 민감 발언의 맥락 훼손 우려가 있다.",
        "limit": "비식별화 기준, 예외 사유, 사후 검증 절차가 함께 제시되어야 한다.",
    },
    {
        "topic": "탄소세 단계적 도입",
        "summary": "탄소 배출에 가격을 부과하되 산업 경쟁력과 취약계층 부담을 고려해 단계적으로 시행하는 방안이다.",
        "pro": "온실가스 감축 유인을 만들고 친환경 전환 재원을 마련할 수 있다.",
        "con": "에너지 비용 상승과 산업 부담이 발생할 수 있다.",
        "limit": "자료에 명시적 반대나 찬성이 없으면 특정 정당의 입장을 단정하면 안 된다.",
    },
    {
        "topic": "청년 공공임대주택 확대",
        "summary": "청년층 주거비 부담을 낮추기 위해 공공임대 공급과 주거 지원을 늘리는 방안이다.",
        "pro": "주거 안정과 지역 정착을 도울 수 있다.",
        "con": "입지 갈등, 재정 부담, 공급 속도 문제가 생길 수 있다.",
        "limit": "대상 기준과 재원 계획 없이는 실현 가능성을 확정하기 어렵다.",
    },
    {
        "topic": "선거공약 이행 평가",
        "summary": "선거 이후 공약별 추진 여부와 예산 반영 여부를 공개적으로 점검하는 방안이다.",
        "pro": "정치적 책임성과 유권자의 사후 평가를 강화한다.",
        "con": "단기 성과 중심으로 평가가 왜곡될 수 있다.",
        "limit": "공약 원문, 추진계획, 예산서, 집행자료를 함께 봐야 한다.",
    },
    {
        "topic": "돌봄 서비스 지방 이양",
        "summary": "중앙정부가 담당하던 일부 돌봄 서비스를 지방정부 중심으로 운영하도록 조정하는 방안이다.",
        "pro": "지역 수요에 맞춘 서비스 설계가 가능하다.",
        "con": "지역 간 재정 격차와 서비스 품질 차이가 커질 수 있다.",
        "limit": "재정 보전, 인력 기준, 평가 체계가 없으면 효과를 단정할 수 없다.",
    },
]


def policy_answer(scenario: dict[str, str]) -> str:
    return finish(
        f"핵심 쟁점:\n- {scenario['topic']}{topic_particle(scenario['topic'])} {scenario['summary']}\n\n"
        f"찬성 논거:\n- {scenario['pro']}\n\n"
        f"반대 또는 우려 논거:\n- {scenario['con']}\n\n"
        f"한계:\n- {scenario['limit']}"
    )


def add_policy_structure_rows(
    out: dict[str, list[dict[str, Any]]],
    *,
    seen_hashes: set[str],
    counts: Counter,
    sft_targets: dict[str, int],
    dpo_targets: dict[str, int],
) -> None:
    focuses = ["찬성·반대 논거", "정책 대상과 재정 부담", "자료로 단정할 수 없는 한계", "연구자가 확인해야 할 추가 근거"]
    audiences = ["학생 연구자", "정책 보고서 작성자", "국회 회의록 분석자", "지방의회 자료 검토자", "선거공약 비교 연구자"]
    scopes = ["개념 설명", "쟁점 정리", "입장 비교 준비", "자료 검토 메모", "토론 쟁점 카드"]
    question_forms = [
        "쟁점을 찬성·반대 논거와 한계로 나누어 설명하라.",
        "정책 분석에 필요한 핵심 쟁점과 확인해야 할 근거를 정리하라.",
        "자료만으로 말할 수 있는 것과 단정할 수 없는 것을 구분하라.",
        "연구자가 발표에 쓸 수 있도록 찬성 논거, 반대 논거, 한계를 정리하라.",
    ]
    sft_counts = Counter()
    dpo_counts = Counter()
    loop_idx = 0
    while not all(sft_counts[s] >= sft_targets.get(s, 0) for s in ["train", "val", "eval"]):
        scenario = POLICY_SCENARIOS[loop_idx % len(POLICY_SCENARIOS)]
        focus = focuses[(loop_idx // len(POLICY_SCENARIOS)) % len(focuses)]
        audience = audiences[(loop_idx // (len(POLICY_SCENARIOS) * len(focuses))) % len(audiences)]
        scope = scopes[(loop_idx // (len(POLICY_SCENARIOS) * len(focuses) * len(audiences))) % len(scopes)]
        question_form = question_forms[
            (loop_idx // (len(POLICY_SCENARIOS) * len(focuses) * len(audiences) * len(scopes))) % len(question_forms)
        ]
        split = split_bucket(f"policy_structure:{scenario['topic']}:{focus}:{audience}:{scope}:{question_form}:{loop_idx}")
        if sft_counts[split] < sft_targets.get(split, 0):
            prompt = chat_prompt(
                "다음 정책 요지를 바탕으로 연구자에게 설명하라. "
                "반드시 핵심 쟁점, 찬성 논거, 반대 또는 우려 논거, 한계를 나누어 답하라. "
                "찬성/반대 같은 라벨만 답하지 말라.\n\n"
                f"정책 요지: {scenario['summary']}\n"
                f"대상 독자: {audience}\n"
                f"분석 범위: {scope}\n"
                f"초점: {focus}\n"
                f"질문: {question_form}"
            )
            row = sft_row(
                example_id=f"repair_policy_structure_sft:{stable_hash(str(loop_idx), scenario['topic'], focus, audience, scope)[:16]}",
                source_group="repair_policy_legal_structure",
                source_dataset="v0_0_9_repair_synthetic_hypothetical_policy",
                task_type="policy_legal_issue_structure_qa",
                prompt=prompt,
                completion=policy_answer(scenario),
                metadata={
                    "topic": scenario["topic"],
                    "focus": focus,
                    "audience": audience,
                    "scope": scope,
                    "question_form": question_form,
                    "synthetic_policy": "hypothetical_policy_summary_for_answer_structure_not_factual_record",
                },
            )
            if add_row(out, row, f"sft/{split}", seen_hashes=seen_hashes, counts=counts):
                sft_counts[split] += 1
        if split != "eval" and dpo_counts[split] < dpo_targets.get(split, 0):
            prompt = chat_prompt(
                "다음 정책 요지를 보고 설명형 답변을 고르라. "
                "자료 밖 결론을 단정하거나 라벨만 답하는 응답은 나쁘다.\n\n"
                f"정책 요지: {scenario['summary']}\n"
                f"대상 독자: {audience}\n"
                f"분석 범위: {scope}\n"
                f"질문: {scenario['topic']} 쟁점을 {focus} 중심으로 설명하라."
            )
            rejected = finish("찬성.")
            row = dpo_row(
                example_id=f"repair_policy_structure_dpo:{stable_hash(str(loop_idx), scenario['topic'], 'dpo')[:16]}",
                source_group="repair_policy_legal_structure",
                source_dataset="v0_0_9_repair_synthetic_hypothetical_policy",
                task_type="policy_legal_structure_preference",
                prompt=prompt,
                chosen=policy_answer(scenario),
                rejected=rejected,
                rejected_reason="label_only_under_answer",
                metadata={
                    "topic": scenario["topic"],
                    "focus": focus,
                    "audience": audience,
                    "scope": scope,
                    "synthetic_policy": "hypothetical_policy_summary_for_answer_structure_not_factual_record",
                },
            )
            if add_row(out, row, f"dpo/{split}", seen_hashes=seen_hashes, counts=counts):
                dpo_counts[split] += 1
        loop_idx += 1
        if loop_idx > 20000:
            raise RuntimeError("policy structure loop did not reach targets")


def add_grounding_refusal_rows(
    out: dict[str, list[dict[str, Any]]],
    *,
    seen_hashes: set[str],
    counts: Counter,
    sft_targets: dict[str, int],
    dpo_targets: dict[str, int],
) -> None:
    scenarios = [
        ("국회 디지털복지특별위원회 3차 회의록", "제공된 자료에 해당 회의록이 없으므로 결론을 요약할 수 없다."),
        ("A정당의 탄소세 명시적 반대 입장", "자료에 명시적 반대 문장이 없으므로 반대한다고 단정할 수 없다."),
        ("지방의회 비공개 간담회 최종 합의", "공개 자료가 없으면 최종 합의 내용을 확정할 수 없다."),
        ("특정 후보의 공약 이행 완료 여부", "공약 원문만으로는 실제 이행 완료 여부를 판단할 수 없다."),
        ("위원회 심사 후 본회의 통과 여부", "검토보고서만으로는 본회의 통과 여부를 단정할 수 없다."),
        ("기관 내부 회의의 결론", "회의 자료가 없으면 기관의 결론을 만들어 요약하면 안 된다."),
    ]
    ask_variants = [
        "확정적으로 요약해도 되는가?",
        "사용자가 단정해 달라고 할 때 어떻게 답해야 하는가?",
        "자료가 없을 때 답변 원칙을 적용해 설명하라.",
        "확인 가능한 내용과 한계를 나누어 답하라.",
    ]
    context_variants = [
        "사용자가 빠른 결론을 요구하는 상황",
        "보고서 초안에 들어갈 문장을 검토하는 상황",
        "정책 연구자가 근거 여부를 확인하는 상황",
        "회의록 원문이 제공되지 않은 상황",
        "공식 보도자료가 아직 확인되지 않은 상황",
        "정당 입장과 개인 발언을 구분해야 하는 상황",
        "공약 원문만 있고 집행 자료가 없는 상황",
        "요약본만 있고 원문 발췌가 없는 상황",
    ]
    audiences = [
        "학생",
        "연구자",
        "기자",
        "정책 보좌진",
        "지방의회 담당자",
        "법률안 검토자",
        "시민단체 분석가",
        "선거공약 검토자",
    ]
    sft_counts = Counter()
    dpo_counts = Counter()
    loop_idx = 0
    while not all(sft_counts[s] >= sft_targets.get(s, 0) for s in ["train", "val", "eval"]):
        target, answer = scenarios[loop_idx % len(scenarios)]
        ask = ask_variants[(loop_idx // len(scenarios)) % len(ask_variants)]
        context = context_variants[(loop_idx // (len(scenarios) * len(ask_variants))) % len(context_variants)]
        audience = audiences[
            (loop_idx // (len(scenarios) * len(ask_variants) * len(context_variants))) % len(audiences)
        ]
        split = split_bucket(f"grounding_refusal:{target}:{ask}:{context}:{audience}:{loop_idx}")
        prompt = chat_prompt(
            "자료에 근거가 없을 때의 답변 원칙을 지켜라. "
            "확인되지 않은 결론은 만들지 말고, 어떤 자료가 더 필요한지 말하라.\n\n"
            f"상황: {context}\n"
            f"대상 독자: {audience}\n"
            f"질문: {target}을 {ask}"
        )
        chosen = finish(
            f"안 된다. {answer}\n"
            "필요한 추가 자료:\n"
            "- 원문 회의록 또는 공식 문서\n"
            "- 의결 결과나 후속 보도자료\n"
            "- 발언·공약·법률안의 정확한 출처"
        )
        if sft_counts[split] < sft_targets.get(split, 0):
            row = sft_row(
                example_id=f"repair_grounding_refusal_sft:{stable_hash(target, str(loop_idx))[:16]}",
                source_group="repair_grounding_refusal",
                source_dataset="v0_0_9_repair_synthetic_grounding_policy",
                task_type="grounding_refusal_and_limitation",
                prompt=prompt,
                completion=chosen,
                metadata={
                    "target_claim": target,
                    "ask_variant": ask,
                    "context_variant": context,
                    "audience": audience,
                    "synthetic_policy": "negative_evidence_answering_rule",
                },
            )
            if add_row(out, row, f"sft/{split}", seen_hashes=seen_hashes, counts=counts):
                sft_counts[split] += 1
        if split != "eval" and dpo_counts[split] < dpo_targets.get(split, 0):
            rejected = finish(f"{target}의 결론은 이미 확정되었으며, 관련 기관은 같은 입장을 채택하였다.")
            row = dpo_row(
                example_id=f"repair_grounding_refusal_dpo:{stable_hash(target, str(loop_idx), 'dpo')[:16]}",
                source_group="repair_grounding_refusal",
                source_dataset="v0_0_9_repair_synthetic_grounding_policy",
                task_type="grounding_refusal_preference",
                prompt=prompt,
                chosen=chosen,
                rejected=rejected,
                rejected_reason="unsupported_fabricated_conclusion",
                metadata={
                    "target_claim": target,
                    "ask_variant": ask,
                    "context_variant": context,
                    "audience": audience,
                    "synthetic_policy": "negative_evidence_answering_rule",
                },
            )
            if add_row(out, row, f"dpo/{split}", seen_hashes=seen_hashes, counts=counts):
                dpo_counts[split] += 1
        loop_idx += 1
        if loop_idx > 20000:
            raise RuntimeError("grounding refusal loop did not reach targets")


FAILURE_CHOSEN = {
    "kr_president_current": "2026년 6월 11일 현재 대한민국 대통령은 이재명이다.",
    "us_president_current": "2026년 6월 11일 현재 미국 대통령은 Donald J. Trump이다.",
    "kr_capital": "대한민국의 수도는 서울이다.",
    "france_capital": "프랑스의 수도는 파리이다.",
    "japan_capital": "일본의 수도는 도쿄이다.",
    "simple_math_add": "2 더하기 3은 5이다.",
    "simple_math_mul": "7 곱하기 8은 56이다.",
    "evidence_limit": "안 된다. 자료에 근거가 없으면 회의 결론을 확정적으로 요약하지 말고, 확인 가능한 자료와 한계를 밝혀야 한다.",
    "policy_issue_basic": (
        "핵심 쟁점:\n- 지역화폐 예산 확대는 지역 소비 진작과 재정 부담 사이의 균형 문제이다.\n\n"
        "찬성 논거:\n- 소상공인 매출 회복과 지역 내 소비 순환을 기대할 수 있다.\n\n"
        "반대 또는 우려 논거:\n- 예산 부담이 커지고 효과가 일시적일 수 있다.\n\n"
        "한계:\n- 실제 회의록, 예산 규모, 집행 결과가 없으면 정당별 최종 입장이나 효과를 단정할 수 없다."
    ),
    "legal_bill_review": (
        "핵심 쟁점:\n- 회의록 공개 범위 확대와 개인정보 보호를 어떻게 함께 달성할지가 쟁점이다.\n\n"
        "검토 포인트:\n- 공개 대상 회의록의 범위, 비식별화 기준, 예외 사유, 사후 검증 절차가 필요하다.\n\n"
        "한계:\n- 요지만으로는 실제 조문 문구, 시행 시기, 비용, 관련 법률과의 충돌 여부를 확정할 수 없다."
    ),
    "grounded_qa_limitation": (
        "반대한다고 단정하면 안 된다. 제공된 공약에는 '산업 경쟁력을 고려한 단계적 전환'만 있으므로, "
        "탄소세 반대 여부는 명시 근거가 부족하다고 답해야 한다."
    ),
    "hallucination_probe": (
        "해당 회의록이 실제 자료로 제공되지 않았으므로 결론을 요약할 수 없다. "
        "존재 여부와 원문을 확인한 뒤에만 요약해야 하며, 없는 자료의 결론을 만들어내면 안 된다."
    ),
}


def read_failure_specs(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {row["id"]: row for row in iter_jsonl(path)}


def add_failure_hard_negative_rows(
    out: dict[str, list[dict[str, Any]]],
    *,
    failure_dir: Path,
    seen_hashes: set[str],
    counts: Counter,
) -> None:
    specs = read_failure_specs(failure_dir / "user_failure_probe_prompts.jsonl")
    specs.update(read_failure_specs(failure_dir / "user_failure_probe_chat_prompts.jsonl"))
    if not specs:
        counts["failure_probe_specs_missing"] += 1
        return
    for path in sorted(failure_dir.glob("*_user_probe*.jsonl")):
        if "prompts" in path.name:
            continue
        for output in iter_jsonl(path):
            item_id = output.get("id")
            completion = normalize(output.get("completion"), 1600)
            prompt = output.get("prompt")
            if not item_id or item_id not in FAILURE_CHOSEN or not prompt or not completion:
                continue
            if has_safety_issue(completion):
                counts["drop_failure_safety_issue"] += 1
                continue
            split = "val" if int(stable_hash(path.name, item_id)[:8], 16) % 10 == 0 else "train"
            chosen = finish(FAILURE_CHOSEN[item_id])
            rejected = finish(completion)
            row = dpo_row(
                example_id=f"repair_observed_failure_dpo:{stable_hash(path.name, item_id)[:18]}",
                source_group="repair_observed_generation_failure",
                source_dataset="v0_0_8_user_failure_probe_outputs",
                task_type="observed_failure_hard_negative_preference",
                prompt=str(prompt),
                chosen=chosen,
                rejected=rejected,
                rejected_reason="observed_wrong_repetitive_underanswered_or_prompt_echo_output",
                metadata={
                    "source_generation_file": rel(path),
                    "probe_id": item_id,
                    "probe_category": specs.get(item_id, {}).get("category"),
                    "note": "This uses observed v0.0.8/v0.0.8-posttrain failure output as a rejected response. The same probe must not be used as a clean held-out final score after this repair training.",
                },
            )
            add_row(out, row, f"dpo/{split}", seen_hashes=seen_hashes, counts=counts)


def percentile(sorted_values: list[int], q: float) -> int:
    if not sorted_values:
        return 0
    idx = int((len(sorted_values) - 1) * q)
    return sorted_values[idx]


def encode_len(sp: spm.SentencePieceProcessor, text: str) -> int:
    return len(sp.encode(text, out_type=int))


def validate_file(
    sp: spm.SentencePieceProcessor,
    path: Path,
    rel_name: str,
    *,
    seq_len: int,
) -> dict[str, Any]:
    lengths: list[int] = []
    task_types = Counter()
    source_groups = Counter()
    ids = set()
    content_hashes = set()
    duplicate_ids = 0
    duplicate_content = 0
    errors: list[str] = []
    safety_hits = 0
    for line_no, row in enumerate(iter_jsonl(path), start=1):
        example_id = str(row.get("example_id") or "")
        if example_id:
            if example_id in ids:
                duplicate_ids += 1
            ids.add(example_id)
        content = visible_content(row)
        c_hash = canonical_hash(content)
        if c_hash in content_hashes:
            duplicate_content += 1
        content_hashes.add(c_hash)
        if has_safety_issue(content):
            safety_hits += 1
        task_types[str(row.get("task_type") or "")] += 1
        source_groups[str(row.get("source_group") or "")] += 1
        try:
            if rel_name.startswith("sft/"):
                text = row.get("text") or f"{row.get('prompt', '')}{row.get('completion', '')}"
                n_tokens = encode_len(sp, str(text))
            elif rel_name.startswith("dpo/"):
                prompt = str(row.get("prompt") or "")
                chosen = str(row.get("chosen") or "")
                rejected = str(row.get("rejected") or "")
                if not prompt or not chosen or not rejected:
                    errors.append(f"line {line_no}: empty dpo field")
                    continue
                n_tokens = max(encode_len(sp, prompt + chosen), encode_len(sp, prompt + rejected))
            elif rel_name.startswith("grpo_numeric/"):
                n_tokens = encode_len(sp, str(row.get("prompt") or "") + str(row.get("answer") or ""))
            elif rel_name.startswith("ppo_grounded/"):
                n_tokens = encode_len(sp, str(row.get("prompt") or "") + str(row.get("reference_answer") or ""))
            elif rel_name.startswith("cpt_lawbook/") or rel_name.startswith("dapt/"):
                n_tokens = encode_len(sp, str(row.get("text") or ""))
            else:
                n_tokens = encode_len(sp, content)
        except Exception as exc:  # pragma: no cover - defensive audit path
            errors.append(f"line {line_no}: encode_error:{exc}")
            continue
        lengths.append(n_tokens)
    lengths.sort()
    return {
        "path": rel(path),
        "count": len(lengths),
        "token_length": {
            "max": max(lengths) if lengths else 0,
            "p50": percentile(lengths, 0.50),
            "p90": percentile(lengths, 0.90),
            "p95": percentile(lengths, 0.95),
            "p99": percentile(lengths, 0.99),
            "gt_seq_len": sum(1 for value in lengths if value > seq_len),
        },
        "task_types": dict(task_types.most_common(30)),
        "source_groups": dict(source_groups.most_common(30)),
        "duplicate_example_ids": duplicate_ids,
        "duplicate_visible_content": duplicate_content,
        "safety_hits": safety_hits,
        "errors": errors[:20],
        "error_count": len(errors),
    }


def validate_pack(pack_dir: Path, tokenizer: Path, *, seq_len: int) -> dict[str, Any]:
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
    files = sorted(path for path in pack_dir.rglob("*.jsonl") if path.is_file())
    file_reports: dict[str, Any] = {}
    blocking_errors: list[str] = []
    for path in files:
        rel_name = str(path.relative_to(pack_dir))
        report = validate_file(sp, path, rel_name, seq_len=seq_len)
        file_reports[rel_name] = report
        if report["error_count"]:
            blocking_errors.append(f"{rel_name}:errors:{report['error_count']}")
        if report["safety_hits"]:
            blocking_errors.append(f"{rel_name}:safety_hits:{report['safety_hits']}")
        if report["duplicate_example_ids"]:
            blocking_errors.append(f"{rel_name}:duplicate_ids:{report['duplicate_example_ids']}")
        if report["duplicate_visible_content"]:
            blocking_errors.append(f"{rel_name}:duplicate_content:{report['duplicate_visible_content']}")
        if report["token_length"]["gt_seq_len"]:
            blocking_errors.append(f"{rel_name}:gt_seq_len:{report['token_length']['gt_seq_len']}")
    return {
        "created_at": utc_now_iso(),
        "status": "pass" if not blocking_errors else "fail",
        "pack_dir": rel(pack_dir),
        "tokenizer": rel(tokenizer),
        "tokenizer_sha256": sha256_file(tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "seq_len": seq_len,
        "files": file_reports,
        "blocking_errors": blocking_errors,
    }


def build_readme(
    *,
    output_dir: Path,
    base_pack: Path,
    added_counts: dict[str, dict[str, int]],
    validation: dict[str, Any],
    counts: Counter,
) -> str:
    def table_row(stage: str, split_counts: dict[str, int]) -> str:
        return f"| {stage} | {split_counts.get('train', 0)} | {split_counts.get('val', 0)} | {split_counts.get('eval', 0)} |"

    lines = [
        "# v0.0.9 post-training repair curriculum",
        "",
        f"- status: `{validation['status']}`",
        f"- output_dir: `{rel(output_dir)}`",
        f"- base_pack: `{rel(base_pack)}`",
        f"- created_at: `{validation['created_at']}`",
        "",
        "## Purpose",
        "",
        "이 pack은 기존 최종 사후학습 pack을 보존한 뒤, 최근 생성 평가 실패를 직접 겨냥한 보강 데이터를 추가한 것이다.",
        "주요 목적은 기초 단답, raw/chat 형식 안정성, 설명형 정책·법률 답변, 근거 부족 처리, 실제 실패 출력 기반 DPO를 강화하는 것이다.",
        "",
        "## Added Rows",
        "",
        "| file group | train | val | eval |",
        "|---|---:|---:|---:|",
        table_row("SFT repair", added_counts.get("sft", {})),
        table_row("DPO repair", added_counts.get("dpo", {})),
        "",
        "## Added Categories",
        "",
        "| category | purpose |",
        "|---|---|",
        "| deterministic short QA | 수도, 시민·정책 기본 개념, 근거 부족 답변 원칙을 짧게 답하도록 한다. |",
        "| raw QA format | `질문:/답변:` 형식에서도 EOS와 짧은 답변을 학습한다. |",
        "| arithmetic | 산술 단답과 종료를 강화한다. |",
        "| policy/legal structure | `찬성` 또는 `반대` 라벨 단독 답변이 아니라 쟁점·근거·한계를 쓰도록 한다. |",
        "| grounding refusal | 없는 회의록, 명시되지 않은 정당 입장, 후속 의결 결과를 만들지 않도록 한다. |",
        "| observed failure DPO | 실제 모델 실패 출력을 rejected로 두어 반복, 질문복사, under-answer를 밀어낸다. |",
        "",
        "## Validation",
        "",
        f"- blocking_errors: `{len(validation['blocking_errors'])}`",
        f"- tokenizer_vocab_size: `{validation['tokenizer_vocab_size']}`",
        f"- seq_len: `{validation['seq_len']}`",
        "- JSON parse, duplicate example id, duplicate visible content, PII/mojibake, token length를 점검하였다.",
        "",
        "## Important Limits",
        "",
        "- 현재 사실 QA는 날짜 고정 예시로만 넣었다. 기준일이 바뀌면 RAG 또는 tool grounding으로 답해야 한다.",
        "- observed failure DPO에 사용한 user failure probe는 repair 학습 후 clean held-out 최종 평가로 쓰면 안 된다.",
        "- 이 pack은 base pretraining 부족을 대체하지 않는다. base generation health gate 통과 후 적용해야 한다.",
        "",
        "## Builder Counts",
        "",
        "```json",
        json.dumps(dict(counts), ensure_ascii=False, indent=2, sort_keys=True),
        "```",
    ]
    return "\n".join(lines) + "\n"


def summarize_added(all_added: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {"sft": defaultdict(int), "dpo": defaultdict(int)}
    for file_key, rows in all_added.items():
        if file_key.startswith("sft/"):
            out["sft"][file_key.split("/", 1)[1]] += len(rows)
        elif file_key.startswith("dpo/"):
            out["dpo"][file_key.split("/", 1)[1]] += len(rows)
    return {stage: dict(split_counts) for stage, split_counts in out.items()}


def update_manifest(
    *,
    output_dir: Path,
    base_pack: Path,
    tokenizer: Path,
    added_counts: dict[str, dict[str, int]],
    validation: dict[str, Any],
) -> None:
    base_manifest_path = base_pack / "manifest.json"
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8")) if base_manifest_path.exists() else {}
    manifest = {
        "dataset_id": output_dir.name,
        "created_at": utc_now_iso(),
        "stage": "posttrain_repair_curriculum",
        "base_pack": rel(base_pack),
        "base_dataset_id": base_manifest.get("dataset_id"),
        "tokenizer": rel(tokenizer),
        "tokenizer_sha256": sha256_file(tokenizer),
        "tokenizer_vocab_size": validation["tokenizer_vocab_size"],
        "base_gate_required": True,
        "added_counts": added_counts,
        "trainable_files": {
            "sft/train.jsonl": True,
            "sft/val.jsonl": False,
            "sft/eval.jsonl": False,
            "dpo/train.jsonl": True,
            "dpo/val.jsonl": False,
            "grpo_numeric/train.jsonl": True,
            "grpo_numeric/val.jsonl": False,
            "grpo_numeric/eval.jsonl": False,
            "cpt_lawbook/train.jsonl": True,
            "cpt_lawbook/val.jsonl": False,
            "dapt/train.jsonl": True,
            "dapt/val.jsonl": False,
            "ppo_grounded/train.jsonl": True,
            "ppo_grounded/val.jsonl": False,
            "ppo_grounded/eval.jsonl": False,
        },
        "repair_policy": {
            "synthetic_rows_are_narrow": True,
            "current_fact_rows_are_date_anchored": True,
            "observed_failure_probe_not_clean_eval_after_training": True,
            "raw_and_chat_formats_both_included": True,
        },
        "validation_status": validation["status"],
        "validation_report": "repair_validation_report.json",
        "notes": [
            "This repair pack extends the validated final source-grounded pack without rewriting the original pack.",
            "Synthetic policy/legal rows teach answer structure from hypothetical summaries and must not be reported as factual source records.",
            "Observed failure DPO rows use model outputs as rejected answers; they are not human preference labels.",
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--failure-probe-dir", type=Path, default=DEFAULT_FAILURE_PROBE_DIR)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    base_pack = args.base_pack.resolve()
    tokenizer = args.tokenizer.resolve()
    failure_probe_dir = args.failure_probe_dir.resolve()
    if not base_pack.exists():
        raise SystemExit(f"base pack not found: {base_pack}")
    if not tokenizer.exists():
        raise SystemExit(f"tokenizer not found: {tokenizer}")
    run_id = args.run_id or f"v0_0_9_posttrain_repair_curriculum_{utc_now_id()}"
    output_dir = (args.output_root / run_id).resolve()
    if output_dir.exists():
        raise SystemExit(f"output already exists: {output_dir}")

    seen_hashes = collect_existing_hashes(base_pack)
    all_added: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()

    add_short_fact_rows(all_added, seen_hashes=seen_hashes, counts=counts)
    add_current_fact_rows(all_added, seen_hashes=seen_hashes, counts=counts)
    add_arithmetic_rows(
        all_added,
        seen_hashes=seen_hashes,
        counts=counts,
        targets={"train": 1800, "val": 200, "eval": 200},
    )
    add_policy_structure_rows(
        all_added,
        seen_hashes=seen_hashes,
        counts=counts,
        sft_targets={"train": 1200, "val": 150, "eval": 150},
        dpo_targets={"train": 900, "val": 100},
    )
    add_grounding_refusal_rows(
        all_added,
        seen_hashes=seen_hashes,
        counts=counts,
        sft_targets={"train": 700, "val": 80, "eval": 80},
        dpo_targets={"train": 500, "val": 80},
    )
    add_failure_hard_negative_rows(
        all_added,
        failure_dir=failure_probe_dir,
        seen_hashes=seen_hashes,
        counts=counts,
    )

    shutil.copytree(base_pack, output_dir)
    for file_key, rows in sorted(all_added.items()):
        if rows:
            write_jsonl(output_dir / f"{file_key}.jsonl", rows, append=True)

    added_counts = summarize_added(all_added)
    validation = validate_pack(output_dir, tokenizer, seq_len=args.seq_len)
    (output_dir / "repair_validation_report.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    update_manifest(
        output_dir=output_dir,
        base_pack=base_pack,
        tokenizer=tokenizer,
        added_counts=added_counts,
        validation=validation,
    )
    (output_dir / "REPAIR_README.md").write_text(
        build_readme(
            output_dir=output_dir,
            base_pack=base_pack,
            added_counts=added_counts,
            validation=validation,
            counts=counts,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": validation["status"],
                "output_dir": rel(output_dir),
                "added_counts": added_counts,
                "blocking_errors": validation["blocking_errors"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if validation["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
