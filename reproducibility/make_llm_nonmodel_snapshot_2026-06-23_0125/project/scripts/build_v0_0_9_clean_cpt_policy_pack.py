#!/usr/bin/env python3
"""Build a clean v0.0.9 post-training pack with synthetic policy CPT.

The previous repair pack contains a small ``dapt/`` election-policy raw bucket.
It is structurally a CPT bucket, but PDF/OCR noise makes it unsuitable for an
official run. This builder creates a new pack that:

- copies the validated non-dapt post-training JSONL files,
- drops the noisy raw ``dapt/`` bucket,
- adds a clean text-only ``cpt_policy_synthetic`` bucket,
- writes a new manifest and README so the official training inputs are clear.

Synthetic rows are not factual source records. They are short policy-analysis
style passages for continued pretraining on report tone, evidence limits, and
domain vocabulary.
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
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_BASE_PACK = (
    PROJECT
    / "data/05_datasets/posttrain/v0_0_9_posttrain_repair_curriculum_2026-06-12_074210"
)
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"
DEFAULT_TOKENIZER = (
    PROJECT / "data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model"
)

SPACE_RE = re.compile(r"\s+")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:01[016789]|0[2-9][0-9]?)[-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìîïðñòóôõöøùûüýþÿ]"
)
CJK_SUSPECT_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")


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
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()


def canonical_hash(text: str) -> str:
    return hashlib.sha256(SPACE_RE.sub("", text).encode("utf-8", errors="replace")).hexdigest()


def has_safety_issue(text: str) -> bool:
    return bool(
        "\ufffd" in text
        or EMAIL_RE.search(text)
        or RRN_RE.search(text)
        or PHONE_RE.search(text)
        or MOJIBAKE_RE.search(text)
    )


def cjk_suspicious(text: str) -> bool:
    n_cjk = len(CJK_SUSPECT_RE.findall(text))
    n_hangul = len(HANGUL_RE.findall(text))
    return n_cjk >= 20 and (n_hangul == 0 or n_cjk / max(1, n_hangul) > 0.3)


def has_batchim(text: str) -> bool:
    for ch in reversed(text.strip()):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            return (code - 0xAC00) % 28 != 0
    return False


def josa(text: str, with_batchim: str, without_batchim: str) -> str:
    return text + (with_batchim if has_batchim(text) else without_batchim)


def obj(text: str) -> str:
    return josa(text, "을", "를")


def subj(text: str) -> str:
    return josa(text, "이", "가")


def euro(text: str) -> str:
    stripped = text.strip()
    for ch in reversed(stripped):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            jong = (code - 0xAC00) % 28
            return stripped + ("로" if jong == 0 or jong == 8 else "으로")
    return stripped + "로"


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def visible_content(row: dict[str, Any]) -> str:
    parts = []
    for key in ["text", "prompt", "completion", "chosen", "rejected", "answer", "reference_answer"]:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value)
    return "\n".join(parts)


TOPICS = [
    ("지역화폐 예산 확대", "지역경제", "소상공인 매출 보전", "재정 지속성과 소비 대체 효과"),
    ("지방의회 회의록 공개 범위 확대", "의회·행정", "주민의 알 권리와 의정 감시", "개인정보 비식별화와 발언 위축"),
    ("청년 주거 지원", "주거·복지", "초기 주거비 부담 완화", "대상 선정 기준과 재원"),
    ("돌봄 인력 처우 개선", "복지·노동", "서비스 질과 인력 유지", "지방재정 부담과 전달체계"),
    ("탄소중립 전환 지원", "환경·산업", "산업 전환 비용 완화", "지원 대상과 성과 측정"),
    ("소상공인 디지털 전환", "경제·산업", "판로 확대와 행정 효율", "디지털 격차와 실효성"),
    ("공공의료 확충", "보건·복지", "지역 간 의료 접근성 개선", "인력 확보와 운영비"),
    ("교육 격차 완화", "교육·복지", "취약계층 학습 기회 보장", "성과 지표와 중복 사업"),
    ("재난 대응 예산 편성", "안전·행정", "예방 중심의 위험 관리", "상시 예산과 긴급 예산 구분"),
    ("지방소멸 대응", "균형발전", "생활 기반 유지와 인구 유입", "단기 행사성 사업 위험"),
]

DOC_TYPES = [
    "법률안 검토 메모",
    "정책 쟁점 정리",
    "공약 비교 초안",
    "회의록 분석 메모",
    "행정자료 검토 의견",
    "연구자용 요약문",
]

AUDIENCES = [
    "학생 연구자",
    "정책 자료 분석자",
    "지방의회 회의록을 읽는 연구자",
    "선거공약 비교 연구자",
    "법률안 검토보고서를 읽는 사용자",
]

EVIDENCE_FORMS = [
    "회의록의 발언 요지",
    "법률안 검토보고서의 검토 의견",
    "선거공약집의 정책 목표",
    "정당정책 자료의 추진 과제",
    "행정자료의 사업 설명",
    "표 수치와 단위가 함께 제시된 분석 자료",
    "조례안 제안 이유",
    "예산 설명자료의 재원 항목",
]

LIMITATION_FORMS = [
    "재원 규모가 빠져 있으면 집행 가능성은 판단하기 어렵다",
    "대상자 범위가 빠져 있으면 정책 효과를 일반화하기 어렵다",
    "반대 의견이 제시되지 않았다고 해서 반대가 없다고 볼 수는 없다",
    "발언자 한 명의 의견을 기관 전체의 결론으로 바꾸면 안 된다",
    "표본이나 기준일이 다르면 수치 비교를 다시 확인해야 한다",
    "법률 개정의 효과는 하위 법령과 집행 기준까지 보아야 한다",
    "공약 문구만으로 예산 확보 여부를 단정하기 어렵다",
    "회의록에 남은 발언과 실제 정책 결정은 구분해서 읽어야 한다",
]

QUESTION_CONTEXTS = [
    "사용자가 찬반 논거를 나누어 달라고 요청한 상황",
    "사용자가 정당별 입장 차이를 비교하려는 상황",
    "사용자가 법률안의 쟁점을 먼저 알고 싶어 하는 상황",
    "사용자가 표 수치의 차이와 단위를 확인하려는 상황",
    "사용자가 자료에 없는 결론을 물어보는 상황",
    "사용자가 회의록의 논의 흐름을 요약하려는 상황",
    "사용자가 공약의 실현 가능성을 묻는 상황",
    "사용자가 행정자료의 근거와 한계를 함께 묻는 상황",
]

CONNECTORS = [
    "먼저 확인할 부분은 자료가 실제로 말하는 범위이다.",
    "문서의 표현과 해석자의 판단을 나누어 읽어야 한다.",
    "정책 효과를 말할 때는 목적, 수단, 재원, 대상이 함께 확인되어야 한다.",
    "같은 표현이라도 공약집, 회의록, 검토보고서에서 맡는 역할은 다를 수 있다.",
    "표 수치가 함께 제시될 때는 값, 단위, 비교 기준을 먼저 맞추어야 한다.",
]


def make_policy_text(idx: int) -> dict[str, Any]:
    topic, field, pro, caution = TOPICS[idx % len(TOPICS)]
    doc_type = DOC_TYPES[(idx // len(TOPICS)) % len(DOC_TYPES)]
    audience = AUDIENCES[(idx // (len(TOPICS) * len(DOC_TYPES))) % len(AUDIENCES)]
    evidence_form = EVIDENCE_FORMS[(idx // 3) % len(EVIDENCE_FORMS)]
    limitation_form = LIMITATION_FORMS[(idx // 5) % len(LIMITATION_FORMS)]
    question_context = QUESTION_CONTEXTS[(idx // 7) % len(QUESTION_CONTEXTS)]
    connector = CONNECTORS[(idx // 11) % len(CONNECTORS)]
    variant = idx % 6

    if variant == 0:
        body = (
            f"문서유형: {doc_type}\n"
            f"주제: {topic}\n"
            f"분야: {field}\n"
            "본문:\n"
            f"{obj(topic)} 검토할 때는 찬반을 먼저 나누기보다 정책이 해결하려는 문제가 무엇인지 확인해야 한다. "
            f"자료 형식은 {evidence_form}이고, 질문 상황은 {question_context}이다. "
            f"찬성 논거는 보통 {pro}에 놓인다. 반대 또는 신중론은 {obj(caution)} 따진다. "
            f"다만 {limitation_form}. "
            f"{connector} 자료에 근거가 없는 정당의 속내, 선거 전략, 회의 결론은 단정하지 않는다. "
            f"{audience}에게 필요한 답변은 한쪽 입장을 대신 주장하는 글이 아니라, 확인된 문장과 해석 가능한 범위를 구분한 설명이다."
        )
    elif variant == 1:
        body = (
            f"문서유형: {doc_type}\n"
            f"분석 대상: {topic}\n"
            "본문:\n"
            f"회의록이나 공약집에서 {topic}이 등장하면 발언의 결론만 뽑기보다 근거 문장을 함께 보아야 한다. "
            f"이때 주어진 자료가 {evidence_form}이라면, 답변은 그 형식이 허용하는 범위 안에서 작성되어야 한다. "
            f"자료가 {obj(pro)} 강조하더라도, 그것만으로 모든 정당이 같은 방식에 동의한다고 볼 수는 없다. "
            f"반대로 {subj(caution)} 언급되었다면 재정, 대상, 집행 주체를 따로 확인해야 한다. "
            f"{limitation_form}. "
            "답변은 '확인되는 내용', '해석 가능한 내용', '자료만으로 단정할 수 없는 내용'을 나누어 쓰는 편이 안전하다."
        )
    elif variant == 2:
        body = (
            f"문서유형: {doc_type}\n"
            f"검토 항목: {topic}\n"
            "본문:\n"
            f"{field} 분야의 정책 자료는 대체로 목표와 수단을 함께 제시하지만, 효과 검증 방식은 빠지는 경우가 많다. "
            f"{question_context}에서는 먼저 {evidence_form}의 문장과 숫자를 분리해 읽어야 한다. "
            f"{topic}의 경우 기대 효과는 {euro(pro)} 정리할 수 있다. 그러나 {subj(caution)} 남아 있으면 정책의 실현 가능성은 별도로 검토해야 한다. "
            f"{limitation_form}. "
            "근거가 부족한 부분은 빈칸으로 두는 것이 아니라, 부족하다고 적어야 한다. "
            "이 원칙은 회의록 요약, 법률안 검토, 선거공약 비교에 모두 적용된다."
        )
    elif variant == 3:
        body = (
            f"문서유형: {doc_type}\n"
            f"질문 유형: 정책 입장 비교\n"
            "본문:\n"
            f"{topic}에 대한 입장 비교는 찬성과 반대라는 두 칸으로 끝나지 않는다. "
            f"비교 근거가 {evidence_form}이라면 문서에 적힌 표현과 해석자의 분류를 섞지 않아야 한다. "
            f"어떤 자료는 {obj(pro)} 앞세우고, 다른 자료는 {obj(caution)} 먼저 다룰 수 있다. "
            "이 차이는 이념 차이일 수도 있고, 재원 조건이나 지역 상황의 차이일 수도 있다. "
            f"하지만 {limitation_form}. "
            "따라서 답변은 정책 목표, 집행 수단, 재원, 이해관계자, 남은 한계를 차례로 정리해야 한다."
        )
    elif variant == 4:
        body = (
            f"문서유형: {doc_type}\n"
            f"사용자: {audience}\n"
            "본문:\n"
            f"{topic} 관련 질문에 답할 때 모델은 먼저 사용자가 제공한 자료의 종류를 확인해야 한다. "
            "회의록은 발언자의 주장과 회의 흐름을 보여 주고, 법률안 검토보고서는 조문 변화와 쟁점을 보여 주며, 공약집은 후보나 정당의 약속을 보여 준다. "
            f"현재 질문은 {question_context}에 가깝고, 근거 형식은 {evidence_form}이다. "
            f"자료가 {obj(pro)} 말하더라도, {subj(caution)} 검토되지 않았다면 결론은 제한적으로 써야 한다. "
            f"{limitation_form}. "
            "이런 제한을 밝히는 답변이 오히려 정책 분석에 더 유용하다."
        )
    else:
        body = (
            f"문서유형: {doc_type}\n"
            f"주제: {topic}\n"
            "본문:\n"
            "정책 자료를 요약할 때 가장 흔한 오류는 문서에 없는 결론을 자연스럽게 덧붙이는 것이다. "
            f"특히 {evidence_form}만 주어진 상황에서는 문장 밖의 정치적 의도를 추정하지 않아야 한다. "
            f"{topic}도 마찬가지다. 자료가 {obj(pro)} 뒷받침하면 그 범위 안에서만 말해야 한다. "
            f"{caution}에 관한 문장이 없다면, 반대 논거가 존재하지 않는다고 단정하지 말고 '제공된 자료에서는 확인되지 않는다'고 적어야 한다. "
            f"{limitation_form}. "
            "이 방식은 답변을 짧게 만들면서도 환각을 줄인다."
        )

    row_id = stable_hash("clean_policy_cpt", str(idx))[:20]
    return {
        "schema_version": "make_llm_cpt_policy_synthetic_v0_0_9",
        "example_id": f"cpt_policy_synthetic:{row_id}",
        "loss_mask_policy": "full_text",
        "source_dataset": "synthetic_policy_cpt_im_not_ai_style_2026-06-13",
        "source_group": "cpt_policy_synthetic",
        "task_type": "continued_pretraining_policy_synthetic",
        "text": body,
        "metadata": {
            "synthetic": True,
            "topic": topic,
            "field": field,
            "doc_type": doc_type,
            "audience": audience,
            "evidence_form": evidence_form,
            "limitation_form": limitation_form,
            "question_context": question_context,
            "style_policy": "formal Korean report tone; avoid translationese, filler, unsupported facts, and over-structured AI phrasing",
            "factuality_policy": "hypothetical policy-analysis text; not a factual source record",
            "replacement_for": "noisy_dapt_election_policy_raw_bucket",
            "generation_seed": idx,
        },
    }


def split_rows(rows: list[dict[str, Any]], val_count: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ranked = sorted(rows, key=lambda row: stable_hash(row["example_id"]))
    val = ranked[:val_count]
    train = ranked[val_count:]
    return train, val


def audit_pack(pack_dir: Path) -> dict[str, Any]:
    file_reports: dict[str, Any] = {}
    global_ids = set()
    global_hashes = set()
    duplicate_ids = 0
    duplicate_content = 0
    blocking_errors: list[str] = []
    for path in sorted(pack_dir.glob("*/*.jsonl")):
        rel_name = str(path.relative_to(pack_dir))
        counts = Counter()
        source_groups = Counter()
        task_types = Counter()
        safety_hits = 0
        cjk_hits = 0
        local_hashes = set()
        with path.open(encoding="utf-8") as fp:
            for line_no, line in enumerate(fp, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    blocking_errors.append(f"{rel_name}:{line_no}:json:{exc}")
                    continue
                counts["rows"] += 1
                example_id = str(row.get("example_id") or "")
                if not example_id:
                    blocking_errors.append(f"{rel_name}:{line_no}:missing_example_id")
                elif example_id in global_ids:
                    duplicate_ids += 1
                else:
                    global_ids.add(example_id)
                content = visible_content(row)
                content_hash = canonical_hash(content)
                if content_hash in local_hashes or content_hash in global_hashes:
                    duplicate_content += 1
                local_hashes.add(content_hash)
                global_hashes.add(content_hash)
                if has_safety_issue(content):
                    safety_hits += 1
                if cjk_suspicious(content):
                    cjk_hits += 1
                source_groups[str(row.get("source_group") or "")] += 1
                task_types[str(row.get("task_type") or "")] += 1
        file_reports[rel_name] = {
            "count": counts["rows"],
            "source_groups": dict(source_groups),
            "task_types": dict(task_types),
            "safety_hits": safety_hits,
            "cjk_suspicious_hits": cjk_hits,
        }
    if duplicate_ids:
        blocking_errors.append(f"duplicate_example_ids:{duplicate_ids}")
    if duplicate_content:
        blocking_errors.append(f"duplicate_visible_content:{duplicate_content}")
    return {
        "created_at": utc_now_iso(),
        "status": "pass" if not blocking_errors else "fail",
        "files": file_reports,
        "global_duplicate_example_ids": duplicate_ids,
        "global_duplicate_visible_content": duplicate_content,
        "blocking_errors": blocking_errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--synthetic-total", type=int, default=800)
    parser.add_argument("--synthetic-val", type=int, default=80)
    parser.add_argument("--output-name", default=None)
    args = parser.parse_args()

    base_pack = args.base_pack.resolve()
    if not base_pack.exists():
        raise SystemExit(f"missing base pack: {base_pack}")
    output_name = args.output_name or f"v0_0_9_posttrain_clean_cpt_policy_{utc_now_id()}"
    out_dir = (args.output_root / output_name).resolve()
    if out_dir.exists():
        raise SystemExit(f"output already exists: {out_dir}")
    out_dir.mkdir(parents=True)

    copied = []
    for rel_path in [
        "cpt_lawbook/train.jsonl",
        "cpt_lawbook/val.jsonl",
        "sft/train.jsonl",
        "sft/val.jsonl",
        "sft/eval.jsonl",
        "dpo/train.jsonl",
        "dpo/val.jsonl",
        "grpo_numeric/train.jsonl",
        "grpo_numeric/val.jsonl",
        "grpo_numeric/eval.jsonl",
        "ppo_grounded/train.jsonl",
        "ppo_grounded/val.jsonl",
        "ppo_grounded/eval.jsonl",
    ]:
        src = base_pack / rel_path
        dst = out_dir / rel_path
        if not src.exists():
            raise SystemExit(f"missing source file: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(rel_path)

    rows = []
    seen_content = set()
    max_attempts = max(args.synthetic_total * 50, 5000)
    for idx in range(max_attempts):
        row = make_policy_text(idx)
        content_hash = canonical_hash(visible_content(row))
        if content_hash in seen_content:
            continue
        content = visible_content(row)
        if has_safety_issue(content) or cjk_suspicious(content):
            continue
        seen_content.add(content_hash)
        rows.append(row)
        if len(rows) >= args.synthetic_total:
            break
    if len(rows) < args.synthetic_total:
        raise SystemExit(f"synthetic generation dropped too many rows: {len(rows)} < {args.synthetic_total}")
    train_rows, val_rows = split_rows(rows, args.synthetic_val)
    write_jsonl(out_dir / "cpt_policy_synthetic/train.jsonl", train_rows)
    write_jsonl(out_dir / "cpt_policy_synthetic/val.jsonl", val_rows)

    validation_report = audit_pack(out_dir)
    (out_dir / "clean_cpt_validation_report.json").write_text(
        json.dumps(validation_report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if validation_report["status"] != "pass":
        raise SystemExit(json.dumps(validation_report["blocking_errors"], ensure_ascii=False, indent=2))

    trainable_files = {
        "cpt_lawbook/train.jsonl": True,
        "cpt_lawbook/val.jsonl": False,
        "cpt_policy_synthetic/train.jsonl": True,
        "cpt_policy_synthetic/val.jsonl": False,
        "sft/train.jsonl": True,
        "sft/val.jsonl": False,
        "sft/eval.jsonl": False,
        "dpo/train.jsonl": True,
        "dpo/val.jsonl": False,
        "grpo_numeric/train.jsonl": True,
        "grpo_numeric/val.jsonl": False,
        "grpo_numeric/eval.jsonl": False,
        "ppo_grounded/train.jsonl": True,
        "ppo_grounded/val.jsonl": False,
        "ppo_grounded/eval.jsonl": False,
    }
    manifest = {
        "created_at": utc_now_iso(),
        "dataset_id": output_name,
        "base_pack": rel(base_pack),
        "stage": "posttrain_clean_cpt_policy",
        "policy": {
            "dropped_noisy_dapt_bucket": True,
            "dapt_replacement": "cpt_policy_synthetic",
            "synthetic_rows_are_not_factual_sources": True,
            "official_core_posttrain": "CPT lawbook -> SFT -> DPO",
            "grpo_ppo_status": "probe_candidates",
        },
        "tokenizer": rel(args.tokenizer),
        "tokenizer_sha256": sha256_file(args.tokenizer) if args.tokenizer.exists() else None,
        "tokenizer_vocab_size": 80000,
        "copied_files": copied,
        "synthetic_counts": {
            "cpt_policy_synthetic/train.jsonl": len(train_rows),
            "cpt_policy_synthetic/val.jsonl": len(val_rows),
        },
        "trainable_files": trainable_files,
        "validation_report": "clean_cpt_validation_report.json",
        "validation_status": validation_report["status"],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    total_rows = sum(item["count"] for item in validation_report["files"].values())
    readme = f"""# v0.0.9 clean CPT policy post-training pack

created_at: `{manifest['created_at']}`

이 pack은 기존 repair curriculum pack에서 OCR/인코딩 노이즈가 높았던 `dapt/` election-policy raw bucket을 제거하고, 깨끗한 `cpt_policy_synthetic/` text-only CPT bucket으로 대체한 버전이다.

## 핵심 결정

| item | decision |
|---|---|
| noisy `dapt/` raw bucket | 제외 |
| replacement | `cpt_policy_synthetic` |
| synthetic rows | train {len(train_rows):,}, val {len(val_rows):,} |
| synthetic purpose | 정책·법률 분석 문체, 근거 한계 고지, 쟁점 구조를 continued pretraining text로 보강 |
| factuality policy | 실제 원천 기록이 아니라 합성 문체 데이터로만 보고 |
| official post-training core | `CPT lawbook -> SFT -> DPO` |
| GRPO/PPO | reward sanity 후 probe 후보 |

## 전체 파일별 row 수

| file | rows | safety hits | CJK/OCR suspicious |
|---|---:|---:|---:|
"""
    for name, audit in sorted(validation_report["files"].items()):
        readme += (
            f"| `{name}` | {audit['count']:,} | {audit['safety_hits']} | "
            f"{audit['cjk_suspicious_hits']} |\n"
        )
    readme += f"""
전체 row 수는 `{total_rows:,}`이다. `clean_cpt_validation_report.json` 기준 validation status는 `{validation_report['status']}`이다.

## 보고서 서술 원칙

`cpt_policy_synthetic`은 공식 선거공약 원문이 아니다. 보고서에는 "OCR 문제가 있던 raw DAPT bucket은 제외하고, 법령 원문 CPT와 정책 분석 문체 합성 CPT를 분리하였다"라고 서술한다.
"""
    (out_dir / "OFFICIAL_CLEAN_CPT_README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({"output": rel(out_dir), "total_rows": total_rows, "manifest": rel(out_dir / "manifest.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
