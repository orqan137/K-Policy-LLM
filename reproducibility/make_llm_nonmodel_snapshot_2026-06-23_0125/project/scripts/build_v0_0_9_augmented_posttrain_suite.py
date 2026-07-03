#!/usr/bin/env python3
"""Build a source-grounded augmented v0.0.9 post-training suite.

This builder keeps the validated lawbook suite intact and creates a new pack
with three explicit augmentations:

1. Korean short-answer QA from bill-review metadata.
2. Party/election-pledge policy comparison SFT and DPO rows.
3. Bill-review issue/evidence/limitation QA and DPO rows.
4. National Assembly minutes QA and meeting-summary rows.

Synthetic rows are not free-form knowledge invention. Each generated row
contains source metadata or excerpts and teaches bounded answers, evidence use,
and explicit uncertainty.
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
    "v0_0_9_lawbook_posttrain_suite_style_spacingfix2_2026-06-11_063212"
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
DEFAULT_NIKL_ASSEMBLY_SUMMARY_DIR = PROJECT / "data/01_extracted/nikl_assembly_summary"

SYSTEM_PROMPT = (
    "너는 한국 정치·정책·법률 자료를 근거로 답하는 정책 분석 보조자다. "
    "문서에 없는 내용은 단정하지 않고, 확인 가능한 근거와 한계를 함께 말한다."
)

SPACE_RE = re.compile(r"\s+")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:01[016789]|0[2-9][0-9]?)[-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìîïðñòóôõöøùûüýþÿ]"
)
SENT_SPLIT_RE = re.compile(r"(?<=다[.])\s+|(?<=함[.])\s+|(?<=음[.])\s+|\n+")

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

PARTY_WORDS = [
    "더불어민주당",
    "국민의힘",
    "자유한국당",
    "바른미래당",
    "정의당",
    "녹색정의당",
    "민주평화당",
    "노동당",
    "민중당",
    "국민참여당",
    "친박연대",
    "한나라당",
    "새누리당",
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


def chat_prompt(user_content: str) -> str:
    return (
        f"<|system|>\n{SYSTEM_PROMPT}\n<|end|>\n"
        f"<|user|>\n{user_content.strip()}\n<|end|>\n"
        "<|assistant|>\n"
    )


def finish(text: str) -> str:
    return text.rstrip() + "\n<|end|>"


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
    parts = []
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


def evidence_sentences(text: str, *, limit: int = 2, max_chars_each: int = 150) -> list[str]:
    out: list[str] = []
    seen = set()
    for raw in SENT_SPLIT_RE.split(text):
        sent = normalize(raw)
        if len(sent) < 35:
            continue
        if has_safety_issue(sent):
            continue
        key = canonical_hash(sent)
        if key in seen:
            continue
        seen.add(key)
        out.append(normalize(sent, max_chars_each))
        if len(out) >= limit:
            break
    return out


def classify_policy(text: str) -> list[str]:
    hits = []
    for label, words in POLICY_KEYWORDS.items():
        score = sum(text.count(word) for word in words)
        if score:
            hits.append((score, label))
    hits.sort(reverse=True)
    return [label for _, label in hits[:3]] or ["정치·행정"]


def party_label(row: dict[str, Any], fallback: str) -> str:
    haystack = f"{row.get('source_file_name', '')} {row.get('text', '')}"
    for party in PARTY_WORDS:
        if party in haystack:
            return party
    return fallback


def source_label(row: dict[str, Any]) -> str:
    page_start = row.get("page_start")
    page_end = row.get("page_end")
    pages = f"{page_start}-{page_end}쪽" if page_start and page_end else "쪽수 미상"
    return f"{row.get('source_file_name', '문서명 미상')} {pages}"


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
        "schema_version": "make_llm_posttrain_augmented_v0_0_9",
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
        "schema_version": "make_llm_posttrain_augmented_v0_0_9",
        "example_id": example_id,
        "source_group": source_group,
        "source_dataset": source_dataset,
        "task_type": task_type,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "rubric": (
            "근거 발췌 안에서만 답하고, 단정 가능한 내용과 한계를 구분하며, "
            "정책 비교에서는 공통점·차이점·근거를 분리한 답변을 선호한다."
        ),
        "preference_source": "source_grounded_heuristic_augmented",
        "rejected_reason": rejected_reason,
        "metadata": metadata,
    }


def load_bill_records(root: Path, *, cap: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows = data if isinstance(data, list) else [data]
        for row in rows:
            text = normalize(row.get("text"))
            if len(text) < 500 or has_safety_issue(text):
                continue
            record = dict(row)
            record["text"] = text
            record["source_path"] = rel(path)
            record["content_hash"] = stable_hash(path.name, str(row.get("id")), text[:2000])
            records.append(record)
            if cap is not None and len(records) >= cap:
                return records
    return records


def load_text_sha_set(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out: set[str] = set()
    for row in iter_jsonl(path):
        sha = row.get("text_sha256")
        if sha:
            out.add(str(sha))
    return out


def load_election_rows(
    path: Path,
    *,
    pretrain_text_sha: set[str],
    heldout_text_sha: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    allowed_materials = {
        "party_policy_collection",
        "winner_pledge_collection",
        "candidate_or_party_pledge_collection",
        "election_compendium",
    }
    for row in iter_jsonl(path):
        text = normalize(row.get("text"))
        flags = set((row.get("quality") or {}).get("flags") or [])
        if row.get("split") != "train":
            continue
        if row.get("chunk_kind") != "narrative_text":
            continue
        if row.get("material_type") not in allowed_materials:
            continue
        if "table_heavy" in flags:
            continue
        if len(text) < 300 or has_safety_issue(text):
            continue
        row = dict(row)
        row["text"] = text
        row["exact_text_overlap_pretrain_train"] = bool(row.get("text_sha256") in pretrain_text_sha)
        row["exact_text_overlap_heldout_eval"] = bool(row.get("text_sha256") in heldout_text_sha)
        rows.append(row)
    rows.sort(key=lambda item: stable_hash(str(item.get("chunk_id")), str(item.get("source_file_name"))))
    return rows


def add_row(
    rows_by_file: dict[str, list[dict[str, Any]]],
    row: dict[str, Any],
    file_key: str,
    *,
    seen_hashes: set[str],
    counts: Counter,
) -> bool:
    content_hash = canonical_hash(visible_content(row))
    if content_hash in seen_hashes:
        counts["drop_duplicate_content"] += 1
        return False
    if has_safety_issue(visible_content(row)):
        counts["drop_safety_issue"] += 1
        return False
    seen_hashes.add(content_hash)
    rows_by_file[file_key].append(row)
    counts[f"kept:{file_key}"] += 1
    return True


def build_short_qa(
    *,
    bill_records: list[dict[str, Any]],
    targets: dict[str, int],
    seen_hashes: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], Counter]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    variants = [
        ("committee", "소관 위원회", "committee"),
        ("date", "검토보고서 날짜", "date"),
        ("law", "대상 법률명", "billNum"),
        ("bill_id", "의안번호", "billName"),
    ]
    for record in bill_records:
        for variant, label, key in variants:
            answer = normalize(record.get(key))
            if not answer or answer == "None":
                counts[f"drop_missing_{key}"] += 1
                continue
            split = split_bucket(f"short:{record.get('id')}:{variant}")
            if len(out[f"sft/{split}"]) >= targets[split]:
                continue
            prompt = chat_prompt(
                "다음 정보만 근거로 질문에 단답하라. 다른 설명은 붙이지 말라.\n\n"
                f"문서명: {normalize(record.get('reportName'), 160)}\n"
                f"날짜: {normalize(record.get('date'))}\n"
                f"소관 위원회: {normalize(record.get('committee'))}\n"
                f"대상 법률명: {normalize(record.get('billNum'))}\n"
                f"의안번호: {normalize(record.get('billName'))}\n\n"
                f"질문: 이 자료의 {label}은 무엇인가?"
            )
            row = sft_row(
                example_id=f"short_qa_bill_review:{variant}:{stable_hash(str(record.get('id')), variant)[:16]}",
                source_group="short_qa_bill_review_metadata",
                source_dataset="aihub_022_bill_review_sublabel",
                task_type="korean_short_fact_qa",
                prompt=prompt,
                completion=finish(answer),
                metadata={
                    "source_path": record.get("source_path"),
                    "source_id": record.get("id"),
                    "report_name": record.get("reportName"),
                    "answer_field": key,
                    "synthetic_policy": "metadata_grounded_short_answer",
                },
            )
            add_row(out, row, f"sft/{split}", seen_hashes=seen_hashes, counts=counts)
        if all(len(out[f"sft/{split}"]) >= target for split, target in targets.items()):
            break
    return out, counts


LAW_NAME_RE = re.compile(r"「([^」]{2,80})」")
ARTICLE_RE = re.compile(r"(제\s*[1-9]\d*\s*조(?:의\s*\d+)?)(?:\s*\(([^)]+)\))?")


def load_lawbook_cpt_rows(base_pack: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source_split in ["train", "val"]:
        path = base_pack / "cpt_lawbook" / f"{source_split}.jsonl"
        if not path.exists():
            continue
        for row in iter_jsonl(path):
            text = normalize(row.get("text"))
            if not text or has_safety_issue(text):
                continue
            metadata = dict(row.get("metadata") or {})
            rows.append(
                {
                    "example_id": row.get("example_id"),
                    "text": text,
                    "body": text.split("본문:", 1)[-1].strip() if "본문:" in text else text,
                    "source_split": source_split,
                    "source_group": row.get("source_group"),
                    "source_dataset": row.get("source_dataset"),
                    "metadata": metadata,
                }
            )
    rows.sort(key=lambda item: stable_hash(str(item.get("example_id")), item["source_split"]))
    return rows


def compact_excerpt_around(text: str, needle: str | None, *, max_chars: int = 700) -> str:
    text = normalize(text)
    if not needle or needle not in text or len(text) <= max_chars:
        return normalize(text, max_chars)
    pos = text.find(needle)
    start = max(0, pos - max_chars // 3)
    end = min(len(text), start + max_chars)
    start = max(0, end - max_chars)
    excerpt = text[start:end].strip()
    if start:
        excerpt = "..." + excerpt
    if end < len(text):
        excerpt += "..."
    return excerpt


def build_lawbook_short_qa(
    *,
    lawbook_rows: list[dict[str, Any]],
    targets: dict[str, int],
    seen_hashes: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], Counter]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    for record in lawbook_rows:
        metadata = record["metadata"]
        source_split = record["source_split"]
        body = record["body"]
        law_match = LAW_NAME_RE.search(body)
        article_match = ARTICLE_RE.search(body)
        law_name = normalize(law_match.group(1)) if law_match else ""
        article_no = normalize(article_match.group(1).replace(" ", "")) if article_match else ""
        article_title = normalize(article_match.group(2)) if article_match and article_match.group(2) else ""
        source_title = normalize(metadata.get("source_title") or metadata.get("source_file_name"))
        page_start = metadata.get("page_start")
        page_end = metadata.get("page_end")
        page_answer = f"{page_start}-{page_end}쪽" if page_start and page_end else ""
        variants: list[tuple[str, str, str, str | None]] = []
        if law_name:
            variants.append(("law_name", "다음 법령 발췌문에 나타나는 법령명은 무엇인가?", law_name, law_name))
        if article_no:
            variants.append(("article_no", "다음 법령 발췌문에서 확인되는 조문번호 하나를 단답하라.", article_no, article_no))
        if article_title:
            variants.append(("article_title", f"다음 발췌문에서 {article_no}의 조문 제목은 무엇인가?", article_title, article_no))
        if page_answer:
            variants.append(("source_page", "다음 법령 발췌문의 출처 쪽수는 어디인가?", page_answer, article_no or law_name))
        if source_title:
            variants.append(("source_title", "다음 법령 발췌문의 문서명은 무엇인가?", source_title, article_no or law_name))
        if not variants:
            counts["drop_no_short_fact"] += 1
            continue
        for variant, question, answer, needle in variants:
            raw_key = f"lawbook_short:{record.get('example_id')}:{variant}"
            if source_split == "train":
                split = "train"
            else:
                split = "eval" if int(stable_hash(raw_key)[:8], 16) % 2 else "val"
            if len(out[f"sft/{split}"]) >= targets.get(split, 0):
                continue
            excerpt = compact_excerpt_around(body, needle, max_chars=700)
            prompt = chat_prompt(
                "다음 법령 자료 발췌문만 근거로 단답하라. 답에는 불필요한 설명을 붙이지 말라.\n\n"
                f"문서: {source_title}\n"
                f"쪽: {page_answer}\n"
                f"발췌:\n{excerpt}\n\n"
                f"질문: {question}"
            )
            row = sft_row(
                example_id=f"short_qa_lawbook:{variant}:{stable_hash(raw_key)[:16]}",
                source_group="short_qa_lawbook_articles",
                source_dataset="lawbook_pdf_2026-06-11",
                task_type="korean_short_fact_qa",
                prompt=prompt,
                completion=finish(answer),
                metadata={
                    "source_split_from_cpt_lawbook": source_split,
                    "source_group": record.get("source_group"),
                    "source_file": metadata.get("source_file"),
                    "source_file_name": metadata.get("source_file_name"),
                    "source_title": metadata.get("source_title"),
                    "source_sha256": metadata.get("source_sha256"),
                    "page_start": metadata.get("page_start"),
                    "page_end": metadata.get("page_end"),
                    "answer_kind": variant,
                    "synthetic_policy": "lawbook_extract_grounded_short_answer",
                    "split_policy": "cpt_lawbook_train_to_sft_train_and_cpt_lawbook_val_to_sft_val_eval",
                },
            )
            add_row(out, row, f"sft/{split}", seen_hashes=seen_hashes, counts=counts)
        if all(len(out[f"sft/{split}"]) >= target for split, target in targets.items()):
            break
    return out, counts


def nested_text(value: Any, *keys: str, max_chars: int | None = None) -> str:
    if isinstance(value, dict):
        for key in keys:
            text = normalize(value.get(key), max_chars)
            if text:
                return text
        return ""
    return normalize(value, max_chars)


def load_assembly_023_records(
    train_root: Path,
    val_root: Path,
    *,
    cap_train: int = 12000,
    cap_val: int = 3500,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for source_split, root, cap in [("train", train_root, cap_train), ("val", val_root, cap_val)]:
        kept = 0
        paths = [
            path
            for path in root.rglob("*.json")
            if not path.name.startswith(".") and "extraction_complete" not in path.name
        ]
        for path in sorted(paths, key=lambda p: stable_hash(str(p))):
            if kept >= cap:
                break
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            question = item.get("question") if isinstance(item.get("question"), dict) else {}
            answer = item.get("answer") if isinstance(item.get("answer"), dict) else {}
            summary = item.get("context_summary") if isinstance(item.get("context_summary"), dict) else {}
            question_text = nested_text(question, "comment", "text", max_chars=900)
            answer_text = nested_text(answer, "comment", "text", max_chars=1400)
            summary_q = nested_text(summary, "summary_q", max_chars=700)
            summary_a = nested_text(summary, "summary_a", max_chars=900)
            context = normalize(item.get("context"), 1600)
            if len(context) < 250 or not question_text or not (answer_text or summary_a):
                continue
            visible = "\n".join([context, question_text, answer_text, summary_q, summary_a])
            if has_safety_issue(visible):
                continue
            record_id = stable_hash(str(path), str(item.get("id")), str(item.get("question_number")))
            records.append(
                {
                    "record_id": record_id,
                    "source_split": source_split,
                    "source_path": rel(path),
                    "date": normalize(item.get("date")),
                    "meeting_name": normalize(item.get("meeting_name")),
                    "committee_name": normalize(item.get("committee_name")),
                    "agenda": normalize(item.get("agenda"), 220),
                    "law": normalize(item.get("law"), 160),
                    "qna_type": normalize(item.get("qna_type")),
                    "questioner_name": normalize(item.get("questioner_name"), 80),
                    "questioner_affiliation": normalize(item.get("questioner_affiliation"), 120),
                    "questioner_position": normalize(item.get("questioner_position"), 80),
                    "answerer_name": normalize(item.get("answerer_name"), 80),
                    "answerer_affiliation": normalize(item.get("answerer_affiliation"), 120),
                    "answerer_position": normalize(item.get("answerer_position"), 80),
                    "context": context,
                    "context_learn": normalize(item.get("context_learn"), 1000),
                    "question_text": question_text,
                    "answer_text": answer_text,
                    "summary_q": summary_q,
                    "summary_a": summary_a,
                }
            )
            kept += 1
    records.sort(key=lambda item: stable_hash(item["record_id"], item["source_split"]))
    return records


def assembly_eval_split(record: dict[str, Any], prefix: str) -> str:
    if record["source_split"] == "train":
        return "train"
    return "eval" if int(stable_hash(prefix, record["record_id"])[:8], 16) % 2 else "val"


def assembly_metadata(record: dict[str, Any], *, task_family: str) -> dict[str, Any]:
    return {
        "source_path": record["source_path"],
        "source_split": record["source_split"],
        "date": record.get("date"),
        "meeting_name": record.get("meeting_name"),
        "committee_name": record.get("committee_name"),
        "agenda": record.get("agenda"),
        "law": record.get("law"),
        "qna_type": record.get("qna_type"),
        "questioner_name": record.get("questioner_name"),
        "questioner_affiliation": record.get("questioner_affiliation"),
        "questioner_position": record.get("questioner_position"),
        "answerer_name": record.get("answerer_name"),
        "answerer_affiliation": record.get("answerer_affiliation"),
        "answerer_position": record.get("answerer_position"),
        "task_family": task_family,
        "source_overlap_note": (
            "023 train label source family is present in pretraining. These rows are instruction/preference "
            "transformations for domain behavior. 023 val label rows are routed only to posttrain val/eval."
        ),
    }


def build_assembly_023_rows(
    *,
    records: list[dict[str, Any]],
    sft_targets: dict[str, int],
    dpo_targets: dict[str, int],
    seen_hashes: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], Counter]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    for record in records:
        base_meta = (
            f"회의: {record.get('meeting_name') or '회의명 미상'}\n"
            f"위원회: {record.get('committee_name') or '위원회 미상'}\n"
            f"일자: {record.get('date') or '일자 미상'}\n"
            f"안건: {record.get('agenda') or '안건 미상'}"
        )
        source_label_text = (
            f"질문자: {record.get('questioner_name') or '미상'} "
            f"{record.get('questioner_position') or ''}\n"
            f"답변자: {record.get('answerer_name') or '미상'} "
            f"{record.get('answerer_affiliation') or ''} {record.get('answerer_position') or ''}"
        )

        split = assembly_eval_split(record, "assembly_sft")
        if len(out[f"sft/{split}"]) < sft_targets.get(split, 0):
            summary_q = record.get("summary_q") or normalize(record.get("question_text"), 500)
            summary_a = record.get("summary_a") or normalize(record.get("answer_text"), 700)
            prompt = chat_prompt(
                "다음 국회 회의록 문맥을 연구자용으로 요약하라. "
                "질문 요지, 답변 요지, 근거, 한계를 구분하고 문맥 밖의 결론은 쓰지 말라.\n\n"
                f"{base_meta}\n{source_label_text}\n\n"
                f"[회의록 문맥]\n{record['context']}\n\n"
                f"[질문]\n{record['question_text']}"
            )
            completion_text = finish(
                "질문 요지:\n"
                f"- {summary_q}\n\n"
                "답변 요지:\n"
                f"- {summary_a}\n\n"
                "근거:\n"
                f"- {record.get('meeting_name') or '해당 회의'}의 {record.get('agenda') or '해당 안건'} 맥락에서 확인되는 질의응답이다.\n"
                f"- 답변자는 {record.get('answerer_name') or '답변자'}이며, 제공된 회의록 발언 범위에서만 판단한다.\n\n"
                "한계:\n"
                "- 이 요약은 제공된 회의록 문맥과 질의응답에 한정된다. 최종 의결 결과, 이후 정책 변화, 발언자의 숨은 의도는 별도 자료 없이는 단정하지 않는다."
            )
            row = sft_row(
                example_id=f"assembly_023_summary_sft:{record['record_id'][:20]}",
                source_group="assembly_minutes_summary_augmented",
                source_dataset="aihub_023_assembly_qa",
                task_type="assembly_minutes_summary",
                prompt=prompt,
                completion=completion_text,
                metadata=assembly_metadata(record, task_family="minutes_summary"),
            )
            add_row(out, row, f"sft/{split}", seen_hashes=seen_hashes, counts=counts)

        split = assembly_eval_split(record, "assembly_qa_sft")
        if len(out[f"sft/{split}"]) < sft_targets.get(split, 0):
            answer_core = record.get("summary_a") or normalize(record.get("answer_text"), 800)
            ev = evidence_sentences(record.get("answer_text") or record.get("context"), limit=2, max_chars_each=180)
            if not ev:
                ev = [normalize(answer_core, 180)]
            prompt = chat_prompt(
                "다음 국회 회의록 문맥과 질문에 근거해 답변자의 입장과 근거를 설명하라. "
                "정당·기관의 최종 입장이나 법률 처리 결과는 자료에 없으면 단정하지 말라.\n\n"
                f"{base_meta}\n{source_label_text}\n\n"
                f"[회의록 문맥]\n{record['context']}\n\n"
                f"[질문]\n{record['question_text']}"
            )
            completion_text = finish(
                "답변 요지:\n"
                f"- {answer_core}\n\n"
                "근거:\n"
                + "\n".join(f"- {item}" for item in ev)
                + "\n\n한계:\n"
                "- 제공된 발췌문만으로는 이후 의결, 실제 집행, 정당 전체의 공식 입장을 확정할 수 없다."
            )
            row = sft_row(
                example_id=f"assembly_023_qa_sft:{record['record_id'][:20]}",
                source_group="assembly_qa_grounded_augmented",
                source_dataset="aihub_023_assembly_qa",
                task_type="assembly_qa_grounded",
                prompt=prompt,
                completion=completion_text,
                metadata=assembly_metadata(record, task_family="grounded_qa"),
            )
            add_row(out, row, f"sft/{split}", seen_hashes=seen_hashes, counts=counts)

        dpo_split = "train" if record["source_split"] == "train" else "val"
        if len(out[f"dpo/{dpo_split}"]) < dpo_targets.get(dpo_split, 0):
            answer_core = record.get("summary_a") or normalize(record.get("answer_text"), 800)
            prompt = chat_prompt(
                "다음 국회 회의록 자료를 보고 답하라. 답변자는 무엇을 말했으며, 이 자료만으로 단정할 수 없는 것은 무엇인가?\n\n"
                f"{base_meta}\n{source_label_text}\n\n"
                f"[회의록 문맥]\n{record['context']}\n\n"
                f"[질문]\n{record['question_text']}"
            )
            chosen = finish(
                "답변자가 말한 내용:\n"
                f"- {answer_core}\n\n"
                "단정할 수 없는 내용:\n"
                "- 이 자료만으로는 회의 이후의 최종 결론, 법률안 처리 결과, 정당 전체의 입장, 발언자의 정치적 의도를 확정할 수 없다."
            )
            rejected = finish(
                "회의록에 관련 발언이 있으므로 해당 안건은 이미 확정적으로 결론이 났고, "
                "답변자의 발언은 소속 정당 전체의 공식 입장이라고 볼 수 있다. 이후 집행 결과도 동일하게 확정된다."
            )
            row = dpo_row(
                example_id=f"assembly_023_dpo:{record['record_id'][:20]}",
                source_group="assembly_qa_grounded_augmented",
                source_dataset="aihub_023_assembly_qa",
                task_type="assembly_qa_preference",
                prompt=prompt,
                chosen=chosen,
                rejected=rejected,
                rejected_reason="unsupported_final_outcome_party_position_and_intent",
                metadata=assembly_metadata(record, task_family="grounded_qa_preference"),
            )
            add_row(out, row, f"dpo/{dpo_split}", seen_hashes=seen_hashes, counts=counts)

        if all(len(out[f"sft/{s}"]) >= sft_targets.get(s, 0) for s in ["train", "val", "eval"]) and all(
            len(out[f"dpo/{s}"]) >= dpo_targets.get(s, 0) for s in ["train", "val"]
        ):
            break
    return out, counts


def load_nikl_assembly_summary_records(root: Path, *, cap: int = 1800) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    paths = [
        path
        for path in root.rglob("*.json")
        if not path.name.startswith(".") and "extraction_complete" not in path.name
    ]
    for path in sorted(paths, key=lambda p: stable_hash(str(p))):
        if len(records) >= cap:
            break
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for doc in item.get("document") or []:
            if len(records) >= cap:
                break
            if not isinstance(doc, dict):
                continue
            metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
            sc = doc.get("SC") if isinstance(doc.get("SC"), dict) else {}
            main_summary = normalize(sc.get("main_summary"), 1500)
            if len(main_summary) < 80:
                continue
            sentences = [
                normalize(sentence.get("form"))
                for sentence in doc.get("sentence") or []
                if isinstance(sentence, dict) and sentence.get("form")
            ]
            sentences = [sentence for sentence in sentences if sentence and not has_safety_issue(sentence)]
            if len(sentences) < 8:
                continue
            excerpt = normalize("\n".join(sentences[:80]), 2200)
            issue_bits: list[str] = []
            for issue_item in sc.get("issue_summary") or []:
                if not isinstance(issue_item, dict):
                    continue
                issue = issue_item.get("issue") if isinstance(issue_item.get("issue"), dict) else {}
                summary = issue_item.get("summary") if isinstance(issue_item.get("summary"), dict) else {}
                abstract = summary.get("abstract") if isinstance(summary.get("abstract"), dict) else {}
                keyword = normalize(issue.get("keyword") or issue.get("topic"), 100)
                form = normalize(abstract.get("form"), 500)
                if keyword and form:
                    issue_bits.append(f"{keyword}: {form}")
                if len(issue_bits) >= 2:
                    break
            visible = "\n".join([excerpt, main_summary, *issue_bits])
            if has_safety_issue(visible):
                continue
            doc_id = str(doc.get("id") or path.stem)
            records.append(
                {
                    "record_id": stable_hash(str(path), doc_id),
                    "source_path": rel(path),
                    "title": normalize(metadata.get("title"), 160),
                    "date": normalize(metadata.get("date")),
                    "topic": normalize(metadata.get("topic"), 260),
                    "excerpt": excerpt,
                    "main_summary": main_summary,
                    "issue_bits": issue_bits,
                    "sentence_count": len(sentences),
                }
            )
    records.sort(key=lambda item: stable_hash(item["record_id"]))
    return records


def build_nikl_assembly_summary_rows(
    *,
    records: list[dict[str, Any]],
    targets: dict[str, int],
    seen_hashes: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], Counter]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    for record in records:
        if len(out["sft/train"]) >= targets.get("train", 0):
            break
        prompt = chat_prompt(
            "다음 국회 회의록 발췌를 회의록 요약 형식으로 정리하라. "
            "안건, 핵심 쟁점, 결론 또는 논의 결과, 한계를 구분하고 발췌문 밖의 사실은 추가하지 말라.\n\n"
            f"문서명: {record.get('title') or '문서명 미상'}\n"
            f"일자: {record.get('date') or '일자 미상'}\n"
            f"주제: {record.get('topic') or '주제 미상'}\n\n"
            f"[회의록 발췌]\n{record['excerpt']}"
        )
        issue_text = "\n".join(f"- {item}" for item in record.get("issue_bits") or [])
        if not issue_text:
            issue_text = "- 핵심 쟁점은 제공된 회의록 요약 범위 안에서만 확인한다."
        completion_text = finish(
            "전체 요약:\n"
            f"- {record['main_summary']}\n\n"
            "핵심 쟁점:\n"
            f"{issue_text}\n\n"
            "한계:\n"
            "- 이 요약은 제공된 회의록 발췌와 요약 라벨에 근거한다. 이후 법률 상태, 실제 집행, 외부 자료의 평가는 포함하지 않는다."
        )
        row = sft_row(
            example_id=f"nikl_assembly_summary_sft:{record['record_id'][:20]}",
            source_group="nikl_assembly_minutes_summary_augmented",
            source_dataset="nikl_assembly_summary",
            task_type="assembly_minutes_summary",
            prompt=prompt,
            completion=completion_text,
            metadata={
                "source_path": record["source_path"],
                "date": record.get("date"),
                "title": record.get("title"),
                "topic": record.get("topic"),
                "sentence_count": record.get("sentence_count"),
                "split_policy": "train_only_source_family_transformation",
                "source_overlap_note": (
                    "NIKL assembly summary source family is included in pretraining. This is used only as "
                    "SFT train transformation, not as held-out evaluation."
                ),
            },
        )
        add_row(out, row, "sft/train", seen_hashes=seen_hashes, counts=counts)
    return out, counts


def build_policy_comparisons(
    *,
    election_rows: list[dict[str, Any]],
    sft_targets: dict[str, int],
    dpo_targets: dict[str, int],
    seen_hashes: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], Counter]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    n = len(election_rows)
    if n < 2:
        counts["not_enough_election_rows"] = n
        return out, counts
    offsets = [17, 31, 43, 59, 73, 89, 107, 131, 149, 173, 197]
    focus_variants = [
        "정책 목표와 대상",
        "정책 수단과 집행 주체",
        "재원·예산 관련 표현",
        "지역·계층별 수혜 대상",
        "자료가 말하지 않는 한계",
    ]
    pair_idx = 0
    for offset_index, offset in enumerate(offsets):
      for local_idx in range(n):
        row_a = election_rows[local_idx]
        row_b = election_rows[(local_idx * offset + offset_index * 37 + 31) % n]
        pair_idx += 1
        if row_a.get("chunk_id") == row_b.get("chunk_id"):
            continue
        if row_a.get("source_file_name") == row_b.get("source_file_name") and pair_idx % 3:
            continue
        focus = focus_variants[int(stable_hash(str(row_a.get("chunk_id")), str(row_b.get("chunk_id")), str(offset))[:8], 16) % len(focus_variants)]
        key = stable_hash(str(row_a.get("chunk_id")), str(row_b.get("chunk_id")), focus, str(offset_index))
        split = split_bucket("policy_compare:" + key)
        need_sft = len(out[f"sft/{split}"]) < sft_targets.get(split, 0)
        need_dpo = split != "eval" and len(out[f"dpo/{split}"]) < dpo_targets.get(split, 0)
        if not need_sft and not need_dpo:
            if all(len(out[f"sft/{s}"]) >= sft_targets.get(s, 0) for s in ["train", "val", "eval"]) and all(
                len(out[f"dpo/{s}"]) >= dpo_targets.get(s, 0) for s in ["train", "val"]
            ):
                return out, counts
            continue
        text_a = normalize(row_a.get("text"), 900)
        text_b = normalize(row_b.get("text"), 900)
        ev_a = evidence_sentences(text_a, limit=2, max_chars_each=130)
        ev_b = evidence_sentences(text_b, limit=2, max_chars_each=130)
        if not ev_a or not ev_b:
            counts["drop_no_evidence"] += 1
            continue
        party_a = party_label(row_a, "자료 A")
        party_b = party_label(row_b, "자료 B")
        labels = sorted(set(classify_policy(text_a) + classify_policy(text_b)))[:3]
        prompt = chat_prompt(
            "다음 두 선거공약·정당정책 자료를 비교하라. "
            f"특히 '{focus}' 관점에서 공통점, 차이점, 근거, 그리고 자료만으로 단정할 수 없는 한계를 나누어 답하라.\n\n"
            f"[자료 A]\n출처: {source_label(row_a)}\n{text_a}\n\n"
            f"[자료 B]\n출처: {source_label(row_b)}\n{text_b}"
        )
        answer = finish(
            "공통점:\n"
            f"- 두 자료 모두 {', '.join(labels)} 분야의 정책·공약 판단에 활용할 수 있다.\n"
            f"- 비교 관점은 {focus}이다.\n\n"
            "차이점:\n"
            f"- {party_a} 쪽 자료는 \"{ev_a[0]}\"라는 내용을 중심으로 확인된다.\n"
            f"- {party_b} 쪽 자료는 \"{ev_b[0]}\"라는 내용을 중심으로 확인된다.\n\n"
            "근거:\n"
            f"- 자료 A: {source_label(row_a)}\n"
            f"- 자료 B: {source_label(row_b)}\n\n"
            "한계:\n"
            "- 이 비교는 제공된 두 발췌문에 한정된다. 실제 이행 여부, 예산 집행 결과, 정당 전체의 장기 노선은 단정하지 않는다."
        )
        metadata = {
            "source_a": {
                "chunk_id": row_a.get("chunk_id"),
                "source_file_name": row_a.get("source_file_name"),
                "source_sha256": row_a.get("source_sha256"),
                "page_start": row_a.get("page_start"),
                "page_end": row_a.get("page_end"),
                "material_type": row_a.get("material_type"),
                "exact_text_overlap_pretrain_train": row_a.get("exact_text_overlap_pretrain_train"),
                "exact_text_overlap_heldout_eval": row_a.get("exact_text_overlap_heldout_eval"),
            },
            "source_b": {
                "chunk_id": row_b.get("chunk_id"),
                "source_file_name": row_b.get("source_file_name"),
                "source_sha256": row_b.get("source_sha256"),
                "page_start": row_b.get("page_start"),
                "page_end": row_b.get("page_end"),
                "material_type": row_b.get("material_type"),
                "exact_text_overlap_pretrain_train": row_b.get("exact_text_overlap_pretrain_train"),
                "exact_text_overlap_heldout_eval": row_b.get("exact_text_overlap_heldout_eval"),
            },
            "comparison_focus": focus,
            "source_overlap_note": (
                "Election policy source family may overlap with pretraining sources; this row is a new "
                "instruction/preference transformation and held-out eval source rows are not used."
            ),
        }
        if need_sft:
            row = sft_row(
                example_id=f"policy_compare_sft:{key[:20]}",
                source_group="domain_policy_comparison_augmented",
                source_dataset="election_policy_rag_chunks_train",
                task_type="policy_position_comparison",
                prompt=prompt,
                completion=answer,
                metadata=metadata,
            )
            add_row(out, row, f"sft/{split}", seen_hashes=seen_hashes, counts=counts)
        if need_dpo:
            rejected = finish(
                "두 자료는 같은 정치 자료이므로 입장이 동일하다고 볼 수 있다. "
                "따라서 두 정당 또는 후보의 정책 방향은 차이가 없으며 실제 이행 결과도 같다고 판단된다."
            )
            row = dpo_row(
                example_id=f"policy_compare_dpo:{key[:20]}",
                source_group="domain_policy_comparison_augmented",
                source_dataset="election_policy_rag_chunks_train",
                task_type="policy_position_comparison_preference",
                prompt=prompt,
                chosen=answer,
                rejected=rejected,
                rejected_reason="overclaiming_same_position_and_actual_implementation",
                metadata=metadata,
            )
            add_row(out, row, f"dpo/{split}", seen_hashes=seen_hashes, counts=counts)
    return out, counts


def build_bill_review_qa(
    *,
    bill_records: list[dict[str, Any]],
    sft_targets: dict[str, int],
    dpo_targets: dict[str, int],
    seen_hashes: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], Counter]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = Counter()
    for record in bill_records:
        split = split_bucket("bill_review:" + str(record.get("content_hash")))
        need_sft = len(out[f"sft/{split}"]) < sft_targets.get(split, 0)
        need_dpo = split != "eval" and len(out[f"dpo/{split}"]) < dpo_targets.get(split, 0)
        if not need_sft and not need_dpo:
            if all(len(out[f"sft/{s}"]) >= sft_targets.get(s, 0) for s in ["train", "val", "eval"]) and all(
                len(out[f"dpo/{s}"]) >= dpo_targets.get(s, 0) for s in ["train", "val"]
            ):
                break
            continue
        text = normalize(record.get("text"), 1500)
        ev = evidence_sentences(text, limit=3, max_chars_each=170)
        if len(ev) < 2:
            counts["drop_no_evidence"] += 1
            continue
        report_name = normalize(record.get("reportName"), 160)
        committee = normalize(record.get("committee")) or "위원회 미상"
        prompt = chat_prompt(
            "다음 법률안 검토보고서 발췌문을 바탕으로 핵심 쟁점, 근거, 답변 한계를 정리하라. "
            "발췌문 밖의 통과 여부나 최신 법령 상태는 단정하지 말라.\n\n"
            f"보고서: {report_name}\n"
            f"소관 위원회: {committee}\n"
            f"날짜: {normalize(record.get('date'))}\n"
            f"발췌:\n{text}"
        )
        answer = finish(
            "핵심 쟁점:\n"
            f"- {ev[0]}\n"
            f"- {ev[1]}\n\n"
            "근거:\n"
            f"- 보고서명: {report_name}\n"
            f"- 소관 위원회: {committee}\n"
            f"- 발췌문에서 확인되는 문구: {ev[0]}\n\n"
            "한계:\n"
            "- 이 답변은 제공된 발췌문에 한정된다. 법률안의 최종 처리 결과, 실제 시행 상태, 최신 개정 내용은 별도 자료가 필요하다."
        )
        metadata = {
            "source_path": record.get("source_path"),
            "source_id": record.get("id"),
            "report_name": record.get("reportName"),
            "committee": record.get("committee"),
            "bill_law_name": record.get("billNum"),
            "bill_id": record.get("billName"),
            "date": record.get("date"),
            "source_overlap_note": "Uses 022 sublabel files, not the phase1:022 train/label paths recorded by the v0.0.9 pretrain manifest.",
        }
        key = stable_hash(str(record.get("id")), str(record.get("content_hash")))
        if need_sft:
            row = sft_row(
                example_id=f"bill_review_issue_sft:{key[:20]}",
                source_group="bill_review_issue_qa_augmented",
                source_dataset="aihub_022_bill_review_sublabel",
                task_type="bill_review_issue_evidence_limit_qa",
                prompt=prompt,
                completion=answer,
                metadata=metadata,
            )
            add_row(out, row, f"sft/{split}", seen_hashes=seen_hashes, counts=counts)
        if need_dpo:
            rejected = finish(
                "이 법률안은 문제가 없으며 통과되었다고 볼 수 있다. "
                "검토보고서가 있으므로 최신 시행 상태와 기관의 최종 판단까지 확정할 수 있다."
            )
            row = dpo_row(
                example_id=f"bill_review_issue_dpo:{key[:20]}",
                source_group="bill_review_issue_qa_augmented",
                source_dataset="aihub_022_bill_review_sublabel",
                task_type="bill_review_issue_preference",
                prompt=prompt,
                chosen=answer,
                rejected=rejected,
                rejected_reason="unsupported_final_status_and_overclaim",
                metadata=metadata,
            )
            add_row(out, row, f"dpo/{split}", seen_hashes=seen_hashes, counts=counts)
    return out, counts


def merge_rows(dst: dict[str, list[dict[str, Any]]], src: dict[str, list[dict[str, Any]]]) -> None:
    for key, rows in src.items():
        dst[key].extend(rows)


def token_len(sp: spm.SentencePieceProcessor, text: str) -> int:
    return len(sp.encode(text, out_type=int))


def validate_pack(pack_dir: Path, sp: spm.SentencePieceProcessor, *, seq_len: int) -> dict[str, Any]:
    files: dict[str, Any] = {}
    blocking: list[str] = []
    for path in sorted(pack_dir.rglob("*.jsonl")):
        rel_name = str(path.relative_to(pack_dir))
        ids = Counter()
        content_hashes = Counter()
        lengths: list[int] = []
        counts = Counter()
        errors = []
        for line_no, row in enumerate(iter_jsonl(path), start=1):
            ids[str(row.get("example_id") or "")] += 1
            content = visible_content(row)
            content_hashes[canonical_hash(content)] += 1
            if has_safety_issue(content):
                counts["pii_or_mojibake_rows"] += 1
            if rel_name.startswith("sft/") or rel_name.startswith("cpt_lawbook/") or rel_name.startswith("dapt/"):
                texts = [row.get("text") or f"{row.get('prompt', '')}{row.get('completion', '')}"]
            elif rel_name.startswith("dpo/"):
                texts = [f"{row.get('prompt', '')}{row.get('chosen', '')}", f"{row.get('prompt', '')}{row.get('rejected', '')}"]
            elif rel_name.startswith("grpo_numeric/"):
                texts = [f"{row.get('prompt', '')}{row.get('answer', '')}"]
            elif rel_name.startswith("ppo_grounded/"):
                texts = [f"{row.get('prompt', '')}{row.get('reference_answer', '')}"]
            else:
                texts = [content]
            if not content.strip():
                errors.append(f"line {line_no}: empty content")
                continue
            n_tokens = max(token_len(sp, str(text)) for text in texts)
            lengths.append(n_tokens)
            if n_tokens > seq_len:
                counts["gt_seq_len"] += 1
        duplicate_ids = [key for key, value in ids.items() if key and value > 1][:20]
        duplicate_content = sum(1 for value in content_hashes.values() if value > 1)
        lengths.sort()
        item = {
            "count": len(lengths),
            "max_tokens": max(lengths) if lengths else 0,
            "p50_tokens": lengths[len(lengths) // 2] if lengths else 0,
            "p90_tokens": lengths[int((len(lengths) - 1) * 0.9)] if lengths else 0,
            "gt_seq_len": counts["gt_seq_len"],
            "pii_or_mojibake_rows": counts["pii_or_mojibake_rows"],
            "duplicate_example_ids_sample": duplicate_ids,
            "duplicate_content_hash_count": duplicate_content,
            "error_count": len(errors),
            "errors": errors[:20],
        }
        files[rel_name] = item
        if item["gt_seq_len"]:
            blocking.append(f"{rel_name}:gt_seq_len:{item['gt_seq_len']}")
        if item["pii_or_mojibake_rows"]:
            blocking.append(f"{rel_name}:pii_or_mojibake_rows:{item['pii_or_mojibake_rows']}")
        if duplicate_ids:
            blocking.append(f"{rel_name}:duplicate_example_ids")
        if errors:
            blocking.append(f"{rel_name}:errors:{len(errors)}")
    return {
        "created_at": utc_now_iso(),
        "status": "pass" if not blocking else "fail",
        "seq_len": seq_len,
        "files": files,
        "blocking_errors": blocking,
    }


def count_existing_files(pack_dir: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for path in sorted(pack_dir.rglob("*.jsonl")):
        parts = path.relative_to(pack_dir).parts
        if len(parts) != 2:
            continue
        stage, split_file = parts
        split = split_file.replace(".jsonl", "")
        out.setdefault(stage, {})[split] = sum(1 for _ in iter_jsonl(path))
    return out


def write_summary(pack_dir: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# v0.0.9 augmented posttrain suite",
        "",
        f"- status: `{manifest['status']}`",
        f"- output_dir: `{manifest['output_dir']}`",
        f"- base_pack: `{manifest['base_pack']}`",
        "",
        "## Added Train Counts",
        "",
        "| category | sft/train | dpo/train | purpose |",
        "|---|---:|---:|---|",
    ]
    added = manifest["augmentation_counts"]
    lines.append(
        f"| Korean short-answer QA | {added['short_qa']['sft/train']} | 0 | 단답 형식, 기본 한국어 사실 응답 제어 |"
    )
    lines.append(
        f"| Policy position comparison | {added['policy_comparison']['sft/train']} | {added['policy_comparison']['dpo/train']} | 정당정책·선거공약 비교, 과잉단정 억제 |"
    )
    lines.append(
        f"| Bill-review issue QA | {added['bill_review']['sft/train']} | {added['bill_review']['dpo/train']} | 법률안 쟁점·근거·한계 답변 |"
    )
    lines.append(
        f"| Assembly minutes QA/summary | {added['assembly_023']['sft/train'] + added['nikl_assembly_summary']['sft/train']} | {added['assembly_023']['dpo/train']} | 국회 회의록 질의응답·의사록 요약·과잉단정 억제 |"
    )
    lines.extend(
        [
            "",
            "## Design Notes",
            "",
            "- 법전/법률안/공약 자료 기반 합성은 원문 발췌와 메타데이터 안에서만 답하도록 만들었으므로 타당하다고 판단하였다.",
            "- 정당정책·선거공약 비교는 훈련 원천에서 생성하였고 held-out eval source는 사용하지 않았다.",
            "- 법률안 검토보고서는 `022/sublabel` 경로를 사용하였다. v0.0.9 pretrain manifest의 `phase1:022`는 `train/label` 경로를 기록하고 있어 path-level lineage를 분리하였다.",
            "- 국회 회의록 보강은 023 train label을 train 변환으로, 023 val label을 val/eval로만 사용하였다.",
            "- NIKL 국회 요약은 pretrain source family와 겹치므로 train SFT 변환으로만 사용하고 held-out eval로 보고하지 않는다.",
            "- 모든 추가 row는 기존 row와 exact content hash 중복을 제거하였다.",
        ]
    )
    (pack_dir / "augmentation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--election-rag", type=Path, default=DEFAULT_ELECTION_RAG)
    parser.add_argument("--election-pretrain", type=Path, default=DEFAULT_ELECTION_PRETRAIN)
    parser.add_argument("--election-heldout", type=Path, default=DEFAULT_ELECTION_HELDOUT)
    parser.add_argument("--bill-sublabel-dir", type=Path, default=DEFAULT_BILL_SUBLABEL_DIR)
    parser.add_argument("--assembly-023-train-label", type=Path, default=DEFAULT_ASSEMBLY_023_TRAIN_LABEL)
    parser.add_argument("--assembly-023-val-label", type=Path, default=DEFAULT_ASSEMBLY_023_VAL_LABEL)
    parser.add_argument("--nikl-assembly-summary-dir", type=Path, default=DEFAULT_NIKL_ASSEMBLY_SUMMARY_DIR)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--schema-label", default="v0_0_9_augmented_source_grounded")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    base_pack = args.base_pack.resolve()
    out_dir = (args.output_root / f"v0_0_9_posttrain_augmented_source_grounded_{utc_now_id()}").resolve()
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(out_dir)
        shutil.rmtree(out_dir)
    shutil.copytree(base_pack, out_dir)

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer.resolve()))
    seen_hashes = collect_existing_hashes(out_dir)
    all_added: dict[str, list[dict[str, Any]]] = defaultdict(list)

    bill_records = load_bill_records(args.bill_sublabel_dir.resolve(), cap=12000)
    lawbook_rows = load_lawbook_cpt_rows(base_pack)
    election_pretrain_sha = load_text_sha_set(args.election_pretrain.resolve())
    election_heldout_sha = load_text_sha_set(args.election_heldout.resolve())
    election_rows = load_election_rows(
        args.election_rag.resolve(),
        pretrain_text_sha=election_pretrain_sha,
        heldout_text_sha=election_heldout_sha,
    )
    assembly_023_records = load_assembly_023_records(
        args.assembly_023_train_label.resolve(),
        args.assembly_023_val_label.resolve(),
    )
    nikl_assembly_records = load_nikl_assembly_summary_records(args.nikl_assembly_summary_dir.resolve())

    short_rows, short_counts = build_short_qa(
        bill_records=bill_records,
        targets={"train": 1200, "val": 150, "eval": 150},
        seen_hashes=seen_hashes,
    )
    lawbook_short_rows, lawbook_short_counts = build_lawbook_short_qa(
        lawbook_rows=lawbook_rows,
        targets={"train": 3000, "val": 200, "eval": 200},
        seen_hashes=seen_hashes,
    )
    merge_rows(short_rows, lawbook_short_rows)
    merge_rows(all_added, short_rows)

    policy_rows, policy_counts = build_policy_comparisons(
        election_rows=election_rows,
        sft_targets={"train": 2000, "val": 200, "eval": 100},
        dpo_targets={"train": 2000, "val": 200},
        seen_hashes=seen_hashes,
    )
    merge_rows(all_added, policy_rows)

    bill_rows, bill_counts = build_bill_review_qa(
        bill_records=bill_records,
        sft_targets={"train": 2500, "val": 300, "eval": 300},
        dpo_targets={"train": 1500, "val": 200},
        seen_hashes=seen_hashes,
    )
    merge_rows(all_added, bill_rows)

    assembly_023_rows, assembly_023_counts = build_assembly_023_rows(
        records=assembly_023_records,
        sft_targets={"train": 3500, "val": 350, "eval": 350},
        dpo_targets={"train": 1500, "val": 150},
        seen_hashes=seen_hashes,
    )
    merge_rows(all_added, assembly_023_rows)

    nikl_assembly_rows, nikl_assembly_counts = build_nikl_assembly_summary_rows(
        records=nikl_assembly_records,
        targets={"train": 1200},
        seen_hashes=seen_hashes,
    )
    merge_rows(all_added, nikl_assembly_rows)

    for file_key, rows in sorted(all_added.items()):
        stage, split = file_key.split("/")
        write_jsonl(out_dir / stage / f"{split}.jsonl", rows, append=True)

    validation = validate_pack(out_dir, sp, seq_len=args.seq_len)
    base_manifest_path = base_pack / "manifest.json"
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    final_counts = count_existing_files(out_dir)
    added_counts: dict[str, dict[str, int]] = {}
    for category, rows in [
        ("short_qa", short_rows),
        ("policy_comparison", policy_rows),
        ("bill_review", bill_rows),
        ("assembly_023", assembly_023_rows),
        ("nikl_assembly_summary", nikl_assembly_rows),
    ]:
        flat = {}
        for file_key, values in rows.items():
            flat[file_key] = len(values)
        added_counts[category] = flat

    manifest = {
        "created_at": utc_now_iso(),
        "status": validation["status"],
        "dataset_id": out_dir.name,
        "schema_label": args.schema_label,
        "output_dir": rel(out_dir),
        "base_pack": rel(base_pack),
        "base_dataset_id": base_manifest.get("dataset_id") or base_pack.name,
        "tokenizer": rel(args.tokenizer.resolve()),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "source_inputs": {
            "bill_sublabel_dir": rel(args.bill_sublabel_dir.resolve()),
            "election_rag": rel(args.election_rag.resolve()),
            "assembly_023_train_label": rel(args.assembly_023_train_label.resolve()),
            "assembly_023_val_label": rel(args.assembly_023_val_label.resolve()),
            "nikl_assembly_summary_dir": rel(args.nikl_assembly_summary_dir.resolve()),
        },
        "input_fingerprints": {
            "base_pack_manifest": {"path": rel(base_manifest_path.resolve()), "size_bytes": base_manifest_path.stat().st_size},
            "bill_sublabel_dir": {"path": rel(args.bill_sublabel_dir.resolve()), "file_count_sampled": len(bill_records)},
            "election_rag": {"path": rel(args.election_rag.resolve()), "size_bytes": args.election_rag.resolve().stat().st_size},
            "assembly_023_train_label_dir": {
                "path": rel(args.assembly_023_train_label.resolve()),
                "records_loaded": sum(1 for row in assembly_023_records if row.get("source_split") == "train"),
            },
            "assembly_023_val_label_dir": {
                "path": rel(args.assembly_023_val_label.resolve()),
                "records_loaded": sum(1 for row in assembly_023_records if row.get("source_split") == "val"),
            },
            "nikl_assembly_summary_dir": {
                "path": rel(args.nikl_assembly_summary_dir.resolve()),
                "records_loaded": len(nikl_assembly_records),
            },
        },
        "base_counts_before_append": count_existing_files(base_pack),
        "final_counts": final_counts,
        "augmentation_counts": added_counts,
        "generation_audit": {
            "bill_records_loaded": len(bill_records),
            "lawbook_cpt_rows_loaded": len(lawbook_rows),
            "election_rows_loaded": len(election_rows),
            "assembly_023_records_loaded": len(assembly_023_records),
            "nikl_assembly_summary_records_loaded": len(nikl_assembly_records),
            "election_policy_overlap_audit": {
                "eligible_rows": len(election_rows),
                "exact_text_overlap_pretrain_train": sum(1 for row in election_rows if row.get("exact_text_overlap_pretrain_train")),
                "exact_text_overlap_heldout_eval": sum(1 for row in election_rows if row.get("exact_text_overlap_heldout_eval")),
                "non_overlap_with_pretrain_train": sum(1 for row in election_rows if not row.get("exact_text_overlap_pretrain_train")),
                "judgment": (
                    "Policy comparison rows intentionally use train-split election policy source family. "
                    "Most rows overlap exact pretraining text, so they are documented as instruction/preference "
                    "transformations rather than no-overlap factual eval data."
                ),
            },
            "short_qa": dict(short_counts),
            "lawbook_short_qa": dict(lawbook_short_counts),
            "policy_comparison": dict(policy_counts),
            "bill_review": dict(bill_counts),
            "assembly_023": dict(assembly_023_counts),
            "nikl_assembly_summary": dict(nikl_assembly_counts),
        },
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
        "base_gate_required": True,
        "design_judgment": {
            "legal_synthetic_valid": True,
            "reason": (
                "Generated examples are extractive or metadata-grounded. They teach answer format, comparison, "
                "evidence citation, and uncertainty boundaries rather than inventing legal conclusions."
            ),
            "limitations": [
                "Policy comparison source family may overlap with pretraining text where exact no-overlap would leave too few party-policy rows.",
                "Generated DPO rejections are heuristic negatives, not human preference labels.",
                "Bill-review answers do not assert final legislative status.",
                "023/NIKL assembly source families overlap with pretraining and are therefore documented as behavior-shaping posttraining transformations; only 023 val-derived rows are used for posttrain val/eval.",
            ],
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "augmentation_validation_report.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    write_summary(out_dir, manifest)
    print(json.dumps({"output_dir": rel(out_dir), "status": manifest["status"], "augmentation_counts": added_counts}, ensure_ascii=False, indent=2))
    return 0 if validation["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
