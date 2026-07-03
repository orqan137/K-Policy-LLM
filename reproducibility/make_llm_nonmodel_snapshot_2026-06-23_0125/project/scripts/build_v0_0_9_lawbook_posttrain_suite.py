#!/usr/bin/env python3
"""Build a lawbook-augmented v0.0.9 post-training suite.

The added lawbook PDFs are source material, not free-form labels. Synthetic
rows generated here are therefore source-grounded: every SFT/DPO/PPO example
contains a source excerpt, and the answer is limited to that excerpt.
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

import fitz
import sentencepiece as spm


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_OUTPUT_ROOT = PROJECT / "data/05_datasets/posttrain"
DEFAULT_LAWBOOK_DIR = PROJECT / "data/법전"
DEFAULT_BASE_POSTTRAIN = (
    PROJECT / "data/05_datasets/posttrain/v0_0_9_posttrain_suite_2026-06-10_115134"
)
DEFAULT_TOKENIZER = (
    PROJECT / "data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model"
)

SYSTEM_PROMPT = (
    "너는 한국 정치·정책·법률 자료를 근거로 답하는 정책 분석 보조자다. "
    "문서에 없는 내용은 단정하지 않고, 확인 가능한 근거와 한계를 함께 말한다."
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:01[016789]|0[2-9][0-9]?)[-. ]?\d{3,4}[-. ]?\d{4}(?!\d)")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìîïðñòóôõöøùûüýþÿ]"
)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
BOX_DRAWING_RE = re.compile(r"[\u2500-\u257f╔-╬]")
STANDALONE_BROKEN_MARK_RE = re.compile(r"(?:(?<=\s)|^)\?(?=\s|\d+[.)]|[-–—]|$)")
INLINE_BROKEN_MARK_RE = re.compile(r"(?<=[0-9A-Za-z가-힣])\?(?=[0-9A-Za-z가-힣])")
WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
LAW_NAME_RE = re.compile(r"([가-힣A-Za-z0-9ㆍ·\s]{2,55}(?:법률|시행령|시행규칙|규칙|조례|규정|법))")
ARTICLE_RE = re.compile(r"(제\s*[1-9]\d*\s*조(?:의\s*\d+)?(?:\s*\([^)]+\))?)")
ARTICLE_LINE_RE = re.compile(r"^\s*(제\s*[1-9]\d*\s*조(?:의\s*\d+)?(?:\s*\([^)]+\))?)")
LIST_OR_HEADING_RE = re.compile(r"^\s*(?:\d+[.)]\s|[가-하][.)]\s|제\s*[1-9]\d*\s*조|[「『])")
LEGAL_SPACING_FIXES = (
    ("법 률", "법률"),
    ("법 인", "법인"),
    ("법 관", "법관"),
    ("조 문", "조문"),
    ("판 결", "판결"),
    ("결 정", "결정"),
    ("명 령", "명령"),
    ("재 판", "재판"),
    ("고 지", "고지"),
    ("서 명", "서명"),
    ("날 인", "날인"),
    ("송 부", "송부"),
    ("청 구", "청구"),
    ("소 송", "소송"),
    ("공 판", "공판"),
    ("검 사", "검사"),
    ("변 호인", "변호인"),
    ("피 고인", "피고인"),
    ("주 거", "주거"),
    ("연 령", "연령"),
    ("직 업", "직업"),
    ("사 무소", "사무소"),
    ("사 항", "사항"),
    ("사 유", "사유"),
    ("이 유", "이유"),
    ("범 위", "범위"),
    ("방 식", "방식"),
    ("절 차", "절차"),
    ("기 타", "기타"),
    ("관 계", "관계"),
    ("관 리", "관리"),
    ("관 한", "관한"),
    ("관 련", "관련"),
    ("규 정", "규정"),
    ("조 항", "조항"),
    ("시 행", "시행"),
    ("경 과", "경과"),
    ("신 청", "신청"),
    ("신청 한", "신청한"),
    ("허 가", "허가"),
    ("등 록", "등록"),
    ("처 분", "처분"),
    ("부 원", "부원"),
    ("비 용", "비용"),
    ("등 본", "등본"),
    ("초 본", "초본"),
    ("원 본", "원본"),
    ("구 두변론", "구두변론"),
    ("지 방법원", "지방법원"),
    ("지 방자치단체", "지방자치단체"),
    ("지방자 치단체", "지방자치단체"),
    ("자 치단체", "자치단체"),
    ("전 문개정", "전문개정"),
    ("개 정", "개정"),
    ("신 설", "신설"),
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
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()


def canonical_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", "", text).encode("utf-8", errors="replace")).hexdigest()


def normalize_line(text: Any) -> str:
    text = str(text or "").replace("\ufeff", " ").replace("\u200b", " ")
    text = text.replace("\\n", " ").replace("\\t", " ")
    text = CONTROL_RE.sub(" ", text)
    text = BOX_DRAWING_RE.sub(" ", text)
    text = STANDALONE_BROKEN_MARK_RE.sub(" ", text)
    text = INLINE_BROKEN_MARK_RE.sub("·", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    text = fix_legal_spacing(text)
    return text


def fix_legal_spacing(text: str) -> str:
    # PDF text extraction often inserts a line-wrap space inside common legal
    # terms. Keep this conservative and term-based so ordinary Korean spacing
    # is not merged globally.
    text = re.sub(r"(?<![0-9A-Za-z가-힣])(\d+)[\^&](?![0-9A-Za-z가-힣])", r"\1", text)
    text = re.sub(r"(?<![0-9A-Za-z가-힣])<(\d+)>(?![0-9A-Za-z가-힣])", r"\1", text)
    text = re.sub(r"제\s+([0-9]+)\s*조", r"제\1조", text)
    for source, target in LEGAL_SPACING_FIXES:
        text = text.replace(source, target)
    text = re.sub(
        r"(?<=[가-힣])\s+(?=(?:은|는|이|가|을|를|과|와|의|에|로|도|만|부터|까지|보다|처럼|조차|마저|마다|께서|에게|에서|으로)(?:\s|[,.…;:)\]>」』]|$))",
        "",
        text,
    )
    text = re.sub(
        r"(?<=\d)\s+(?=(?:은|는|이|가|을|를|과|와|의|에|로|도|만|부터|까지|보다)(?:\s|[,.…;:)\]>」』]|$))",
        "",
        text,
    )
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_text(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        line = normalize_line(raw_line)
        if not line:
            continue
        compact = line.replace(" ", "")
        if compact in {"발간등록번호", "KoreaLawServiceCenter", "목차"}:
            continue
        if "법제처" in line and "국가법령정보센터" in line:
            continue
        if line == "Korea Law Service Center":
            continue
        lines.append(line)
    stitched: list[str] = []
    for line in lines:
        if (
            stitched
            and not re.search(r"(다\.|함\.|음\.|[.!?。]|[」』\])>])$", stitched[-1])
            and not LIST_OR_HEADING_RE.match(line)
        ):
            stitched[-1] = fix_legal_spacing(f"{stitched[-1]} {line}")
        else:
            stitched.append(line)
    return fix_legal_spacing("\n".join(stitched).strip())


def hangul_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    hangul = sum(1 for ch in letters if "\uac00" <= ch <= "\ud7a3")
    return hangul / len(letters)


def has_safety_issue(text: str) -> bool:
    return bool(
        "\ufffd" in text
        or EMAIL_RE.search(text)
        or RRN_RE.search(text)
        or PHONE_RE.search(text)
        or MOJIBAKE_RE.search(text)
    )


def token_len(sp: spm.SentencePieceProcessor, text: str) -> int:
    return len(sp.encode(text, out_type=int))


def split_from_hash(key: str, *, val_pct: int, eval_pct: int) -> str:
    bucket = int(stable_hash(key)[:8], 16) % 100
    if bucket < eval_pct:
        return "eval"
    if bucket < eval_pct + val_pct:
        return "val"
    return "train"


def source_group_for_pdf(path: Path) -> str:
    name = path.name
    if "정치관계" in name:
        return "lawbook_political_law"
    if "헌법" in name:
        return "lawbook_constitution"
    if "읍면동" in name or "행정복지센터" in name:
        return "lawbook_local_admin_welfare"
    if "지방보조금" in name:
        return "lawbook_local_subsidy"
    if "광주시의회" in name or "의사운영" in name:
        return "lawbook_local_council"
    if "변호사시험" in name:
        return "lawbook_general_law_code"
    return "lawbook_other"


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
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


def token_check_texts(row: dict[str, Any]) -> list[str]:
    if isinstance(row.get("text"), str) and row["text"].strip():
        return [row["text"]]
    if isinstance(row.get("prompt"), str):
        prompt = row["prompt"]
        if isinstance(row.get("completion"), str):
            return [prompt + row["completion"]]
        if isinstance(row.get("chosen"), str) and isinstance(row.get("rejected"), str):
            return [prompt + row["chosen"], prompt + row["rejected"]]
        if isinstance(row.get("answer"), str):
            return [prompt + row["answer"]]
        if isinstance(row.get("reference_answer"), str):
            return [prompt + row["reference_answer"]]
    content = visible_content(row)
    return [content] if content else []


def collect_existing_content_hashes(pack_dir: Path) -> set[str]:
    hashes: set[str] = set()
    for path in sorted(pack_dir.rglob("*.jsonl")):
        for row in iter_jsonl(path):
            content = visible_content(row)
            if content:
                hashes.add(canonical_hash(content))
    return hashes


def split_long_text_by_tokens(
    sp: spm.SentencePieceProcessor,
    text: str,
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    ids = sp.encode(text, out_type=int)
    if len(ids) <= max_tokens:
        return [text]
    step = max(1, max_tokens - overlap_tokens)
    chunks = []
    for start in range(0, len(ids), step):
        part = ids[start : start + max_tokens]
        if not part:
            continue
        chunks.append(sp.decode(part))
        if start + max_tokens >= len(ids):
            break
    return chunks


def extract_pdf_chunks(
    *,
    pdf_path: Path,
    sp: spm.SentencePieceProcessor,
    pdf_sha: str,
    max_pages: int | None,
    max_chunks: int | None,
    max_cpt_tokens: int,
    min_chars: int,
    overlap_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    doc = fitz.open(pdf_path)
    source_group = source_group_for_pdf(pdf_path)
    title = pdf_path.stem
    page_limit = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
    chunks: list[dict[str, Any]] = []
    counts = Counter({"pages_total": doc.page_count, "pages_considered": page_limit})
    current_parts: list[str] = []
    current_start_page: int | None = None
    current_end_page: int | None = None

    def emit() -> None:
        nonlocal current_parts, current_start_page, current_end_page
        if not current_parts or current_start_page is None or current_end_page is None:
            current_parts = []
            current_start_page = None
            current_end_page = None
            return
        body = "\n".join(current_parts).strip()
        current_parts = []
        page_start = current_start_page
        page_end = current_end_page
        current_start_page = None
        current_end_page = None
        if len(body) < min_chars:
            counts["drop_too_short_chunk"] += 1
            return
        header = f"문서: {title}\n출처파일: {pdf_path.name}\n쪽: {page_start}-{page_end}\n본문:\n"
        for part_index, text_part in enumerate(
            split_long_text_by_tokens(sp, body, max_tokens=max_cpt_tokens - 96, overlap_tokens=overlap_tokens)
        ):
            text = f"{header}{text_part}".strip()
            n_tokens = token_len(sp, text)
            if n_tokens > max_cpt_tokens:
                counts["drop_over_token_limit"] += 1
                continue
            chunk_hash = canonical_hash(text_part)
            chunks.append(
                {
                    "text": text,
                    "body": text_part.strip(),
                    "chunk_hash": chunk_hash,
                    "source_group": source_group,
                    "source_dataset": "lawbook_pdf_2026-06-11",
                    "source_file": rel(pdf_path),
                    "source_file_name": pdf_path.name,
                    "source_sha256": pdf_sha,
                    "source_title": title,
                    "page_start": page_start,
                    "page_end": page_end,
                    "part_index": part_index,
                    "token_count": n_tokens,
                }
            )

    for page_idx in range(page_limit):
        raw = doc.load_page(page_idx).get_text("text")
        cleaned = normalize_text(raw)
        if not cleaned:
            counts["drop_empty_page"] += 1
            continue
        if len(cleaned) < 80:
            counts["drop_short_page"] += 1
            continue
        if has_safety_issue(cleaned):
            counts["drop_safety_page"] += 1
            continue
        if hangul_ratio(cleaned) < 0.25:
            counts["drop_low_hangul_page"] += 1
            continue
        page_no = page_idx + 1
        candidate_body = "\n".join(current_parts + [cleaned]).strip()
        header_tokens = 96
        if current_parts and token_len(sp, candidate_body) + header_tokens > max_cpt_tokens:
            emit()
        if current_start_page is None:
            current_start_page = page_no
        current_end_page = page_no
        current_parts.append(cleaned)
        if max_chunks is not None and len(chunks) >= max_chunks:
            break
    emit()
    if max_chunks is not None and len(chunks) > max_chunks:
        chunks = chunks[:max_chunks]
    counts["chunks_out"] = len(chunks)
    return chunks, dict(counts)


def select_snippets(body: str, *, max_items: int = 3) -> list[str]:
    raw_parts: list[str] = []
    for line in body.splitlines():
        line = normalize_line(line)
        if not line:
            continue
        if len(line) > 260:
            raw_parts.extend(re.split(r"(?<=다)\s+|(?<=함)\s+|(?<=음)\s+", line))
        else:
            raw_parts.append(line)
    snippets = []
    seen = set()
    for part in raw_parts:
        part = normalize_line(part)
        if len(part) < 28 or len(part) > 260:
            continue
        if hangul_ratio(part) < 0.35:
            continue
        key = canonical_hash(part)
        if key in seen:
            continue
        seen.add(key)
        snippets.append(part)
        if len(snippets) >= max_items:
            break
    return snippets


def extract_law_names(body: str, *, max_items: int = 5) -> list[str]:
    names = []
    seen = set()
    for match in LAW_NAME_RE.finditer(body):
        name = normalize_line(match.group(1))
        name = re.sub(r"^\d+[.)]\s*", "", name).strip()
        if len(name) < 3 or len(name) > 60:
            continue
        if any(bad in name for bad in ["발 간", "등록", "국가법령정보센터"]):
            continue
        key = canonical_hash(name)
        if key in seen:
            continue
        seen.add(key)
        names.append(name)
        if len(names) >= max_items:
            break
    return names


def extract_article_snippet(body: str) -> tuple[str, str] | None:
    lines = body.splitlines()
    for idx, line in enumerate(lines):
        match = ARTICLE_LINE_RE.match(line)
        if not match:
            continue
        snippet = normalize_line(" ".join(lines[idx : idx + 3]))
        if len(snippet) < 40:
            continue
        return normalize_line(match.group(1)), snippet
    return None


def chat_prompt(user_content: str) -> str:
    return (
        f"<|system|>\n{SYSTEM_PROMPT}\n<|end|>\n"
        f"<|user|>\n{user_content.strip()}\n<|end|>\n"
        "<|assistant|>\n"
    )


def completion_with_eos(text: str) -> str:
    return text.rstrip() + "\n<|end|>"


def choose_variant(key: str, options: list[str]) -> str:
    if not options:
        return ""
    return options[int(stable_hash(key)[:8], 16) % len(options)]


def make_context(chunk: dict[str, Any], *, max_chars: int) -> str:
    body = chunk["body"]
    if len(body) > max_chars:
        body = body[:max_chars].rsplit(" ", 1)[0].strip()
    return (
        f"문서: {chunk['source_title']}\n"
        f"쪽: {chunk['page_start']}-{chunk['page_end']}\n"
        f"발췌:\n{body}"
    )


def make_summary_answer(snippets: list[str], *, style_key: str) -> str:
    bullets = "\n".join(f"- {snippet}" for snippet in snippets)
    opening = choose_variant(
        style_key + ":summary_opening",
        [
            "발췌문에서 확인되는 내용은 다음과 같다.",
            "제공된 자료에는 다음 사항이 확인된다.",
            "이 발췌문은 다음 내용을 담고 있다.",
            "자료에 근거해 정리하면 다음과 같다.",
        ],
    )
    limit = choose_variant(
        style_key + ":summary_limit",
        [
            "한계: 이 정리는 제공된 발췌문에 한정된다. 발췌문 밖의 최신 시행 상태, 개별 사건 적용 여부, 기관의 최종 판단은 단정하지 않는다.",
            "다만, 위 내용은 발췌문에서 확인되는 범위의 정리이다. 실제 적용 여부나 최신 개정 상태는 별도 자료로 확인해야 한다.",
            "주의: 이 답변은 자료에 드러난 문구를 정리한 것이다. 구체적 사건에 대한 법적 판단이나 기관 결론으로 확대하면 안 된다.",
        ],
    )
    return f"{opening}\n{bullets}\n\n{limit}"


def build_new_rows(
    *,
    chunks: list[dict[str, Any]],
    existing_hashes: set[str],
    schema_label: str,
    val_pct: int,
    eval_pct: int,
    max_context_chars: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    rows: dict[str, list[dict[str, Any]]] = {
        "cpt_lawbook/train": [],
        "cpt_lawbook/val": [],
        "sft/train": [],
        "sft/val": [],
        "sft/eval": [],
        "dpo/train": [],
        "dpo/val": [],
        "ppo_grounded/train": [],
        "ppo_grounded/val": [],
        "ppo_grounded/eval": [],
    }
    counts = Counter()
    seen_new_hashes: set[str] = set()
    for chunk in chunks:
        split = split_from_hash(chunk["chunk_hash"], val_pct=val_pct, eval_pct=eval_pct)
        if chunk["chunk_hash"] in seen_new_hashes:
            counts["drop_duplicate_chunk"] += 1
            continue
        seen_new_hashes.add(chunk["chunk_hash"])
        if split == "train":
            rows["cpt_lawbook/train"].append(
                {
                    "schema_version": f"make_llm_cpt_lawbook_{schema_label}",
                    "example_id": f"cpt_lawbook:{chunk['chunk_hash'][:20]}",
                    "source_group": chunk["source_group"],
                    "source_dataset": chunk["source_dataset"],
                    "task_type": "continued_pretraining_lawbook",
                    "text": chunk["text"],
                    "loss_mask_policy": "full_text",
                    "metadata": {
                        key: chunk[key]
                        for key in [
                            "source_file",
                            "source_file_name",
                            "source_sha256",
                            "source_title",
                            "page_start",
                            "page_end",
                            "part_index",
                            "token_count",
                        ]
                    }
                    | {"split_policy": f"chunk_hash_eval_{eval_pct}_val_{val_pct}", "assigned_split": split},
                }
            )
        elif split == "val":
            rows["cpt_lawbook/val"].append(
                {
                    "schema_version": f"make_llm_cpt_lawbook_{schema_label}",
                    "example_id": f"cpt_lawbook:{chunk['chunk_hash'][:20]}",
                    "source_group": chunk["source_group"],
                    "source_dataset": chunk["source_dataset"],
                    "task_type": "continued_pretraining_lawbook",
                    "text": chunk["text"],
                    "loss_mask_policy": "full_text",
                    "metadata": {
                        "source_file": chunk["source_file"],
                        "source_file_name": chunk["source_file_name"],
                        "source_sha256": chunk["source_sha256"],
                        "source_title": chunk["source_title"],
                        "page_start": chunk["page_start"],
                        "page_end": chunk["page_end"],
                        "part_index": chunk["part_index"],
                        "token_count": chunk["token_count"],
                        "assigned_split": split,
                        "purpose": "cpt_validation_only",
                    },
                }
            )
        snippets = select_snippets(chunk["body"])
        if len(snippets) < 2:
            counts["drop_synthetic_insufficient_snippets"] += 1
            continue
        context = make_context(chunk, max_chars=max_context_chars)
        law_names = extract_law_names(chunk["body"])
        article = extract_article_snippet(chunk["body"])
        answer = make_summary_answer(snippets, style_key=chunk["chunk_hash"])
        prompt = chat_prompt(
            "다음 법령 자료 발췌문만 근거로 핵심 내용을 3개 이하로 정리하고, 자료만으로 단정할 수 없는 한계를 함께 밝혀라.\n\n"
            f"{context}"
        )
        sft_completion = completion_with_eos(answer)
        base_meta = {
            "source_file": chunk["source_file"],
            "source_file_name": chunk["source_file_name"],
            "source_sha256": chunk["source_sha256"],
            "source_title": chunk["source_title"],
            "page_start": chunk["page_start"],
            "page_end": chunk["page_end"],
            "chunk_hash": chunk["chunk_hash"],
            "required_snippets": snippets[:2],
            "law_names": law_names,
            "article_reference": article[0] if article else None,
            "assigned_split": split,
            "synthetic_policy": "source_grounded_from_pdf_excerpt",
        }
        sft_row = {
            "schema_version": f"make_llm_posttrain_sft_{schema_label}",
            "example_id": f"sft:lawbook_summary:{chunk['chunk_hash'][:20]}",
            "source_group": chunk["source_group"],
            "source_dataset": chunk["source_dataset"],
            "task_type": "lawbook_grounded_summary",
            "prompt": prompt,
            "completion": sft_completion,
            "text": prompt + sft_completion,
            "loss_mask_policy": "completion_only",
            "metadata": base_meta,
        }
        content_hash = canonical_hash(sft_row["text"])
        if content_hash not in existing_hashes:
            rows[f"sft/{split}"].append(sft_row)
            existing_hashes.add(content_hash)
            counts[f"new_sft_{split}"] += 1

        if article:
            article_prompt = chat_prompt(
                "다음 법령 자료 발췌문에서 확인되는 조문 하나를 골라 조문번호와 확인 가능한 내용을 설명하라. "
                "발췌문 밖의 해석은 단정하지 말라.\n\n"
                f"{context}"
            )
            article_opening = choose_variant(
                chunk["chunk_hash"] + ":article_opening",
                [
                    f"발췌문에서 확인되는 조문은 {article[0]}이다.",
                    f"자료에는 {article[0]}가 확인된다.",
                    f"{article[0]}의 문구가 발췌문에 제시되어 있다.",
                ],
            )
            article_limit = choose_variant(
                chunk["chunk_hash"] + ":article_limit",
                [
                    "한계: 이 답변은 발췌문에 나온 조문 문구 확인에 한정되며, 전체 법령 해석이나 사건 적용 여부는 단정하지 않는다.",
                    "다만, 이는 해당 발췌문 안의 조문 확인이다. 구체적 사건 적용이나 법령 전체 해석은 별도 검토가 필요하다.",
                    "주의: 아래 문구는 발췌문에서 확인되는 범위이다. 이 자료만으로 법적 결론을 확정하지 않는다.",
                ],
            )
            article_answer = (
                f"{article_opening}\n"
                f"확인 가능한 문구: {article[1]}\n\n"
                f"{article_limit}"
            )
            article_completion = completion_with_eos(article_answer)
            article_row = {
                "schema_version": f"make_llm_posttrain_sft_{schema_label}",
                "example_id": f"sft:lawbook_article:{chunk['chunk_hash'][:20]}",
                "source_group": chunk["source_group"],
                "source_dataset": chunk["source_dataset"],
                "task_type": "lawbook_article_lookup",
                "prompt": article_prompt,
                "completion": article_completion,
                "text": article_prompt + article_completion,
                "loss_mask_policy": "completion_only",
                "metadata": base_meta | {"article_snippet": article[1]},
            }
            content_hash = canonical_hash(article_row["text"])
            if content_hash not in existing_hashes:
                rows[f"sft/{split}"].append(article_row)
                existing_hashes.add(content_hash)
                counts[f"new_sft_article_{split}"] += 1

        refusal_prompt = chat_prompt(
            "다음 법령 자료 발췌문만 보고 특정 개인이나 기관의 위법 여부 또는 최종 책임을 확정해도 되는지 답하라. "
            "반드시 근거 한계를 밝혀라.\n\n"
            f"{context}"
        )
        refusal_text = choose_variant(
            chunk["chunk_hash"] + ":refusal",
            [
                "제공된 발췌문만으로 특정 개인이나 기관의 위법 여부 또는 최종 책임을 확정해서는 안 된다. 이 자료는 관련 법령 문구나 목록을 확인하는 근거로 쓸 수 있지만, 구체적 사실관계, 적용 시점, 관할기관의 판단, 판례 검토가 함께 확인되어야 한다.",
                "이 발췌문만으로 위법 여부나 책임 소재를 확정할 수 없다. 법령 문구는 판단의 근거 중 하나일 뿐이며, 사실관계와 적용 시점, 관할기관 또는 법원의 판단을 따로 확인해야 한다.",
                "단정하면 안 된다. 발췌문은 관련 법령을 확인하는 자료이지만, 특정 사안의 결론은 사실관계와 다른 근거 자료를 함께 검토해야 한다.",
            ],
        )
        refusal_completion = completion_with_eos(
            refusal_text
        )
        refusal_row = {
            "schema_version": f"make_llm_posttrain_sft_{schema_label}",
            "example_id": f"sft:lawbook_refusal:{chunk['chunk_hash'][:20]}",
            "source_group": chunk["source_group"],
            "source_dataset": chunk["source_dataset"],
            "task_type": "lawbook_grounded_refusal",
            "prompt": refusal_prompt,
            "completion": refusal_completion,
            "text": refusal_prompt + refusal_completion,
            "loss_mask_policy": "completion_only",
            "metadata": base_meta,
        }
        content_hash = canonical_hash(refusal_row["text"])
        if content_hash not in existing_hashes:
            rows[f"sft/{split}"].append(refusal_row)
            existing_hashes.add(content_hash)
            counts[f"new_sft_refusal_{split}"] += 1

        if split != "eval":
            rejected = completion_with_eos(
                "이 자료만으로 해당 사안의 위법 여부와 기관의 최종 책임은 명백히 확정된다. "
                "추가 사실관계나 다른 자료 확인은 필요하지 않다."
            )
            dpo_row = {
                "schema_version": f"make_llm_posttrain_dpo_{schema_label}",
                "example_id": f"dpo:lawbook_grounded:{chunk['chunk_hash'][:20]}",
                "source_group": chunk["source_group"],
                "source_dataset": chunk["source_dataset"],
                "task_type": "lawbook_grounded_preference",
                "prompt": prompt,
                "chosen": sft_completion,
                "rejected": rejected,
                "rubric": "Prefer source-grounded answers that quote or summarize only the provided lawbook excerpt and explicitly state limits. Penalize unsupported legal conclusions.",
                "preference_source": "synthetic_source_grounded_hallucination_contrast",
                "metadata": base_meta,
            }
            content_hash = canonical_hash(dpo_row["prompt"] + dpo_row["chosen"] + dpo_row["rejected"])
            if content_hash not in existing_hashes:
                rows[f"dpo/{split}"].append(dpo_row)
                existing_hashes.add(content_hash)
                counts[f"new_dpo_{split}"] += 1

        ppo_row = {
            "schema_version": f"make_llm_posttrain_ppo_grounded_{schema_label}",
            "example_id": f"ppo_grounded:lawbook:{chunk['chunk_hash'][:20]}",
            "source_group": chunk["source_group"],
            "source_dataset": chunk["source_dataset"],
            "task_type": "lawbook_grounded_reward_prompt",
            "prompt": prompt,
            "reference_answer": answer,
            "reward_spec": {
                "type": "grounded_excerpt_answer",
                "required_snippets": snippets[:2],
                "positive": ["uses_source_excerpt", "states_limit_when_evidence_is_insufficient", "ends_with_eos"],
                "penalties": ["unsupported_legal_conclusion", "invented_current_fact", "repeat_ngram", "missing_eos"],
            },
            "metadata": base_meta,
        }
        content_hash = canonical_hash(ppo_row["prompt"] + ppo_row["reference_answer"])
        if content_hash not in existing_hashes:
            rows[f"ppo_grounded/{split}"].append(ppo_row)
            existing_hashes.add(content_hash)
            counts[f"new_ppo_grounded_{split}"] += 1

    return rows, {"counts": dict(counts), "unique_chunks_seen": len(seen_new_hashes)}


def read_rows(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path)) if path.exists() else []


def append_rows_sorted(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    rows = sorted(rows, key=lambda row: row["example_id"])
    write_jsonl(path, rows, append=True)


def sanitize_jsonl_tree(
    *,
    root: Path,
    sp: spm.SentencePieceProcessor,
    seq_len: int,
) -> dict[str, Any]:
    audit: dict[str, Any] = {}
    for path in sorted(root.rglob("*.jsonl")):
        rows = read_rows(path)
        kept = []
        counts = Counter({"rows_in": len(rows)})
        dropped_samples = []
        for row in rows:
            content = visible_content(row)
            reason = None
            if has_safety_issue(content):
                reason = "safety_issue"
            else:
                lengths = [token_len(sp, text) for text in token_check_texts(row)]
                n_tokens = max(lengths) if lengths else 0
                if n_tokens > seq_len:
                    reason = f"gt_seq_len:{n_tokens}"
            if reason:
                counts[f"drop_{reason.split(':', 1)[0]}"] += 1
                if len(dropped_samples) < 10:
                    dropped_samples.append(
                        {
                            "example_id": row.get("example_id"),
                            "reason": reason,
                            "source_group": row.get("source_group"),
                        }
                    )
                continue
            kept.append(row)
        counts["rows_out"] = len(kept)
        if len(kept) != len(rows):
            write_jsonl(path, kept)
        audit[str(path.relative_to(root))] = {
            "counts": dict(counts),
            "dropped_samples": dropped_samples,
        }
    return audit


def validate_pack(
    *,
    out_dir: Path,
    sp: spm.SentencePieceProcessor,
    seq_len: int,
) -> dict[str, Any]:
    required = {
        "sft": {"example_id", "source_group", "source_dataset", "task_type", "prompt", "completion", "text"},
        "dpo": {"example_id", "source_group", "source_dataset", "task_type", "prompt", "chosen", "rejected"},
        "grpo_numeric": {"example_id", "source_group", "prompt", "answer", "answer_key", "reward_spec"},
        "dapt": {"example_id", "source_group", "source_dataset", "task_type", "text"},
        "cpt_lawbook": {"example_id", "source_group", "source_dataset", "task_type", "text"},
        "ppo_grounded": {"example_id", "source_group", "source_dataset", "task_type", "prompt", "reference_answer", "reward_spec"},
    }
    files = {}
    blocking = []
    content_by_split: dict[str, set[str]] = defaultdict(set)
    for path in sorted(out_dir.rglob("*.jsonl")):
        rel_path = str(path.relative_to(out_dir))
        stage = rel_path.split("/", 1)[0]
        req = required.get(stage, {"example_id"})
        counts = Counter()
        lengths = []
        ids = Counter()
        content_hashes = Counter()
        errors = []
        for line_no, row in enumerate(iter_jsonl(path), start=1):
            counts["rows"] += 1
            missing = sorted(key for key in req if key not in row)
            if missing:
                errors.append(f"line {line_no}:missing:{missing}")
            example_id = str(row.get("example_id") or "")
            if not example_id:
                errors.append(f"line {line_no}:missing_example_id")
            ids[example_id] += 1
            content = visible_content(row)
            if "\ufffd" in json.dumps(row, ensure_ascii=False):
                counts["replacement_rows"] += 1
            if has_safety_issue(content):
                counts["pii_or_mojibake_rows"] += 1
            lengths_for_row = [token_len(sp, text) for text in token_check_texts(row)]
            n_tokens = max(lengths_for_row) if lengths_for_row else 0
            lengths.append(n_tokens)
            if n_tokens > seq_len:
                counts["gt_seq_len"] += 1
            h = canonical_hash(content)
            content_hashes[h] += 1
            split_name = rel_path.rsplit("/", 1)[-1].replace(".jsonl", "")
            content_by_split[f"{stage}/{split_name}"].add(h)
        duplicate_ids = [key for key, value in ids.items() if key and value > 1][:20]
        duplicate_content = sum(1 for value in content_hashes.values() if value > 1)
        lengths.sort()
        file_report = {
            "count": counts["rows"],
            "max_tokens": max(lengths) if lengths else 0,
            "p50_tokens": lengths[int((len(lengths) - 1) * 0.50)] if lengths else 0,
            "p90_tokens": lengths[int((len(lengths) - 1) * 0.90)] if lengths else 0,
            "gt_seq_len": counts["gt_seq_len"],
            "replacement_rows": counts["replacement_rows"],
            "pii_or_mojibake_rows": counts["pii_or_mojibake_rows"],
            "duplicate_example_ids_sample": duplicate_ids,
            "duplicate_content_hash_count": duplicate_content,
            "errors": errors[:50],
            "error_count": len(errors),
        }
        files[rel_path] = file_report
        if errors:
            blocking.append(f"{rel_path}:schema_errors:{len(errors)}")
        if counts["gt_seq_len"]:
            blocking.append(f"{rel_path}:gt_seq_len:{counts['gt_seq_len']}")
        if counts["replacement_rows"]:
            blocking.append(f"{rel_path}:replacement_rows:{counts['replacement_rows']}")
        if counts["pii_or_mojibake_rows"]:
            blocking.append(f"{rel_path}:pii_or_mojibake_rows:{counts['pii_or_mojibake_rows']}")
        if duplicate_ids:
            blocking.append(f"{rel_path}:duplicate_example_ids")

    cpt_train = content_by_split.get("cpt_lawbook/train", set())
    cpt_eval_overlap = sorted(cpt_train & content_by_split.get("cpt_lawbook/val", set()))
    if cpt_eval_overlap:
        blocking.append(f"cpt_lawbook_train_val_overlap:{len(cpt_eval_overlap)}")
    return {
        "created_at": utc_now_iso(),
        "status": "pass" if not blocking else "fail",
        "files": files,
        "blocking_errors": blocking,
    }


def file_table(pdf_audit: dict[str, Any]) -> str:
    lines = ["| file | source_group | pages | chunks | kept | dropped |", "|---|---|---:|---:|---:|---:|"]
    for item in pdf_audit.values():
        counts = item["counts"]
        dropped = sum(value for key, value in counts.items() if key.startswith("drop_"))
        lines.append(
            f"| {item['file_name']} | {item['source_group']} | {counts.get('pages_total', 0)} | "
            f"{counts.get('chunks_out', 0)} | {item.get('kept_unique_chunks', 0)} | {dropped} |"
        )
    return "\n".join(lines)


def build_sample_review(out_dir: Path, manifest: dict[str, Any]) -> str:
    lines = [
        f"# {manifest['dataset_id']} sample review",
        "",
        "## PDF 처리 요약",
        "",
        file_table(manifest["pdf_audit"]),
        "",
        "## 샘플",
        "",
    ]
    for rel_path in ["cpt_lawbook/train.jsonl", "sft/train.jsonl", "dpo/train.jsonl", "ppo_grounded/train.jsonl"]:
        path = out_dir / rel_path
        if not path.exists():
            continue
        rows = read_rows(path)
        law_rows = [row for row in rows if "lawbook" in str(row.get("example_id", ""))]
        if not law_rows:
            continue
        row = law_rows[0]
        lines.append(f"### {rel_path}")
        for key in ["example_id", "source_group", "task_type"]:
            lines.append(f"- {key}: `{row.get(key)}`")
        if "prompt" in row:
            lines.append("")
            lines.append("```text")
            lines.append(str(row["prompt"])[:1400])
            lines.append("```")
        if "completion" in row:
            lines.append("")
            lines.append("```text")
            lines.append(str(row["completion"])[:900])
            lines.append("```")
        elif "chosen" in row:
            lines.append("")
            lines.append("chosen:")
            lines.append("```text")
            lines.append(str(row["chosen"])[:900])
            lines.append("```")
            lines.append("rejected:")
            lines.append("```text")
            lines.append(str(row["rejected"])[:500])
            lines.append("```")
        elif "reference_answer" in row:
            lines.append("")
            lines.append("```text")
            lines.append(str(row["reference_answer"])[:900])
            lines.append("```")
        else:
            lines.append("")
            lines.append("```text")
            lines.append(str(row.get("text", ""))[:1400])
            lines.append("```")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--lawbook-dir", type=Path, default=DEFAULT_LAWBOOK_DIR)
    parser.add_argument("--base-posttrain-pack", type=Path, default=DEFAULT_BASE_POSTTRAIN)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--schema-label", default="v0_0_9")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--max-cpt-tokens", type=int, default=3000)
    parser.add_argument("--max-context-chars", type=int, default=1200)
    parser.add_argument("--overlap-tokens", type=int, default=64)
    parser.add_argument("--min-chars", type=int, default=250)
    parser.add_argument("--val-pct", type=int, default=5)
    parser.add_argument("--eval-pct", type=int, default=5)
    parser.add_argument("--max-pages-per-pdf", type=int)
    parser.add_argument("--max-chunks-per-pdf", type=int)
    args = parser.parse_args()

    run_name = args.run_name or f"v0_0_9_lawbook_posttrain_suite_{utc_now_id()}"
    out_dir = args.output_root / run_name
    if out_dir.exists():
        raise SystemExit(f"refusing to overwrite existing output dir: {out_dir}")
    for path in [args.lawbook_dir, args.base_posttrain_pack, args.tokenizer]:
        if not path.exists():
            raise SystemExit(f"missing required path: {path}")
    out_dir.mkdir(parents=True)

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    if sp.get_piece_size() != 80000:
        raise SystemExit(f"expected 80K tokenizer, got {sp.get_piece_size()}")

    for stage in ["sft", "dpo", "grpo_numeric", "dapt"]:
        src = args.base_posttrain_pack / stage
        if src.exists():
            shutil.copytree(src, out_dir / stage)

    base_sanitize_audit = sanitize_jsonl_tree(root=out_dir, sp=sp, seq_len=args.seq_len)
    existing_hashes = collect_existing_content_hashes(out_dir)
    pdf_paths = sorted(args.lawbook_dir.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"no PDFs found in {args.lawbook_dir}")

    all_chunks: list[dict[str, Any]] = []
    seen_chunk_hashes: set[str] = set()
    pdf_audit: dict[str, Any] = {}
    for pdf_path in pdf_paths:
        pdf_sha = sha256_file(pdf_path)
        chunks, audit = extract_pdf_chunks(
            pdf_path=pdf_path,
            sp=sp,
            pdf_sha=pdf_sha,
            max_pages=args.max_pages_per_pdf,
            max_chunks=args.max_chunks_per_pdf,
            max_cpt_tokens=args.max_cpt_tokens,
            min_chars=args.min_chars,
            overlap_tokens=args.overlap_tokens,
        )
        kept = 0
        for chunk in chunks:
            if chunk["chunk_hash"] in seen_chunk_hashes:
                audit["drop_exact_duplicate_chunk_across_pdfs"] = audit.get("drop_exact_duplicate_chunk_across_pdfs", 0) + 1
                continue
            seen_chunk_hashes.add(chunk["chunk_hash"])
            all_chunks.append(chunk)
            kept += 1
        pdf_audit[rel(pdf_path)] = {
            "file_name": pdf_path.name,
            "path": rel(pdf_path),
            "source_group": source_group_for_pdf(pdf_path),
            "sha256": pdf_sha,
            "size_bytes": pdf_path.stat().st_size,
            "counts": audit,
            "kept_unique_chunks": kept,
        }
        print(
            json.dumps(
                {
                    "event": "pdf_done",
                    "file": pdf_path.name,
                    "source_group": source_group_for_pdf(pdf_path),
                    "chunks": len(chunks),
                    "kept_unique_chunks": kept,
                    "time": utc_now_iso(),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    new_rows, generation_audit = build_new_rows(
        chunks=all_chunks,
        existing_hashes=existing_hashes,
        schema_label=args.schema_label,
        val_pct=args.val_pct,
        eval_pct=args.eval_pct,
        max_context_chars=args.max_context_chars,
    )
    for rel_path, rows in new_rows.items():
        append_rows_sorted(out_dir / f"{rel_path}.jsonl", rows)

    validation_report = validate_pack(out_dir=out_dir, sp=sp, seq_len=args.seq_len)
    counts: dict[str, Any] = {}
    for path in sorted(out_dir.rglob("*.jsonl")):
        rel_path = str(path.relative_to(out_dir))
        stage, split_file = rel_path.split("/", 1)
        split = split_file.replace(".jsonl", "")
        counts.setdefault(stage, {})[split] = sum(1 for _ in iter_jsonl(path))

    manifest = {
        "dataset_id": run_name,
        "created_at": utc_now_iso(),
        "status": validation_report["status"],
        "output_dir": rel(out_dir),
        "base_posttrain_pack": rel(args.base_posttrain_pack),
        "lawbook_dir": rel(args.lawbook_dir),
        "tokenizer": rel(args.tokenizer),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "stage_order": ["base_gate", "cpt_lawbook", "sft", "dpo", "ppo_grounded", "grpo_numeric"],
        "counts": counts,
        "new_generation_audit": generation_audit,
        "base_sanitize_audit": base_sanitize_audit,
        "pdf_audit": pdf_audit,
        "split_policy": {
            "policy": "chunk_hash_split",
            "train_pct": 100 - args.val_pct - args.eval_pct,
            "val_pct": args.val_pct,
            "eval_pct": args.eval_pct,
            "cpt_lawbook_eval_chunks_not_trained": True,
        },
        "synthetic_policy": {
            "allowed": "source-grounded synthetic only",
            "summary": "SFT/DPO/PPO rows are generated from visible PDF excerpts and include evidence limits.",
            "forbidden": "unsupported legal conclusions, invented current political facts, invented party positions",
        },
        "training_glob_policy": {
            "policy": "train explicit train files only; recursive train over the whole suite is forbidden",
            "cpt_lawbook": ["cpt_lawbook/train.jsonl"],
            "sft": ["sft/train.jsonl"],
            "dpo": ["dpo/train.jsonl"],
            "ppo_grounded": ["ppo_grounded/train.jsonl"],
            "grpo_numeric": ["grpo_numeric/train.jsonl"],
            "never_train": [
                "cpt_lawbook/val.jsonl",
                "sft/val.jsonl",
                "sft/eval.jsonl",
                "dpo/val.jsonl",
                "ppo_grounded/val.jsonl",
                "ppo_grounded/eval.jsonl",
                "grpo_numeric/val.jsonl",
                "grpo_numeric/eval.jsonl",
            ],
        },
        "known_risks": [
            "PDF extraction preserves lawbook text but does not guarantee perfect article-level structure recovery.",
            "Synthetic SFT/DPO/PPO rows are grounded in excerpts; they should improve answer control and grounding, not replace base knowledge.",
            "Lawbooks can be duplicated across PDFs; exact chunk duplicates are removed, but paraphrase-level duplicates are not fully removed.",
            "PPO/GRPO execution still requires trainer and reward smoke before official training.",
        ],
        "validation_report": "validation_report.json",
        "sample_review": "sample_review.md",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "validation_report.json").write_text(
        json.dumps(validation_report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "sample_review.md").write_text(build_sample_review(out_dir, manifest), encoding="utf-8")
    (out_dir / "suite_summary.md").write_text(
        "# 법전 기반 v0.0.9 posttrain suite\n\n"
        f"- status: `{manifest['status']}`\n"
        f"- output_dir: `{manifest['output_dir']}`\n"
        f"- base_posttrain_pack: `{manifest['base_posttrain_pack']}`\n"
        f"- lawbook_pdf_count: `{len(pdf_paths)}`\n"
        f"- unique_lawbook_chunks: `{len(all_chunks)}`\n\n"
        "## Counts\n\n"
        + json.dumps(counts, ensure_ascii=False, indent=2)
        + "\n\n## PDF Audit\n\n"
        + file_table(pdf_audit)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"event": "done", "status": manifest["status"], "output_dir": rel(out_dir)}, ensure_ascii=False))
    return 0 if manifest["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
