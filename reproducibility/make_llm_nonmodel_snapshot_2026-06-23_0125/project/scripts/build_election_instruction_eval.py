#!/usr/bin/env python3
"""Build grounded election SFT seed and held-out eval examples."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_INPUT_DIR = PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed"
DEFAULT_SFT_DIR = PROJECT / "data/05_datasets/sft/election_grounded_seed_v0_0_2"
DEFAULT_EVAL_DIR = PROJECT / "data/05_datasets/eval/election_grounded_v0_0_2"
DEFAULT_XLSX_JSONL = PROJECT / "data/01_extracted/external/election_raw_pdf_2026-05-22_1250_ocr_fixed/xlsx_sheets.jsonl"

SYSTEM = "너는 한국 선거·공약·정당정책 자료를 근거로 답하는 정책 분석 보조자다. 문서에 없는 내용은 추측하지 않고, 근거와 해석을 구분한다."
SPACE_RE = re.compile(r"\s+")
SENTENCE_RE = re.compile(r"(?<=[.!?。])\s+|\n+")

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
}
REGION_WORDS = [
    "서울특별시",
    "부산광역시",
    "대구광역시",
    "인천광역시",
    "광주광역시",
    "대전광역시",
    "울산광역시",
    "세종특별자치시",
    "경기도",
    "강원도",
    "충청북도",
    "충청남도",
    "전라북도",
    "전라남도",
    "경상북도",
    "경상남도",
    "제주특별자치도",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def compact(text: str | None, max_chars: int | None = None) -> str:
    value = SPACE_RE.sub(" ", (text or "").strip())
    if max_chars is not None and len(value) > max_chars:
        return value[: max_chars - 1].rstrip() + "…"
    return value


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def sentences(text: str, *, limit: int = 4, max_chars: int = 900) -> list[str]:
    parts = [compact(part) for part in SENTENCE_RE.split(text) if compact(part)]
    if len(parts) < limit:
        parts = [compact(line) for line in text.splitlines() if compact(line)]
    picked: list[str] = []
    total = 0
    for part in parts:
        if len(picked) >= limit:
            break
        if len(part) < 12:
            continue
        piece = compact(part, max_chars // max(1, limit))
        if picked and total + len(piece) > max_chars:
            break
        picked.append(piece)
        total += len(piece)
    return picked


def classify_policy(text: str) -> list[str]:
    scores: list[tuple[str, int]] = []
    for label, keywords in POLICY_KEYWORDS.items():
        score = sum(text.count(keyword) for keyword in keywords)
        if score:
            scores.append((label, score))
    scores.sort(key=lambda item: (-item[1], item[0]))
    return [label for label, _ in scores[:3]] or ["정책 일반"]


def is_instruction_candidate(row: dict[str, Any]) -> bool:
    text = compact(row.get("text"), 2400)
    if len(text) < 180:
        return False
    if not any(keyword in text for keywords in POLICY_KEYWORDS.values() for keyword in keywords):
        return False
    head = text[:500]
    region_hits = sum(1 for word in REGION_WORDS if word in head)
    if region_hits >= 8:
        return False
    if "Part " in head and region_hits >= 3:
        return False
    if head.count("_") >= 8:
        return False
    flags = ((row.get("quality") or {}).get("flags") or [])
    return not any(flag in flags for flag in ["garbled", "toc_like"])


def page_ref(row: dict[str, Any]) -> str:
    start = row.get("page_start")
    end = row.get("page_end")
    if start and end and start != end:
        return f"{start}-{end}쪽"
    if start:
        return f"{start}쪽"
    return "쪽수 미상"


def chat_prompt(user: str) -> str:
    return f"<|system|>\n{SYSTEM}\n<|end|>\n<|user|>\n{user}\n<|end|>\n<|assistant|>\n"


def completion(final: str, evidence: list[str]) -> str:
    evidence_text = "\n".join(f"- {item}" for item in evidence) if evidence else "- 문서에서 직접 확인 가능한 근거가 제한적이다."
    return f"<|evidence|>\n{evidence_text}\n<|final|>\n{compact(final, 1400)}\n<|end|>"


def base_meta(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_file_name": row.get("source_file_name"),
        "page_start": row.get("page_start"),
        "page_end": row.get("page_end"),
        "election_round": row.get("election_round"),
        "election_type": row.get("election_type"),
        "material_type": row.get("material_type"),
        "chunk_id": row.get("chunk_id"),
        "chunk_kind": row.get("chunk_kind"),
    }


def make_summary_example(row: dict[str, Any]) -> dict[str, Any] | None:
    text = compact(row.get("text"), 1800)
    ev = sentences(text, limit=4)
    if len(ev) < 2:
        return None
    labels = classify_policy(text)
    source = row.get("source_file_name") or "문서명 미상"
    user = (
        "다음 선거 공약/정당정책 자료를 근거로 핵심 정책을 요약하라. "
        "답변에는 문서명, 쪽수, 정책 분야, 근거를 포함하라.\n\n"
        f"문서: {source}\n쪽수: {page_ref(row)}\n자료:\n{text}"
    )
    final = (
        f"{source} {page_ref(row)}의 핵심 분야는 {', '.join(labels)}이다. "
        f"자료에서 확인되는 주요 내용은 {compact('; '.join(ev), 900)}이다. "
        "따라서 이 답변은 해당 문서 범위에서 확인되는 공약·정책만 요약한 것이며, 문서 밖의 이행 여부나 실제 효과는 별도 자료가 필요하다."
    )
    return {
        "task_type": "election_policy_grounded_summary",
        "prompt": chat_prompt(user),
        "completion": completion(final, ev),
        "metadata": {**base_meta(row), "policy_labels": labels},
    }


def make_classification_example(row: dict[str, Any]) -> dict[str, Any] | None:
    text = compact(row.get("text"), 1400)
    ev = sentences(text, limit=3)
    if not ev:
        return None
    labels = classify_policy(text)
    user = (
        "다음 공약 문장을 정책 분야로 분류하고, 왜 그렇게 분류했는지 근거 문구를 제시하라.\n\n"
        f"문서: {row.get('source_file_name')}\n쪽수: {page_ref(row)}\n자료:\n{text}"
    )
    final = (
        f"정책 분야는 {', '.join(labels)}로 분류할 수 있다. "
        f"분류 근거는 자료 안의 {compact(', '.join(ev[:2]), 500)}라는 내용이다. "
        "복수 분야에 걸치는 공약일 수 있으므로 단일 이념 판단으로 단정하지 않는다."
    )
    return {
        "task_type": "election_policy_field_classification",
        "prompt": chat_prompt(user),
        "completion": completion(final, ev[:3]),
        "metadata": {**base_meta(row), "policy_labels": labels},
    }


def make_limit_example(row: dict[str, Any]) -> dict[str, Any] | None:
    text = compact(row.get("text"), 1400)
    ev = sentences(text, limit=3)
    if not ev:
        return None
    user = (
        "다음 자료만 보고 특정 정당/후보의 정책 입장을 설명하려 한다. "
        "자료에서 확인되는 내용과 확인할 수 없는 내용을 구분해서 답하라.\n\n"
        f"문서: {row.get('source_file_name')}\n쪽수: {page_ref(row)}\n자료:\n{text}"
    )
    final = (
        f"이 자료에서 확인되는 내용은 {compact('; '.join(ev), 800)}이다. "
        "다만 이 범위만으로는 공약의 실제 이행 여부, 예산 집행 결과, 다른 선거 회차의 입장 변화까지 단정할 수 없다. "
        "따라서 답변은 제시된 문서와 쪽수에 근거한 정책 설명으로 제한해야 한다."
    )
    return {
        "task_type": "election_policy_grounding_limits",
        "prompt": chat_prompt(user),
        "completion": completion(final, ev),
        "metadata": base_meta(row),
    }


def make_comparison_example(row_a: dict[str, Any], row_b: dict[str, Any]) -> dict[str, Any] | None:
    text_a = compact(row_a.get("text"), 900)
    text_b = compact(row_b.get("text"), 900)
    ev_a = sentences(text_a, limit=2, max_chars=500)
    ev_b = sentences(text_b, limit=2, max_chars=500)
    if not ev_a or not ev_b:
        return None
    labels_a = classify_policy(text_a)
    labels_b = classify_policy(text_b)
    user = (
        "다음 두 선거 공약/정당정책 자료를 비교하라. 공통점, 차이점, 근거가 부족한 부분을 구분하라.\n\n"
        f"[자료 A]\n문서: {row_a.get('source_file_name')}\n쪽수: {page_ref(row_a)}\n{text_a}\n\n"
        f"[자료 B]\n문서: {row_b.get('source_file_name')}\n쪽수: {page_ref(row_b)}\n{text_b}"
    )
    final = (
        f"자료 A의 주요 분야는 {', '.join(labels_a)}이고, 자료 B의 주요 분야는 {', '.join(labels_b)}이다. "
        f"공통적으로 확인되는 정책 방향은 {compact('; '.join((ev_a + ev_b)[:2]), 500)}이다. "
        f"차이는 자료 A가 {compact('; '.join(ev_a), 450)}를 강조하는 반면, 자료 B는 {compact('; '.join(ev_b), 450)}를 강조한다는 점이다. "
        "다만 두 자료만으로 실제 이행 결과나 정당 전체의 장기 노선까지 단정할 수는 없다."
    )
    return {
        "task_type": "election_policy_comparison",
        "prompt": chat_prompt(user),
        "completion": completion(final, ev_a + ev_b),
        "metadata": {
            "sources": [base_meta(row_a), base_meta(row_b)],
            "policy_labels_a": labels_a,
            "policy_labels_b": labels_b,
        },
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def build_examples(rows: list[dict[str, Any]], *, max_examples: int) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    builders = [make_summary_example, make_classification_example, make_limit_example]
    clean_rows = [row for row in rows if is_instruction_candidate(row)]
    for row in clean_rows:
        if len(examples) >= max_examples:
            break
        if row.get("chunk_kind") == "table_pdf_text":
            continue
        for builder in builders:
            if len(examples) >= max_examples:
                break
            payload = builder(row)
            if not payload:
                continue
            idx = len(examples)
            examples.append(
                {
                    "schema_version": "election_grounded_sft_v1",
                    "example_id": f"election_grounded:{idx:06d}:{row.get('chunk_id', row.get('text_sha256', 'unknown'))}",
                    "source_dataset": "election_raw_pdf",
                    "source_type": row.get("material_type") or "election_document",
                    "assigned_split": row.get("split"),
                    "task_type": payload["task_type"],
                    "prompt": payload["prompt"],
                    "completion": payload["completion"],
                    "text": payload["prompt"] + payload["completion"],
                    "loss_mask_policy": "assistant_completion_only",
                    "metadata": payload["metadata"],
                }
            )
    pair_index = 0
    while len(examples) < max_examples and len(clean_rows) >= 2 and pair_index < len(clean_rows) * 2:
        row_a = clean_rows[pair_index % len(clean_rows)]
        row_b = clean_rows[(pair_index * 7 + 11) % len(clean_rows)]
        pair_index += 1
        if row_a.get("chunk_id") == row_b.get("chunk_id"):
            continue
        payload = make_comparison_example(row_a, row_b)
        if not payload:
            continue
        idx = len(examples)
        examples.append(
            {
                "schema_version": "election_grounded_sft_v1",
                "example_id": f"election_grounded:{idx:06d}:comparison",
                "source_dataset": "election_raw_pdf",
                "source_type": "election_policy_comparison",
                "assigned_split": row_a.get("split"),
                "task_type": payload["task_type"],
                "prompt": payload["prompt"],
                "completion": payload["completion"],
                "text": payload["prompt"] + payload["completion"],
                "loss_mask_policy": "assistant_completion_only",
                "metadata": payload["metadata"],
            }
        )
    return examples


def turnout_column_candidates(rows: list[str]) -> list[int]:
    candidates: list[int] = []
    for line in rows[:8]:
        cells = [cell.strip() for cell in line.split("\t")]
        for idx, cell in enumerate(cells):
            if "투표율" in cell and "인구대비" not in cell and "비고" not in cell:
                candidates.append(idx)
    return sorted(set(candidates))


def turnout_value(row_text: str, column_index: int) -> float | None:
    cells = row_text.split("\t")
    if column_index >= len(cells):
        return None
    value = cells[column_index].replace(",", "").strip()
    if re.fullmatch(r"\d{1,3}(?:\.\d+)?", value):
        number = float(value)
        if 20 <= number <= 95:
            return number
    return None


def build_numeric_eval(xlsx_jsonl: Path, *, max_examples: int) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for sheet in iter_jsonl(xlsx_jsonl):
        if len(examples) >= max_examples:
            break
        text = sheet.get("text") or ""
        if "투표율" not in text:
            continue
        rows = [line for line in text.splitlines() if line.strip()]
        best_values: dict[str, float] = {}
        for column_index in turnout_column_candidates(rows):
            values: dict[str, float] = {}
            for line in rows:
                cells = line.split("\t")
                if not cells:
                    continue
                region = cells[0].strip()
                if region in REGION_WORDS:
                    value = turnout_value(line, column_index)
                    if value is not None:
                        values[region] = value
            if len(values) > len(best_values):
                best_values = values
        values = best_values
        if len(values) < 2:
            continue
        pairs = [("서울특별시", "부산광역시"), ("서울특별시", "인천광역시"), ("대구광역시", "광주광역시"), ("경기도", "강원도")]
        for left, right in pairs:
            if len(examples) >= max_examples:
                break
            if left not in values or right not in values:
                continue
            diff = round(values[left] - values[right], 2)
            prompt = (
                f"다음 투표율 표에서 {left}와 {right}의 투표율 컬럼 값을 비교하고 차이를 계산하라.\n\n"
                f"자료: {sheet.get('archive_file_name')} / {sheet.get('zip_member_name')} / {sheet.get('sheet_name')}\n"
                f"표 일부:\n{compact(text, 1800)}"
            )
            reference = (
                f"{left}의 기준 투표율은 {values[left]:g}%, {right}의 기준 투표율은 {values[right]:g}%이다. "
                f"차이는 {abs(diff):g}%p이며, {'왼쪽 지역이 더 높다' if diff > 0 else '오른쪽 지역이 더 높다' if diff < 0 else '두 지역이 같다'}."
            )
            examples.append(
                {
                    "schema_version": "election_eval_v0_0_2",
                    "eval_id": f"election_eval:turnout_numeric:{len(examples):06d}",
                    "task_type": "turnout_numeric_qa",
                    "source_dataset": "election_raw_xlsx",
                    "source_ids": [sheet.get("sheet_id")],
                    "prompt": prompt,
                    "reference_answer": reference,
                    "answer_key": {
                        "type": "numeric_difference",
                        "left": left,
                        "right": right,
                        "left_value": values[left],
                        "right_value": values[right],
                        "value": abs(diff),
                        "signed_value": diff,
                        "unit": "%p",
                        "tolerance": 0.05,
                    },
                    "metadata": {
                        "archive_file_name": sheet.get("archive_file_name"),
                        "zip_member_name": sheet.get("zip_member_name"),
                        "sheet_name": sheet.get("sheet_name"),
                    },
                    "rubric": ["numeric_accuracy", "evidence_grounding", "unit", "uncertainty"],
                }
            )
    return examples


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--xlsx-jsonl", type=Path, default=DEFAULT_XLSX_JSONL)
    parser.add_argument("--sft-output-dir", type=Path, default=DEFAULT_SFT_DIR)
    parser.add_argument("--eval-output-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--max-train-examples", type=int, default=3000)
    parser.add_argument("--max-val-examples", type=int, default=300)
    parser.add_argument("--max-eval-examples", type=int, default=500)
    args = parser.parse_args()

    pretrain_rows = list(iter_jsonl(args.input_dir / "pretrain_train.jsonl"))
    rag_rows = list(iter_jsonl(args.input_dir / "rag_chunks.jsonl"))
    train_rows = [
        {
            **((row.get("metadata") or {})),
            "text": row.get("text"),
            "quality": row.get("quality"),
            "split": "train",
            "chunk_kind": "narrative_text",
        }
        for row in pretrain_rows
    ]
    val_rows = [row for row in rag_rows if row.get("split") == "val"]
    heldout_rows = list(iter_jsonl(args.input_dir / "heldout_eval_source.jsonl"))

    train_examples = build_examples(train_rows, max_examples=args.max_train_examples)
    val_examples = build_examples(val_rows, max_examples=args.max_val_examples)
    eval_examples = build_examples(heldout_rows, max_examples=args.max_eval_examples)
    numeric_eval_examples = build_numeric_eval(args.xlsx_jsonl, max_examples=200)

    counts = {
        "train": write_jsonl(args.sft_output_dir / "train.jsonl", train_examples),
        "val": write_jsonl(args.sft_output_dir / "val.jsonl", val_examples),
        "eval": write_jsonl(args.eval_output_dir / "eval.jsonl", eval_examples),
        "numeric_eval": write_jsonl(args.eval_output_dir / "numeric_eval.jsonl", numeric_eval_examples),
    }
    eval_source_path = args.eval_output_dir / "heldout_eval_source.jsonl"
    write_jsonl(eval_source_path, heldout_rows)
    task_counts = Counter(example["task_type"] for example in train_examples + val_examples + eval_examples)
    manifest = {
        "schema_version": "election_grounded_instruction_eval_manifest_v1",
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "input_dir": rel(args.input_dir),
        "xlsx_jsonl": rel(args.xlsx_jsonl),
        "sft_output_dir": rel(args.sft_output_dir),
        "eval_output_dir": rel(args.eval_output_dir),
        "counts": counts,
        "task_counts": dict(task_counts),
        "split_policy": {
            "sft_train": "rag_chunks split=train, narrative_text only",
            "sft_val": "rag_chunks split=val, narrative_text only",
            "eval": "heldout_eval_source, narrative_text only",
            "table_policy": "table_pdf_text kept as RAG/eval source; not converted into SFT until numeric QA is verifiable",
            "numeric_eval": "xlsx_sheets-derived deterministic first-turnout regional comparisons",
        },
        "notes": [
            "Examples are grounded/extractive instruction seeds, not human-verified final alignment data.",
            "Held-out eval source is copied separately so generated eval items can be audited against source chunks.",
        ],
        "paths": {
            "sft_train": rel(args.sft_output_dir / "train.jsonl"),
            "sft_val": rel(args.sft_output_dir / "val.jsonl"),
            "eval": rel(args.eval_output_dir / "eval.jsonl"),
            "numeric_eval": rel(args.eval_output_dir / "numeric_eval.jsonl"),
            "eval_source": rel(eval_source_path),
        },
    }
    (args.sft_output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.eval_output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
