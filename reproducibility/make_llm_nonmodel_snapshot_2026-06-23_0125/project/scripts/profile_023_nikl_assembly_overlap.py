#!/usr/bin/env python3
"""Profile structural differences and coarse overlap between 023 and NIKL assembly corpora."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
EXTRACTED = PROJECT / "data/01_extracted"
AUDIT_ROOT = PROJECT / "results/00_data_audit"
NOTES_ROOT = PROJECT / "notes"

DATE_KO_RE = re.compile(r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일")
DATE_DIGIT_RE = re.compile(r"(\d{4})(\d{2})(\d{2})")
SPACE_RE = re.compile(r"\s+")


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def parse_date(value: str | None) -> str | None:
    if not value:
        return None
    match = DATE_KO_RE.search(str(value))
    if match:
        year, month, day = match.groups()
        return f"{int(year):04d}{int(month):02d}{int(day):02d}"
    match = DATE_DIGIT_RE.search(str(value))
    if match:
        return "".join(match.groups())
    return None


def norm(text: str | None) -> str:
    return SPACE_RE.sub("", str(text or "")).lower()


def pct(value: int, total: int) -> float:
    return round(value / total * 100, 2) if total else 0.0


def quantiles(values: list[int]) -> dict[str, int | None]:
    if not values:
        return {"min": None, "median": None, "max": None}
    return {"min": min(values), "median": int(median(values)), "max": max(values)}


def profile_023(limit: int | None = None) -> dict[str, Any]:
    paths = sorted((EXTRACTED / "023").glob("*/label/**/*.json"))
    if limit:
        paths = paths[:limit]
    dates: Counter[str] = Counter()
    conference_numbers: set[str] = set()
    meeting_keys: Counter[str] = Counter()
    qna_types: Counter[str] = Counter()
    context_chars: list[int] = []
    examples = []
    for path in paths:
        item = load_json(path)
        date = parse_date(item.get("date"))
        if date:
            dates[date] += 1
        conference = str(item.get("conference_number") or item.get("id") or path.stem)
        conference_numbers.add(conference)
        key = "|".join(
            [
                date or "",
                str(item.get("generation_number") or ""),
                str(item.get("session_number") or ""),
                str(item.get("meeting_number") or ""),
                str(item.get("meeting_name") or ""),
                str(item.get("committee_name") or ""),
            ]
        )
        meeting_keys[key] += 1
        qna_types[str(item.get("qna_type") or "unknown")] += 1
        context = item.get("context") or ""
        context_chars.append(len(context))
        if len(examples) < 3:
            examples.append(
                {
                    "path": rel(path),
                    "date": date,
                    "conference_number": conference,
                    "meeting_name": item.get("meeting_name"),
                    "committee_name": item.get("committee_name"),
                    "agenda": item.get("agenda"),
                    "question_present": bool((item.get("question") or {}).get("comment")),
                    "answer_present": bool((item.get("answer") or {}).get("comment")),
                    "context_chars": len(context),
                }
            )
    return {
        "records": len(paths),
        "unique_conference_numbers": len(conference_numbers),
        "unique_meeting_keys": len(meeting_keys),
        "unique_dates": len(dates),
        "date_min": min(dates) if dates else None,
        "date_max": max(dates) if dates else None,
        "qna_types": qna_types.most_common(20),
        "context_chars": quantiles(context_chars),
        "dates": dates,
        "meeting_keys": meeting_keys,
        "examples": examples,
    }


def iter_nikl_docs(root: Path):
    for path in sorted(root.rglob("*.json")):
        if path.name == ".extraction_complete.json":
            continue
        item = load_json(path)
        for doc in item.get("document") or []:
            yield path, item, doc


def profile_nikl_kparlty(limit: int | None = None) -> dict[str, Any]:
    root = EXTRACTED / "nikl_kparlty_2021"
    dates: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    utterance_counts: list[int] = []
    text_chars: list[int] = []
    examples = []
    total = 0
    for path, item, doc in iter_nikl_docs(root):
        if limit and total >= limit:
            break
        meta = doc.get("metadata") or {}
        date = parse_date(meta.get("date"))
        if date:
            dates[date] += 1
        categories[str((item.get("metadata") or {}).get("category") or "unknown")] += 1
        utterances = doc.get("utterance") or []
        utterance_counts.append(len(utterances))
        chars = sum(len(utterance.get("form") or "") for utterance in utterances if isinstance(utterance, dict))
        text_chars.append(chars)
        if len(examples) < 3:
            examples.append(
                {
                    "path": rel(path),
                    "doc_id": doc.get("id"),
                    "date": date,
                    "title": meta.get("title"),
                    "topic": meta.get("topic"),
                    "speaker_count": len(meta.get("speaker") or []),
                    "utterances": len(utterances),
                    "text_chars": chars,
                }
            )
        total += 1
    return {
        "documents": total,
        "unique_dates": len(dates),
        "date_min": min(dates) if dates else None,
        "date_max": max(dates) if dates else None,
        "categories": categories.most_common(20),
        "utterances": quantiles(utterance_counts),
        "text_chars": quantiles(text_chars),
        "dates": dates,
        "examples": examples,
    }


def profile_nikl_summary(limit: int | None = None) -> dict[str, Any]:
    root = EXTRACTED / "nikl_assembly_summary"
    dates: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    sentence_counts: list[int] = []
    sc_counts: Counter[str] = Counter()
    reference_counts: list[int] = []
    examples = []
    total = 0
    for path, item, doc in iter_nikl_docs(root):
        if limit and total >= limit:
            break
        meta = doc.get("metadata") or {}
        date = parse_date(meta.get("date"))
        if date:
            dates[date] += 1
        categories[str((item.get("metadata") or {}).get("category") or "unknown")] += 1
        sentences = doc.get("sentence") or []
        sentence_counts.append(len(sentences))
        summary_blocks = list(iter_sc_summary_blocks(doc.get("SC")))
        for label, references in summary_blocks:
            sc_counts[label] += 1
            reference_counts.append(len(references))
        if len(examples) < 3:
            examples.append(
                {
                    "path": rel(path),
                    "doc_id": doc.get("id"),
                    "date": date,
                    "title": meta.get("title"),
                    "topic": meta.get("topic"),
                    "speaker_count": len(meta.get("speaker") or []),
                    "sentences": len(sentences),
                    "summary_items": len(summary_blocks),
                    "summary_types": sorted({label for label, _ in summary_blocks}),
                }
            )
        total += 1
    return {
        "documents": total,
        "unique_dates": len(dates),
        "date_min": min(dates) if dates else None,
        "date_max": max(dates) if dates else None,
        "categories": categories.most_common(20),
        "sentences": quantiles(sentence_counts),
        "summary_types": sc_counts.most_common(20),
        "summary_reference_counts": quantiles(reference_counts),
        "dates": dates,
        "examples": examples,
    }


def iter_sc_summary_blocks(sc_payload: Any):
    if isinstance(sc_payload, dict):
        if sc_payload.get("main_summary"):
            yield "main_summary", []
        for issue_item in sc_payload.get("issue_summary") or []:
            if not isinstance(issue_item, dict):
                continue
            summary = issue_item.get("summary") or {}
            abstract = summary.get("abstract") or {}
            if isinstance(abstract, dict) and abstract.get("form"):
                yield "issue_abstract", list(abstract.get("reference") or [])
            for sub in summary.get("sub") or []:
                if isinstance(sub, dict):
                    yield str(sub.get("type") or "issue_sub"), list(sub.get("reference") or [])
        return
    if isinstance(sc_payload, list):
        for item in sc_payload:
            yield from iter_sc_summary_blocks(item)


def coarse_overlap(profile_023_data: dict[str, Any], kparlty: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    dates_023 = set(profile_023_data["dates"])
    dates_kparlty = set(kparlty["dates"])
    dates_summary = set(summary["dates"])
    return {
        "date_overlap": {
            "023_and_kparlty_dates": len(dates_023 & dates_kparlty),
            "kparlty_docs_on_023_dates": sum(count for date, count in kparlty["dates"].items() if date in dates_023),
            "kparlty_docs_on_023_dates_pct": pct(sum(count for date, count in kparlty["dates"].items() if date in dates_023), kparlty["documents"]),
            "023_and_summary_dates": len(dates_023 & dates_summary),
            "summary_docs_on_023_dates": sum(count for date, count in summary["dates"].items() if date in dates_023),
            "summary_docs_on_023_dates_pct": pct(sum(count for date, count in summary["dates"].items() if date in dates_023), summary["documents"]),
        },
        "important_caveat": "Date overlap is a coarse risk signal, not proof of same meeting. Split should use normalized meeting title/date/topic when parsers are added.",
    }


def strip_counters(payload: dict[str, Any]) -> dict[str, Any]:
    payload = dict(payload)
    payload.pop("dates", None)
    payload.pop("meeting_keys", None)
    return payload


def write_note(summary: dict[str, Any], path: Path, run_stamp: str) -> None:
    lines = [
        "# make_llm 023-NIKL 국회 데이터 비교",
        "",
        f"Date: {run_stamp[:10]} {run_stamp[11:]} UTC",
        "Project: `/DATA/castle/projects/make_llm`",
        "",
        "## 핵심 결론",
        "",
        "- `023`은 국회 회의록 기반 QA 데이터다. record 단위가 질문-답변 쌍이며 `context`, `question`, `answer`, `context_summary`가 있다.",
        "- `nikl_kparlty_2021`은 국립국어원 국회 회의록 원시 말뭉치다. record 단위가 회의 문서이며 `utterance[]`와 발언자 metadata가 있다.",
        "- `nikl_assembly_summary`는 국회 회의록 요약 분석 데이터다. 원문 `sentence[]`와 요약/쟁점/결정류 `SC.summary[]` 및 근거 sentence reference가 있다.",
        "- 세 데이터는 같은 국회 회의가 겹칠 수 있으므로 사전학습/SFT/eval split을 dataset별로 나누면 누수 위험이 있다.",
        "",
        "## 규모",
        "",
        "| dataset | records/docs | unique_dates | date_range | main unit |",
        "|---|---:|---:|---|---|",
    ]
    p023 = summary["023"]
    kp = summary["nikl_kparlty_2021"]
    sm = summary["nikl_assembly_summary"]
    lines.append(f"| 023 | {p023['records']} | {p023['unique_dates']} | {p023['date_min']}..{p023['date_max']} | QA pair/context |")
    lines.append(f"| nikl_kparlty_2021 | {kp['documents']} | {kp['unique_dates']} | {kp['date_min']}..{kp['date_max']} | meeting utterance document |")
    lines.append(f"| nikl_assembly_summary | {sm['documents']} | {sm['unique_dates']} | {sm['date_min']}..{sm['date_max']} | sentence + SC summary/reference |")
    overlap = summary["overlap"]["date_overlap"]
    lines.extend(
        [
            "",
            "## 겹침 위험",
            "",
            f"- KParlty 문서 중 023 날짜와 겹치는 문서: `{overlap['kparlty_docs_on_023_dates']}` / `{kp['documents']}` ({overlap['kparlty_docs_on_023_dates_pct']}%).",
            f"- SBSC/SC 문서 중 023 날짜와 겹치는 문서: `{overlap['summary_docs_on_023_dates']}` / `{sm['documents']}` ({overlap['summary_docs_on_023_dates_pct']}%).",
            "- 날짜 겹침은 동일 회의 증거는 아니지만 강한 누수 위험 신호다. parser 추가 시 `date + title/topic + committee/session/meeting number` 기반 공통 meeting key가 필요하다.",
            "",
            "## 활용 판단",
            "",
            "- 023: QA SFT/eval의 핵심. pretrain에는 `context`만 넣고 question/answer는 제외.",
            "- KParlty: pretrain용 국회 원문. SFT target은 없으므로 직접 SFT보다는 teacher QA/summary 생성 후보.",
            "- SBSC/SC: SFT/eval 우선 후보. `SC.summary[].reference`를 근거 id로 사용할 수 있다.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    run_stamp = stamp()
    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    NOTES_ROOT.mkdir(parents=True, exist_ok=True)

    p023 = profile_023(limit=args.limit)
    kparlty = profile_nikl_kparlty(limit=args.limit)
    summary_data = profile_nikl_summary(limit=args.limit)
    output = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": rel(Path(__file__)),
        "023": strip_counters(p023),
        "nikl_kparlty_2021": strip_counters(kparlty),
        "nikl_assembly_summary": strip_counters(summary_data),
        "overlap": coarse_overlap(p023, kparlty, summary_data),
    }

    json_path = AUDIT_ROOT / f"make_llm_{run_stamp}_023_nikl_assembly_overlap.json"
    note_path = NOTES_ROOT / f"make_llm_{run_stamp}_023_nikl_국회데이터_비교.md"
    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    write_note(output, note_path, run_stamp)
    print(json.dumps({"summary": rel(json_path), "note": rel(note_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
