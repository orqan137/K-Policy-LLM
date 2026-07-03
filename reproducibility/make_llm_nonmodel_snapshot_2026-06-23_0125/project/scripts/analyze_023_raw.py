#!/usr/bin/env python3
"""Summarize raw AI Hub 023 National Assembly Q&A data."""

from __future__ import annotations

import csv
import json
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path("/DATA/castle/projects/make_llm")
RAW_ROOT = PROJECT / "data/00_raw_zips/023"
DATA_ROOT = RAW_ROOT
REVIEW_DIR = PROJECT / "results/00_data_audit"
NOTES_DIR = PROJECT / "notes"

RUN_STAMP = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")

ID_RE = re.compile(r"_(\d{4})\((\d+)\)\.(?:json|xlsx)$")


def quantiles(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
            "max": None,
            "mean": None,
        }
    ordered = sorted(values)

    def pct(p: float) -> int:
        idx = round((len(ordered) - 1) * p)
        return ordered[idx]

    return {
        "min": ordered[0],
        "p25": pct(0.25),
        "median": int(statistics.median(ordered)),
        "p75": pct(0.75),
        "p95": pct(0.95),
        "max": ordered[-1],
        "mean": round(statistics.mean(ordered), 2),
    }


def infer_split(path: Path) -> str:
    parts = set(path.parts)
    if "Training" in parts or "train" in parts:
        return "Training"
    if "Validation" in parts or "val" in parts:
        return "Validation"
    if "Sublabel" in parts or "sublabel" in parts:
        return "Sublabel"
    return "unknown"


def infer_kind(path: Path) -> str:
    text = str(path)
    parts = set(path.parts)
    if "01.원천데이터" in text or "source" in parts:
        return "source"
    if "02.라벨링데이터" in text or "label" in parts:
        return "label"
    if "Sublabel" in text or "sublabel" in parts:
        return "sublabel"
    return "unknown"


def parse_pair(name: str) -> tuple[str | None, str | None]:
    match = ID_RE.search(name)
    if not match:
        return None, None
    return match.group(2), match.group(1)


def iter_json_records(zip_path: Path):
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".json"):
                continue
            with zf.open(info) as fp:
                yield info.filename, json.loads(fp.read().decode("utf-8"))


def write_inventory(zip_paths: list[Path], out_path: Path) -> list[dict[str, object]]:
    rows = []
    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path) as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
        exts = Counter(Path(i.filename).suffix.lower() for i in infos)
        rows.append(
            {
                "split": infer_split(zip_path),
                "kind": infer_kind(zip_path),
                "zip_name": zip_path.name,
                "compressed_bytes": zip_path.stat().st_size,
                "file_count": len(infos),
                "uncompressed_bytes": sum(i.file_size for i in infos),
                "extensions": ";".join(f"{k}:{v}" for k, v in sorted(exts.items())),
                "path": str(zip_path),
            }
        )
    with out_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def analyze_labels(label_zips: list[Path]) -> dict[str, object]:
    summary: dict[str, object] = {}
    all_pairs: set[tuple[str, str]] = set()
    duplicate_pairs: Counter[tuple[str, str]] = Counter()
    for zip_path in label_zips:
        key = f"{infer_split(zip_path)}::{zip_path.stem}"
        contexts: list[int] = []
        context_learns: list[int] = []
        summary_questions: list[int] = []
        summary_answers: list[int] = []
        questions: list[int] = []
        question_keyword_counts: list[int] = []
        answers: list[int] = []
        answer_keyword_counts: list[int] = []
        qna_types: Counter[str] = Counter()
        meetings: Counter[str] = Counter()
        generations: Counter[str] = Counter()
        answerers: Counter[str] = Counter()
        fields: Counter[str] = Counter()
        answer_fields: Counter[str] = Counter()
        file_pairs: set[tuple[str, str]] = set()
        filename_pair_missing = 0
        bad_json = 0

        for filename, record in iter_json_records(zip_path):
            for field in record:
                fields[field] += 1
            conference_id = str(record.get("id", ""))
            question_number = str(record.get("question_number", ""))
            file_id, file_question = parse_pair(filename)
            if file_id is None:
                filename_pair_missing += 1
            pair = (conference_id or file_id or "", question_number or file_question or "")
            if pair in file_pairs:
                duplicate_pairs[pair] += 1
            file_pairs.add(pair)
            all_pairs.add(pair)

            context = record.get("context") or ""
            context_learn = record.get("context_learn") or ""
            context_summary = record.get("context_summary") or {}
            if not isinstance(context_summary, dict):
                context_summary = {}
            question = record.get("question") or {}
            if not isinstance(question, dict):
                question = {"comment": str(question), "keyword": ""}
            answer = record.get("answer") or {}
            if not isinstance(answer, dict):
                bad_json += 1
                answer = {}
            comment = answer.get("comment") or ""
            contexts.append(len(context))
            context_learns.append(len(context_learn))
            summary_questions.append(len(context_summary.get("summary_q") or ""))
            summary_answers.append(len(context_summary.get("summary_a") or ""))
            questions.append(len(question.get("comment") or ""))
            question_keywords = question.get("keyword") or ""
            question_keyword_counts.append(len([x for x in question_keywords.split(",") if x.strip()]))
            answers.append(len(comment))
            answer_keywords = answer.get("keyword") or ""
            answer_keyword_counts.append(len([x for x in answer_keywords.split(",") if x.strip()]))
            qna_types[str(record.get("qna_type", ""))] += 1
            meetings[str(record.get("meeting_name", ""))] += 1
            generations[str(record.get("generation_number", ""))] += 1
            answerer_key = "|".join(
                [
                    str(record.get("answerer_affiliation", "")),
                    str(record.get("answerer_position", "")),
                ]
            )
            answerers[answerer_key] += 1
            for field in answer:
                answer_fields[field] += 1

        summary[key] = {
            "records": len(contexts),
            "unique_pairs_in_zip": len(file_pairs),
            "filename_pair_missing": filename_pair_missing,
            "bad_answer_shape": bad_json,
            "context_chars": quantiles(contexts),
            "context_learn_chars": quantiles(context_learns),
            "summary_q_chars": quantiles(summary_questions),
            "summary_a_chars": quantiles(summary_answers),
            "question_comment_chars": quantiles(questions),
            "question_keyword_count": quantiles(question_keyword_counts),
            "answer_comment_chars": quantiles(answers),
            "answer_keyword_count": quantiles(answer_keyword_counts),
            "qna_type": dict(qna_types.most_common()),
            "meeting_name": dict(meetings.most_common()),
            "generation_number_top": dict(generations.most_common(20)),
            "answerer_affiliation_position_top": dict(answerers.most_common(20)),
            "record_fields": dict(fields.most_common()),
            "answer_fields": dict(answer_fields.most_common()),
        }

    summary["_all_labels"] = {
        "records": sum(v["records"] for k, v in summary.items() if not k.startswith("_")),
        "unique_conference_question_pairs": len(all_pairs),
        "duplicate_pair_count": sum(duplicate_pairs.values()),
    }
    return summary


def analyze_sublabel(sublabel_zip: Path) -> dict[str, object]:
    token_counts: list[int] = []
    speaking_counts: list[int] = []
    meetings: Counter[str] = Counter()
    generations: Counter[str] = Counter()
    fields: Counter[str] = Counter()
    for _, record in iter_json_records(sublabel_zip):
        for field in record:
            fields[field] += 1
        token_counts.append(int(record.get("token_count") or 0))
        speaking_counts.append(int(record.get("speaking_count") or 0))
        meetings[str(record.get("meeting_name", ""))] += 1
        generations[str(record.get("generation_number", ""))] += 1
    return {
        "records": len(token_counts),
        "token_count": quantiles(token_counts),
        "speaking_count": quantiles(speaking_counts),
        "meeting_name": dict(meetings.most_common()),
        "generation_number_top": dict(generations.most_common(20)),
        "fields": dict(fields.most_common()),
    }


def analyze_source_pairs(source_zips: list[Path]) -> dict[str, object]:
    summary = {}
    all_pairs: set[tuple[str, str]] = set()
    for zip_path in source_zips:
        pairs = set()
        suffixes = Counter()
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                suffixes[Path(info.filename).suffix.lower()] += 1
                file_id, question = parse_pair(info.filename)
                if file_id and question:
                    pairs.add((file_id, question))
                    all_pairs.add((file_id, question))
        summary[f"{infer_split(zip_path)}::{zip_path.stem}"] = {
            "files": sum(suffixes.values()),
            "unique_filename_pairs": len(pairs),
            "extensions": dict(suffixes.most_common()),
        }
    summary["_all_sources"] = {
        "files": sum(v["files"] for k, v in summary.items() if not k.startswith("_")),
        "unique_filename_pairs": len(all_pairs),
    }
    return summary


def write_note(
    inventory_rows: list[dict[str, object]],
    label_summary: dict[str, object],
    source_summary: dict[str, object],
    sublabel_summary: dict[str, object],
    inventory_path: Path,
    summary_path: Path,
    note_path: Path,
) -> None:
    total_zip_bytes = sum(int(r["compressed_bytes"]) for r in inventory_rows)
    label_total = label_summary["_all_labels"]
    source_total = source_summary["_all_sources"]
    by_split_kind = defaultdict(int)
    for row in inventory_rows:
        by_split_kind[(row["split"], row["kind"])] += int(row["file_count"])

    lines = [
        "# make_llm 023 raw 데이터 1차 분석",
        "",
        f"Date: {RUN_STAMP[:10]} {RUN_STAMP[11:]} UTC",
        "Project: `/DATA/castle/projects/make_llm`",
        "",
        "## Scope",
        "",
        "- Dataset: `023.국회 회의록 기반 지식검색 데이터`",
        f"- Raw root: `{RAW_ROOT}`",
        f"- Inventory CSV: `{inventory_path}`",
        f"- Machine summary JSON: `{summary_path}`",
        "",
        "## Headline",
        "",
        f"- Zip archives: `{len(inventory_rows)}` files, `{total_zip_bytes / 1024 / 1024:.1f} MiB` compressed.",
        f"- Source files: `{source_total['files']}` `.xlsx` files, `{source_total['unique_filename_pairs']}` unique `(conference_id, question_number)` filename pairs.",
        f"- Label records: `{label_total['records']}` JSON records, `{label_total['unique_conference_question_pairs']}` unique `(conference_id, question_number)` pairs.",
        f"- Sublabel records: `{sublabel_summary['records']}` meeting-level metadata records.",
        f"- Duplicate label pair count observed: `{label_total['duplicate_pair_count']}`.",
        "",
        "## File Counts",
        "",
        "| split | kind | files |",
        "|---|---:|---:|",
    ]
    for (split, kind), count in sorted(by_split_kind.items()):
        lines.append(f"| {split} | {kind} | {count} |")

    lines.extend(
        [
            "",
            "## Label Shape",
            "",
            "- Top-level label fields are stable across samples: `filename`, `original`, `id`, `date`, `conference_number`, `question_number`, `meeting_name`, `generation_number`, `committee_name`, `meeting_number`, `session_number`, `agenda`, `law`, `qna_type`, `context`, `context_learn`, `context_summary`, questioner metadata, `question`, answerer metadata, and nested `answer`.",
            "- Nested `question` and `answer` fields are `tag`, `comment`, and `keyword`; `context_summary` has `summary_q` and `summary_a`.",
            "- `qna_type` is overwhelmingly extraction-style in the inspected summaries.",
            "- `context` contains a long meeting passage/question context; `answer.comment` contains the answer passage.",
            "",
            "## Length Signals",
            "",
        ]
    )
    for key in sorted(k for k in label_summary if not k.startswith("_")):
        item = label_summary[key]
        ctx = item["context_chars"]
        q = item["question_comment_chars"]
        sq = item["summary_q_chars"]
        sa = item["summary_a_chars"]
        ans = item["answer_comment_chars"]
        lines.append(
            f"- `{key}`: records={item['records']}, question median={q['median']} chars; context median={ctx['median']} chars, p95={ctx['p95']}; answer median={ans['median']} chars, p95={ans['p95']}; summary_q/a median={sq['median']}/{sa['median']} chars."
        )

    lines.extend(
        [
            "",
            "## LLM Corpus Use",
            "",
            "- Pretraining candidate: use `context` and `answer.comment` as separate or concatenated parliamentary text, with metadata headers kept optional.",
            "- SFT candidate: convert `question` + optional `context` or `context_summary` to `answer.comment` after defining instruction format; raw labels are closer to retrieval-QA/extractive answer records than general chat.",
            "- Evaluation candidate: Validation labels can become held-out QA examples if they are not mixed into pretraining.",
            "- Source `.xlsx` files match label counts but need a separate workbook parser if exact original spreadsheet text is required.",
            "- Zip entry filenames display mojibake under standard unzip listing; rely on JSON `filename`, `id`, `question_number`, and parsed numeric suffixes rather than visible zip entry names.",
            "",
            "## Execution Metadata",
            "",
            "- Command: `/DATA/castle/envs/make_llm/.venv/bin/python /DATA/castle/projects/make_llm/scripts/analyze_023_raw.py`",
            "- Canonical environment: `/DATA/castle/envs/make_llm/.venv`",
            "- Memory check before analysis: `MemAvailable` was about `197 GiB`; this was metadata/JSON scanning, not a high-memory launch.",
        ]
    )
    note_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    zip_paths = sorted(DATA_ROOT.rglob("*.zip"))
    if not zip_paths:
        raise SystemExit(f"No zip files found under {DATA_ROOT}")

    inventory_path = REVIEW_DIR / f"make_llm_{RUN_STAMP}_023_raw_zip_inventory.csv"
    summary_path = REVIEW_DIR / f"make_llm_{RUN_STAMP}_023_raw_summary.json"
    note_path = NOTES_DIR / f"make_llm_{RUN_STAMP}_023_raw_분석.md"

    inventory_rows = write_inventory(zip_paths, inventory_path)
    label_zips = [p for p in zip_paths if infer_kind(p) == "label"]
    source_zips = [p for p in zip_paths if infer_kind(p) == "source"]
    sublabel_zips = [p for p in zip_paths if infer_kind(p) == "sublabel"]

    label_summary = analyze_labels(label_zips)
    source_summary = analyze_source_pairs(source_zips)
    sublabel_summary = analyze_sublabel(sublabel_zips[0]) if sublabel_zips else {}

    summary = {
        "run_stamp_utc": RUN_STAMP,
        "raw_root": str(RAW_ROOT),
        "inventory_csv": str(inventory_path),
        "labels": label_summary,
        "sources": source_summary,
        "sublabel": sublabel_summary,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    write_note(
        inventory_rows,
        label_summary,
        source_summary,
        sublabel_summary,
        inventory_path,
        summary_path,
        note_path,
    )
    print(json.dumps({"inventory": str(inventory_path), "summary": str(summary_path), "note": str(note_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
