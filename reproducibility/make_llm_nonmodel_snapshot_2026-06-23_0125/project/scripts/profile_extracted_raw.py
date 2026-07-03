#!/usr/bin/env python3
"""Profile extracted make_llm raw datasets for downstream corpus work."""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
RAW_ROOT = PROJECT / "data/01_extracted"
REVIEW_DIR = PROJECT / "results/00_data_audit"
NOTES_DIR = PROJECT / "notes"

DATASET_022 = RAW_ROOT / "022"
DATASET_030 = RAW_ROOT / "030"


def run_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")


def stats(values: list[int]) -> dict[str, int | float | None]:
    if not values:
        return {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "p95": None, "max": None, "mean": None}
    values = sorted(values)

    def pct(p: float) -> int:
        return values[round((len(values) - 1) * p)]

    return {
        "count": len(values),
        "min": values[0],
        "p25": pct(0.25),
        "median": int(statistics.median(values)),
        "p75": pct(0.75),
        "p95": pct(0.95),
        "max": values[-1],
        "mean": round(statistics.mean(values), 2),
    }


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def safe_int(value: Any) -> int:
    try:
        if value is None or value == "None":
            return 0
        return int(value)
    except (TypeError, ValueError):
        return 0


def split_of(path: Path) -> str:
    text = str(path)
    parts = set(path.parts)
    if "Training" in text or "1.Training" in text or "train" in parts:
        return "Training"
    if "Validation" in text or "2.Validation" in text or "val" in parts:
        return "Validation"
    if "Sublabel" in text or "sublabel" in parts:
        return "Sublabel"
    return "unknown"


def kind_of(path: Path) -> str:
    text = str(path)
    parts = set(path.parts)
    if "원천데이터" in text or "source" in parts:
        return "source"
    if "라벨링데이터" in text or "label" in parts:
        return "label"
    if "Sublabel" in text or "sublabel" in parts:
        return "sublabel"
    return "unknown"


def profile_022() -> dict[str, Any]:
    source_lengths = defaultdict(list)
    label_ext_lengths = defaultdict(list)
    label_gen_lengths = defaultdict(list)
    paragraph_lengths = defaultdict(list)
    sublabel_text_lengths = []
    sublabel_token_counts = []
    fields = defaultdict(Counter)
    committees = Counter()
    label_ids = set()
    source_stems = set()

    for path in sorted(DATASET_022.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        split = split_of(path)
        kind = kind_of(path)
        key = f"{split}::{kind}"
        if path.suffix == ".txt":
            text = path.read_text(encoding="utf-8", errors="replace")
            source_lengths[key].append(len(text))
            source_stems.add(path.stem)
        elif path.suffix == ".json" and kind == "label":
            record = load_json(path)
            fields[key].update(record.keys())
            label_ids.add(path.stem)
            committees[str(record.get("committee", ""))] += 1
            label_ext_lengths[key].append(len(record.get("ext_summary") or ""))
            label_gen_lengths[key].append(len(record.get("gen_summary") or ""))
            paragraph = record.get("paragraph") or []
            paragraph_lengths[key].append(len(paragraph) if isinstance(paragraph, list) else 0)
        elif path.suffix == ".json" and kind == "sublabel":
            records = load_json(path)
            if isinstance(records, dict):
                records = [records]
            for record in records:
                fields[key].update(record.keys())
                sublabel_text_lengths.append(len(record.get("text") or ""))
                sublabel_token_counts.append(safe_int(record.get("tokenCount")))
                committees[str(record.get("committee", ""))] += 1

    return {
        "source_files": sum(len(v) for v in source_lengths.values()),
        "label_files": len(label_ids),
        "source_label_stem_intersection": len(source_stems & label_ids),
        "source_text_chars": {k: stats(v) for k, v in sorted(source_lengths.items())},
        "ext_summary_chars": {k: stats(v) for k, v in sorted(label_ext_lengths.items())},
        "gen_summary_chars": {k: stats(v) for k, v in sorted(label_gen_lengths.items())},
        "paragraph_count": {k: stats(v) for k, v in sorted(paragraph_lengths.items())},
        "sublabel_records": len(sublabel_text_lengths),
        "sublabel_text_chars": stats(sublabel_text_lengths),
        "sublabel_token_count": stats(sublabel_token_counts),
        "top_committees": dict(committees.most_common(30)),
        "fields": {k: dict(v.most_common()) for k, v in sorted(fields.items())},
    }


def join_030_source_text(record: dict[str, Any]) -> tuple[str, str, str]:
    sjml = record.get("SJML") or {}
    header = sjml.get("header") or {}
    chunks = []
    boards = []
    for item in sjml.get("text") or []:
        if not isinstance(item, dict):
            continue
        for field in ("title", "subtitle", "content"):
            value = item.get(field)
            if value:
                chunks.append(str(value))
        if item.get("board"):
            boards.append(str(item["board"]))
    return str(header.get("source_file") or ""), "\n".join(chunks), " | ".join(boards)


def count_030_label(record: dict[str, Any]) -> tuple[str, int, int, int]:
    header = record.get("header") or {}
    sentence_count = 0
    label_count = 0
    chars = 0
    for item in record.get("named_entity") or []:
        if not isinstance(item, dict):
            continue
        for field in ("title", "subtitle", "content"):
            for sent in item.get(field) or []:
                sentence = sent.get("sentence") or ""
                sentence_count += 1
                chars += len(sentence)
                label_count += len(sent.get("labels") or [])
    return str(header.get("source_file") or ""), sentence_count, label_count, chars


def profile_030() -> dict[str, Any]:
    source_lengths = defaultdict(list)
    label_sentence_counts = defaultdict(list)
    label_counts = defaultdict(list)
    label_sentence_chars = defaultdict(list)
    boards = Counter()
    subjects = Counter()
    source_ids = set()
    label_ids = set()
    source_files = 0
    label_files = 0

    for path in sorted(DATASET_030.rglob("*.json")):
        if path.name.startswith("."):
            continue
        split = split_of(path)
        kind = kind_of(path)
        key = f"{split}::{kind}"
        record = load_json(path)
        if kind == "source":
            source_file, text, board = join_030_source_text(record)
            source_files += 1
            source_ids.add(source_file or path.stem)
            source_lengths[key].append(len(text))
            if board:
                boards[board] += 1
        elif kind == "label":
            source_file, sentence_count, label_count, chars = count_030_label(record)
            label_files += 1
            label_ids.add(source_file or path.stem)
            label_sentence_counts[key].append(sentence_count)
            label_counts[key].append(label_count)
            label_sentence_chars[key].append(chars)
            header = record.get("header") or {}
            subjects[str(header.get("subject", ""))] += 1

    return {
        "source_files": source_files,
        "label_files": label_files,
        "source_label_id_intersection": len(source_ids & label_ids),
        "source_text_chars": {k: stats(v) for k, v in sorted(source_lengths.items())},
        "label_sentence_count": {k: stats(v) for k, v in sorted(label_sentence_counts.items())},
        "named_entity_label_count": {k: stats(v) for k, v in sorted(label_counts.items())},
        "label_sentence_chars": {k: stats(v) for k, v in sorted(label_sentence_chars.items())},
        "top_boards": dict(boards.most_common(30)),
        "top_subjects": dict(subjects.most_common(30)),
    }


def write_note(profile: dict[str, Any], note_path: Path, summary_path: Path, stamp: str) -> None:
    p022 = profile["022"]
    p030 = profile["030"]
    lines = [
        "# make_llm 022/030 raw profile",
        "",
        f"Date: {stamp[:10]} {stamp[11:]} UTC",
        "Project: `/DATA/castle/projects/make_llm`",
        "",
        "## Scope",
        "",
        f"- Extracted raw root: `{RAW_ROOT}`",
        f"- Machine summary JSON: `{summary_path}`",
        "",
        "## 022 법률안 검토 보고서 요약",
        "",
        f"- Source text files: `{p022['source_files']}`",
        f"- Label JSON files: `{p022['label_files']}`",
        f"- Source/label stem intersection: `{p022['source_label_stem_intersection']}`",
        f"- Sublabel records: `{p022['sublabel_records']}`",
    ]
    for key, value in p022["source_text_chars"].items():
        lines.append(f"- `{key}` source text median={value['median']} chars, p95={value['p95']}.")
    for key, value in p022["gen_summary_chars"].items():
        ext = p022["ext_summary_chars"].get(key, {})
        lines.append(
            f"- `{key}` gen_summary median={value['median']} chars, p95={value['p95']}; ext_summary median={ext.get('median')} chars."
        )
    lines.extend(
        [
            "",
            "LLM use: 022 is a strong summarization/SFT candidate. Use source `.txt` or `paragraph` as input and `gen_summary` or `ext_summary` as target. Keep Validation separate for evaluation.",
            "",
            "## 030 웹데이터 기반 한국어 말뭉치",
            "",
            f"- Source JSON files: `{p030['source_files']}`",
            f"- Label JSON files: `{p030['label_files']}`",
            f"- Source/label id intersection: `{p030['source_label_id_intersection']}`",
        ]
    )
    for key, value in p030["source_text_chars"].items():
        lines.append(f"- `{key}` source text median={value['median']} chars, p95={value['p95']}.")
    for key, value in p030["named_entity_label_count"].items():
        sent = p030["label_sentence_count"].get(key, {})
        lines.append(
            f"- `{key}` named-entity labels median={value['median']}, p95={value['p95']}; sentence count median={sent.get('median')}, p95={sent.get('p95')}."
        )
    lines.extend(
        [
            "",
            "LLM use: 030 is primarily pretraining/general Korean web text. NER labels can be ignored for base pretraining or retained for a later extraction/NER auxiliary task.",
            "",
            "## Processing Decision",
            "",
            "- Original zips are under `projects/make_llm/data/00_raw_zips/`.",
            "- Extracted files and completion markers are under `projects/make_llm/data/01_extracted/`.",
            "- Archive manifests are under `projects/make_llm/data/manifests/`; audit summaries are under `projects/make_llm/results/00_data_audit/`.",
            "- Next concrete step for model data is to build normalized JSONL exports from 022/023/030 with explicit split and task columns.",
        ]
    )
    note_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    stamp = run_stamp()
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = REVIEW_DIR / f"make_llm_{stamp}_022_030_raw_profile.json"
    note_path = NOTES_DIR / f"make_llm_{stamp}_022_030_raw_profile.md"
    profile = {
        "run_stamp_utc": stamp,
        "raw_root": str(RAW_ROOT),
        "022": profile_022(),
        "030": profile_030(),
    }
    summary_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    write_note(profile, note_path, summary_path, stamp)
    print(json.dumps({"summary": str(summary_path), "note": str(note_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
