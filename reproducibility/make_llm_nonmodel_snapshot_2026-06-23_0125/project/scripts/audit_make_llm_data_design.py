#!/usr/bin/env python3
"""Audit make_llm data lineage and clean-data design candidates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT = Path("/DATA/castle/projects/make_llm")

CURRENT_PRETRAIN = PROJECT / "data/05_datasets/pretrain/phase1_1p2b_361m_election_full_v0_0_3_2026-05-27_103921"
BASE_PRETRAIN = PROJECT / "data/05_datasets/pretrain/phase1_1p2b_350m_2026-05-18_010140"
ELECTION_FULL_PACKED = PROJECT / "data/05_datasets/pretrain/election_only_full_seq4096_2026-05-22_1325"
ELECTION_FULL_JSONL = PROJECT / "data/02_clean/election/election_only_pretrain_2026-05-22_1325/train.jsonl"
ELECTION_POLICY_PACKED = PROJECT / "data/05_datasets/pretrain/election_policy_seq4096_2026-05-22_1250_ocr_fixed"
ELECTION_POLICY_JSONL = PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed/pretrain_train.jsonl"
SFT_DIR = PROJECT / "data/05_datasets/sft/election_grounded_v0_0_3"
EVAL_DIR = PROJECT / "data/05_datasets/eval/election_grounded_v0_0_3"
DPO_DIR = PROJECT / "data/05_datasets/dpo/election_grounded_preference_v0_0_3_2026-05-28_1146"

TABLE_OR_NUMERIC_TYPES = {"turnout_table", "turnout_analysis", "election_compendium"}
POLICY_TYPES = {"winner_pledge_collection", "party_policy_collection", "candidate_or_party_pledge_collection"}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_text(text: str | None) -> str:
    compact = " ".join((text or "").split())
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def get_meta(row: dict[str, Any]) -> dict[str, Any]:
    meta = row.get("metadata")
    return meta if isinstance(meta, dict) else {}


def first_value(*values: Any) -> Any:
    for value in values:
        if value not in (None, ""):
            return value
    return None


def source_record(row: dict[str, Any], dataset_role: str) -> dict[str, Any]:
    meta = get_meta(row)
    source_ids = row.get("source_ids") or []
    if isinstance(source_ids, str):
        source_ids = [source_ids]
    record = {
        "dataset_role": dataset_role,
        "record_id": first_value(row.get("record_id"), row.get("example_id"), row.get("id")),
        "source_dataset": row.get("source_dataset"),
        "source_type": first_value(row.get("source_type"), meta.get("material_type")),
        "task_type": row.get("task_type"),
        "assigned_split": first_value(row.get("assigned_split"), row.get("split")),
        "unit_type": row.get("unit_type"),
        "doc_id": first_value(row.get("doc_id"), meta.get("doc_id")),
        "chunk_id": first_value(row.get("chunk_id"), meta.get("chunk_id")),
        "source_ids": "|".join(str(x) for x in source_ids),
        "split_group_id": row.get("split_group_id"),
        "archive_id": first_value(row.get("archive_id"), meta.get("archive_id"), row.get("split_group_id")),
        "sheet_id": first_value(row.get("sheet_id"), meta.get("sheet_id")),
        "source_file_name": first_value(row.get("source_file_name"), meta.get("source_file_name")),
        "archive_file_name": first_value(row.get("archive_file_name"), meta.get("archive_file_name")),
        "zip_member_name": first_value(row.get("zip_member_name"), meta.get("zip_member_name")),
        "election_round": first_value(row.get("election_round"), meta.get("election_round")),
        "election_type": first_value(row.get("election_type"), meta.get("election_type")),
        "text_sha256": first_value(row.get("text_sha256"), meta.get("text_sha256"), sha256_text(row.get("text"))),
        "text_chars": len(row.get("text") or row.get("prompt") or ""),
    }
    return record


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_records(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_source_type = Counter(str(row.get("source_type") or "") for row in rows)
    by_source_dataset = Counter(str(row.get("source_dataset") or "") for row in rows)
    by_task_type = Counter(str(row.get("task_type") or "") for row in rows if row.get("task_type"))
    by_archive = Counter(str(row.get("archive_file_name") or row.get("archive_id") or "") for row in rows if row.get("archive_file_name") or row.get("archive_id"))
    return {
        "records": len(rows),
        "by_source_type": dict(by_source_type.most_common()),
        "by_source_dataset": dict(by_source_dataset.most_common()),
        "by_task_type": dict(by_task_type.most_common()),
        "top_archives": dict(by_archive.most_common(20)),
    }


def build_overlap(pretrain_rows: list[dict[str, Any]], other_rows: list[dict[str, Any]], other_name: str) -> dict[str, Any]:
    pretrain_chunk_ids = {str(row["chunk_id"]) for row in pretrain_rows if row.get("chunk_id")}
    pretrain_doc_ids = {str(row["doc_id"]) for row in pretrain_rows if row.get("doc_id")}
    pretrain_archive_ids = {str(row["archive_id"]) for row in pretrain_rows if row.get("archive_id")}
    pretrain_archive_names = {str(row["archive_file_name"]) for row in pretrain_rows if row.get("archive_file_name")}
    pretrain_text_hashes = {str(row["text_sha256"]) for row in pretrain_rows if row.get("text_sha256")}

    source_id_hits = []
    chunk_hits = []
    doc_hits = []
    archive_id_hits = []
    archive_name_hits = []
    text_hash_hits = []
    for row in other_rows:
        source_ids = [x for x in str(row.get("source_ids") or "").split("|") if x]
        if any(source_id in pretrain_chunk_ids for source_id in source_ids):
            source_id_hits.append(row)
        if row.get("chunk_id") and str(row["chunk_id"]) in pretrain_chunk_ids:
            chunk_hits.append(row)
        if row.get("doc_id") and str(row["doc_id"]) in pretrain_doc_ids:
            doc_hits.append(row)
        if row.get("archive_id") and str(row["archive_id"]) in pretrain_archive_ids:
            archive_id_hits.append(row)
        if row.get("archive_file_name") and str(row["archive_file_name"]) in pretrain_archive_names:
            archive_name_hits.append(row)
        if row.get("text_sha256") and str(row["text_sha256"]) in pretrain_text_hashes:
            text_hash_hits.append(row)

    return {
        "other_dataset": other_name,
        "rows": len(other_rows),
        "source_id_hits": len(source_id_hits),
        "chunk_id_hits": len(chunk_hits),
        "doc_id_hits": len(doc_hits),
        "archive_id_hits": len(archive_id_hits),
        "archive_name_hits": len(archive_name_hits),
        "text_hash_hits": len(text_hash_hits),
        "examples": {
            "source_id_hits": source_id_hits[:5],
            "doc_id_hits": doc_hits[:5],
            "archive_id_hits": archive_id_hits[:5],
            "archive_name_hits": archive_name_hits[:5],
            "text_hash_hits": text_hash_hits[:5],
        },
    }


def load_dataset_records(path: Path, role: str) -> list[dict[str, Any]]:
    return [source_record(row, role) for row in iter_jsonl(path)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir or PROJECT / "results/01_data_audits" / f"make_llm_data_design_audit_{stamp()}"
    output_dir.mkdir(parents=True, exist_ok=False)

    manifests = {
        "current_pretrain": read_json(CURRENT_PRETRAIN / "manifest.json"),
        "base_pretrain": read_json(BASE_PRETRAIN / "manifest.json"),
        "election_full_packed": read_json(ELECTION_FULL_PACKED / "manifest.json"),
        "election_policy_packed": read_json(ELECTION_POLICY_PACKED / "manifest.json"),
        "sft": read_json(SFT_DIR / "manifest.json"),
        "eval": read_json(EVAL_DIR / "manifest.json"),
        "dpo": read_json(DPO_DIR / "manifest.json"),
    }

    election_full_rows = load_dataset_records(ELECTION_FULL_JSONL, "pretrain_election_full")
    election_policy_rows = load_dataset_records(ELECTION_POLICY_JSONL, "pretrain_election_policy_clean")
    sft_train_rows = load_dataset_records(SFT_DIR / "train.jsonl", "sft_train")
    sft_val_rows = load_dataset_records(SFT_DIR / "val.jsonl", "sft_val")
    eval_rows = load_dataset_records(EVAL_DIR / "eval.jsonl", "election_eval")
    numeric_eval_rows = load_dataset_records(EVAL_DIR / "numeric_eval.jsonl", "numeric_eval")
    dpo_train_rows = load_dataset_records(DPO_DIR / "train.jsonl", "dpo_train")
    dpo_val_rows = load_dataset_records(DPO_DIR / "val.jsonl", "dpo_val")

    write_csv(output_dir / "pretrain_election_full_inventory.csv", election_full_rows)
    write_csv(output_dir / "pretrain_election_policy_clean_inventory.csv", election_policy_rows)
    write_csv(output_dir / "sft_eval_dpo_inventory.csv", sft_train_rows + sft_val_rows + eval_rows + numeric_eval_rows + dpo_train_rows + dpo_val_rows)

    full_type_tokens = manifests["election_full_packed"].get("source_type_tokens", {})
    policy_type_tokens = manifests["election_policy_packed"].get("source_type_tokens", {})
    bad_election_tokens = sum(int(full_type_tokens.get(key, 0)) for key in TABLE_OR_NUMERIC_TYPES)
    policy_election_tokens = sum(int(full_type_tokens.get(key, 0)) for key in POLICY_TYPES)

    pretrain_22_turnout_pdf_rows = [
        row
        for row in election_full_rows
        if row.get("source_type") == "turnout_analysis"
        and str(row.get("source_file_name") or "").endswith("제22대_국회의원선거_투표율_분석.pdf")
    ]
    top_label_note = {
        "v0_0_5_step_17648": "subagent reported 650/650 A predictions on light eval; treat public score as label-collapse until independently rechecked.",
    }

    overlap = {
        "sft_train_vs_current_election_pretrain": build_overlap(election_full_rows, sft_train_rows, "sft_train"),
        "sft_val_vs_current_election_pretrain": build_overlap(election_full_rows, sft_val_rows, "sft_val"),
        "eval_vs_current_election_pretrain": build_overlap(election_full_rows, eval_rows, "election_eval"),
        "numeric_eval_vs_current_election_pretrain": build_overlap(election_full_rows, numeric_eval_rows, "numeric_eval"),
        "dpo_train_vs_current_election_pretrain": build_overlap(election_full_rows, dpo_train_rows, "dpo_train"),
        "dpo_val_vs_current_election_pretrain": build_overlap(election_full_rows, dpo_val_rows, "dpo_val"),
    }

    clean_design = {
        "recommended_next_data_version": "v0.0.6_clean_data_candidate",
        "pretrain_include": [
            rel(BASE_PRETRAIN),
            rel(ELECTION_POLICY_PACKED),
        ],
        "pretrain_exclude": [
            rel(ELECTION_FULL_PACKED),
            "source_type=turnout_table",
            "source_type=turnout_analysis",
            "source_type=election_compendium",
            "xlsx_sheets",
            "table_rag_chunks",
            "turnout_numeric_qa_review",
        ],
        "clean_existing_candidate": rel(PROJECT / "data/05_datasets/pretrain/phase1_1p2b_350m_election2p_policy_2026-05-25_1040"),
        "policy_only_tokens": int(manifests["election_policy_packed"].get("tokens", 0)),
        "current_full_election_tokens": int(manifests["election_full_packed"].get("tokens", 0)),
        "current_bad_election_tokens_table_turnout_compendium": bad_election_tokens,
        "current_policy_like_election_tokens": policy_election_tokens,
        "model_size_recommendation": {
            "if_clean_tokens_about_350m": "300M-500M parameters",
            "avoid_for_official_next": "3B parameters",
            "reason": "current clean token budget is too small for 1.2B/3B foundation-style scratch pretraining",
        },
        "posttraining_gate": [
            "no official SFT/DPO/PPO/GRPO until clean pretrain data audit passes",
            "matched200 public eval plus label-distribution audit",
            "heldout LM loss and qualitative Korean generations",
            "archive-family separated grounded/numeric eval",
        ],
    }

    summary = {
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "output_dir": rel(output_dir),
        "manifests": {key: rel(path) for key, path in {
            "current_pretrain": CURRENT_PRETRAIN / "manifest.json",
            "base_pretrain": BASE_PRETRAIN / "manifest.json",
            "election_full_packed": ELECTION_FULL_PACKED / "manifest.json",
            "election_policy_packed": ELECTION_POLICY_PACKED / "manifest.json",
            "sft": SFT_DIR / "manifest.json",
            "eval": EVAL_DIR / "manifest.json",
            "dpo": DPO_DIR / "manifest.json",
        }.items()},
        "dataset_summaries": {
            "election_full_pretrain_jsonl": summarize_records(election_full_rows),
            "election_policy_clean_jsonl": summarize_records(election_policy_rows),
            "sft_train": summarize_records(sft_train_rows),
            "sft_val": summarize_records(sft_val_rows),
            "eval": summarize_records(eval_rows),
            "numeric_eval": summarize_records(numeric_eval_rows),
            "dpo_train": summarize_records(dpo_train_rows),
            "dpo_val": summarize_records(dpo_val_rows),
        },
        "token_findings": {
            "current_pretrain_tokens": int(manifests["current_pretrain"].get("tokens", 0)),
            "base_pretrain_tokens": int(manifests["current_pretrain"].get("base_tokens", manifests["base_pretrain"].get("tokens", 0))),
            "election_full_tokens": int(manifests["election_full_packed"].get("tokens", 0)),
            "election_policy_clean_tokens": int(manifests["election_policy_packed"].get("tokens", 0)),
            "election_full_source_type_tokens": full_type_tokens,
            "election_policy_source_type_tokens": policy_type_tokens,
            "bad_election_tokens_table_turnout_compendium": bad_election_tokens,
            "policy_like_election_tokens_in_full": policy_election_tokens,
        },
        "known_risks": {
            "current_361m_uses_full_election_not_policy_only": True,
            "pretrain_contains_turnout_table_analysis_compendium": True,
            "pretrain_22_turnout_pdf_rows": len(pretrain_22_turnout_pdf_rows),
            "numeric_eval_xlsx_direct_archive_overlap_expected": "check overlap section; direct XLSX archive overlap is usually 0, but same 22nd turnout PDF family is present",
            "dpo_is_heuristic_not_human_preference": True,
            "label_bias_note": top_label_note,
        },
        "overlap": overlap,
        "clean_design": clean_design,
        "artifacts": {
            "pretrain_election_full_inventory_csv": rel(output_dir / "pretrain_election_full_inventory.csv"),
            "pretrain_election_policy_clean_inventory_csv": rel(output_dir / "pretrain_election_policy_clean_inventory.csv"),
            "sft_eval_dpo_inventory_csv": rel(output_dir / "sft_eval_dpo_inventory.csv"),
            "summary_json": rel(output_dir / "summary.json"),
            "summary_md": rel(output_dir / "summary.md"),
        },
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_lines = [
        "# make_llm data design audit",
        "",
        f"- created_at_utc: `{summary['created_at_utc']}`",
        f"- current_pretrain_tokens: `{summary['token_findings']['current_pretrain_tokens']}`",
        f"- election_full_tokens: `{summary['token_findings']['election_full_tokens']}`",
        f"- election_policy_clean_tokens: `{summary['token_findings']['election_policy_clean_tokens']}`",
        f"- table/turnout/compendium tokens in current election extra: `{bad_election_tokens}`",
        f"- 22nd turnout PDF rows in current election pretrain: `{len(pretrain_22_turnout_pdf_rows)}`",
        "",
        "## Decision",
        "",
        "- Keep v0.0.5 running as a baseline.",
        "- Do not start SFT/DPO/PPO/GRPO from the current base.",
        "- Build the next official data version from base phase1 plus policy-only election data, not full election data.",
        "- Keep table/turnout/numeric sources for context-grounded SFT/eval only.",
        "",
        "## Clean Candidate",
        "",
        f"- existing clean mix candidate: `{clean_design['clean_existing_candidate']}`",
        "- recommended official next version name: `v0.0.6_clean_data_candidate`",
    ]
    (output_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": rel(output_dir), "summary": rel(output_dir / "summary.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
