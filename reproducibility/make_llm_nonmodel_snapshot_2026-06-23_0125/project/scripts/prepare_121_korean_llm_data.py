#!/usr/bin/env python3
"""Prepare AI Hub 121 Korean LLM data into make_llm staging JSONL files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_RAW_ROOT = PROJECT / "data/00_raw_external/121.한국어 성능이 개선된 초거대AI 언어모델 개발 및 데이터"
DEFAULT_OUTPUT_ROOT = PROJECT / "data/02_clean/korean_llm_121"


CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
SPACE_RE = re.compile(r"[ \t]+")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_RE.sub(" ", text)
    text = "\n".join(SPACE_RE.sub(" ", line).strip() for line in text.split("\n"))
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def quality_flags(text: str, min_chars: int = 1) -> list[str]:
    flags: list[str] = []
    if not text:
        flags.append("empty")
    if "�" in text:
        flags.append("replacement_char")
    if len(text) < min_chars:
        flags.append("too_short")
    return flags


def stable_split(value: str, *, val_ratio: float = 0.01) -> str:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).hexdigest()
    bucket = int(digest, 16) % 10_000
    return "val" if bucket < int(val_ratio * 10_000) else "train"


def open_json_member(zip_path: Path, member: zipfile.ZipInfo) -> Any:
    with zipfile.ZipFile(zip_path) as zf:
        raw = zf.read(member)
    return json.loads(raw.decode("utf-8"))


def iter_zip_json_objects(zip_path: Path) -> Iterable[tuple[str, Any]]:
    with zipfile.ZipFile(zip_path) as zf:
        infos = [info for info in zf.infolist() if not info.is_dir() and info.filename.endswith(".json")]
    for info in infos:
        yield info.filename, open_json_member(zip_path, info)


def other_limit_reached(kind: str, counters: Counter, args: argparse.Namespace) -> bool:
    if kind == "rag_korean":
        return (
            limit_reached(counters, "pretrain_other_rag_train", args.max_other_rag_records)
            and limit_reached(counters, "pretrain_other_rag_val", args.max_other_rag_records)
        )
    if kind.startswith("external_"):
        return (
            limit_reached(counters, "pretrain_external_train", args.max_other_external_records)
            and limit_reached(counters, "pretrain_external_val", args.max_other_external_records)
        )
    return False


def safe_zip_paths(raw_root: Path) -> list[Path]:
    paths: list[Path] = []
    for path in sorted(raw_root.rglob("*.zip")):
        try:
            with zipfile.ZipFile(path) as zf:
                zf.infolist()
            paths.append(path)
        except Exception:
            continue
    return paths


def split_of(path: Path) -> str:
    text = str(path)
    if "/Training/" in text:
        return "train"
    if "/Validation/" in text:
        return "val"
    return "unknown"


def is_121_unlabeled_corpus(path: Path) -> bool:
    text = str(path)
    return "/01.원천데이터/" in text and "한국어말뭉치데이터" in path.name


def is_rlhf_source(path: Path) -> bool:
    return "/01.원천데이터/" in str(path) and "RLHF데이터" in path.name


def is_rlhf_label(path: Path) -> bool:
    return "/02.라벨링데이터/" in str(path) and (path.name.startswith("TL_02") or path.name == "VL.zip")


def is_other_zip(path: Path) -> bool:
    return path.name == "Other.zip" and "/Other/" in str(path)


def other_member_kind(member_name: str) -> str:
    if "/RaG 데이터/" in member_name:
        return "rag_korean"
    if "/외부데이터/peS2o/" in member_name:
        return "external_pes2o"
    if "/외부데이터/project_gutenberg/" in member_name:
        return "external_project_gutenberg"
    return "other_unknown"


def limit_reached(counters: Counter, key: str, max_records: int | None) -> bool:
    return max_records is not None and counters[key] >= max_records


def make_prompt(question: str) -> str:
    return (
        "<|system|>\n"
        "너는 한국어로 정확하고 도움이 되는 답변을 제공하는 AI 보조자다.\n"
        "<|end|>\n"
        "<|user|>\n"
        f"{question.strip()}\n"
        "<|end|>\n"
        "<|assistant|>\n"
    )


def write_jsonl(fp, obj: dict[str, Any]) -> None:
    fp.write(json.dumps(obj, ensure_ascii=False) + "\n")


def contents_text(value: Any) -> str:
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                text = clean_text(item.get("text"))
            else:
                text = clean_text(item)
            if text:
                parts.append(text)
        return clean_text("\n\n".join(parts))
    return clean_text(value)


def prepare_unlabeled(
    zip_path: Path,
    member_name: str,
    obj: dict[str, Any],
    split: str,
    out_fp,
    counters: Counter,
    max_records: int | None,
) -> bool:
    dataset_info = obj.get("dataset_info", {})
    for record in obj.get("data_info", []):
        if max_records is not None and counters[f"pretrain_{split}"] >= max_records:
            return False
        text = contents_text(record.get("contents"))
        flags = quality_flags(text, min_chars=40)
        if flags:
            counters.update(f"pretrain_drop:{flag}" for flag in flags)
            continue
        title = clean_text(record.get("data_title"))
        if title and title not in {"<NAME>", "None"} and title not in text[:300]:
            model_text = f"{title}\n\n{text}"
        else:
            model_text = text
        item = {
            "schema_version": "aihub_121_pretrain_v1",
            "source_dataset": "aihub_121_korean_llm",
            "source_type": "aihub_121_corpus",
            "assigned_split": split,
            "source_zip": str(zip_path),
            "source_member": member_name,
            "data_id": record.get("data_id"),
            "text": model_text,
            "metadata": {
                "data_file": record.get("data_file"),
                "data_title": title,
                "data_type": record.get("data_type"),
                "data_year": record.get("data_year"),
                "collected_date": record.get("collected_date"),
                "data_institution": record.get("data_institution"),
                "data_author": record.get("data_author"),
                "data_source": record.get("data_source"),
                "data_ccl": record.get("data_ccl"),
                "data_count": record.get("data_count"),
                "data_category": record.get("data_category"),
                "dataset_info": dataset_info,
            },
        }
        write_jsonl(out_fp, item)
        counters[f"pretrain_{split}"] += 1
    return True


def prepare_other_rag_records(
    zip_path: Path,
    member_name: str,
    records: list[Any],
    fps: dict[str, Any],
    counters: Counter,
    max_records: int | None,
) -> None:
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            counters["pretrain_other_rag_drop:not_object"] += 1
            continue
        record_id = clean_text(record.get("id")) or f"{member_name}:{index}"
        split = stable_split(record_id)
        if max_records is not None and counters[f"pretrain_other_rag_{split}"] >= max_records:
            counters[f"pretrain_other_rag_limit:{split}"] += 1
            continue
        text = contents_text(record.get("contents"))
        flags = quality_flags(text, min_chars=40)
        if flags:
            counters.update(f"pretrain_other_rag_drop:{flag}" for flag in flags)
            continue
        title = clean_text(record.get("data_title"))
        if title and title not in {"<NAME>", "None"} and title not in text[:300]:
            model_text = f"{title}\n\n{text}"
        else:
            model_text = text
        item = {
            "schema_version": "aihub_121_pretrain_v1",
            "source_dataset": "aihub_121_korean_llm",
            "source_type": "aihub_121_other_rag_korean",
            "assigned_split": split,
            "source_zip": str(zip_path),
            "source_member": member_name,
            "data_id": record_id,
            "text": model_text,
            "metadata": {
                "data_file": record.get("data_file"),
                "data_title": title,
                "data_type": record.get("data_type"),
                "data_year": record.get("data_year"),
                "collected_date": record.get("collected_date"),
                "data_institution": record.get("data_institution"),
                "data_author": record.get("data_author"),
                "data_source": record.get("data_source"),
                "data_ccl": record.get("data_ccl"),
                "data_count": record.get("data_count") or record.get("data_counts"),
                "data_category": record.get("data_category"),
            },
        }
        write_jsonl(fps[f"pretrain_{split}"], item)
        counters[f"pretrain_{split}"] += 1
        counters[f"pretrain_other_rag_{split}"] += 1


def prepare_other_external_records(
    zip_path: Path,
    member_name: str,
    records: list[Any],
    kind: str,
    fps: dict[str, Any],
    counters: Counter,
    max_records: int | None,
) -> None:
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            counters[f"pretrain_external_drop:{kind}:not_object"] += 1
            continue
        record_id = clean_text((record.get("metadata") or {}).get("id") if isinstance(record.get("metadata"), dict) else "")
        record_id = record_id or f"{member_name}:{index}"
        split = stable_split(record_id)
        if max_records is not None and counters[f"pretrain_external_{split}"] >= max_records:
            counters[f"pretrain_external_limit:{split}"] += 1
            continue
        text = clean_text(record.get("text"))
        flags = quality_flags(text, min_chars=80)
        if flags:
            counters.update(f"pretrain_external_drop:{kind}:{flag}" for flag in flags)
            continue
        item = {
            "schema_version": "aihub_121_external_pretrain_v1",
            "source_dataset": "aihub_121_other_external",
            "source_type": f"aihub_121_{kind}",
            "assigned_split": split,
            "source_zip": str(zip_path),
            "source_member": member_name,
            "data_id": record_id,
            "text": text,
            "metadata": {
                "dataset": record.get("dataset"),
                "metadata": record.get("metadata") or record.get("meta"),
                "nw": record.get("nw"),
                "official_mix_decision": "exclude_from_v0_0_7_korean_core_by_default",
            },
        }
        write_jsonl(fps[f"pretrain_external_{split}"], item)
        counters[f"pretrain_external_{split}"] += 1
        counters[f"pretrain_external_{kind}_{split}"] += 1


def prepare_sft_label(
    zip_path: Path,
    member_name: str,
    obj: dict[str, Any],
    split: str,
    out_fp,
    counters: Counter,
    max_records: int | None,
) -> bool:
    dataset_info = obj.get("dataset_info", {})
    for record in obj.get("data_info", []):
        if max_records is not None and counters[f"sft_{split}"] >= max_records:
            return False
        question = clean_text(record.get("question"))
        answer_obj = record.get("answer") or {}
        answer = clean_text(answer_obj.get("contents") if isinstance(answer_obj, dict) else "")
        flags = quality_flags(question, min_chars=2) + quality_flags(answer, min_chars=10)
        if flags:
            counters.update(f"sft_drop:{flag}" for flag in flags)
            continue
        prompt = make_prompt(question)
        completion = answer + "\n<|end|>"
        item = {
            "schema_version": "aihub_121_sft_v1",
            "example_id": f"aihub_121_sft:{split}:{record.get('data_id')}",
            "source_dataset": "aihub_121_korean_llm",
            "assigned_split": split,
            "prompt": prompt,
            "completion": completion,
            "text": prompt + completion,
            "loss_mask_policy": "assistant_completion_only",
            "metadata": {
                "data_id": record.get("data_id"),
                "question_type": record.get("question_type"),
                "question_count": record.get("question_count"),
                "answer_count": answer_obj.get("answer_count") if isinstance(answer_obj, dict) else None,
                "data_category": record.get("data_category"),
                "dataset_info": dataset_info,
                "source_zip": str(zip_path),
                "source_member": member_name,
            },
        }
        write_jsonl(out_fp, item)
        counters[f"sft_{split}"] += 1
    return True


def answer_items(record: dict[str, Any]) -> list[tuple[int, str, dict[str, Any]]]:
    answers: list[tuple[int, str, dict[str, Any]]] = []
    for key, value in record.items():
        if not key.startswith("answer") or not isinstance(value, dict):
            continue
        content = clean_text(value.get("contents"))
        try:
            ranking = int(value.get("ranking"))
        except Exception:
            ranking = 9999
        if content:
            answers.append((ranking, content, value))
    return sorted(answers, key=lambda item: item[0])


def prepare_rm_label(
    zip_path: Path,
    member_name: str,
    obj: dict[str, Any],
    split: str,
    out_fp,
    counters: Counter,
    max_records: int | None,
) -> bool:
    dataset_info = obj.get("dataset_info", {})
    for record in obj.get("data_info", []):
        if max_records is not None and counters[f"preference_{split}"] >= max_records:
            return False
        question = clean_text(record.get("question"))
        answers = answer_items(record)
        if len(answers) < 2:
            counters["preference_drop:less_than_2_answers"] += 1
            continue
        chosen_rank, chosen, chosen_meta = answers[0]
        rejected_rank, rejected, rejected_meta = answers[-1]
        flags = (
            quality_flags(question, min_chars=2)
            + quality_flags(chosen, min_chars=10)
            + quality_flags(rejected, min_chars=10)
        )
        if flags:
            counters.update(f"preference_drop:{flag}" for flag in flags)
            continue
        prompt = make_prompt(question)
        item = {
            "schema_version": "aihub_121_preference_v1",
            "example_id": f"aihub_121_pref:{split}:{record.get('data_id')}",
            "source_dataset": "aihub_121_korean_llm",
            "assigned_split": split,
            "prompt": prompt,
            "chosen": chosen + "\n<|end|>",
            "rejected": rejected + "\n<|end|>",
            "preference_source": "aihub_121_rm_ranking",
            "metadata": {
                "data_id": record.get("data_id"),
                "question_type": record.get("question_type"),
                "question_count": record.get("question_count"),
                "chosen_rank": chosen_rank,
                "rejected_rank": rejected_rank,
                "chosen_answer_count": chosen_meta.get("answer_count"),
                "rejected_answer_count": rejected_meta.get("answer_count"),
                "data_category": record.get("data_category"),
                "dataset_info": dataset_info,
                "source_zip": str(zip_path),
                "source_member": member_name,
            },
        }
        write_jsonl(out_fp, item)
        counters[f"preference_{split}"] += 1
    return True


def prepare_ppo_source(
    zip_path: Path,
    member_name: str,
    obj: dict[str, Any],
    split: str,
    out_fp,
    counters: Counter,
    max_records: int | None,
) -> bool:
    dataset_info = obj.get("dataset_info", {})
    for record in obj.get("data_info", []):
        if max_records is not None and counters[f"rl_prompt_{split}"] >= max_records:
            return False
        question = clean_text(record.get("question"))
        flags = quality_flags(question, min_chars=2)
        if flags:
            counters.update(f"rl_prompt_drop:{flag}" for flag in flags)
            continue
        item = {
            "schema_version": "aihub_121_rl_prompt_v1",
            "example_id": f"aihub_121_rl_prompt:{split}:{record.get('data_id')}",
            "source_dataset": "aihub_121_korean_llm",
            "assigned_split": split,
            "prompt": make_prompt(question),
            "metadata": {
                "data_id": record.get("data_id"),
                "question_type": record.get("question_type"),
                "question_count": record.get("question_count"),
                "data_category": record.get("data_category"),
                "dataset_info": dataset_info,
                "source_zip": str(zip_path),
                "source_member": member_name,
            },
        }
        write_jsonl(out_fp, item)
        counters[f"rl_prompt_{split}"] += 1
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-source-records", type=int, default=None)
    parser.add_argument("--max-other-rag-records", type=int, default=None)
    parser.add_argument("--max-other-external-records", type=int, default=None)
    parser.add_argument("--max-sft-records", type=int, default=None)
    parser.add_argument("--max-preference-records", type=int, default=None)
    parser.add_argument("--max-rl-prompt-records", type=int, default=None)
    parser.add_argument("--stage-other-external", action="store_true")
    args = parser.parse_args()

    stamp = utc_stamp()
    output_dir = args.output_dir or DEFAULT_OUTPUT_ROOT / f"korean_llm_121_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    for subdir in ["pretrain", "pretrain_external", "sft", "preference", "rl_prompts"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    counters: Counter = Counter()
    skipped_zips: list[dict[str, Any]] = []
    processed_zips: list[str] = []

    output_paths = {
        "pretrain_train": output_dir / "pretrain/train.jsonl",
        "pretrain_val": output_dir / "pretrain/val.jsonl",
        "pretrain_external_train": output_dir / "pretrain_external/train.jsonl",
        "pretrain_external_val": output_dir / "pretrain_external/val.jsonl",
        "sft_train": output_dir / "sft/train.jsonl",
        "sft_val": output_dir / "sft/val.jsonl",
        "preference_train": output_dir / "preference/train.jsonl",
        "preference_val": output_dir / "preference/val.jsonl",
        "rl_prompt_train": output_dir / "rl_prompts/train.jsonl",
        "rl_prompt_val": output_dir / "rl_prompts/val.jsonl",
    }
    fps = {key: path.open("w", encoding="utf-8") for key, path in output_paths.items()}
    try:
        for zip_path in sorted(args.raw_root.rglob("*.zip")):
            try:
                with zipfile.ZipFile(zip_path) as zf:
                    zf.infolist()
            except Exception as exc:
                skipped_zips.append({"path": str(zip_path), "reason": str(exc)})
                continue
            split = split_of(zip_path)
            if is_other_zip(zip_path):
                processed_zips.append(str(zip_path))
                with zipfile.ZipFile(zip_path) as zf:
                    infos = [
                        info
                        for info in zf.infolist()
                        if not info.is_dir() and info.filename.endswith(".json")
                    ]
                    for info in infos:
                        member_name = info.filename
                        member_kind = other_member_kind(member_name)
                        if member_kind.startswith("external_") and not args.stage_other_external:
                            counters[f"skipped_other_external_member:{member_kind}"] += 1
                            continue
                        if other_limit_reached(member_kind, counters, args):
                            counters[f"skipped_other_member_after_limit:{member_kind}"] += 1
                            continue
                        try:
                            obj = json.loads(zf.read(info).decode("utf-8"))
                        except Exception as exc:
                            counters[f"failed_other_member:{member_kind}"] += 1
                            skipped_zips.append(
                                {"path": str(zip_path), "member": member_name, "reason": str(exc)}
                            )
                            continue
                        if not isinstance(obj, list):
                            counters[f"ignored_other_member:{member_kind}:not_list"] += 1
                            continue
                        if member_kind == "rag_korean":
                            prepare_other_rag_records(
                                zip_path,
                                member_name,
                                obj,
                                fps,
                                counters,
                                args.max_other_rag_records,
                            )
                        elif member_kind.startswith("external_"):
                            prepare_other_external_records(
                                zip_path,
                                member_name,
                                obj,
                                member_kind,
                                fps,
                                counters,
                                args.max_other_external_records,
                            )
                        else:
                            counters[f"ignored_other_member:{member_kind}"] += 1
                continue
            if split not in {"train", "val"}:
                skipped_zips.append({"path": str(zip_path), "reason": f"unsupported_split:{split}"})
                continue
            if is_121_unlabeled_corpus(zip_path) and limit_reached(
                counters, f"pretrain_{split}", args.max_source_records
            ):
                counters["skipped_zip_after_limit:pretrain"] += 1
                continue
            if is_rlhf_source(zip_path) and limit_reached(
                counters, f"rl_prompt_{split}", args.max_rl_prompt_records
            ):
                counters["skipped_zip_after_limit:rl_prompt"] += 1
                continue
            if is_rlhf_label(zip_path) and limit_reached(
                counters, f"sft_{split}", args.max_sft_records
            ) and limit_reached(counters, f"preference_{split}", args.max_preference_records):
                counters["skipped_zip_after_limit:rlhf_label"] += 1
                continue
            processed_zips.append(str(zip_path))
            for member_name, obj in iter_zip_json_objects(zip_path):
                dataset_type = (obj.get("dataset_info") or {}).get("dataset_type")
                if is_121_unlabeled_corpus(zip_path):
                    keep_going = prepare_unlabeled(
                        zip_path,
                        member_name,
                        obj,
                        split,
                        fps[f"pretrain_{split}"],
                        counters,
                        args.max_source_records,
                    )
                elif is_rlhf_label(zip_path) and dataset_type == "SFT":
                    keep_going = prepare_sft_label(
                        zip_path,
                        member_name,
                        obj,
                        split,
                        fps[f"sft_{split}"],
                        counters,
                        args.max_sft_records,
                    )
                elif is_rlhf_label(zip_path) and dataset_type == "RM":
                    keep_going = prepare_rm_label(
                        zip_path,
                        member_name,
                        obj,
                        split,
                        fps[f"preference_{split}"],
                        counters,
                        args.max_preference_records,
                    )
                elif is_rlhf_source(zip_path) and dataset_type == "PPO":
                    keep_going = prepare_ppo_source(
                        zip_path,
                        member_name,
                        obj,
                        split,
                        fps[f"rl_prompt_{split}"],
                        counters,
                        args.max_rl_prompt_records,
                    )
                else:
                    counters[f"ignored_member:{dataset_type or 'none'}"] += 1
                    keep_going = True
                if not keep_going:
                    counters[f"member_limit_reached:{dataset_type or 'none'}"] += 1
                    if is_121_unlabeled_corpus(zip_path):
                        break
                    continue
    finally:
        for fp in fps.values():
            fp.close()

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/prepare_121_korean_llm_data.py",
        "raw_root": str(args.raw_root),
        "output_dir": str(output_dir),
        "limits": {
            "max_source_records": args.max_source_records,
            "max_other_rag_records": args.max_other_rag_records,
            "max_other_external_records": args.max_other_external_records,
            "max_sft_records": args.max_sft_records,
            "max_preference_records": args.max_preference_records,
            "max_rl_prompt_records": args.max_rl_prompt_records,
            "stage_other_external": args.stage_other_external,
        },
        "counts": dict(counters),
        "processed_zips": processed_zips,
        "skipped_zips": skipped_zips,
        "outputs": {key: str(path.relative_to(output_dir)) for key, path in output_paths.items()},
        "notes": [
            "Unlabeled 121 corpus records are staged for pretraining only.",
            "SFT/RM/PPO records are staged separately for post-training review.",
            "Other.zip RaG data is staged as Korean pretraining text with deterministic hash split.",
            "Other.zip external English data is excluded unless --stage-other-external is set.",
            "Not-listable zip files are skipped; rerun after upload completion.",
            "This staging step does not pack/tokenize data and does not mutate any versioned training dataset.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output_dir)


if __name__ == "__main__":
    main()
