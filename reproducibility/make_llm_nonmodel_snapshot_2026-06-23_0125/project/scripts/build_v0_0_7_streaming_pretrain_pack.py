#!/usr/bin/env python3
"""Build v0.0.7 pretraining shards from staged sources without repeating data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import torch


PROJECT = Path("/DATA/castle/projects/make_llm")
sys.path.insert(0, str(PROJECT / "scripts"))

from build_clean_records import iter_records  # noqa: E402
from export_training_corpus import pretrain_text  # noqa: E402
from split_policy import assign_split_streaming  # noqa: E402


PHASE1_DATASET_GROUPS = {
    "nikl_newspaper": "ko_legacy_news",
    "030": "ko_legacy_web",
    "nikl_kparlty_2021": "ko_legacy_parliament_minutes",
    "022": "ko_legacy_law",
    "023": "ko_legacy_assembly",
    "nikl_assembly_summary": "ko_legacy_assembly_summary",
    "korea_policy_rss": "ko_policy_rss",
}

GROUPS = {
    "ko_legacy_news": {"language": "ko", "source_type": "legacy_phase1_nikl_news", "license": "mixed"},
    "ko_legacy_web": {"language": "ko", "source_type": "legacy_phase1_aihub_030_web", "license": "mixed"},
    "ko_legacy_law": {"language": "ko", "source_type": "legacy_phase1_aihub_022_law", "license": "mixed"},
    "ko_legacy_assembly": {"language": "ko", "source_type": "legacy_phase1_aihub_023_assembly", "license": "mixed"},
    "ko_legacy_parliament_minutes": {"language": "ko", "source_type": "legacy_phase1_nikl_kparlty", "license": "mixed"},
    "ko_legacy_assembly_summary": {"language": "ko", "source_type": "legacy_phase1_nikl_assembly_summary", "license": "mixed"},
    "ko_policy_rss": {"language": "ko", "source_type": "legacy_phase1_korea_policy_rss", "license": "mixed"},
    "ko_election_policy": {"language": "ko", "source_type": "policy_only", "license": "mixed"},
    "ko_121": {"language": "ko", "source_type": "aihub_121_korean", "license": "mixed"},
    "ko_rag": {"language": "ko", "source_type": "aihub_121_rag_korean", "license": "mixed"},
    "ko_029_books": {"language": "ko", "source_type": "aihub_029_purchased_books", "license": "license_review_required"},
    "ko_added_expert": {"language": "ko", "source_type": "added_expert_domain_source", "license": "license_review_required"},
    "ko_added_topic_dialog": {"language": "ko", "source_type": "added_topic_dialog_source", "license": "license_review_required"},
    "ko_added_civil": {"language": "ko", "source_type": "added_civil_consulting_source", "license": "license_review_required"},
    "ko_added_xlsx_dialog": {"language": "ko", "source_type": "added_xlsx_dialog_source", "license": "license_review_required"},
    "ko_fineweb2_general": {"language": "ko", "source_type": "fineweb2_kor_hang_general_filtered", "license": "ODC-By 1.0"},
    "ko_fineweb2_policy_core": {"language": "ko", "source_type": "fineweb2_kor_hang_policy_keyword_filtered", "license": "ODC-By 1.0"},
    "ko_synthetic": {"language": "ko", "source_type": "nemotron_persona_prose", "license": "CC BY 4.0"},
    "ko_maywell_pretrain": {"language": "ko", "source_type": "maywell_filtered_pretrain", "license": "license_review_required"},
    "en_external": {"language": "en", "source_type": "aihub_121_external_english", "license": "mixed"},
}

OFFICIAL_WEIGHTS = {
    "ko_fineweb2_general": 0.46,
    "ko_fineweb2_policy_core": 0.12,
    "ko_legacy_news": 0.06,
    "ko_legacy_web": 0.04,
    "ko_legacy_law": 0.01,
    "ko_legacy_assembly": 0.01,
    "ko_legacy_parliament_minutes": 0.015,
    "ko_legacy_assembly_summary": 0.003,
    "ko_policy_rss": 0.003,
    "ko_election_policy": 0.004,
    "ko_121": 0.08,
    "ko_rag": 0.02,
    "ko_029_books": 0.045,
    "ko_added_expert": 0.01,
    "ko_added_topic_dialog": 0.007,
    "ko_added_civil": 0.004,
    "ko_added_xlsx_dialog": 0.004,
    "ko_synthetic": 0.01,
    "ko_maywell_pretrain": 0.015,
    "en_external": 0.08,
}

FULL_UNIQUE_WEIGHTS = {
    "ko_legacy_news": 0.032,
    "ko_legacy_web": 0.073,
    "ko_legacy_law": 0.018,
    "ko_legacy_assembly": 0.018,
    "ko_legacy_parliament_minutes": 0.018,
    "ko_legacy_assembly_summary": 0.014,
    "ko_policy_rss": 0.005,
    "ko_election_policy": 0.005,
    "ko_121": 0.218,
    "ko_rag": 0.045,
    "ko_029_books": 0.045,
    "ko_added_expert": 0.045,
    "ko_added_topic_dialog": 0.01,
    "ko_added_civil": 0.015,
    "ko_added_xlsx_dialog": 0.005,
    "ko_synthetic": 0.045,
    "ko_maywell_pretrain": 0.045,
    "en_external": 0.344,
}


CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
MOJIBAKE_RE = re.compile(
    r"[ÃÂÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞßàáâãäåæçèéêëìíîïðñòóôõöøùûüýþÿ]"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
RRN_RE = re.compile(r"(?<!\d)\d{6}[- ]?[1-4]\d{6}(?!\d)")
HANGUL_RE = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")
FINEWEB2_BOILERPLATE_RE = re.compile(
    r"정보통신망법 변경에 따라|인증하러 가기닫기|현재\s*\d+\s*/\s*\d+자|"
    r"로그인\s*회원가입|무단전재.*재배포\s*금지|저작권자.*무단복제"
)
FINEWEB2_POLICY_CORE_RE = re.compile(
    r"국회|지방의회|시의회|도의회|구의회|군의회|국회의원|지방의원|의안|법률안|법안|조례|"
    r"입법|법령|시행령|법제처|헌법재판소|헌재|대법원|선거공약|공약|정당|정책자료|"
    r"국정감사|국정조사|대통령선거|지방선거|총선|대선|중앙선거관리위원회|선관위"
)


@dataclass(frozen=True)
class TextRecord:
    text: str
    group: str
    source_name: str
    source_type: str
    language: str
    license: str
    input_path: str
    record_id: str | None
    assigned_split: str


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path | str) -> str:
    value = Path(path)
    try:
        return str(value.relative_to(PROJECT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_text_hash(text: str) -> str:
    return sha256_text("".join(text.split()))


def safety_flags(text: str, *, drop_mojibake: bool) -> list[str]:
    flags: list[str] = []
    if "\ufffd" in text:
        flags.append("replacement_char")
    if CONTROL_RE.search(text):
        flags.append("control_char")
    if EMAIL_RE.search(text):
        flags.append("email_pattern")
    if RRN_RE.search(text):
        flags.append("rrn_pattern")
    if drop_mojibake and MOJIBAKE_RE.search(text):
        flags.append("mojibake_suspect")
    return flags


def hangul_ratio(text: str) -> float:
    compact = "".join(ch for ch in text if not ch.isspace())
    if not compact:
        return 0.0
    return len(HANGUL_RE.findall(compact)) / len(compact)


def fineweb2_skip_reason(
    row: dict[str, Any],
    *,
    min_language_score: float,
    min_hangul_ratio: float,
    max_minhash_cluster_size: int,
    min_chars: int,
    max_chars: int,
) -> str | None:
    text = str(row.get("text") or "").strip()
    if len(text) < min_chars:
        return "too_short"
    if max_chars > 0 and len(text) > max_chars:
        return "too_long"
    if row.get("language") != "kor":
        return "not_kor"
    if row.get("language_script") != "Hang":
        return "not_hang_script"
    score = row.get("language_score")
    if score is not None and float(score) < min_language_score:
        return "low_language_score"
    cluster_size = row.get("minhash_cluster_size")
    if max_minhash_cluster_size > 0 and cluster_size is not None and int(cluster_size) > max_minhash_cluster_size:
        return "large_minhash_cluster"
    if hangul_ratio(text) < min_hangul_ratio:
        return "low_hangul_ratio"
    if FINEWEB2_BOILERPLATE_RE.search(text):
        return "boilerplate"
    return None


def fineweb2_group(text: str) -> str:
    if FINEWEB2_POLICY_CORE_RE.search(text):
        return "ko_fineweb2_policy_core"
    return "ko_fineweb2_general"


def parse_weights(items: list[str] | None, default: dict[str, float]) -> dict[str, float]:
    weights = dict(default)
    if items:
        weights = {}
        for item in items:
            if "=" not in item:
                raise SystemExit(f"invalid --weight item, expected group=value: {item}")
            key, value = item.split("=", 1)
            if key not in GROUPS:
                raise SystemExit(f"unknown group in --weight: {key}")
            weights[key] = float(value)
    total = sum(max(0.0, value) for value in weights.values())
    if total <= 0:
        raise SystemExit("weights must sum to a positive value")
    return {key: max(0.0, value) / total for key, value in weights.items()}


def target_by_group(target_tokens: int | None, weights: dict[str, float]) -> dict[str, int | None]:
    if not target_tokens:
        return {group: None for group in weights}
    targets = {group: int(target_tokens * weight) for group, weight in weights.items()}
    shortfall = target_tokens - sum(targets.values())
    if shortfall:
        first = next(iter(targets))
        targets[first] += shortfall
    return targets


def chunk_text(text: str, max_chars: int) -> Iterator[str]:
    text = text.strip()
    while text:
        if len(text) <= max_chars:
            yield text
            return
        cut = text.rfind("\n", 0, max_chars)
        if cut < max_chars // 2:
            cut = text.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        yield text[:cut].strip()
        text = text[cut:].strip()


def group_for_121(row: dict[str, Any]) -> str:
    source_dataset = row.get("source_dataset")
    source_type = row.get("source_type")
    if source_dataset == "aihub_121_other_external" or str(source_type).startswith("aihub_121_external"):
        return "en_external"
    if source_type == "aihub_121_other_rag_korean":
        return "ko_rag"
    return "ko_121"


def iter_jsonl_source(path: Path, *, split: str, source_name: str) -> Iterator[TextRecord]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fp:
        for line_number, line in enumerate(fp, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            assigned_split = str(row.get("assigned_split") or split)
            if assigned_split != split:
                continue
            text = str(row.get("text") or "")
            if not text:
                continue
            if source_name == "aihub_121":
                group = group_for_121(row)
            elif source_name == "nemotron_personas_korea":
                group = "ko_synthetic"
            elif source_name == "election_policy":
                group = "ko_election_policy"
            elif source_name == "purchased_books_029":
                group = "ko_029_books"
            elif source_name == "maywell_pretrain":
                group = "ko_maywell_pretrain"
            elif source_name == "added_korean_v0_0_8":
                source_dataset = row.get("source_dataset")
                if source_dataset == "added_korean_expert":
                    group = "ko_added_expert"
                elif source_dataset == "added_korean_topic_dialog":
                    group = "ko_added_topic_dialog"
                elif source_dataset == "added_korean_civil_consulting":
                    group = "ko_added_civil"
                elif source_dataset == "added_korean_xlsx_dialog":
                    group = "ko_added_xlsx_dialog"
                else:
                    raise SystemExit(f"unknown added Korean source_dataset: {source_dataset}")
            else:
                raise SystemExit(f"unknown JSONL source_name: {source_name}")
            info = GROUPS[group]
            metadata = row.get("metadata") or {}
            license_name = str(metadata.get("data_ccl") or info["license"])
            source_type = str(row.get("source_type") or metadata.get("dataset") or info["source_type"])
            yield TextRecord(
                text=text,
                group=group,
                source_name=source_name,
                source_type=source_type,
                language=info["language"],
                license=license_name,
                input_path=rel(path),
                record_id=str(row.get("record_id") or row.get("example_id") or row.get("data_id") or f"{path}:{line_number}"),
                assigned_split=assigned_split,
            )


def iter_fineweb2_kor_hang_source(args: argparse.Namespace) -> Iterator[TextRecord]:
    if args.split != "train":
        return
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit("pyarrow is required for --include-fineweb2-kor-hang") from exc

    root = args.fineweb2_root / "data/kor_Hang/train"
    files = sorted(root.glob("*.parquet"))
    if args.fineweb2_max_files:
        files = files[: args.fineweb2_max_files]
    if not files:
        return

    columns = [
        "text",
        "id",
        "url",
        "language",
        "language_score",
        "language_script",
        "minhash_cluster_size",
    ]
    for parquet_path in files:
        parquet_file = pq.ParquetFile(parquet_path)
        for row_group_index in range(0, parquet_file.num_row_groups, args.fineweb2_row_group_step):
            table = parquet_file.read_row_group(row_group_index, columns=columns)
            for row_number, row in enumerate(table.to_pylist()):
                if fineweb2_skip_reason(
                    row,
                    min_language_score=args.fineweb2_min_language_score,
                    min_hangul_ratio=args.fineweb2_min_hangul_ratio,
                    max_minhash_cluster_size=args.fineweb2_max_minhash_cluster_size,
                    min_chars=args.fineweb2_min_chars,
                    max_chars=args.fineweb2_max_chars,
                ):
                    continue
                text = str(row.get("text") or "").strip()
                group = fineweb2_group(text)
                info = GROUPS[group]
                record_id = str(row.get("id") or f"{parquet_path.name}:{row_group_index}:{row_number}")
                yield TextRecord(
                    text=text,
                    group=group,
                    source_name="fineweb2_kor_hang",
                    source_type=info["source_type"],
                    language=info["language"],
                    license=info["license"],
                    input_path=rel(parquet_path),
                    record_id=record_id,
                    assigned_split="train",
                )


def iter_phase1_dataset(
    dataset: str,
    split: str,
    *,
    seed: int,
    min_chars: int,
    selection_mode: str,
) -> Iterator[TextRecord]:
    group = PHASE1_DATASET_GROUPS[dataset]
    info = GROUPS[group]
    for row in iter_records(
        datasets=[dataset],
        splits=[split],
        max_records=None,
        min_chars=min_chars,
        seed=seed,
        selection_mode=selection_mode,
    ):
        routing = row.get("routing") or {}
        if routing.get("decision") != "approve":
            continue
        assigned = assign_split_streaming(row["source_dataset"], routing["split_group_id"])
        if assigned != split:
            continue
        text = pretrain_text(row)
        if not text:
            continue
        yield TextRecord(
            text=text,
            group=group,
            source_name=f"phase1:{row['source_dataset']}",
            source_type=str(row.get("source_type") or info["source_type"]),
            language=info["language"],
            license=info["license"],
            input_path=str(row.get("source_path") or row.get("paired_source_path") or "phase1_iter_records"),
            record_id=str(row.get("record_id") or row.get("doc_id")),
            assigned_split=assigned,
        )


def iter_source_streams(args: argparse.Namespace):
    split = args.split
    root_121 = PROJECT / "data/02_clean/korean_llm_121/full_2026-06-01_english_included"
    root_nemotron = PROJECT / "data/02_clean/nemotron_personas_korea/full_2026-06-01"
    root_029 = PROJECT / "data/02_clean/purchased_books_029/full_2026-06-05_0549_pretrain_only"
    root_maywell = PROJECT / "data/02_clean/maywell_korean/filtered_2026-06-05_0637"
    root_added_korean = PROJECT / "data/02_clean/added_korean_v0_0_8/latest"
    election_policy = PROJECT / "data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed/pretrain_train.jsonl"

    if args.include_phase1:
        for dataset, group in PHASE1_DATASET_GROUPS.items():
            yield (
                f"phase1:{dataset}",
                {group},
                iter_phase1_dataset(dataset, split, seed=args.seed, min_chars=args.min_chars, selection_mode=args.selection_mode),
            )
    if args.include_election_policy and split == "train":
        yield ("election_policy", {"ko_election_policy"}, iter_jsonl_source(election_policy, split="train", source_name="election_policy"))
    if args.include_121:
        yield (
            "aihub_121_pretrain",
            {"ko_121", "ko_rag"},
            iter_jsonl_source(root_121 / f"pretrain/{split}.jsonl", split=split, source_name="aihub_121"),
        )
    if args.include_121_external:
        yield (
            "aihub_121_external",
            {"en_external"},
            iter_jsonl_source(root_121 / f"pretrain_external/{split}.jsonl", split=split, source_name="aihub_121"),
        )
    if args.include_nemotron:
        nemotron_name = "pretrain_train.jsonl" if split == "train" else "pretrain_val.jsonl"
        yield (
            "nemotron_personas_korea",
            {"ko_synthetic"},
            iter_jsonl_source(root_nemotron / nemotron_name, split=split, source_name="nemotron_personas_korea"),
        )
    if args.include_029:
        yield (
            "purchased_books_029",
            {"ko_029_books"},
            iter_jsonl_source(root_029 / f"pretrain/{split}.jsonl", split=split, source_name="purchased_books_029"),
        )
    if args.include_maywell_pretrain:
        yield (
            "maywell_pretrain",
            {"ko_maywell_pretrain"},
            iter_jsonl_source(root_maywell / f"pretrain/{split}.jsonl", split=split, source_name="maywell_pretrain"),
        )
    if args.include_added_korean:
        yield (
            "added_korean_v0_0_8",
            {"ko_added_expert", "ko_added_topic_dialog", "ko_added_civil", "ko_added_xlsx_dialog"},
            iter_jsonl_source(root_added_korean / f"pretrain/{split}.jsonl", split=split, source_name="added_korean_v0_0_8"),
        )
    if args.include_fineweb2_kor_hang:
        yield (
            "fineweb2_kor_hang",
            {"ko_fineweb2_general", "ko_fineweb2_policy_core"},
            iter_fineweb2_kor_hang_source(args),
        )


def group_reached_target(group: str, group_targets: dict[str, int | None], group_tokens: dict[str, int]) -> bool:
    target = group_targets.get(group)
    return target is not None and group_tokens[group] >= target


def all_possible_groups_done(possible_groups: set[str], group_targets: dict[str, int | None], group_tokens: dict[str, int]) -> bool:
    relevant = [group for group in possible_groups if group in group_targets]
    return bool(relevant) and all(group_reached_target(group, group_targets, group_tokens) for group in relevant)


def consume_source_counts(queue: deque[tuple[int, str]], count: int) -> Counter:
    consumed: Counter = Counter()
    remaining = count
    while remaining > 0:
        if not queue:
            raise RuntimeError("source queue underflow")
        chunk_count, group = queue[0]
        take = min(remaining, chunk_count)
        consumed[group] += take
        remaining -= take
        if take == chunk_count:
            queue.popleft()
        else:
            queue[0] = (chunk_count - take, group)
    return consumed


def write_shard(
    *,
    shard_index: int,
    output_dir: Path,
    ids: list[int],
    source_queue: deque[tuple[int, str]],
    seq_len: int,
    split: str,
    compat_blocks: list[torch.Tensor] | None,
) -> dict[str, Any]:
    if len(ids) % seq_len:
        raise RuntimeError("shard ids must be seq_len aligned")
    source_counts = consume_source_counts(source_queue, len(ids))
    tensor = torch.tensor(ids, dtype=torch.long).view(-1, seq_len)
    shard_name = f"{split}_shard_{shard_index:05d}.pt"
    shard_path = output_dir / "shards" / shard_name
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "input_ids": tensor,
            "seq_len": seq_len,
            "tokens": int(tensor.numel()),
            "blocks": int(tensor.shape[0]),
            "split": split,
        },
        shard_path,
    )
    if compat_blocks is not None:
        compat_blocks.append(tensor.cpu())
    return {
        "path": rel(shard_path),
        "sha256": sha256_file(shard_path),
        "tokens": int(tensor.numel()),
        "blocks": int(tensor.shape[0]),
        "shape": list(tensor.shape),
        "source_mix_tokens": dict(source_counts),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["official_korean_focused", "full_unique", "all_sources_full_english"],
        default="official_korean_focused",
    )
    parser.add_argument("--manifest-version", default="v0.0.7")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=PROJECT / "data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model")
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=50_000_000,
        help="Positive token target. 0 consumes all unique records and is intended for full_unique ablations only.",
    )
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--shard-tokens", type=int, default=8_388_608)
    parser.add_argument("--weight", action="append", help="Override source group weight as group=value. Repeatable.")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--compat-single-pt", action="store_true")
    parser.add_argument("--compat-max-tokens", type=int, default=120_000_000)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--max-chars-per-tokenize-chunk", type=int, default=20_000)
    parser.add_argument("--sample-decodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--selection-mode", choices=["path", "hash"], default="hash")
    parser.add_argument("--include-phase1", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-election-policy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-121", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-121-external", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-nemotron", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-029", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-maywell-pretrain", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-added-korean", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-fineweb2-kor-hang", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--fineweb2-root",
        type=Path,
        default=PROJECT / "data/00_raw_external/huggingface/fineweb2_kor_hang_subset",
    )
    parser.add_argument("--fineweb2-max-files", type=int, default=None)
    parser.add_argument("--fineweb2-row-group-step", type=int, default=1)
    parser.add_argument("--fineweb2-min-language-score", type=float, default=0.90)
    parser.add_argument("--fineweb2-min-hangul-ratio", type=float, default=0.30)
    parser.add_argument("--fineweb2-max-minhash-cluster-size", type=int, default=200)
    parser.add_argument("--fineweb2-min-chars", type=int, default=200)
    parser.add_argument("--fineweb2-max-chars", type=int, default=100_000)
    parser.add_argument("--drop-safety-patterns", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--drop-mojibake-suspect", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise SystemExit("sentencepiece is not installed. Run scripts/sync_env.sh first.") from exc

    if args.shard_tokens % args.seq_len:
        raise SystemExit("--shard-tokens must be divisible by --seq-len")
    if not args.tokenizer.exists():
        raise SystemExit(f"missing tokenizer: {args.tokenizer}")

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    bos_id = sp.bos_id()
    eos_id = sp.eos_id()
    mode_default = OFFICIAL_WEIGHTS if args.mode == "official_korean_focused" else FULL_UNIQUE_WEIGHTS
    weights = parse_weights(args.weight, mode_default)
    target_tokens = args.target_tokens if args.target_tokens and args.target_tokens > 0 else None
    if target_tokens is None and args.mode == "official_korean_focused":
        raise SystemExit(
            "official_korean_focused requires a positive --target-tokens so Korean/English caps are enforced. "
            "Use --mode full_unique --target-tokens 0 for an all-unique ablation."
        )
    group_targets = target_by_group(target_tokens, weights)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = args.output_dir / f"{args.split}_sample_decodes.jsonl"
    log_path = args.output_dir / f"{args.split}_pack_progress.jsonl"
    if sample_path.exists():
        sample_path.unlink()
    if log_path.exists():
        log_path.unlink()

    seen_hashes: set[str] = set()
    ids_buffer: list[int] = []
    source_queue: deque[tuple[int, str]] = deque()
    shard_reports: list[dict[str, Any]] = []
    compat_blocks: list[torch.Tensor] | None = [] if args.compat_single_pt and not args.estimate_only else None
    sample_text_ids: list[list[int]] = []
    counts: Counter = Counter()
    group_counts: dict[str, Counter] = defaultdict(Counter)
    source_counts: dict[str, Counter] = defaultdict(Counter)
    group_tokens = defaultdict(int)
    source_tokens = defaultdict(int)
    group_records = defaultdict(int)
    source_records = defaultdict(int)
    source_input_paths: dict[str, set[str]] = defaultdict(set)

    started_at = time.time()
    shard_index = 0

    def maybe_flush(final: bool = False) -> None:
        nonlocal shard_index
        if args.estimate_only:
            return
        while len(ids_buffer) >= args.shard_tokens or (final and len(ids_buffer) >= args.seq_len):
            if len(ids_buffer) >= args.shard_tokens:
                usable = args.shard_tokens
            else:
                usable = (len(ids_buffer) // args.seq_len) * args.seq_len
            if usable <= 0:
                return
            shard_ids = ids_buffer[:usable]
            del ids_buffer[:usable]
            report = write_shard(
                shard_index=shard_index,
                output_dir=args.output_dir,
                ids=shard_ids,
                source_queue=source_queue,
                seq_len=args.seq_len,
                split=args.split,
                compat_blocks=compat_blocks,
            )
            shard_reports.append(report)
            shard_index += 1

    stop_all = False
    for stream_name, possible_groups, records in iter_source_streams(args):
        if all_possible_groups_done(possible_groups, group_targets, group_tokens):
            counts[f"stream_skipped_cap:{stream_name}"] += 1
            continue
        for record in records:
            if args.max_records is not None and counts["records_in"] >= args.max_records:
                stop_all = True
                break
            if all_possible_groups_done(possible_groups, group_targets, group_tokens):
                counts[f"stream_stopped_cap:{stream_name}"] += 1
                break
            counts["records_in"] += 1
            group_counts[record.group]["records_in"] += 1
            source_counts[record.source_name]["records_in"] += 1
            source_input_paths[record.source_name].add(record.input_path)

            if record.group not in group_targets:
                counts["records_skipped_group_not_in_weights"] += 1
                continue
            group_target = group_targets[record.group]
            if group_target is not None and group_tokens[record.group] >= group_target:
                group_counts[record.group]["records_skipped_group_cap"] += 1
                continue
            if not record.text.strip():
                counts["records_skipped_empty"] += 1
                continue
            if args.drop_safety_patterns:
                flags = safety_flags(record.text, drop_mojibake=args.drop_mojibake_suspect)
                if flags:
                    counts["records_skipped_safety_pattern"] += 1
                    group_counts[record.group]["records_skipped_safety_pattern"] += 1
                    source_counts[record.source_name]["records_skipped_safety_pattern"] += 1
                    for flag in flags:
                        counts[f"records_skipped_safety_pattern:{flag}"] += 1
                        group_counts[record.group][f"records_skipped_safety_pattern:{flag}"] += 1
                        source_counts[record.source_name][f"records_skipped_safety_pattern:{flag}"] += 1
                    continue
            digest = normalized_text_hash(record.text)
            if digest in seen_hashes:
                counts["exact_duplicates_removed"] += 1
                group_counts[record.group]["exact_duplicates_removed"] += 1
                source_counts[record.source_name]["exact_duplicates_removed"] += 1
                continue
            seen_hashes.add(digest)

            doc_ids: list[int] = []
            if bos_id >= 0:
                doc_ids.append(bos_id)
            for chunk in chunk_text(record.text, args.max_chars_per_tokenize_chunk):
                if chunk:
                    doc_ids.extend(sp.encode(chunk, out_type=int))
            if eos_id >= 0:
                doc_ids.append(eos_id)
            if not doc_ids:
                counts["records_skipped_empty_after_tokenize"] += 1
                continue

            if group_target is not None:
                remaining_group = group_target - group_tokens[record.group]
                if remaining_group <= 0:
                    continue
                if len(doc_ids) > remaining_group:
                    doc_ids = doc_ids[:remaining_group]

            remaining_total = None if target_tokens is None else target_tokens - counts["raw_tokens_after_dedup"]
            if remaining_total is not None:
                if remaining_total <= 0:
                    stop_all = True
                    break
                if len(doc_ids) > remaining_total:
                    doc_ids = doc_ids[:remaining_total]
                    stop_all = True

            token_count = len(doc_ids)
            counts["records_after_filter"] += 1
            counts["raw_tokens_after_dedup"] += token_count
            group_tokens[record.group] += token_count
            source_tokens[record.source_name] += token_count
            group_records[record.group] += 1
            source_records[record.source_name] += 1
            group_counts[record.group]["records_after_filter"] += 1
            source_counts[record.source_name]["records_after_filter"] += 1
            group_counts[record.group]["tokens_after_dedup"] += token_count
            source_counts[record.source_name]["tokens_after_dedup"] += token_count

            if len(sample_text_ids) < args.sample_decodes:
                sample_text_ids.append(doc_ids[: min(len(doc_ids), 256)])
                with sample_path.open("a", encoding="utf-8") as fp:
                    fp.write(
                        json.dumps(
                            {
                                "group": record.group,
                                "source_name": record.source_name,
                                "record_id": record.record_id,
                                "tokens": token_count,
                                "decoded_preview": sp.decode(doc_ids[: min(len(doc_ids), 128)]),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            if not args.estimate_only:
                ids_buffer.extend(doc_ids)
                source_queue.append((token_count, record.group))
                maybe_flush(final=False)

            if counts["records_after_filter"] % 10_000 == 0:
                with log_path.open("a", encoding="utf-8") as fp:
                    fp.write(
                        json.dumps(
                            {
                                "created_at_utc": utc_now(),
                                "records_in": counts["records_in"],
                                "records_after_filter": counts["records_after_filter"],
                                "raw_tokens_after_dedup": counts["raw_tokens_after_dedup"],
                                "elapsed_seconds": round(time.time() - started_at, 3),
                                "group_tokens": dict(group_tokens),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            if stop_all:
                break
        if stop_all:
            break

    dropped_tail_tokens = 0
    if not args.estimate_only:
        maybe_flush(final=True)
        dropped_tail_tokens = len(ids_buffer)
        if dropped_tail_tokens:
            consume_source_counts(source_queue, dropped_tail_tokens)
        ids_buffer.clear()

    compat_path = None
    if compat_blocks is not None:
        compat_tokens = sum(int(block.numel()) for block in compat_blocks)
        if compat_tokens > args.compat_max_tokens:
            raise SystemExit(f"compat-single-pt would exceed --compat-max-tokens: {compat_tokens}")
        if compat_blocks:
            combined = torch.cat(compat_blocks, dim=0).contiguous()
            compat_path = args.output_dir / "input_ids.pt"
            torch.save(
                {
                    "input_ids": combined,
                    "seq_len": args.seq_len,
                    "tokens": int(combined.numel()),
                    "blocks": int(combined.shape[0]),
                    "split": args.split,
                    "source": "v0.0.7 streaming pack compatibility tensor",
                },
                compat_path,
            )

    emitted_tokens = sum(item["tokens"] for item in shard_reports)
    fineweb2_policy_tokens = int(group_tokens.get("ko_fineweb2_policy_core", 0))
    official_primary_domain_groups = [
        "ko_legacy_law",
        "ko_legacy_assembly",
        "ko_legacy_parliament_minutes",
        "ko_legacy_assembly_summary",
        "ko_policy_rss",
        "ko_election_policy",
        "ko_added_expert",
        "ko_added_topic_dialog",
        "ko_added_civil",
        "ko_added_xlsx_dialog",
    ]
    official_primary_domain_tokens = sum(int(group_tokens.get(group, 0)) for group in official_primary_domain_groups)
    domain_total_tokens = fineweb2_policy_tokens + official_primary_domain_tokens
    denominator = counts["raw_tokens_after_dedup"] or 1
    manifest = {
        "version": args.manifest_version,
        "mode": args.mode,
        "split": args.split,
        "created_at_utc": utc_now(),
        "script": rel(Path(__file__)),
        "command": " ".join(sys.argv),
        "env_path": str(PROJECT.parent.parent / "envs/make_llm/.venv"),
        "tokenizer_path": rel(args.tokenizer),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "tokenizer_vocab_size": sp.get_piece_size(),
        "special_ids": {"pad": sp.pad_id(), "unk": sp.unk_id(), "bos": bos_id, "eos": eos_id},
        "seq_len": args.seq_len,
        "target_tokens": target_tokens,
        "target_mix_ratio": weights,
        "source_caps": group_targets,
        "near_duplicate_policy": "audit_only_no_near_duplicate_deletion",
        "fineweb2_near_duplicate_policy": {
            "max_minhash_cluster_size": args.fineweb2_max_minhash_cluster_size,
            "note": "FineWeb2 rows above this source-provided minhash cluster size are dropped when FineWeb2 is included.",
        },
        "exact_dedup_policy": "sha256(remove_all_whitespace(text)) across all included pretrain sources in this pack run",
        "pii_policy": "Drop email and Korean resident-registration-number patterns during pack build when --drop-safety-patterns is enabled; upstream 029 and Maywell staging also drop source-specific PII flags.",
        "license_status": "mixed; each source group retains its license field. Groups marked license_review_required must be disclosed before public reporting.",
        "eval_leakage_policy": "Pretraining reads train split only for staged sources. Public benchmark/eval/posttrain paths are blocked by validator and not read as pretraining input.",
        "domain_strategy": {
            "base_pretrain": "Korean-heavy general base. Official parliamentary/legal/policy source volume is limited, so domain specialization is completed through domain continued pretraining and post-training, not by repeating scarce source text inside the base pack.",
            "fineweb2_policy_core": "Keyword-filtered web policy/legal/politics auxiliary text; useful for coverage but not equivalent to official National Assembly/legal source data.",
        },
        "safety_filter_policy": {
            "drop_safety_patterns": args.drop_safety_patterns,
            "drop_mojibake_suspect": args.drop_mojibake_suspect,
            "dropped_patterns": ["replacement_char", "control_char", "email_pattern", "rrn_pattern"]
            + (["mojibake_suspect"] if args.drop_mojibake_suspect else []),
        },
        "repeated_tokens": 0,
        "repeated_token_ratio": 0.0,
        "counts": dict(counts),
        "group_records": dict(group_records),
        "source_records": dict(source_records),
        "tokens_by_source_group": dict(group_tokens),
        "domain_token_breakdown": {
            "domain_total_tokens": domain_total_tokens,
            "domain_total_ratio": domain_total_tokens / denominator,
            "fineweb2_policy_core_tokens": fineweb2_policy_tokens,
            "fineweb2_policy_core_ratio": fineweb2_policy_tokens / denominator,
            "official_primary_domain_tokens": official_primary_domain_tokens,
            "official_primary_domain_ratio": official_primary_domain_tokens / denominator,
            "official_primary_domain_groups": official_primary_domain_groups,
            "note": "FineWeb2 policy core is auxiliary keyword-filtered web text. Official primary domain ratio is reported separately to avoid overstating primary legal/parliament/election coverage.",
        },
        "tokens_by_source_name": dict(source_tokens),
        "tokens_by_language": {
            language: sum(tokens for group, tokens in group_tokens.items() if GROUPS[group]["language"] == language)
            for language in sorted({GROUPS[group]["language"] for group in group_tokens})
        },
        "actual_mix_ratio": {
            group: (tokens / counts["raw_tokens_after_dedup"] if counts["raw_tokens_after_dedup"] else 0.0)
            for group, tokens in group_tokens.items()
        },
        "groups": GROUPS,
        "source_input_paths": {key: sorted(value) for key, value in source_input_paths.items()},
        "group_counts": {key: dict(value) for key, value in group_counts.items()},
        "source_counts": {key: dict(value) for key, value in source_counts.items()},
        "estimate_only": args.estimate_only,
        "raw_tokens_after_dedup": counts["raw_tokens_after_dedup"],
        "packed_tokens": emitted_tokens,
        "dropped_tail_tokens": dropped_tail_tokens,
        "num_shards": len(shard_reports),
        "shards": shard_reports,
        "compat_single_pt": rel(compat_path) if compat_path else None,
        "compat_single_pt_sha256": sha256_file(compat_path) if compat_path else None,
        "sample_decode_path": rel(sample_path) if sample_path.exists() else None,
        "progress_log_path": rel(log_path) if log_path.exists() else None,
        "elapsed_seconds": round(time.time() - started_at, 3),
        "expected_host_ram_gib": 8 if not args.compat_single_pt else 16,
        "observed_peak_rss_gib": None,
        "disk_usage_gib": None,
        "validation_status": "created_not_yet_validated",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": rel(args.output_dir), "tokens": emitted_tokens, "raw_tokens_after_dedup": counts["raw_tokens_after_dedup"], "shards": len(shard_reports)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
