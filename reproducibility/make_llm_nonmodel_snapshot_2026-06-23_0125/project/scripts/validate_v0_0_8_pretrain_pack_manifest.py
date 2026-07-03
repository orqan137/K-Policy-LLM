#!/usr/bin/env python3
"""Validate a v0.0.8 pretraining pack manifest before training."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT = Path("/DATA/castle/projects/make_llm")
FORBIDDEN_PATH_PARTS = (
    "/sft/",
    "/preference/",
    "/rl_prompts/",
    "/eval/",
    "public_benchmarks",
    "mmlu",
)
EXPECTED_CORE_SPECIAL_IDS = {"pad": 0, "unk": 1, "bos": 2, "eos": 3}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_project_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT / path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--require-version", default="v0.0.8")
    parser.add_argument("--require-mode", default="official_korean_focused")
    parser.add_argument("--tokens-field", choices=["packed_tokens", "raw_tokens_after_dedup"], default="packed_tokens")
    parser.add_argument("--min-tokens", type=int, default=24_000_000_000)
    parser.add_argument("--max-english-ratio", type=float, default=0.12)
    parser.add_argument("--min-korean-ratio", type=float, default=0.85)
    parser.add_argument("--min-domain-ratio", type=float, default=0.08)
    parser.add_argument("--min-official-primary-domain-ratio-warn", type=float, default=0.02)
    parser.add_argument("--max-synthetic-ratio", type=float, default=0.05)
    parser.add_argument("--expected-tokenizer-vocab-size", type=int, default=None)
    parser.add_argument("--forbid-tokenizer-path-substring", action="append", default=[])
    parser.add_argument("--require-core-special-ids", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-tokenizer-sha256-file", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-no-sample-decodes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-safety-filters", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-policy-fields", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.expected_tokenizer_vocab_size is None and args.require_version == "v0.0.9":
        args.expected_tokenizer_vocab_size = 80_000
    if args.require_version == "v0.0.9":
        default_forbidden = ["phase1_1p2b_64k", "v0_0_8"]
        for item in default_forbidden:
            if item not in args.forbid_tokenizer_path_substring:
                args.forbid_tokenizer_path_substring.append(item)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    errors: list[str] = []
    warnings: list[str] = []

    if manifest.get("version") != args.require_version:
        errors.append(f"version_mismatch:{manifest.get('version')} != {args.require_version}")
    if manifest.get("mode") != args.require_mode:
        errors.append(f"mode_mismatch:{manifest.get('mode')} != {args.require_mode}")

    tokenizer_path_text = str(manifest.get("tokenizer_path") or "")
    tokenizer_path = resolve_project_path(tokenizer_path_text)
    tokenizer_vocab_size = manifest.get("tokenizer_vocab_size")
    tokenizer_sha256 = manifest.get("tokenizer_sha256")
    if not tokenizer_path_text:
        errors.append("missing_tokenizer_path")
    for substring in args.forbid_tokenizer_path_substring:
        if substring and substring in tokenizer_path_text:
            errors.append(f"forbidden_tokenizer_path_substring:{substring}:{tokenizer_path_text}")
    if args.expected_tokenizer_vocab_size is not None:
        if int(tokenizer_vocab_size or 0) != args.expected_tokenizer_vocab_size:
            errors.append(
                "tokenizer_vocab_size_mismatch:"
                f"{tokenizer_vocab_size} != {args.expected_tokenizer_vocab_size}"
            )
    if args.require_core_special_ids:
        special_ids = manifest.get("special_ids") or {}
        normalized_special_ids = {
            key: int(special_ids.get(key)) if special_ids.get(key) is not None else None
            for key in EXPECTED_CORE_SPECIAL_IDS
        }
        if normalized_special_ids != EXPECTED_CORE_SPECIAL_IDS:
            errors.append(
                "special_ids_mismatch:"
                f"{json.dumps(normalized_special_ids, ensure_ascii=False)} != "
                f"{json.dumps(EXPECTED_CORE_SPECIAL_IDS, ensure_ascii=False)}"
            )
    if args.require_tokenizer_sha256_file:
        if not tokenizer_sha256:
            errors.append("missing_tokenizer_sha256")
        elif tokenizer_path is None or not tokenizer_path.exists():
            errors.append(f"tokenizer_file_missing_for_sha256:{tokenizer_path_text}")
        else:
            actual_sha256 = sha256_file(tokenizer_path)
            if actual_sha256 != tokenizer_sha256:
                errors.append(f"tokenizer_sha256_mismatch:{actual_sha256} != {tokenizer_sha256}")

    token_value = int(manifest.get(args.tokens_field) or 0)
    if token_value < args.min_tokens:
        errors.append(f"{args.tokens_field}_below_min:{token_value} < {args.min_tokens}")

    total_for_ratio = int(manifest.get("raw_tokens_after_dedup") or token_value or 0)
    language_tokens = manifest.get("tokens_by_language") or {}
    english_tokens = int(language_tokens.get("en") or 0)
    korean_tokens = int(language_tokens.get("ko") or 0)
    english_ratio = english_tokens / total_for_ratio if total_for_ratio else 0.0
    korean_ratio = korean_tokens / total_for_ratio if total_for_ratio else 0.0
    if english_ratio > args.max_english_ratio:
        errors.append(f"english_ratio_above_cap:{english_ratio:.6f} > {args.max_english_ratio:.6f}")
    if korean_ratio < args.min_korean_ratio:
        errors.append(f"korean_ratio_below_min:{korean_ratio:.6f} < {args.min_korean_ratio:.6f}")

    safety = manifest.get("safety_filter_policy") or {}
    if args.require_safety_filters:
        if not safety.get("drop_safety_patterns"):
            errors.append("safety_filter_drop_safety_patterns_disabled")
        if not safety.get("drop_mojibake_suspect"):
            errors.append("safety_filter_drop_mojibake_suspect_disabled")

    if args.require_no_sample_decodes and manifest.get("sample_decode_path"):
        errors.append(f"sample_decode_path_present:{manifest.get('sample_decode_path')}")

    if int(manifest.get("repeated_tokens") or 0) != 0:
        errors.append(f"repeated_tokens_nonzero:{manifest.get('repeated_tokens')}")

    source_input_paths = manifest.get("source_input_paths") or {}
    forbidden_hits: list[str] = []
    for source_name, paths in source_input_paths.items():
        for path in paths:
            lowered = f"/{str(path).lower()}"
            if any(part in lowered for part in FORBIDDEN_PATH_PARTS):
                forbidden_hits.append(f"{source_name}:{path}")
    if forbidden_hits:
        errors.append("forbidden_pretrain_input_paths:" + "|".join(forbidden_hits[:20]))

    actual_mix = manifest.get("actual_mix_ratio") or {}
    domain_groups = [
        "ko_fineweb2_policy_core",
        "ko_legacy_law",
        "ko_legacy_assembly",
        "ko_legacy_parliament_minutes",
        "ko_legacy_assembly_summary",
        "ko_policy_rss",
        "ko_election_policy",
        "ko_added_expert",
        "ko_added_civil",
    ]
    domain_ratio = sum(float(actual_mix.get(group) or 0.0) for group in domain_groups)
    if domain_ratio < args.min_domain_ratio:
        errors.append(f"domain_ratio_below_min:{domain_ratio:.6f} < {args.min_domain_ratio:.6f}")
    domain_breakdown = manifest.get("domain_token_breakdown") or {}
    fineweb_policy_ratio = float(domain_breakdown.get("fineweb2_policy_core_ratio") or actual_mix.get("ko_fineweb2_policy_core") or 0.0)
    official_primary_domain_ratio = float(domain_breakdown.get("official_primary_domain_ratio") or 0.0)
    if official_primary_domain_ratio < args.min_official_primary_domain_ratio_warn:
        warnings.append(
            "official_primary_domain_ratio_low:"
            f"{official_primary_domain_ratio:.6f} < {args.min_official_primary_domain_ratio_warn:.6f}; "
            "report as source-volume limitation and rely on DAPT/post-training/eval for behavior."
        )

    synthetic_groups = ["ko_synthetic", "ko_maywell_pretrain"]
    synthetic_ratio = sum(float(actual_mix.get(group) or 0.0) for group in synthetic_groups)
    if synthetic_ratio > args.max_synthetic_ratio:
        errors.append(f"synthetic_or_weakly_reviewed_ratio_above_cap:{synthetic_ratio:.6f} > {args.max_synthetic_ratio:.6f}")

    if args.require_policy_fields:
        required_fields = [
            "pii_policy",
            "license_status",
            "eval_leakage_policy",
            "domain_strategy",
            "exact_dedup_policy",
            "near_duplicate_policy",
        ]
        for field in required_fields:
            if not manifest.get(field):
                errors.append(f"missing_manifest_policy_field:{field}")

    report = {
        "created_at_utc": utc_now(),
        "manifest": rel(args.manifest),
        "status": "pass" if not errors else "fail",
        "tokens_field": args.tokens_field,
        "token_value": token_value,
        "min_tokens": args.min_tokens,
        "tokenizer_path": tokenizer_path_text,
        "tokenizer_vocab_size": tokenizer_vocab_size,
        "expected_tokenizer_vocab_size": args.expected_tokenizer_vocab_size,
        "tokenizer_sha256": tokenizer_sha256,
        "english_tokens": english_tokens,
        "english_ratio": english_ratio,
        "max_english_ratio": args.max_english_ratio,
        "korean_tokens": korean_tokens,
        "korean_ratio": korean_ratio,
        "min_korean_ratio": args.min_korean_ratio,
        "domain_ratio": domain_ratio,
        "min_domain_ratio": args.min_domain_ratio,
        "fineweb2_policy_core_ratio": fineweb_policy_ratio,
        "official_primary_domain_ratio": official_primary_domain_ratio,
        "min_official_primary_domain_ratio_warn": args.min_official_primary_domain_ratio_warn,
        "synthetic_or_weakly_reviewed_ratio": synthetic_ratio,
        "max_synthetic_ratio": args.max_synthetic_ratio,
        "errors": errors,
        "warnings": warnings,
    }

    report_path = args.report_json or (args.manifest.parent / f"validation_{args.tokens_field}.json")
    write_report(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
