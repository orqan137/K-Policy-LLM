#!/usr/bin/env python3
"""Audit the v0.0.9 SentencePiece tokenizer before packing pretraining data."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT = Path("/DATA/castle/projects/make_llm")
EXPECTED_CORE_IDS = {"pad": 0, "unk": 1, "bos": 2, "eos": 3}
SPECIAL_TOKENS = [
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|context|>",
    "<|question|>",
    "<|answer|>",
    "<|evidence|>",
    "<|think|>",
    "<|final|>",
    "<|verify|>",
    "<|claim|>",
    "<|stance|>",
    "<|url|>",
    "<|email|>",
    "<|phone|>",
    "<|rrn|>",
    "<|address|>",
    "<|person|>",
    "<|org|>",
]
BYTE_PIECE_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
PROBES = [
    ("legal", "제1조의2 ① 국회는 법률안을 심의하고, 위원회는 검토보고서를 작성한다."),
    ("assembly", "제409회 국회 제3차 본회의에서 의안번호 2123456 법률안이 상정되었다."),
    ("policy", "더불어민주당과 국민의힘은 주거·복지·재정 정책에서 서로 다른 입장을 제시하였다."),
    ("election", "제22대 국회의원선거 공약 비교: 청년 주거 지원, 지역 균형 발전, 조세 정책."),
    ("numeric", "서울특별시 A구의 사전투표율은 34.56%, 본투표율은 62.10%이며 차이는 27.54%p이다."),
    ("table", "지역 | 선거인수 | 투표수 | 투표율\n서울 | 8,000,000 | 5,120,000 | 64.00%"),
    ("chat", "<|user|> 국회 회의록 근거로 쟁점을 요약해줘. <|assistant|> 근거가 있는 내용만 요약하겠습니다. <|end|>"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def read_model_vocab_size(path: Path | None) -> int | None:
    if path is None or not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("vocab_size:"):
            _, value = stripped.split(":", 1)
            return int(value.strip().replace("_", ""))
    return None


def load_sentencepiece_model_proto(path: Path) -> tuple[dict[str, Any], list[str]]:
    """Read trainer/normalizer details that the runtime processor hides."""
    errors: list[str] = []
    try:
        from sentencepiece import sentencepiece_model_pb2 as sp_pb2
    except Exception as exc:  # pragma: no cover - import shape differs by version
        return {}, [f"model_proto_import_failed:{exc}"]

    proto = sp_pb2.ModelProto()
    try:
        proto.ParseFromString(path.read_bytes())
    except Exception as exc:
        return {}, [f"model_proto_parse_failed:{exc}"]

    trainer = proto.trainer_spec
    normalizer = proto.normalizer_spec
    try:
        model_type = sp_pb2.TrainerSpec.ModelType.Name(trainer.model_type)
    except Exception:
        model_type = str(trainer.model_type)
    user_defined_symbols = list(trainer.user_defined_symbols)
    byte_pieces = [
        piece.piece
        for piece in proto.pieces
        if BYTE_PIECE_RE.fullmatch(piece.piece)
    ]
    piece_type_counts: dict[str, int] = defaultdict(int)
    for piece in proto.pieces:
        try:
            piece_type = sp_pb2.ModelProto.SentencePiece.Type.Name(piece.type)
        except Exception:
            piece_type = str(piece.type)
        piece_type_counts[piece_type] += 1
    report = {
        "model_type": model_type,
        "trainer_vocab_size": int(trainer.vocab_size),
        "byte_fallback": bool(trainer.byte_fallback),
        "character_coverage": float(trainer.character_coverage),
        "hard_vocab_limit": bool(trainer.hard_vocab_limit),
        "input_sentence_size": int(trainer.input_sentence_size),
        "normalization_rule_name": normalizer.name,
        "add_dummy_prefix": bool(normalizer.add_dummy_prefix),
        "remove_extra_whitespaces": bool(normalizer.remove_extra_whitespaces),
        "escape_whitespaces": bool(normalizer.escape_whitespaces),
        "user_defined_symbols": user_defined_symbols,
        "byte_piece_count": len(byte_pieces),
        "piece_type_counts": dict(piece_type_counts),
    }
    return report, errors


def encode_stats(sp: Any, text: str) -> dict[str, Any]:
    ids = sp.encode(text, out_type=int)
    pieces = sp.encode(text, out_type=str)
    byte_count = sum(1 for piece in pieces if piece.startswith("<0x") and piece.endswith(">"))
    unk_count = sum(1 for item in ids if item == sp.unk_id())
    decoded = sp.decode(ids)
    return {
        "chars": len(text),
        "tokens": len(ids),
        "chars_per_token": len(text) / len(ids) if ids else 0.0,
        "byte_fallback_pieces": byte_count,
        "byte_fallback_ratio": byte_count / len(ids) if ids else 0.0,
        "unk_pieces": unk_count,
        "unk_ratio": unk_count / len(ids) if ids else 0.0,
        "roundtrip_equal": decoded == text,
        "pieces_preview": pieces[:80],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--sample-jsonl", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--max-samples-per-group", type=int, default=20)
    parser.add_argument("--expected-vocab-size", type=int, default=80_000)
    parser.add_argument(
        "--model-config",
        type=Path,
        default=PROJECT / "configs/02_model/make_llm_1.2b_v0_0_9_80k.yaml",
    )
    parser.add_argument("--max-probe-byte-fallback-ratio", type=float, default=0.02)
    parser.add_argument("--max-group-byte-fallback-ratio", type=float, default=0.05)
    parser.add_argument("--expected-normalization-rule-name", default="identity")
    parser.add_argument("--expected-model-type", default="BPE")
    parser.add_argument("--expected-character-coverage", type=float, default=0.9995)
    parser.add_argument("--character-coverage-tolerance", type=float, default=1e-7)
    args = parser.parse_args()

    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise SystemExit("sentencepiece is not installed in the canonical environment") from exc

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    proto_report, proto_errors = load_sentencepiece_model_proto(args.tokenizer)
    group_counts: dict[str, int] = defaultdict(int)
    group_totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    group_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with args.sample_jsonl.open(encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            row = json.loads(line)
            group = str(row.get("group") or "unknown")
            if group_counts[group] >= args.max_samples_per_group:
                continue
            text = str(row.get("text") or "")
            stats = encode_stats(sp, text)
            group_counts[group] += 1
            for key in ("chars", "tokens", "byte_fallback_pieces", "unk_pieces"):
                group_totals[group][key] += float(stats[key])
            if len(group_examples[group]) < 3:
                group_examples[group].append(
                    {
                        "source_name": row.get("source_name"),
                        "record_id": row.get("record_id"),
                        "stats": {k: v for k, v in stats.items() if k != "pieces_preview"},
                        "pieces_preview": stats["pieces_preview"],
                    }
                )

    special_token_checks = {
        token: {
            "ids": sp.encode(token, out_type=int),
            "pieces": sp.encode(token, out_type=str),
            "atomic": len(sp.encode(token, out_type=int)) == 1,
        }
        for token in SPECIAL_TOKENS
    }
    probe_checks = {
        name: {
            "text": text,
            **encode_stats(sp, text),
        }
        for name, text in PROBES
    }
    group_summary = {}
    group_warnings: list[str] = []
    for group, totals in group_totals.items():
        tokens = totals.get("tokens", 0.0)
        byte_fallback_ratio = totals.get("byte_fallback_pieces", 0.0) / tokens if tokens else 0.0
        unk_ratio = totals.get("unk_pieces", 0.0) / tokens if tokens else 0.0
        group_summary[group] = {
            "samples": group_counts[group],
            "chars": int(totals.get("chars", 0.0)),
            "tokens": int(tokens),
            "chars_per_token": totals.get("chars", 0.0) / tokens if tokens else 0.0,
            "byte_fallback_ratio": byte_fallback_ratio,
            "unk_ratio": unk_ratio,
            "examples": group_examples[group],
        }
        if byte_fallback_ratio > args.max_group_byte_fallback_ratio:
            group_warnings.append(
                f"group_byte_fallback_high:{group}:{byte_fallback_ratio:.6f} > "
                f"{args.max_group_byte_fallback_ratio:.6f}"
            )
        if unk_ratio > 0:
            group_warnings.append(f"group_unk_nonzero:{group}:{unk_ratio:.6f}")

    errors: list[str] = []
    warnings: list[str] = []
    errors.extend(proto_errors)
    if sp.get_piece_size() != args.expected_vocab_size:
        errors.append(f"vocab_size_mismatch:{sp.get_piece_size()} != {args.expected_vocab_size}")
    if proto_report:
        if proto_report["model_type"] != args.expected_model_type:
            errors.append(f"model_type_mismatch:{proto_report['model_type']} != {args.expected_model_type}")
        if proto_report["trainer_vocab_size"] != args.expected_vocab_size:
            errors.append(
                f"trainer_vocab_size_mismatch:{proto_report['trainer_vocab_size']} != {args.expected_vocab_size}"
            )
        if not proto_report["byte_fallback"]:
            errors.append("byte_fallback_disabled")
        if proto_report["byte_piece_count"] != 256:
            errors.append(f"byte_piece_count_mismatch:{proto_report['byte_piece_count']} != 256")
        if proto_report["normalization_rule_name"] != args.expected_normalization_rule_name:
            errors.append(
                "normalization_rule_name_mismatch:"
                f"{proto_report['normalization_rule_name']} != {args.expected_normalization_rule_name}"
            )
        if proto_report["add_dummy_prefix"]:
            errors.append("add_dummy_prefix_enabled")
        if proto_report["hard_vocab_limit"]:
            errors.append("hard_vocab_limit_enabled")
        if abs(proto_report["character_coverage"] - args.expected_character_coverage) > args.character_coverage_tolerance:
            errors.append(
                "character_coverage_mismatch:"
                f"{proto_report['character_coverage']} != {args.expected_character_coverage}"
            )
        user_symbols = set(proto_report["user_defined_symbols"])
        expected_symbols = set(SPECIAL_TOKENS)
        missing_symbols = sorted(expected_symbols - user_symbols)
        extra_symbols = sorted(user_symbols - expected_symbols)
        if missing_symbols:
            errors.append("user_defined_symbols_missing:" + ",".join(missing_symbols))
        if extra_symbols:
            errors.append("user_defined_symbols_extra:" + ",".join(extra_symbols))
    model_vocab_size = read_model_vocab_size(args.model_config)
    if model_vocab_size is None:
        errors.append(f"model_config_vocab_missing:{args.model_config}")
    elif model_vocab_size != sp.get_piece_size():
        errors.append(f"model_config_vocab_mismatch:{model_vocab_size} != {sp.get_piece_size()}")
    core_id_checks = {
        "pad": sp.pad_id(),
        "unk": sp.unk_id(),
        "bos": sp.bos_id(),
        "eos": sp.eos_id(),
    }
    for key, expected in EXPECTED_CORE_IDS.items():
        actual = core_id_checks.get(key)
        if actual != expected:
            errors.append(f"core_id_mismatch:{key}:{actual} != {expected}")
    non_atomic = [token for token, info in special_token_checks.items() if not info["atomic"]]
    if non_atomic:
        errors.append("special_tokens_not_atomic:" + ",".join(non_atomic))
    probe_unk = {name: info["unk_ratio"] for name, info in probe_checks.items() if info["unk_ratio"] > 0}
    if probe_unk:
        errors.append("probe_unk_nonzero:" + json.dumps(probe_unk, ensure_ascii=False))
    probe_byte = {
        name: info["byte_fallback_ratio"]
        for name, info in probe_checks.items()
        if info["byte_fallback_ratio"] > args.max_probe_byte_fallback_ratio
    }
    if probe_byte:
        errors.append("probe_byte_fallback_high:" + json.dumps(probe_byte, ensure_ascii=False))
    roundtrip_mismatch = [name for name, info in probe_checks.items() if not info["roundtrip_equal"]]
    if roundtrip_mismatch:
        warnings.append("probe_roundtrip_mismatch:" + ",".join(roundtrip_mismatch))
    warnings.extend(group_warnings)

    report = {
        "created_at_utc": utc_now(),
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "warnings": warnings,
        "tokenizer": rel(args.tokenizer),
        "sample_jsonl": rel(args.sample_jsonl),
        "model_config": rel(args.model_config) if args.model_config else None,
        "vocab_size": sp.get_piece_size(),
        "expected_vocab_size": args.expected_vocab_size,
        "model_config_vocab_size": model_vocab_size,
        "sentencepiece_model_proto": proto_report,
        "core_id_checks": core_id_checks,
        "expected_core_ids": EXPECTED_CORE_IDS,
        "max_probe_byte_fallback_ratio": args.max_probe_byte_fallback_ratio,
        "max_group_byte_fallback_ratio": args.max_group_byte_fallback_ratio,
        "special_token_checks": special_token_checks,
        "probe_checks": probe_checks,
        "group_summary": group_summary,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_path = args.output_md
    if md_path:
        lines = [
            "# v0.0.9 Tokenizer Audit",
            "",
            f"- status: {report['status']}",
            f"- tokenizer: `{report['tokenizer']}`",
            f"- vocab_size: {report['vocab_size']}",
            "",
            "## Group Summary",
            "",
            "| group | samples | chars_per_token | byte_fallback_ratio | unk_ratio |",
            "|---|---:|---:|---:|---:|",
        ]
        for group, item in sorted(group_summary.items()):
            lines.append(
                f"| {group} | {item['samples']} | {item['chars_per_token']:.4f} | "
                f"{item['byte_fallback_ratio']:.6f} | {item['unk_ratio']:.6f} |"
            )
        lines.extend(
            [
                "",
                "## Errors",
                "",
                json.dumps(errors, ensure_ascii=False, indent=2),
                "",
                "## Warnings",
                "",
                json.dumps(warnings, ensure_ascii=False, indent=2),
            ]
        )
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "status": report["status"],
                "errors": errors,
                "warnings": warnings,
                "vocab_size": sp.get_piece_size(),
            },
            ensure_ascii=False,
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
