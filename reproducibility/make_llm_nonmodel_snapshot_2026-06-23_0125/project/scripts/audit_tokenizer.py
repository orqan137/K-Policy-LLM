#!/usr/bin/env python3
"""Audit a SentencePiece tokenizer on exported corpus samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_TOKENIZER = PROJECT / "data/04_tokenizer/test_v1/tokenizer.model"
DEFAULT_SAMPLE = PROJECT / "data/02_clean/pretrain_text/test_v1/train.jsonl"
DEFAULT_OUTPUT = PROJECT / "results/00_data_audit/tokenizer_test_v1/audit.json"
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
NORMALIZATION_PROBES = [
    "제1조의2 ① 국회는 법률안을 심의한다.",
    "㈜한국정책연구원과 ㉠ 항목을 검토했다.",
    "의안번호 2123456, 제409회 제3차 본회의, 2024. 4. 10.",
    "더불어민주당 국민의힘 조국혁신당 법제사법위원회",
]


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--sample-jsonl", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-docs", type=int, default=200)
    args = parser.parse_args()

    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise SystemExit("sentencepiece is not installed. Run scripts/sync_env.sh first.") from exc

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    total_pieces = 0
    byte_pieces = 0
    unk_pieces = 0
    docs = 0
    with args.sample_jsonl.open(encoding="utf-8") as fp:
        for line in fp:
            if docs >= args.max_docs:
                break
            text = json.loads(line).get("text") or ""
            pieces = sp.encode(text, out_type=str)
            total_pieces += len(pieces)
            byte_pieces += sum(1 for piece in pieces if piece.startswith("<0x") and piece.endswith(">"))
            unk_pieces += sum(1 for piece in sp.encode(text, out_type=int) if piece == sp.unk_id())
            docs += 1

    special_token_checks = {
        token: {
            "pieces": sp.encode(token, out_type=str),
            "ids": sp.encode(token, out_type=int),
            "atomic": len(sp.encode(token, out_type=int)) == 1,
        }
        for token in SPECIAL_TOKENS
    }
    normalization_checks = {
        text: {
            "pieces": sp.encode(text, out_type=str),
            "decoded": sp.decode(sp.encode(text, out_type=int)),
            "roundtrip_equal": sp.decode(sp.encode(text, out_type=int)) == text,
        }
        for text in NORMALIZATION_PROBES
    }
    report = {
        "tokenizer": rel(args.tokenizer),
        "sample_jsonl": rel(args.sample_jsonl),
        "vocab_size": sp.get_piece_size(),
        "docs": docs,
        "total_pieces": total_pieces,
        "byte_fallback_pieces": byte_pieces,
        "byte_fallback_ratio": byte_pieces / total_pieces if total_pieces else 0.0,
        "unk_pieces": unk_pieces,
        "unk_ratio": unk_pieces / total_pieces if total_pieces else 0.0,
        "special_token_checks": special_token_checks,
        "normalization_checks": normalization_checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
