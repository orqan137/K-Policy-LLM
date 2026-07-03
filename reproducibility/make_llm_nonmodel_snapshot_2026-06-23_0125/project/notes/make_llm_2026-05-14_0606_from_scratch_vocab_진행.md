# make_llm from scratch vocab 진행

Date: 2026-05-14 06:06 UTC
Project: `/DATA/castle/projects/make_llm`

## Current State

- 023 raw archives are now extracted under `data/01_extracted/023`.
- 022, 023, 030 are all on the same raw pipeline structure.
- Added `scripts/build_stage02_text.py` for `01_extracted -> 02_clean` text JSONL.
- Added `scripts/train_tokenizer.py` for SentencePiece BPE vocab training.

## Recommended Order

1. Build full normalized text:

```bash
/DATA/castle/envs/make_llm/.venv/bin/python scripts/build_stage02_text.py --tokenizer-text
```

2. Sync/install dependencies if `sentencepiece` is missing:

```bash
bash scripts/sync_env.sh
```

3. Train tokenizer:

```bash
/DATA/castle/envs/make_llm/.venv/bin/python scripts/train_tokenizer.py
```

4. Inspect tokenizer quality before pretraining:

- legal/political Korean terms
- National Assembly names and committee names
- byte fallback frequency
- average chars/token or bytes/token
- sample encode/decode roundtrip

5. Build packed pretrain dataset under `data/05_datasets/pretrain/`.
6. Run tiny pretrain smoke before any pilot run.

## Initial Choice

Use SentencePiece BPE 64k with byte fallback:

- `vocab_size`: 64000
- `character_coverage`: 0.9995
- `byte_fallback`: true
- special ids: pad=0, unk=1, bos=2, eos=3

