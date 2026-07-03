#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"

STAMP="${STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v0_0_9_posttrain_targeted_opendataloader_improvement_2026-06-15_0130}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT}/data/05_datasets/cpt/v0_0_9_targeted_clean_cpt_80k_${STAMP}}"
SEQ_LEN="${SEQ_LEN:-2048}"
OPENDATALOADER_REPEAT="${OPENDATALOADER_REPEAT:-1}"
SYNTHETIC_REPEAT="${SYNTHETIC_REPEAT:-2}"
RAW_CLEAN_REPEAT="${RAW_CLEAN_REPEAT:-3}"

LAWBOOK_DIR="${OUTPUT_DIR}/lawbook_${SEQ_LEN}"
OPENDATALOADER_DIR="${OUTPUT_DIR}/policy_opendataloader_clean_${SEQ_LEN}"
SYNTHETIC_DIR="${OUTPUT_DIR}/policy_synthetic_${SEQ_LEN}"
RAW_CLEAN_DIR="${OUTPUT_DIR}/policy_raw_clean_${SEQ_LEN}"
LAW_ODL_DIR="${OUTPUT_DIR}/combined_lawbook_opendataloader_${SEQ_LEN}_shuffle"
LAW_ODL_SYNTH_DIR="${OUTPUT_DIR}/combined_lawbook_opendataloader_policy_synthetic_${SEQ_LEN}_shuffle"
COMBINED_DIR="${OUTPUT_DIR}/combined_${SEQ_LEN}_shuffle"

cd "${PROJECT}"

for path in \
  "${PYTHON}" \
  "${TOKENIZER}" \
  "${POSTTRAIN_PACK}/cpt_lawbook/train.jsonl" \
  "${POSTTRAIN_PACK}/cpt_policy_opendataloader_clean/train.jsonl" \
  "${POSTTRAIN_PACK}/cpt_policy_synthetic/train.jsonl" \
  "${POSTTRAIN_PACK}/cpt_policy_raw_clean/train.jsonl"; do
  if [ ! -e "${path}" ]; then
    echo "missing required path: ${path}" >&2
    exit 1
  fi
done

if [ -e "${OUTPUT_DIR}" ]; then
  echo "refusing to reuse output dir: ${OUTPUT_DIR}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

"${PYTHON}" -u scripts/pack_pretrain_dataset.py \
  --input-jsonl "${POSTTRAIN_PACK}/cpt_lawbook/train.jsonl" \
  --tokenizer "${TOKENIZER}" \
  --output-dir "${LAWBOOK_DIR}" \
  --seq-len "${SEQ_LEN}"

"${PYTHON}" -u scripts/pack_pretrain_dataset.py \
  --input-jsonl "${POSTTRAIN_PACK}/cpt_policy_opendataloader_clean/train.jsonl" \
  --tokenizer "${TOKENIZER}" \
  --output-dir "${OPENDATALOADER_DIR}" \
  --seq-len "${SEQ_LEN}"

"${PYTHON}" -u scripts/pack_pretrain_dataset.py \
  --input-jsonl "${POSTTRAIN_PACK}/cpt_policy_synthetic/train.jsonl" \
  --tokenizer "${TOKENIZER}" \
  --output-dir "${SYNTHETIC_DIR}" \
  --seq-len "${SEQ_LEN}"

"${PYTHON}" -u scripts/pack_pretrain_dataset.py \
  --input-jsonl "${POSTTRAIN_PACK}/cpt_policy_raw_clean/train.jsonl" \
  --tokenizer "${TOKENIZER}" \
  --output-dir "${RAW_CLEAN_DIR}" \
  --seq-len "${SEQ_LEN}"

"${PYTHON}" -u scripts/append_packed_pretrain_dataset.py \
  --base-dataset "${LAWBOOK_DIR}" \
  --extra-dataset "${OPENDATALOADER_DIR}" \
  --output-dir "${LAW_ODL_DIR}" \
  --extra-repeat "${OPENDATALOADER_REPEAT}" \
  --shuffle-blocks \
  --seed 41

"${PYTHON}" -u scripts/append_packed_pretrain_dataset.py \
  --base-dataset "${LAW_ODL_DIR}" \
  --extra-dataset "${SYNTHETIC_DIR}" \
  --output-dir "${LAW_ODL_SYNTH_DIR}" \
  --extra-repeat "${SYNTHETIC_REPEAT}" \
  --shuffle-blocks \
  --seed 42

"${PYTHON}" -u scripts/append_packed_pretrain_dataset.py \
  --base-dataset "${LAW_ODL_SYNTH_DIR}" \
  --extra-dataset "${RAW_CLEAN_DIR}" \
  --output-dir "${COMBINED_DIR}" \
  --extra-repeat "${RAW_CLEAN_REPEAT}" \
  --shuffle-blocks \
  --seed 43

"${PYTHON}" - <<'PY' "${OUTPUT_DIR}" "${POSTTRAIN_PACK}" "${TOKENIZER}" "${COMBINED_DIR}" "${OPENDATALOADER_REPEAT}" "${SYNTHETIC_REPEAT}" "${RAW_CLEAN_REPEAT}"
import json
import sys
from pathlib import Path

output_dir = Path(sys.argv[1])
posttrain_pack = Path(sys.argv[2])
tokenizer = Path(sys.argv[3])
combined_dir = Path(sys.argv[4])
opendataloader_repeat = int(sys.argv[5])
synthetic_repeat = int(sys.argv[6])
raw_clean_repeat = int(sys.argv[7])
manifest = json.loads((combined_dir / "manifest.json").read_text(encoding="utf-8"))
summary = {
    "output_dir": str(output_dir),
    "posttrain_pack": str(posttrain_pack),
    "tokenizer": str(tokenizer),
    "combined_dataset": str(combined_dir),
    "combined_blocks": manifest.get("blocks"),
    "combined_tokens": manifest.get("tokens"),
    "seq_len": manifest.get("seq_len"),
    "opendataloader_repeat": opendataloader_repeat,
    "synthetic_repeat": synthetic_repeat,
    "raw_clean_repeat": raw_clean_repeat,
    "policy": {
        "included": [
            "cpt_lawbook",
            "cpt_policy_opendataloader_clean",
            "cpt_policy_synthetic",
            "cpt_policy_raw_clean"
        ],
        "excluded": ["noisy_dapt"],
        "purpose": "v0.0.9 clean CPT before targeted SFT/DPO; GRPO numeric remains a table/numeric probe.",
        "synthetic_rows_are_not_factual_sources": True
    },
}
(output_dir / "BUILD_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
