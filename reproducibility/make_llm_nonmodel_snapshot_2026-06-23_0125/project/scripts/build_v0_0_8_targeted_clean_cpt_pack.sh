#!/usr/bin/env bash
set -euo pipefail

PROJECT="/DATA/castle/projects/make_llm"
PYTHON="/DATA/castle/envs/make_llm/.venv/bin/python"

STAMP="${STAMP:-$(date -u +%Y-%m-%d_%H%M%S)}"
POSTTRAIN_PACK="${POSTTRAIN_PACK:-${PROJECT}/data/05_datasets/posttrain/v0_0_8_adapted_targeted_posttrain_64k_2026-06-15_010611}"
TOKENIZER="${TOKENIZER:-${PROJECT}/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT}/data/05_datasets/cpt/v0_0_8_step190464_targeted_clean_cpt_64k_${STAMP}}"
SEQ_LEN="${SEQ_LEN:-2048}"
SYNTHETIC_REPEAT="${SYNTHETIC_REPEAT:-2}"
RAW_CLEAN_REPEAT="${RAW_CLEAN_REPEAT:-3}"

LAWBOOK_DIR="${OUTPUT_DIR}/lawbook_${SEQ_LEN}"
SYNTHETIC_DIR="${OUTPUT_DIR}/policy_synthetic_${SEQ_LEN}"
RAW_CLEAN_DIR="${OUTPUT_DIR}/policy_raw_clean_${SEQ_LEN}"
LAW_SYNTH_DIR="${OUTPUT_DIR}/combined_lawbook_policy_synthetic_${SEQ_LEN}_shuffle"
COMBINED_DIR="${OUTPUT_DIR}/combined_${SEQ_LEN}_shuffle"

cd "${PROJECT}"

for path in \
  "${PYTHON}" \
  "${TOKENIZER}" \
  "${POSTTRAIN_PACK}/cpt_lawbook/train.jsonl" \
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
  --extra-dataset "${SYNTHETIC_DIR}" \
  --output-dir "${LAW_SYNTH_DIR}" \
  --extra-repeat "${SYNTHETIC_REPEAT}" \
  --shuffle-blocks \
  --seed 42

"${PYTHON}" -u scripts/append_packed_pretrain_dataset.py \
  --base-dataset "${LAW_SYNTH_DIR}" \
  --extra-dataset "${RAW_CLEAN_DIR}" \
  --output-dir "${COMBINED_DIR}" \
  --extra-repeat "${RAW_CLEAN_REPEAT}" \
  --shuffle-blocks \
  --seed 43

"${PYTHON}" - <<'PY' "${OUTPUT_DIR}" "${POSTTRAIN_PACK}" "${TOKENIZER}" "${COMBINED_DIR}"
import json
import sys
from pathlib import Path

output_dir = Path(sys.argv[1])
posttrain_pack = Path(sys.argv[2])
tokenizer = Path(sys.argv[3])
combined_dir = Path(sys.argv[4])
manifest = json.loads((combined_dir / "manifest.json").read_text(encoding="utf-8"))
summary = {
    "output_dir": str(output_dir),
    "posttrain_pack": str(posttrain_pack),
    "tokenizer": str(tokenizer),
    "combined_dataset": str(combined_dir),
    "combined_blocks": manifest.get("blocks"),
    "combined_tokens": manifest.get("tokens"),
    "seq_len": manifest.get("seq_len"),
    "synthetic_repeat": manifest.get("base_manifest", {}).get("extra_repeat"),
    "raw_clean_repeat": manifest.get("extra_repeat"),
    "policy": {
        "included": ["cpt_lawbook", "cpt_policy_synthetic", "cpt_policy_raw_clean"],
        "excluded": ["noisy_dapt"],
        "purpose": "v0.0.8 rehearsal clean CPT before targeted SFT/DPO",
    },
}
(output_dir / "BUILD_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
