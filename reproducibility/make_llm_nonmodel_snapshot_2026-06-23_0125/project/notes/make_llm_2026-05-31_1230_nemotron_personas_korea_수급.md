# make_llm 2026-05-31 12:30 UTC Nemotron Personas Korea 수급

## Goal

Bring raw Hugging Face dataset `nvidia/Nemotron-Personas-Korea` into the workspace for later make_llm data audit and preprocessing.

## Source Metadata

- repo_id: `nvidia/Nemotron-Personas-Korea`
- repo_type: `dataset`
- revision: `main`
- resolved sha before download: `d0a9272116a2ebf139b964ca72b8b8f604616689`
- last_modified: `2026-04-23T07:42:48+00:00`
- private: `false`
- gated: `false`
- license tag: `cc-by-4.0`
- language tag: `ko`
- format tags: `parquet`, `optimized-parquet`
- size from Hugging Face sibling metadata: `1,984,405,985` bytes

## Paths

- target raw snapshot:
  - `/DATA/castle/common/datasets/nvidia_nemotron_personas_korea/raw_snapshot`
- Hugging Face cache:
  - `/DATA/castle/common/cache/huggingface`
- download log:
  - `/DATA/castle/projects/make_llm/results/00_data_ingest/logs/nemotron_personas_korea_snapshot_2026-05-31_1230.log`

## Safety Checks

- `MemAvailable` before download: about `184 GiB`
- disk available under `/DATA`: about `7.4 TiB`
- expected_host_ram_gib: `< 4`
- min_mem_available_gib: `64`
- overlap_assessment:
  - safe to run alongside current GPU training because this is a CPU/network snapshot download and does not use CUDA.
  - use Hugging Face `max_workers=1` through the workspace helper.

## Planned Command

```bash
HF_HOME=/DATA/castle/common/cache/huggingface \
/DATA/castle/envs/make_llm/.venv/bin/python - <<'PY'
from common.datasets.hf_snapshot_download import workspace_snapshot_download

workspace_snapshot_download(
    repo_id="nvidia/Nemotron-Personas-Korea",
    repo_type="dataset",
    revision="main",
    local_dir="/DATA/castle/common/datasets/nvidia_nemotron_personas_korea/raw_snapshot",
    max_workers=1,
)
PY
```

## Current Status

Downloaded and validated.

## Completion

- completed_at_utc: `2026-05-31T12:35Z`
- local snapshot size: `1.9G`
- downloaded file count:
  - snapshot files: `23` local files including `.cache/huggingface/.gitignore`
  - data shards: `9` parquet files
  - README: `1`
  - images and metadata files: present
- checksums:
  - `/DATA/castle/common/datasets/nvidia_nemotron_personas_korea/checksums.sha256`
- file manifest:
  - `/DATA/castle/common/datasets/nvidia_nemotron_personas_korea/files.tsv`

## Validation

- parquet shards:
  - `data/train-00000-of-00009.parquet` through `data/train-00008-of-00009.parquet`
- total rows from parquet metadata:
  - `1,000,000`
- row groups:
  - `45`
- columns:
  - `26`
- schema consistency:
  - all 9 parquet shards have the same schema.
- first-row read:
  - succeeded.
- README states:
  - `1M records`
  - `7M persona descriptions`
  - `2.0 GB`
  - `CC BY 4.0`
  - synthetic Korean persona dataset aligned to Korean demographic/geographic distributions.

## Schema

Columns:

- `uuid`
- `professional_persona`
- `sports_persona`
- `arts_persona`
- `travel_persona`
- `culinary_persona`
- `family_persona`
- `persona`
- `cultural_background`
- `skills_and_expertise`
- `skills_and_expertise_list`
- `hobbies_and_interests`
- `hobbies_and_interests_list`
- `career_goals_and_ambitions`
- `sex`
- `age`
- `marital_status`
- `military_status`
- `family_type`
- `housing_type`
- `education_level`
- `bachelors_field`
- `occupation`
- `district`
- `province`
- `country`

## Next Processing Gate

Do not mix this into an official pretrain dataset blindly.

Recommended next step:

1. Run a license and citation note for `CC BY 4.0` attribution.
2. Audit synthetic style, repetition, unsafe demographic stereotypes, and privacy-like memorization risk.
3. Build a text extraction recipe that separates:
   - persona prose fields for pretraining.
   - structured demographic fields for metadata or controlled balancing.
   - UUID excluded from model text.
4. Estimate tokenizer tokens with the active make_llm tokenizer before deciding blend ratio.
5. For official make_llm use, create a new data version rather than mutating current v0.0.6.
