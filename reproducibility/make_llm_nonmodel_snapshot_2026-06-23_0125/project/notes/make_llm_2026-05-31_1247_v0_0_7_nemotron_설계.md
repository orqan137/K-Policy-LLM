# make_llm 2026-05-31 12:47 UTC v0.0.7 Nemotron 설계

## Context

User proposed `v0.0.7` around the `1B` parameter scale and asked whether `nvidia/Nemotron-Personas-Korea` should be used for pretraining or post-training.

Raw dataset already exists at:

- `/DATA/castle/common/datasets/nvidia_nemotron_personas_korea/raw_snapshot`

## Subagent Review Summary

Three read-only reviews were used:

1. Data auditor
2. Pretraining strategist
3. Post-training/SFT/RL strategist

Consensus:

- Nemotron-Personas-Korea is useful, but not as a primary general corpus.
- It is synthetic persona/profile data, not instruction-response or preference data.
- Raw data should not be used directly for SFT, DPO, PPO, or GRPO.
- For `v0.0.7`, the safest immediate use is capped pretrain augmentation.
- Any SFT/RL use must be derived from the personas and separately audited.

## Local Token Sampling

Tokenizer:

- `/DATA/castle/projects/make_llm/data/04_tokenizer/phase1_1p2b_64k_2026-05-18_010140/tokenizer.model`

Sample:

- `18,000` rows
- `2,000` rows from each of the 9 parquet shards

Estimated token totals over `1,000,000` rows:

| field set | mean tokens / row | p50 | p95 | estimated total tokens |
|---|---:|---:|---:|---:|
| 7 persona prose fields | 386.1 | 397 | 474 | 386M |
| 7 persona + 4 prose attributes | 580.5 | 588 | 690 | 581M |
| prose + 2 list fields | 656.5 | 663 | 770 | 657M |
| all non-uuid fields with labels | 927.2 | 934 | 1041 | 927M |

Important interpretation:

- README says `1.7B tokens` and `1B persona tokens`, but with the active make_llm tokenizer and recommended field selection, usable pretrain text is closer to `386M-657M`.
- Using all non-uuid fields with labels would approach `927M`, but that is not recommended because structured demographics become repeated key-value training text.

## Recommended v0.0.7 Data Use

### Pretraining

Use Nemotron as a capped synthetic augmentation source.

Recommended official candidate:

- model: around `1B` scratch
- data: clean base corpus centered
- Nemotron ratio: `25-30%` of training tokens
- upper bound for official candidate: `40%`
- avoid: `60%+` synthetic ratio unless explicitly labeled as `synthetic-heavy ablation`

Reason:

- The current clean base is too small for a 1B model by normal standards.
- Nemotron helps Korean everyday style, region, occupation, age, family, hobby, and life-context language.
- But too much will bias the model toward fake biography/profile generation, e.g. repeated `OO 씨는...` patterns.

### Pretrain Field Selection

Recommended text fields:

- `professional_persona`
- `sports_persona`
- `arts_persona`
- `travel_persona`
- `culinary_persona`
- `family_persona`
- `persona`
- `cultural_background`
- `skills_and_expertise`
- `hobbies_and_interests`
- `career_goals_and_ambitions`

Optional and limited:

- `skills_and_expertise_list`
- `hobbies_and_interests_list`

Exclude from model text:

- `uuid`
- raw column names
- Python list representation
- demographic key-value fields such as `sex`, `age`, `district`, `province`, `occupation`

Use structured fields only for balancing, audit, and split metadata.

### Post-Training

Raw direct use:

- SFT: no
- DPO/IPO: no
- PPO: no
- GRPO: not directly

Potential derived uses:

- persona-conditioned SFT
- persona consistency preference pairs
- rule-verifiable GRPO tasks:
  - JSON profile reconstruction
  - contradiction detection
  - field-consistency QA
  - safe anonymization or non-identification compliance

These derived datasets require a separate train/val/test split by `uuid` or row id so that personas do not leak across pretrain/SFT/eval.

## Required Audits Before v0.0.7 Launch

1. CC BY 4.0 attribution manifest:
   - dataset name
   - `NVIDIA Corporation`
   - Hugging Face URL
   - revision sha `d0a9272116a2ebf139b964ca72b8b8f604616689`
   - local modifications
2. Full-row regex scan:
   - email
   - phone
   - resident-number-like patterns
   - URL and address-like strings
3. Near-duplicate and prefix/style repetition audit.
4. Stereotype audit by:
   - sex
   - age
   - occupation
   - province/district
   - education level
5. `uuid`/row-level split before any derived SFT/eval generation.
6. Generation audit after first checkpoint:
   - fake biography overproduction
   - repeated `OO 씨는...` style
   - demographic stereotype amplification
   - public benchmark and Korean benchmark movement

## Decision

Recommended plan:

`v0.0.7 = 1B-ish scratch + clean base centered + Nemotron prose capped at 25-30% + no raw SFT/RL + derived post-training only after separate audit`.

Do not mutate current `v0.0.6`. Build a new dataset lineage and config under `v0.0.7`.
