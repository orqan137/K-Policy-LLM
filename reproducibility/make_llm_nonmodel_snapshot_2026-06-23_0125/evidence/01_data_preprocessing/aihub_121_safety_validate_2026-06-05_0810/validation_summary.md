# AI Hub 121 Safety Validation

- created_at_utc: `2026-06-05T08:51:15Z`
- staged_dir: `data/02_clean/korean_llm_121/full_2026-06-01_english_included`
- status: `fail`
- blocking_issues: `['pretrain/train.jsonl: records_with_email_pattern=36', 'pretrain/train.jsonl: records_with_rrn_pattern=32', 'pretrain/val.jsonl: records_with_email_pattern=2', 'pretrain/val.jsonl: records_with_rrn_pattern=19', 'pretrain_external/train.jsonl: records_with_email_pattern=50306', 'pretrain_external/train.jsonl: records_with_rrn_pattern=480', 'pretrain_external/val.jsonl: records_with_email_pattern=513', 'pretrain_external/val.jsonl: records_with_rrn_pattern=11']`

Raw text samples were not written to this report.

| file | records | email | phone | rrn | metadata_pii | replacement | control | mojibake |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pretrain/train.jsonl | 2934412 | 36 | 1812 | 32 | 0 | 0 | 0 | 3980 |
| pretrain/val.jsonl | 338664 | 2 | 233 | 19 | 0 | 0 | 0 | 436 |
| pretrain_external/train.jsonl | 2989864 | 50306 | 673 | 480 | 0 | 0 | 0 | 218162 |
| pretrain_external/val.jsonl | 30338 | 513 | 4 | 11 | 0 | 0 | 0 | 2167 |
| sft/train.jsonl | 10580 | 0 | 0 | 0 | 0 | 0 | 0 | 31 |
| sft/val.jsonl | 1322 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| preference/train.jsonl | 26402 | 0 | 1 | 0 | 0 | 0 | 0 | 117 |
| preference/val.jsonl | 3300 | 0 | 1 | 0 | 0 | 0 | 0 | 10 |
| rl_prompts/train.jsonl | 25443 | 0 | 1 | 0 | 0 | 0 | 0 | 2 |
| rl_prompts/val.jsonl | 3180 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
