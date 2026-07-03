# v0.0.9 Tokenizer Audit

- status: fail
- tokenizer: `data/04_tokenizer/v0_0_9_80k_15shard_official_2026-06-08_092211/tokenizer.model`
- vocab_size: 80000

## Group Summary

| group | samples | chars_per_token | byte_fallback_ratio | unk_ratio |
|---|---:|---:|---:|---:|
| en_external | 20 | 4.2673 | 0.014245 | 0.000000 |
| ko_029_books | 20 | 2.7976 | 0.000000 | 0.000000 |
| ko_121 | 20 | 2.6129 | 0.007525 | 0.000000 |
| ko_added_civil | 20 | 2.4171 | 0.059694 | 0.000000 |
| ko_added_expert | 20 | 2.6900 | 0.028415 | 0.000000 |
| ko_added_topic_dialog | 20 | 2.4047 | 0.082340 | 0.000000 |
| ko_added_xlsx_dialog | 20 | 2.0494 | 0.107968 | 0.000000 |
| ko_election_policy | 20 | 2.4280 | 0.048535 | 0.000000 |
| ko_fineweb2_general | 20 | 2.4105 | 0.055580 | 0.000000 |
| ko_fineweb2_policy_core | 20 | 2.5365 | 0.034108 | 0.000000 |
| ko_legacy_assembly | 20 | 2.9736 | 0.000000 | 0.000000 |
| ko_legacy_assembly_summary | 20 | 2.6761 | 0.048639 | 0.000000 |
| ko_legacy_law | 20 | 2.6945 | 0.023590 | 0.000000 |
| ko_legacy_news | 20 | 2.6016 | 0.023782 | 0.000000 |
| ko_legacy_parliament_minutes | 20 | 2.6617 | 0.046345 | 0.000000 |
| ko_legacy_web | 20 | 2.6868 | 0.006031 | 0.000000 |
| ko_maywell_pretrain | 20 | 2.7631 | 0.063796 | 0.000000 |
| ko_policy_rss | 20 | 2.5897 | 0.045397 | 0.000000 |
| ko_rag | 20 | 2.8137 | 0.054516 | 0.000000 |
| ko_synthetic | 20 | 2.9947 | 0.041034 | 0.000000 |

## Errors

[
  "probe_byte_fallback_high:{\"table\": 0.045454545454545456}"
]

## Warnings

[
  "group_byte_fallback_high:ko_rag:0.054516 > 0.050000",
  "group_byte_fallback_high:ko_maywell_pretrain:0.063796 > 0.050000",
  "group_byte_fallback_high:ko_added_topic_dialog:0.082340 > 0.050000",
  "group_byte_fallback_high:ko_added_civil:0.059694 > 0.050000",
  "group_byte_fallback_high:ko_added_xlsx_dialog:0.107968 > 0.050000",
  "group_byte_fallback_high:ko_fineweb2_general:0.055580 > 0.050000"
]
