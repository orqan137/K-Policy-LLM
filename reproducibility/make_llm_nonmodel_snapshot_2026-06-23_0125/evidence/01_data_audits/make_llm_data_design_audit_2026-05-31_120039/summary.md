# make_llm data design audit

- created_at_utc: `2026-05-31T12:00:40Z`
- current_pretrain_tokens: `361299968`
- election_full_tokens: `11300864`
- election_policy_clean_tokens: `897024`
- table/turnout/compendium tokens in current election extra: `9459215`
- 22nd turnout PDF rows in current election pretrain: `167`

## Decision

- Keep v0.0.5 running as a baseline.
- Do not start SFT/DPO/PPO/GRPO from the current base.
- Build the next official data version from base phase1 plus policy-only election data, not full election data.
- Keep table/turnout/numeric sources for context-grounded SFT/eval only.

## Clean Candidate

- existing clean mix candidate: `data/05_datasets/pretrain/phase1_1p2b_350m_election2p_policy_2026-05-25_1040`
- recommended official next version name: `v0.0.6_clean_data_candidate`
