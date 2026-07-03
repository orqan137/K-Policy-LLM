# make_llm NIKL raw zip 해제 정리

Date: 2026-05-15 0455 UTC
Project: `/DATA/castle/projects/make_llm`

## Summary

| source_dataset | archives | status | json_entries | uncompressed_gib | extracted_root |
|---|---:|---|---:|---:|---|
| nikl_assembly_summary | 2 | extracted | 800 | 1.68 | `/DATA/castle/projects/make_llm/data/01_extracted/nikl_assembly_summary` |
| nikl_kparlty_2021 | 1 | extracted | 5395 | 2.10 | `/DATA/castle/projects/make_llm/data/01_extracted/nikl_kparlty_2021` |
| nikl_newspaper | 5 | extracted | 156 | 15.81 | `/DATA/castle/projects/make_llm/data/01_extracted/nikl_newspaper` |

## Notes

- Top-level NIKL zip files are kept in `data/00_raw_zips/`.
- Extracted archives are separated by source family, not merged into `030` or `023`.
- Archives currently open for writing are skipped unless `--include-uploading` is passed.
- Each extracted archive directory gets `.extraction_complete.json`.
