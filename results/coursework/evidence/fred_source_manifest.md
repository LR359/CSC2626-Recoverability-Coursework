# Source manifest

Versions, paths and hashes of every input this report was built from. Sizes and sha256 of the repository files are in
`../tables/source_inventory.csv`; the sha256 of each of the 110 sequence files is in `../tables/sequence_files.csv`.

## Repository

| item | value |
| --- | --- |
| repository | `fredwang1012/recoverability-aware-world-models` (private), branch `fred-contribution-report` |
| base commit of the report | `026db2f` (merge of PR #28, dataset v3) |
| dataset v3 build | `data/wm_dataset_v3/manifest.json`: `built_utc` 2026-11-22T23:47:41Z, `code_version` `1488f61`, `inputs_commit` `a99e7428500eda601a0f340042fb0834ae980fde` |
| code since the build | only `wmdata/card.py` changed between `1488f61` and `026db2f` |
| earlier revisions | v1 `12ae07e`; v2 `7fd2b26`; v2.1 `f04201a`; first v3 build `3106609`; v3 `7278ddc` (see `../tables/dataset_revisions.csv`) |
| specification | `docs/superpowers/specs/2026-11-15-wm-dataset-v2-design.md`, amendments 2026-11-17 and (b) to (m) |
| contract | `docs/dataset/PIPELINE_HANDOFF.md` |
| generated documents | `docs/dataset/WM_DATASET_V3.md` (card), `docs/dataset/WM_COVERAGE_REPORT_V3.md` |
| code | `wmdata/*.py` (16 modules, 5,011 lines) |
| tests | `tests/test_wmdata_*.py` (13 files; 12 run, `test_wmdata_ticks.py` excluded by instruction) |
| Fred's ScenarioRunner records | `mining/results/carla_scenariorunner/` (284 files, 29 MB) |

## Sequence files (not in git)

| item | value |
| --- | --- |
| local folder read | `C:/dev/UofT/CSC2626/recoverability-aware-world-models/data/wm_dataset_v3/sequences/` (main checkout, read-only) |
| files | 110, 688,295,243 bytes |
| release | tag `wm-dataset-v3`, asset `wm_dataset_v3_sequences.zip`, 688,311,765 bytes, sha256 `bc75049b9e1d63d53f9d3d05f5358b87a383e822645f3bf7d705839ffea5ce14` (recomputed from the local copy `wm_raw/wm_dataset_v3_sequences.zip`; its 110 members equal the files on disk) |

## Raw delivery (read-only teammate data)

| item | value |
| --- | --- |
| repository | `chaohsuchen/Handoff-iCEM-Search-Results` (private, Victor and Kent) |
| local clone | `C:/dev/UofT/CSC2626/wm_raw/handoff_icem/`, HEAD `a99e7428500eda601a0f340042fb0834ae980fde` (read from its `.git` files as text) |
| index | `results_search/summary/carla_runs.csv`, 24,712 rows (sha256 in `../tables/source_inventory.csv`) |
| per-run files read | `summary.json` (all 24,712, 229 MB); gzipped tables of two runs for the examples; nothing else |
| documents read | `README.md`, `docs/RUN_SCHEMA.md`, `results_search/README.md`, `results_search/DELIVERY_STATUS.md`, `docs/handoff/PIPELINE_HANDOFF_REPLY.md` |
| not read | videos, `.pkl` files, code; nothing in the delivery was executed or imported |
| older deliveries | `wm_raw/results_search` (old format) and `wm_raw/results_search_rcx` (RC01/RC03): used by v1-v2.1 only, not read for this report |

The package holds excerpts of two run folders only (`selected_examples/E1`-`E5`, `E11`), not whole folders, because
the delivery is a teammate's private repository.

## Not available on this machine

- The manifest of the controlled coursework learning programme (3,096 executions, 48 model fits): overlap with v3 is
  UNKNOWN.
- Any world-model training output on v3 (none exists).
- Videos of the delivery's runs (not delivered).
