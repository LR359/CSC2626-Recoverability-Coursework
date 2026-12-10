# Source manifest

Paths are relative to `~/Desktop/2626 proj/` on Kent's Mac mini unless stated. "Read" means the report's scripts or
text read this source; nothing here was modified.

## Repositories and revisions

| Source | Revision | Used for |
|---|---|---|
| `iCEM-Search/` (github.com/chaohsuchen/iCEM-Search), branch `main` | `fa7a13bcc` (PR #1 merged `kent` up to `1e7ab2f56`) | scene code `carla_rc/teachers/*` (dumped by `scripts/dump_scene_specs.py`), search code `search/kent_*.py`, `pipeline.py`, run folders of the selected variations `results_search/<rc>/carla/<batch>/runs/` |
| `iCEM-Search/`, local branch `kent` | `88c4fe502` (RC20) + `f147f4aa5` (merge); **not pushed, not on main** | RC20 results (`results_search/rc20/`), `tools/kent/rc20.py` |
| `recoverability-aware-world-models/` (github.com/fredwang1012/...), `origin/main` | `026db2f` | Fred's dataset v3 (`data/wm_dataset_v3/{runs.jsonl.gz, manifest.json, ...}`, built from code `1488f61`), `docs/dataset/WM_DATASET_V3.md`, `docs/dataset/PIPELINE_HANDOFF.md` (commit `4c9cd74`) |
| `recoverability-aware-world-models/`, branch `kent` (local `5385872`, remote `b1e9480`) | Kent's 4 commits 2026-11-05..15 | `kent/RC-variations/*` (teacher-phase datasets and READMEs), `RC_scenarios_for_policy_search.md` (local copy has uncommitted edits) |
| `recoverability-aware-world-models/kent/results_search/` (untracked, 8.9 GB) | state on disk 2026-12-03 | **primary result tree** for every Kent-engine count (superset of the iCEM-Search copy: includes RC03, RC07 baseline / validation / pilot2, and complete-fill results) |
| delivery `chaohsuchen/Handoff-iCEM-Search-Results` | `a99e742` | **not accessible locally**; known only through Fred's v3 run table and docs |

## Files and folders

| Path | Content |
|---|---|
| `Recoverability_Definitions_and_CARLA_Cases.pdf`, `Recoverability_Vehicle_Envelope_and_Policy_Search_v2.pdf` | team definitions; vehicle-envelope design (by a teammate, not Kent) |
| `RC01_RC20_HighwayEnv_CARLA_prototype.ipynb`, `carla_handoff.json`, `carla_handoff_summary.csv` | HighwayEnv prototype of all 20 RCs and its checks (2026-10-28) |
| `RC_scenarios_HighwayEnv_CARLA.ipynb`, `carla_handoff_scenarios.json`, `carla_handoff_scenarios_summary.csv`, `2D animations/`, `gifs/` | Kent's story variants (2026-10-29..11-08) |
| `recoverability.py`, `find_unrecoverable.py`, `categorize_cases.py`, `collision_stats.py`, `nuplan_map.py`, `render_unrecoverable.py`, `find_crashes.py`, `result/` | nuPlan scan (2026-10-15..22) |
| `archive/carla/` | first direct CARLA construction (rcbench, 2026-10-22); no retained runs |
| `archive/claude_chats/*.md` | AI-assisted session transcripts (design decisions, user rulings) |
| `carla_rc/` | Kent's working CARLA framework (identical sources to `iCEM-Search/carla_rc/teachers`); `teachers_out/` holds clips and stills |
| `vsearch/` | working copy of the combined pipeline (copied into iCEM-Search `search/`) |
| `victor/`, `results_search_victor/` | Victor's code and RC01 / RC03 results as received 2026-11-16 (reference only) |

## Environment for the report scripts

Python 3.14 venv with numpy, pandas, matplotlib, scipy, shapely, gymnasium, highway-env, imageio-ffmpeg, Pillow.
CARLA is replaced by `carla_rc/tests/fake_carla` for the spec dump and schematics. No simulation was run for this report.

## Missing or inaccessible evidence

- The CARLA VM (`carla-vm`, GCP): complete run folders of the non-selected variations, VM logs, the batches RC12 `pre4`,
  RC18 `vsearch`, RC19 `on_rc03_pre4` (present in v3 only).
- The delivery commit `a99e742` and its `PIPELINE_HANDOFF_REPLY.md`.
- Any manifest of the coursework learning programme (3,096 executions, 48 fits).
- No retained outputs of `archive/carla` (rcbench).
