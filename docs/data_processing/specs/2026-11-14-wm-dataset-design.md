# World-model dataset v1: design

Date: 2026-11-14. Owner: Fred (Approach 1). Reader: the teammate who trains the world model.

## Purpose

Turn two raw sources of labelled policy runs into one dataset with one format, so the world-model teammate can load every run the same
way. The dataset is the hand-off; nothing here trains a model.

## Sources

| id | what | where (raw, never committed) |
| --- | --- | --- |
| `teammate_search` | RC01, RC05, RC09, RC13. Policies found by CEM / iCEM / MPPI on a surrogate, then each run in CARLA with a 20 Hz `telemetry.csv`, a `summary.json` and a video | `<teammate_search root>/results_search/` (local copy, outside the repository) |
| `fred_scenariorunner` | RC02, RC06, RC10, RC14, RC18 real-life scenes run through ScenarioRunner. ExecutionRecord rows (schema 0.2): a policy x world margin matrix per scene setting | `mining/results/carla_scenariorunner/Town*/` |

## Two label levels (both are written)

- **Run label** (`runs.jsonl`): one policy in one scene setting in one world. `PASS`, `FAIL` or `INVALID`.
- **Scene label** (`scenes.jsonl`): one scene setting over all its policies and worlds.
  - A policy **passes the scene** when its run label is `PASS` in every world of the scene.
  - `RECOVERABLE`: at least one policy passes the scene.
  - `UNRECOVERABLE_IN_LIBRARY`: no policy passes, and every policy has a `FAIL` in at least one world. The scope is the policies tried,
    never a physical-impossibility claim.
  - `UNRESOLVED`: anything else (a policy with no `FAIL` whose remaining runs are `INVALID`).

A `FAIL` run is not an unrecoverable scene. The dataset card must say this in its first section.

## Files (`data/wm_dataset_v1/`)

| file | content |
| --- | --- |
| `runs.jsonl` | one JSON object per run, fields below |
| `scenes.jsonl` | one JSON object per scene, fields below |
| `telemetry/<source>__<case>.npz` | per-tick arrays, key `<run_id>/<channel>` |
| `telemetry_meta.json` | channel list with units, the phase vocabulary, per-case notes |
| `manifest.json` | dataset version, build time, code version, counts per source / case / label, input roots |

### `runs.jsonl` fields

| field | type | meaning |
| --- | --- | --- |
| `run_id` | str | unique; `<source>:<case>:<rest>` |
| `source` | str | `teammate_search` or `fred_scenariorunner` |
| `case` | str | `RC01` ... `RC18` (upper case, no suffix) |
| `scene_id` | str | the scene this run belongs to |
| `scenario` | str | human-readable scene setting name |
| `theta_s` | object | scene parameters (numbers) |
| `world` | str | the source's world name; `"default"` only when the source names no world (teammate scenes with one world) |
| `town` | str or null | CARLA map |
| `policy_family` | str | family name |
| `policy_name` | str | name unique within the scene |
| `policy_kind` | str | `best`, `boundary` or `library` |
| `theta_p` | object | policy parameters |
| `label` | str | `PASS`, `FAIL`, `INVALID` |
| `fail_reason` | str or null | source's own reason text or termination cause |
| `contact` | bool or null | a collision happened |
| `margin_norm` | number or null | Fred: normalised margin (R_norm). Teammate: null |
| `terminal_ok` | bool or null | Fred: terminal condition met. Teammate: null |
| `in_noise_band` | bool or null | Fred: `abs(margin_norm) < 0.03`. Teammate: null |
| `min_clearance_m` | number or null | smallest measured clearance to another object |
| `metrics` | object | source-specific numeric metrics, verbatim |
| `surrogate` | object or null | teammate: the surrogate's verdict for this policy. Fred: null |
| `commands` | array or null | Fred: the commands issued (decision time, effective time, longitudinal, lateral target). Teammate: null |
| `superseded` | bool | this run was replaced by a later one |
| `in_default_set` | bool | `not superseded and label != "INVALID"`; the set a trainer should use |
| `has_telemetry` | bool | per-tick arrays exist |
| `telemetry_file`, `telemetry_key` | str or null | where the arrays are |
| `n_steps`, `dt_s`, `cue_step` | number or null | length, tick, index of the first tick at or after the cue |
| `split`, `split_group` | str | `train` / `val` / `test`, and the leak-free group |
| `provenance` | object | `raw_path` (relative to the source root), `row_index`, `code_version` |

### `scenes.jsonl` fields

`scene_id`, `source`, `case`, `scenario`, `theta_s`, `town`, `worlds` (list), `policies` (list of names), `policies_passing` (list),
`scene_label`, `evidence_class` (Fred: `contract.classify` result at band 0, or `INVALID_RUN` when every record of the scene has `invalid_reasons`; teammate: null), `n_runs`, `n_invalid`, `split`, `split_group`,
`in_default_set` (false when every run of the scene is superseded), `label_notes` (list of strings, e.g. a documented correction).

### Telemetry channels (float32 unless noted; length `n_steps`)

`t` (s from the first tick), `t_since_cue` (s, NaN before the cue), `ego_s` (m along the road), `ego_t` (m lateral), `ego_yaw_rel` (rad),
`speed` (m/s), `a_req` (m/s^2 requested), `throttle`, `brake`, `steer` (commands, unit range), `accel_long`, `accel_lat` (m/s^2 measured),
`contact` (uint8), `phase_id` (int8, vocabulary in `telemetry_meta.json`), `gap_front`, `gap_rear` (m, NaN when the case has none).
Every other numeric column of a source file is kept verbatim as `x_<column>`.

`gap_front` / `gap_rear` mapping for `teammate_search`: RC01 `gap` / none; RC05 `lead_gap` / `rl_gap`; RC09 `front_gap` / `rear_gap`;
RC13 `ped_gap_s` / none.

### Splits

Leak rule: all runs of one `split_group` share one split. Groups: teammate = `<case>:<scenario with a trailing "__benign" removed>`;
Fred = the record's own `split_group`. Per `(source, case)`: sort the groups by `sha1(group)` hex, and give position `i` the split
`["train", "test", "train", "val", "train"][i % 5]`.

## Rules for the teammate source

- Current sets: `rc01_carla`, `rc05_carla`, `rc09_carla`, `rc09_carla_fix`, `rc13_carla`. A `rc09_carla_fix` row supersedes the
  `rc09_carla` row with the same `id`.
- Folders ending `_v1_old` are read, and every row in them is `superseded: true`.
- A row whose run folder or `telemetry.csv` is missing keeps its label and gets `has_telemetry: false`.
- RC13 `<name>__benign` scenarios are the second world (`benign`) of scene `<name>` (world `dart`) for policies whose `theta_p` equals
  the dart policy's of the same family and kind; otherwise they stay separate one-world scenes. The build reports both counts.
- In a merged RC13 scene every run carries the scene's `theta_s`; the run's own raw values are kept in `metrics` as `raw_theta_s.<key>`.
- `.pkl` files are never opened.

## Rules for the Fred source

- Files with `_prev` in the name are superseded (`superseded: true`). Others are current.
- One run per policy x world of a record. `label`: `INVALID` when the record has `invalid_reasons` or the entry is null; else `PASS`
  when `terminal_ok` and `margin_norm >= eps` (the record's `margin_config.eps`); else `FAIL`.
- `has_telemetry` is true only when the record holds per-tick data (`traces[...]["ticks"]`, added by this work as an opt-in).
- Documented corrections (`*_corrected_verdict_*.json`, `band_relabel_2026-11-05.json`) are not applied to labels; each is copied into
  the scene's `label_notes` so the reader sees it. The band-relabel note goes only on situations listed under the file's
  `record_changes`.
- A current file holds lines that are not ExecutionRecords (plant checks, no `policies`); they are skipped and counted.
- Repeated records of one scene setting share one `scene_id`. A policy passes the scene only when every repeat passes in every
  world; `evidence_class` uses the worst repeat of each policy x world entry, over the records without `invalid_reasons`.

## Out of scope for v1

Videos, the surrogate rollouts (`rollouts.npz`), Fred's plain-road and mock records, and any new CARLA run.
