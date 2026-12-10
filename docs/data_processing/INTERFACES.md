# Interfaces of the data-processing component (`wmdata`, dataset version `wm_dataset_v3`)

The package is in `components/data_processing/wmdata`. The authoritative
field lists are the code: `wmdata/schema.py` (fields, allowed values, row checks) and the generated
`feature_spec.json` of a built dataset (unit and role of every array and field). The design reason for every rule is in
`docs/design/specs/2026-11-15-wm-dataset-v2-design.md`, amendments (k), (l) and (m).

Every sample record below is from the SYNTHETIC smoke dataset (`examples/synthetic_smoke_dataset/`), not from real
runs.

## 1. Pipeline position

```
Scenario catalogue  -->  policy search, CARLA runs and evaluator labels
        --> hand-off delivery (run folders, rcx-run-1)  -->  wmdata (this component)  -->  dataset folder
        --> world model / teacher / student training (the paper's direct archive study; see section 8)
Fred's own ScenarioRunner records (mining/results/carla_scenariorunner)  -->  wmdata (second source)
```

## 2. Inputs

### 2.1 `teammate_rcx`: the hand-off delivery (Victor's and Kent's runs)

Repository `chaohsuchen/Handoff-iCEM-Search-Results` (private to the team), commit `a99e742` for v3. `wmdata` reads
`<clone>/results_search` (`--rcx-root`). The delivery documents its own format in its `docs/RUN_SCHEMA.md`
(`rcx-run-1`).

| file (relative to `results_search/`) | read by | mandatory | what `wmdata` uses |
| --- | --- | --- | --- |
| `summary/carla_runs.csv` | `rcx.load` | yes | one row per run folder: `case`, `batch`, `role`, `current` (`True` = not superseded), `run_id`, `evidence_dir` (relative to the parent of `results_search/`); `label`, `pass_rule_id`, `family`, `kind`, `reason`, `history_id`, `short_history` as fall-backs when `summary.json` is missing |
| `<rc>/carla/<batch>/runs/<run>/summary.json` (repeats: `<rc>/carla/<batch>/repeats/runs/<run>/`) | `rcx.load` | no (a row without it keeps a row from the index alone, counted in `reports.teammate_rcx.no_summary`) | `label`, `pass_rule_id`, `constraints` (`name`, `kind`, `measured`, `required`, `op`, `unit`, `passed`, optional `reserve_m`), `scene` (`history_id`, `hidden_world`, `uid`, `site`, `split`), `hidden_settings`, `scenario_params`, `scenario` (`map` or `town`), `policy` (`name`, `version`, `params`), `policy_params`, `family`, `candidate_kind`, `variation_id`, `metrics`, `reason`, `first_violated_constraint`, `contact_detail`, `evidence_meta`, `short_history`, `scene_seed`, `policy_source`, `surrogate_prediction` (reference only) |
| `.../ego_observable.csv.gz` (or plain `.csv`) | `rcx.steps`, `rcx.read_run` | for a sequence | per tick, 0.05 s: `frame`, `sim_time`, `t_since_cue` (empty before the cue), `phase`; EGO `speed`, `accel_long`, `accel_lat_f`, `ego_yaw_rel`, `ego_t`; ACTION `throttle`, `brake`, `steer`, `hand_brake` (Kent's engine has none: 0); `contact`; `seen_<actor>_{visible, rel_s, rel_t, rel_vs, rel_vt, yaw_rel, length, width}`; `obs_*` |
| `.../decisions.jsonl.gz` (or plain) | `rcx.read_pending` | no | `frame` and `pending_commands` of the record at the decision point (history alignment only) |
| `rc02/members.json`, `rc17/members.json`, `rc20/members.json` | `rcx.views` | no | the derived cases RC02, RC17, RC20 as views over other cases' runs |
| `ground_truth.csv.gz`, videos, `.pkl` files | never read | - | - |

Rules applied on input (a violation stops the build with an error): a label outside `PASS`, `FAIL`, `INVALID`; a
`pass_rule_id` other than `victor-v1` (engine `victor`) or `kent-v1` (engine `kent`); a constraint with an unknown
`op` or `unit`, or two constraints with one name; a row with a different number of cells than the header. A NaN or a
missing EGO or ACTION column leaves that run without a sequence and is listed in `manifest.json` `sequence_errors`
(v3: 0).

**How Kent's scenarios are identified.** By `case` (`RC01` ... `RC20`), the batch, the delivered
`scene.history_id` (kept as `source_history_id`), `scene.uid` (`source_uid`), `scene.site` (`site`), `variation_id`
and `scenario_params` (`theta_s`). The hidden world of a run is `scene.hidden_world`; the declared hidden settings are
`hidden_settings`. Kent's `scene.split` is kept as `source_split` only.

### 2.2 `fred_scenariorunner`: Fred's ScenarioRunner records

`mining/results/carla_scenariorunner/Town*/<situation>[_<variant>].jsonl` (`--fred-root`), one ExecutionRecord
(schema 0.2) per line; lines without `policies` are plant-check lines and are skipped; `_prev` in a file name marks a
superseded file. Corrections (`*_corrected_verdict_*.json`, `band_relabel_2026-11-05.json`) are copied to scene notes
only. These records have no per-tick data in v3 (`runs_with_ticks` 0), so these runs have no sequence. Their labels
come from Fred's contract (`mining/contract.py`, `classify`).

The two sources name cases from different scenario catalogues (Fred's `RC02` is a pedestrian scene; the delivery's
`RC02` is a view over RC01). Do not join rows across sources by `case`.

### 2.3 `teammate_search` (older format)

`wmdata/teammate.py` still loads the older `teammate_search` layout (`--teammate-root`). It was not used for v3: the
delivery re-ran those cases.

## 3. Output: the dataset folder

`python -m wmdata.build ... --out <folder>` writes (see also `docs/dataset/WM_DATASET_V3.md`):

| file | content | read with |
| --- | --- | --- |
| `runs.jsonl.gz` | one run row per run of every source, superseded and INVALID runs included | `wmdata.io.load_runs` |
| `scenes.jsonl` | one row per scene | `io.load_scenes` |
| `profiles.jsonl` | one recovery profile per history (current runs only) | `io.load_profiles` |
| `sequences/teammate_rcx__<CASE>__<NNN>.npz` | model-input arrays, key `<run_id>/<array>`, at most 200 runs per file | `io.load_sequence(folder, run)` |
| `feature_spec.json` | unit and role of every array and field; `policy_obs_columns` per case; `policy_descriptor` names and families; `hidden_params` per case | `json` |
| `views.json` | RC02, RC17, RC20 as delivered, with the dataset's run_ids | `io.load_views` |
| `telemetry_meta.json` | channels of the older sources (no telemetry files in v3) | `json` |
| `manifest.json` | `dataset_version`, `built_utc`, `code_version` (git SHA of the code), `inputs` (root folder names only), `inputs_commit` (commit of the delivery clone), `counts`, `sequence_errors`, loader `reports` | `json` |

Version: `wmdata.DATASET_VERSION` = `manifest.json` `dataset_version` = `wm_dataset_v3`. Paths inside the folder are
relative to it. No absolute local path is written (`inputs` holds folder names; `provenance.run_dir` is relative to
the input root).

### 3.1 Identifiers

| ID | format (`teammate_rcx`) | example (synthetic) |
| --- | --- | --- |
| `run_id` | `teammate_rcx:<CASE>:<batch>:<run folder>` | `teammate_rcx:RC01:baseline:000_g20_brake_best` |
| `scene_id` | `teammate_rcx:<CASE>:<base batch>/<variation_id>` (a repeat batch names its base batch) | `teammate_rcx:RC01:baseline/g20` |
| `history_id` | `teammate_rcx:<CASE>:<source_history_id>[:<key>=<value>;...][#obs<k>]`: the keys are the observable `scenario_params` keys that split one delivered id; `#obs<k>` is group k of hidden worlds that look different before the decision point | `teammate_rcx:RC10:A_p_benign:rear=0` |
| `world` | `default` when `scene.hidden_world` is null, else the delivered text, or `<key>=<value>;...` over sorted keys for a dict | `hidden1` |
| `policy_name` | `<policy.name>:<family>:<candidate_kind>`; one profile entry is one `policy_family` with equal `theta_p` | `profile_policy:brake:best` |
| `sequence_file`, `sequence_key` | shard path relative to the dataset folder, and the key prefix (= `run_id`) | `sequences/teammate_rcx__RC01__000.npz` |

`fred_scenariorunner`: `run_id` `fred_scenariorunner:<CASE>:<Town>:<situation>:<record index>:<policy>/<world>`,
`scene_id` `fred_scenariorunner:<Town>:<situation>@<theta_s>`, one profile per scene (`<scene_id>:h`).

### 3.2 Run row (selected fields; all fields: `wmdata/schema.py` `RUN_FIELDS`, meanings: `feature_spec.json` `run_fields`)

| field | type | meaning |
| --- | --- | --- |
| `label` | `PASS` / `FAIL` / `INVALID` | as delivered, never recomputed |
| `validity` | `valid` / `invalid` / `inconsistent` | `invalid`: label INVALID, or a check in `setup_vs_spec`, `source_evidence_flag`, `ended_before_decision` failed; `inconsistent`: a label-vs-evidence check failed |
| `checks` | list of str | names of the failed checks |
| `superseded` | bool | `current` is not `True` in the delivery index |
| `in_default_set` | bool | not superseded and label not INVALID |
| `margin_signed` | float in [-1, 1] or null | run-level target. Null on INVALID |
| `constraint_margins` | dict | one entry per delivered constraint: `kind`, `unit`, `measured`, `required` and `margin` (numeric) or `value` (yes/no) |
| `limiting_constraint` | str or null | the constraint that sets `margin_signed` |
| `terminal_ok`, `contact`, `min_clearance_m` | bool / bool / m | see `feature_spec.json` |
| `engine`, `pass_rule_id` | `victor`/`kent`, `victor-v1`/`kent-v1` | which threshold convention the label uses |
| `history_id`, `decision_step`, `decision_step_source` | str, int (tick index), `cue`/`act`/`history`/`preroll_end` | the run's history and its decision point |
| `history_s`, `short_history` | s, bool | seconds before the decision point; `short_history` when below 5.0 s |
| `has_sequence`, `sequence_file`, `sequence_key`, `n_steps`, `dt_s` | | where the arrays are; T = `n_steps`; tick 0.05 s |
| `policy_descriptor` | `{"values": [...], "mask": [...]}` | named slots, then a one-hot over `feature_spec.json` `policy_descriptor.families` (the one-hot length depends on the families in the build) |
| `split`, `split_strict`, `split_group` | `train`/`val`/`test` | see section 5 |
| `provenance` | dict | `run_dir` (relative to the input root), `raw_path`, `row_index`, `schema`, `scene_seed`, `policy_source`, `evidence_meta` |
| `world`, `theta_s`, `theta_p`, `hidden_world`, `hidden_settings`, `source_*`, `surrogate` | | reference only, never a model input |

Sample (synthetic run row, abbreviated):

```json
{"run_id": "teammate_rcx:RC01:baseline:000_g20_brake_best", "source": "teammate_rcx", "case": "RC01",
 "label": "PASS", "validity": "valid", "checks": [], "superseded": false, "in_default_set": true,
 "margin_signed": 0.32721712538226305, "limiting_constraint": "envelope_braking", "terminal_ok": true,
 "constraint_margins": {"no_contact": {"kind": "contact", "unit": "frames", "measured": 0.0, "required": 0.0, "value": true},
   "clearance_during_hold": {"kind": "clearance", "unit": "m", "measured": 4.5, "required": 2.0, "margin": 0.5},
   "stop_and_hold": {"kind": "state", "unit": "bool", "measured": true, "required": true, "value": true},
   "envelope_braking": {"kind": "limit", "unit": "m/s2", "measured": 6.6, "required": 9.81, "margin": 0.32721712538226305}},
 "history_id": "teammate_rcx:RC01:h01", "decision_step": 2, "decision_step_source": "cue", "n_steps": 6, "dt_s": 0.05,
 "has_sequence": true, "sequence_file": "sequences/teammate_rcx__RC01__000.npz",
 "sequence_key": "teammate_rcx:RC01:baseline:000_g20_brake_best", "engine": "victor", "pass_rule_id": "victor-v1",
 "split": "train", "world": "default"}
```

### 3.3 Profile row (one per history) and entry (one per policy)

| field | meaning |
| --- | --- |
| `worlds_compatible` | the hidden worlds of the history |
| `alignment.status` | `aligned` / `misaligned` (kept, flagged) / `unverified` |
| `entries[].margins_by_world` | per world the smallest margin of its valid runs; null when the world is inconclusive |
| `entries[].margin_robust` | history-level target: the smallest conclusive world margin; null when none |
| `entries[].status` | `supported` (every world conclusive and `margin_robust` >= +0.03), `refuted` (a conclusive world below -0.03), else `unresolved` |
| `entries[].margin_robust_complete` | mask: false when a world is missing, then `margin_robust` is only an upper bound |
| `entries[].worlds_missing` | the inconclusive worlds (no valid margin, or repeats that disagree in sign) |
| `recoverable_in_library` | true when an entry is supported; false when every entry is refuted; else null |
| `n_supported`, `n_refuted`, `n_unresolved` | entry counts |

Sample (synthetic; the only run of this history is INVALID, so its entry is unresolved, not refuted):

```json
{"history_id": "teammate_rcx:RC01:h02", "case": "RC01", "worlds_compatible": ["default"],
 "alignment": {"status": "unverified", "n_runs_compared": 0},
 "entries": [{"policy_name": "profile_policy:brake:best", "margins_by_world": {"default": null},
              "margin_robust": null, "status": "unresolved", "worlds_missing": ["default"],
              "margin_robust_complete": false, "run_ids": ["teammate_rcx:RC01:rerun_invalid:000_g15_brake_best"]}],
 "n_supported": 0, "n_refuted": 0, "n_unresolved": 1, "recoverable_in_library": null, "split": "train"}
```

### 3.4 Sequence arrays (per run, `teammate_rcx` only)

| array | shape | unit | role |
| --- | --- | --- | --- |
| `t` | `[T]` | s from the first tick | input |
| `ego` | `[T, 5]` | `speed` m/s, `accel_long` m/s2, `accel_lat_f` m/s2, `ego_yaw_rel` deg, `ego_t` m | input |
| `action` | `[T, 4]` | `throttle` [0, 1], `brake` [0, 1], `steer` [-1, 1], `hand_brake` 0/1 | input |
| `valid` | `[T]` | 0/1 | input |
| `actors_free` | `[T, 16, 7]` | `rel_s` m, `rel_t` m, `rel_vs` m/s, `rel_vt` m/s, `yaw_rel` deg, `length` m, `width` m | input |
| `actor_free_visible`, `actor_free_new` | `[T, 16]` | 0/1 | input |
| `policy_obs` | `[T, N_case]` | per column, `feature_spec.json` `policy_obs_columns[case]` | input |
| `policy_obs_valid` | `[T, N_case]` | 0/1 | mask |

Conventions (as delivered): lane frame, `s` forward along the road, `t` lateral, positive to the right; yaw angles in
degrees, positive = nose to the right of the road direction (the v2 feature specs said rad; the values were degrees);
actors are relative to the ego. Tick 0.05 s. `t_since_cue` is reference only. The arrays before `decision_step` are
the history, the arrays from it on are the future (the card's "training sample" example).

## 4. Which values come from the delivery and which `wmdata` computes

| from Victor's / Kent's evaluator and run harness (never recomputed) | computed by `wmdata` |
| --- | --- |
| `label` (PASS / FAIL / INVALID), `pass_rule_id` | `constraint_margins` (normalised slack per constraint), `margin_signed`, `limiting_constraint`, `terminal_ok`, `contact` (from the `no_contact` constraint), `min_clearance_m` (`kent-v1`: plus the 0.5 m reserve) |
| each constraint's `measured`, `required`, `op`, `unit`, `passed`; `reason`, `first_violated_constraint`, `contact_detail` | `checks` and `validity` (label vs constraints, evidence flags, contact column vs label, contiguous telemetry, `ended_before_decision`, margin sign vs label) |
| `scene.history_id`, `scene.hidden_world`, `hidden_settings`, `scene.split`, `short_history`, `role`, `current` | `history_id` (observable keys that split a delivered id; `#obs` groups), `decision_step`, `decision_step_source`, history alignment |
| the per-tick tables, `decisions.jsonl` | sequences (role-free actor slots checked cell by cell against the `seen_*` columns, `policy_obs`), `history_s`, `short_history` |
| RC02 / RC17 / RC20 membership (`members.json`) | `views.json`, `derived_cases` |
| `policy_params`, `scenario_params` | `policy_descriptor`; recovery profiles (entries, `status`, `margin_robust`, `recoverable_in_library`); scene rows and `scene_label`; `split`, `split_strict`; manifest counts; the validator |

The margin of a `teammate_rcx` run uses each constraint's own `required`, so its sign agrees with the delivered label
(check `margin_sign_vs_label`). Numeric slack is `measured - required` (op `>=`) or `required - measured` (op `<=`),
divided by 5.0 for m, by `required` for m/s2, kept as is for a fraction of the budget; a failed yes/no constraint (a
contact is one) gives -1.0; the result is clipped to [-1, 1].

## 5. Splits and grouping

- `split` (`teammate_rcx`): per case, every history cut from one delivered `source_history_id` (its worlds, repeats,
  look-alike variants and `#obs` groups) is in one split; groups sorted by sha1 take `train, test, train, val, train`
  in turn. Split by history, not by run.
- `split_strict`: per base scenario; for `teammate_rcx` that is the whole case.
- Splits belong to one build. RC19's histories imitate RC03, RC07 and RC10 scenes and their split is not tied to
  those cases' splits: check before training on several cases together.

## 6. Statuses and masks: what missing evidence becomes

| situation | what the dataset does |
| --- | --- |
| label INVALID | `validity` invalid, `margin_signed` null, outside the default set; still a member of its profile, but gives no margin |
| run ends before the decision point | check `ended_before_decision`, `validity` invalid, no sequence, not in any profile |
| a world without a valid margin, or repeats that disagree in sign | the world is in `worlds_missing`; the entry cannot be `supported`; `margin_robust_complete` false |
| no conclusive world below -0.03 and not every world conclusive | entry `unresolved` (never a negative label) |
| no entry supported and not all refuted | `recoverable_in_library` null |
| a missing `obs_*` cell | `policy_obs` 0 with `policy_obs_valid` 0 |
| superseded run | kept as a row; no history, no sequence, no profile |

## 7. Ownership of checks

| check | owner |
| --- | --- |
| the label and each constraint's pass / fail | Victor's and Kent's evaluator (delivery) |
| `evidence_meta` flags (`frames_contiguous`, `collision_sensor_ok`) | the delivery's run harness; `wmdata` turns a false flag into `source_evidence_flag` |
| every check in `wmdata/checks.py`, history alignment, the sequence cross-check, the validator (`wmdata/validate.py`: schema, duplicate IDs, NaN tokens, file references, profile consistency, split rules, manifest counts) | `wmdata` (Fred) |
| the label of a `fred_scenariorunner` run | Fred's contract (`mining/contract.py`) and run harness |

## 8. Downstream use and integration status

The current interface is the loading code in `docs/dataset/WM_DATASET_V3.md` ("training sample", "one shard at a
time", "recovery profile"), which uses `wmdata.io` only:

- world-model input: the sequence arrays before `decision_step`; dynamics target: the arrays from `decision_step` on;
- run-level target: `margin_signed` (with `limiting_constraint`), conditioned on `policy_descriptor`;
- history-level target: profile `entries[].margin_robust` and `status`, masked by `margin_robust_complete`;
- filters: `in_default_set`, `validity == "valid"`, `has_sequence`, `alignment.status`, `split`.

**Connected downstream (2026-12-06).** The team's final paper trains its direct archive prediction study on
`wm_dataset_v3` (934 of 938 histories, 9,021 of 9,116 entries); that adapter is Yige's code and is not part of this
release. The paper's controlled studies (3,096 executions, two scene families) use separately generated data. Any other
consumer's adapter would have to:

1. map its scenes to the cases and histories here;
2. read the arrays above with `wmdata.io` and pad or cut `T` (history length varies: median 3.05 s; 18,983 of 20,947
   runs are below 5.0 s) and `N_case` (`policy_obs` width differs per case);
3. map the training code's policy representation to `policy_descriptor` (or the reverse);
4. choose the target (`margin_signed` per run, or `margin_robust` per history with its mask) and keep `unresolved`
   entries out of a classification loss;
5. keep the dataset's `split` (by delivered history id) instead of a random split.

The broader delivery dataset (21,577 current `teammate_rcx` runs) and the 3,096 controlled executions are separate
programmes; their counts must not be summed.

## 9. Mapping to the team's proposed contract

| proposed | actual |
| --- | --- |
| `src/data_processing/` | the package is `wmdata/` (its name is in the tests, in the card's loading examples and in the dataset's `manifest.json`); it goes to `src/data_processing/wmdata/` unchanged, and `mining/contract.py` to `src/data_processing/mining/contract.py` |
| `configs/data/` | no config files: the inputs are command-line arguments (`--rcx-root`, `--fred-root`, `--out`, `--cases`); the constants are in the code (`margins.py`, `profiles.py`, `sequences.py`) and are reported in `feature_spec.json` |
| a "policy run record" from policy search | the delivery's `rcx-run-1` run folder, consumed as is (section 2.1) |
| learning-ready records | the dataset folder (section 3); no adapter to the team's training code (section 8) |
