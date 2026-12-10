# World-model dataset v2: design

Date: 2026-11-15. Owner: Fred (data validation and dataset). Reader: Alfa (world model). Builds on v1
(`docs/design/specs/2026-11-14-wm-dataset-design.md`, `wmdata/`, `data/wm_dataset_v1/`); everything in v1 stays valid unless this
document changes it.

## What the world-model owner asked for (2026-11-15)

- The model takes **observation time series and applied ego actions**: ego motion, other actors' relative positions and velocities,
  visibility, timestamps, past controls. For recovery prediction it also takes a **candidate-policy descriptor** (braking strength,
  manoeuvre duration, intervention timing).
- It predicts **world dynamics** and the **signed recovery margin** of a candidate policy from the current observation history.
- Labels: per-policy execution outcome, signed constraint margins, failure reasons, reference validity, policy parameters. Then a
  **recovery profile** per matched decision history: which policies are supported, refuted or unresolved. Unresolved is kept, never
  turned into a failure. "Recoverable within the tested library" is derived, not the main target.
- **Hidden simulator state and scene parameters are for reference and audit, not model inputs.**
- Label-only runs stay useful for recovery supervision when they have an observable decision history and a policy descriptor; the
  dataset must say which runs lack one and need recording.
- Deliverable: a validated, training-ready dataset with recovery profiles, processed observation/action sequences, grouped splits, and
  a coverage and quality report that says where more evidence is needed.

## Output (`data/wm_dataset_v2/`)

| file | content |
| --- | --- |
| `runs.jsonl` | v1 fields plus the new run fields below |
| `scenes.jsonl` | as v1 |
| `profiles.jsonl` | one recovery profile per matched decision history |
| `sequences/<source>__<case>.npz` | model-ready arrays, key `<run_id>/<array>` |
| `telemetry/<source>__<case>.npz` | as v1 (raw channels, kept for audit) |
| `feature_spec.json` | every array and field, its unit, and whether it is `input`, `target` or `reference_only` |
| `telemetry_meta.json`, `manifest.json` | as v1, with the new counts |

`data/wm_dataset_v1/` is left as built. `wmdata.DATASET_VERSION` becomes `"wm_dataset_v2"`.

### New run fields

| field | type | meaning |
| --- | --- | --- |
| `base_scenario` | str | the base scenario a setting varies: teammate `<source>:<case>`; Fred the record's `split_group` |
| `split_strict` | str | `train` / `val` / `test` by `base_scenario` (v1 pattern, per source over its base scenarios) |
| `policy_descriptor` | object | `{"values": [...], "mask": [...]}` in the order of `feature_spec.json` `policy_descriptor.names`; a masked slot holds 0 |
| `margin_signed` | number or null | signed recovery margin, dimensionless: `>= 0` supported, `< 0` refuted, null unresolved. Defined under "Signed margin" |
| `constraint_margins` | object | per constraint: `{"value", "required", "margin", "unit"}` |
| `validity` | str | `valid`, `invalid` (the source or a check says the run does not test what it claims) or `inconsistent` (the recorded outcome disagrees with the evidence) |
| `checks` | array | names of the independent checks that failed for this run; empty when none |
| `has_sequence`, `sequence_file`, `sequence_key` | | model-ready arrays exist, and where |
| `decision_step` | number or null | index in the sequence where the decision history ends |
| `history_id` | str or null | the recovery profile this run belongs to |

### Policy descriptor (fixed length, in this order)

`t_intervene_s` (first command after the cue or scene start), `brake_1` (first braking level), `stage_1_s` (how long it is held;
masked when held to the end), `brake_2`, `surge_accel` (acceleration before braking), `lat_target_m` (lateral target, left negative),
`lc_time_s` (lane-change or return duration), `trigger_ttc_s`, `trigger_gap_m` (observation thresholds), `speed_target_mps`.
Then four generic slots, `family_param_1` to `family_param_4`. For each policy family they hold that family's remaining
parameters: the numeric `theta_p` keys that no named slot reads and that are not scene constants (`lane_w`, `ped_r`,
`ego_half_w`, `ego_half_l`, `lane_half`, Fred `prefix_s`). They are filled in sorted key order, and the unused slots are masked.
Examples are `surge_dur`, `horizon`, `v_ped_max`, `pad` and `thr`. `feature_spec.json` names the key in each slot per family.
A family with more than four such keys is an error.
Plus `brake_unit_is_fraction` (1 when braking levels are command fractions, 0 when m/s^2) and a one-hot of the policy family over the
sorted family list in `feature_spec.json`. Every slot a policy does not have is masked.
One policy has one descriptor in every world and repeat of a scene. Values come from the policy's parameters and its first
command only, never from a later command. A lateral target that a reactive policy chooses from what it observes is masked.

### Signed margin

One dimensionless number per run, comparable in sign across sources.

- **Fred:** `margin_norm` when `terminal_ok` is true; when `terminal_ok` is false the run is refuted: `-abs(margin_norm)` if
  `margin_norm` is a number, else `-1.0`. Null when the run is `INVALID`.
- **Teammate:** recomputed from the run's own evidence, on the same scale as Fred's margin (`mining/margin.py`: a clearance margin is
  `(distance - required) / q_clear` with `q_clear = 5.0` m; a limit margin is `(limit - abs(value)) / limit`). For each constraint the
  source enforces (read them from `summary.json` `scenario` thresholds and the label reasons):
  - a clearance (to a vehicle, a pedestrian, a wall): `(value - required) / 5.0`; on a contact the value is at most `0.0`;
  - a limit that must not be exceeded (the braking cap): `(limit - value) / limit`;
  - a floor that must be reached (speed at the pass against the required share of the target speed): `(value - required) / required`;
  - a yes-or-no end condition (held stopped, returned to the lane and stable): no margin of its own; when it fails the run is refuted
    and `margin_signed` is the smallest other margin if that is negative, else `-0.2` (one reserve, `1.0 / 5.0`).
  `margin_signed` is the smallest constraint margin. Null when the run is `INVALID` or has no evidence.
- For both sources `margin_signed` is clipped to [-1.0, +1.0]; `constraint_margins` keep the unclipped values, plus an
  entry `_unclipped_min` with the unclipped smallest margin whenever clipping changed it.
- `constraint_margins` keeps every constraint's `value` and `required` in the source's own unit, so a reader can rebuild any other
  definition. The teammate margin is this dataset's proposal, not the teammate's own number: the card and `feature_spec.json` say so
  (`margin_definition: "proposed"` for the teammate source, `"pdf_margin"` for Fred).

The sign must agree with the label on every valid run (`PASS` gives `>= 0`, `FAIL` gives `< 0`); a disagreement is a failed check
(`margin_sign_vs_label`) and makes the run `inconsistent`, with `margin_signed` left as computed.

### Independent checks

Recomputed from telemetry and record fields, never copied from the label. Teammate (runs with telemetry): `contact_vs_label`,
`clearance_vs_label` (smallest gap against the required clearance), `hold_or_stop_vs_label` where the case has one, `setup_vs_spec`
(start speed and gaps against the scenario within the source's own tolerances), `telemetry_contiguous` (no time gap over 2 ticks).
Fred: `label_vs_margin_and_terminal`, `events_vs_label` (a collision event with a `PASS`), `repeat_sign_flip` (repeats of one policy x
world disagree in label), `in_noise_band` (informational, not a failure). Both: `margin_sign_vs_label`.

### Sequences (teammate runs with telemetry; Fred runs that stored a delivered-observation history)

| array | shape | content |
| --- | --- | --- |
| `t` | [T] | seconds from the first tick |
| `ego` | [T, 5] | speed, longitudinal acceleration, lateral acceleration, heading relative to the road, lateral offset |
| `actors` | [T, K, 4] | per actor slot: longitudinal gap, lateral offset from the ego, relative longitudinal speed, actor speed |
| `actor_visible` | [T, K] | 1 when the actor is observed at that tick, 0 otherwise (values in `actors` are 0 where not visible) |
| `action` | [T, 3] | throttle, brake, steer applied at that tick |
| `valid` | [T] | 1 for a real tick |

K is 4. Slot meaning per case is in `feature_spec.json` (for example RC05: lead car, rear-left car). The decision history is
`[:decision_step]`; the rest is the outcome the dynamics model learns to predict. Anything not listed (phase, hazard flags, the
source's internal predictions, absolute positions, the world name, scene parameters) is `reference_only`.

### History alignment and recovery profiles

A **matched decision history** is a set of runs that are indistinguishable to the ego up to a decision time: same scene setting, and
observations and applied actions equal within tolerance up to that time. Rule: within a scene, the decision time is the earliest
tick at which any policy's action departs from the others' (never later than the cue); a policy that acts before the cue therefore
pulls the decision time earlier for the whole scene. Runs of different hidden worlds belong to one history when the worlds are
observationally the same up to the decision time (the profile lists them as `worlds_compatible`).

`profiles.jsonl` row: `history_id`, `source`, `case`, `scene_id`, `base_scenario`, `worlds_compatible`, `decision_time_s`,
`alignment` (`status`: `matched`, `mismatched` or `unverified` when there is no telemetry; `max_abs_diff` per compared quantity;
`n_runs_compared`), `history_ref` (a run whose sequence holds the history, or null), `entries`, `n_supported`, `n_refuted`,
`n_unresolved`, `recoverable_in_library` (true / false / null), `split`, `split_strict`.

Entry: `policy_name`, `policy_family`, `policy_descriptor`, `margins_by_world`, `margin_robust` (smallest over the compatible worlds,
and over repeats), `status`, `run_ids`, `n_repeats`.

Status: `unresolved` when any compatible world has no valid run, when repeats disagree in sign, or when `abs(margin_robust) < 0.03`
(the noise band); else `supported` when `margin_robust >= 0`; else `refuted`. `recoverable_in_library`: true when any entry is
supported; false when every entry is refuted; else null.

### Coverage and quality report (`docs/dataset/WM_COVERAGE_REPORT.md` with figures in `docs/dataset/figures/`)

Per case and per swept parameter: counts of supported, refuted and unresolved entries; where the recovery boundary lies (the two
neighbouring settings between which `recoverable_in_library` changes); histories with no contrast (every entry supported, or every
entry refuted); margin distributions; label and validity distributions; missing sequences; unresolved causes; surrogate-against-CARLA
disagreement. It ends with **requests for more evidence**: specific cases and parameter ranges to search or record next, each with
the reason, and the list of label-only runs to record first (those nearest a boundary).


---

## Amendment 2026-11-17: the teammate's new run format (source `teammate_rcx`)

On 2026-11-17 the teammate who runs the policy search changed the output format (`schema: "rcx-run-1"`) and sent RC01 and
RC03 in it: 272 CARLA runs. The other cases will follow in the same layout. Each run now separates what the ego observed from the
true state, and records every decision tick. This amendment adds that source and changes the sections below. Where it differs from
the text above, the amendment wins.

### Raw layout (read-only)

`<root>/<rc>/carla/<batch>/results_shard*.jsonl` (one row per candidate: `id`, `scenario`, `family`, `kind`, `theta_s`, `theta_p`,
`surrogate`, `carla`) and `<root>/<rc>/carla/<batch>/runs/<id>/` with:

| file | use |
| --- | --- |
| `summary.json` | label, reason, `scenario` (all scene values and thresholds), `policy`, `policy_params` (the searched parameters), `metrics`, `times`, `contact`, `observation`, `evidence_meta`, `scene_seed`, `policy_source` |
| `ego_observable.csv` | per tick: ego state, `obs_*` (what the policy was told), `seen_<actor>_{visible,rel_s,rel_t,rel_vs,rel_vt,yaw_rel,length,width}`, requested and applied controls. **The only source of model inputs.** |
| `ground_truth.csv` | per tick: true state of every actor, clearances, scene measurements. **Reference only**: used for margins, checks and audit, never for a model input. |
| `decisions.jsonl` | per tick: observation, history frames, policy output, controller state, applied and pending commands. Reference only. |

Videos and `.pkl` files are never read.

### Run rows

`source = "teammate_rcx"`. `case` is the folder name in upper case (`RC01`). `run_id = "teammate_rcx:<CASE>:<batch>:<id>"`.
`scenario = "<batch>/<shard scenario>"`; `scene_id = "teammate_rcx:<CASE>:<scenario>"`; `split_group = "<CASE>:<scenario>"`;
`base_scenario = "teammate_rcx:<CASE>"`. `world = "default"` (the source runs one world per scene).
`theta_s`: for every key of `summary.scenario` whose value is a number and which takes more than one value over the case's runs,
that run's value. Every scene of a case therefore has the same keys.
`policy_family = "<summary.policy.name>:<family>"` (for example `escape:lane_change`), because two cases use the family name `brake`
for different policies. `policy_kind` is the shard `kind`; `policy_name = "<policy_family>:<kind>"`.
`theta_p` is the searched parameters only (the shard `theta_p`, numbers only). The policy's other parameters go to `metrics` as
`policy.<key>`; `metrics` also holds `scenario.<key>`, `times.<key>`, the `carla` block and the flattened `summary.metrics`.
`cue_step` is the first tick with a `t_since_cue` value. `provenance` adds `run_dir` (relative to the root), `schema`, `scene_seed`
and `policy_source`.

**Supersession.** A `teammate_search` run of a case that `teammate_rcx` also holds is `superseded` (the source's README: a re-run
in the new format replaces the old runs).

### Policy descriptor

Values come from `theta_p` (the searched parameters) and from `policy.v_target`. `profile_policy:*` maps as the existing
`profile_policy` rule. `escape:*`: `t_react` to `t_intervene_s`, `a_brake` to `brake_1`, `t_lc` to `lc_time_s`,
`policy.v_target` to `speed_target_mps`; for `escape:lane_change` `lat_target_m = policy.esc_dir * policy.lane_w` (a fixed policy
parameter, the same in every scene). The remaining searched parameters (`shift`, `a_lc`, `a_post`) fill the generic slots.
`brake_unit_is_fraction = 0`.

### Signed margin and checks

The teammate rules above apply, with the constraints of each case read from `summary.scenario` and the label reasons, and the values
recomputed from `ground_truth.csv`. `margin_definition` stays `"proposed"`. Checks for this source: `contact_vs_label`,
`clearance_vs_label`, `hold_or_stop_vs_label`, `setup_vs_spec`, `telemetry_contiguous`, `margin_sign_vs_label`, and two new ones:
`source_evidence_flag` (a false `frames_contiguous` or `collision_sensor_ok` in `evidence_meta`; makes the run `invalid`) and
`observed_vs_truth` (where an actor is visible, its `seen_*` position differs from the ground truth by more than 0.05 m; listed,
does not change `validity`).

### Sequences (replaces the table above)

Built for `teammate_rcx` runs only, from `ego_observable.csv` only.

| array | shape | content |
| --- | --- | --- |
| `t` | [T] | seconds from the first tick |
| `ego` | [T, 5] | `speed`, `accel_long`, `accel_lat`, `ego_yaw_rel`, `ego_t` |
| `actors` | [T, K, 7] | per actor slot: `rel_s`, `rel_t`, `rel_vs`, `rel_vt`, `yaw_rel`, `length`, `width`; 0 where not visible |
| `actor_visible` | [T, K] | the source's `seen_<actor>_visible` |
| `action` | [T, 4] | `throttle`, `brake`, `steer`, `hand_brake` |
| `valid` | [T] | 1 for a real tick |

K is per case: the number of distinct `seen_<actor>` names over the case's runs (RC01 68, RC03 4). Slot order: first appearance,
reading the runs in `run_id` order and each header left to right. `feature_spec.json` lists the slot names per case. An actor a run
does not have is never visible. Everything else in the raw files is `reference_only`: `obs_*`, `phase`, `a_req`, `a_req_clipped`,
`t_des`, `t_since_cue`, `contact`, `ego_s`, frame numbers, and all of `ground_truth.csv` and `decisions.jsonl`.

`teammate_search` and `fred_scenariorunner` runs have `has_sequence = false`. The first is the old format, where observed and true
state are not separated; the teammate is re-running those cases. The second recorded no per-tick data. `feature_spec.json` states
both reasons under `sequence_missing`.

`decision_step` is the tick at which the policy is first told about the hazard: `cue_step` plus
`summary.observation.delivered_frame - captured_frame` when the summary records both, else `cue_step`.

**Audit arrays.** `telemetry/teammate_rcx__<CASE>.npz` holds, per run, `<run_id>/truth` [C, T] (the numeric `ground_truth.csv`
columns, without the per-actor columns of an actor kind that has more than four instances in the case) and `<run_id>/ego_extra`
[C, T] (the numeric `ego_observable.csv` columns that are not `seen_*`; `True`/`False` as 1/0). `telemetry_meta.json` lists the
column names of both, the phase vocabulary, and the columns that were dropped.

### History alignment and profiles (adds to the section above)

In this source a scene parameter can be invisible to the ego at the decision time (for example how far a car will intrude later).
Two scenes that differ only in such a parameter have the same observation history and are hidden worlds of one decision history.

- **Hidden-parameter test, per case and per `theta_s` key.** Take every pair of scenes that differ only in that key. Compare the
  two scenes' observation histories over the common window that ends at `decision_step`: ego speed and lateral offset, each
  actor's `rel_s`, `rel_t`, `rel_vs`, `rel_vt` and visibility, and the applied action. The key is `hidden_at_decision` when every
  such pair agrees within the tolerances (0.3 m/s, 0.5 m, 0.05 command units, equal visibility); `observable` when any pair does
  not; `untested` when no such pair exists (treated as observable). `feature_spec.json` records the result and the largest
  difference per key.
- **A matched decision history** in this source is the set of scenes of one case that have equal values of every key that is not
  `hidden_at_decision`. Its worlds are the distinct value sets of the hidden keys (`"<key>=<value>;..."`, or `default` when there
  is none).
- **One profile entry per policy**, where a policy is one `policy_family` with equal `theta_p`. The same policy run in several
  scenes of the history gives one margin per world.
- The profile row gains `scene_ids` (all scenes of the history; `scene_id` is the first) and `hidden_params`
  (key to its sorted values; empty for the other sources). `alignment` compares all member runs with a sequence.
- Status rules are unchanged. An entry tested in only some worlds of its history is therefore `unresolved`, and the coverage
  report asks for the missing runs.

### Coverage report (adds to the section above)

Per case: which scene parameters are observable, hidden or untested; boundaries along observable parameters; for hidden parameters,
the policies whose outcome changes between worlds; the policy x world runs that are missing; and, because every run of this source
uses one scene seed and has no repeat, a request for repeats of the settings nearest a boundary.

### Amendment 2026-11-17 (b): rules taken from the project definitions PDF

After re-reading `docs/spec/Recoverability_Definitions_and_CARLA_Cases.pdf`:

- **A failed yes-or-no end condition (PDF section 2.1).** The PDF stores a Boolean terminal test separately and gives the margin
  negative infinity on a failure, "not a fabricated distance". For both teammate sources: `terminal_ok` is false on such a run
  (true on a `PASS`, null when `INVALID` or when no end condition was evaluated) and `margin_signed = -1.0`, the clip floor. This
  replaces the `-0.2` rule above. A clearance or limit that is missed keeps its own measured margin.
- **Splits (PDF section 10.3).** All neighbours of one base scene (distance, delay and observation variants) must stay in one
  split. `split_strict` satisfies this; `split` (per scene) does not for a parameter sweep. The card says so and the loading
  example uses `split_strict`.
- **Actor slots and role names (PDF section 8.2).** The source names actors by role (`victim`, `esc_lead`), and a slot index
  therefore reveals the role before the hazard. `feature_spec.json` marks `actor_slots` as `reveals_role: true` per case; the card
  states it as an open point for the world-model owner.
- **Observed against true position.** In RC03 `seen_*_rel_s` differs from the ground truth by a steady 6 to 7 cm in every run. The
  `observed_vs_truth` tolerance stays 0.05 m and is not re-tuned: all 111 RC03 runs list the check, which does not change
  `validity`. The offset is reported in the card and asked of the search owner.

### Amendment 2026-11-17 (c): corrections found in an audit against the project definitions PDF

- **Entry status (replaces the status rule above; PDF sections 2.1, 2.2 and 3).** The robust margin of a policy is the smallest
  over the compatible worlds, so one valid counterexample refutes the policy, while support needs every world. The earlier rule
  called an entry `unresolved` whenever a world was missing, even when another world already refuted it. New rule, with
  `BAND = 0.03`:
  - a world's value is the smallest `margin_signed` of its valid runs with a number; the world is `inconclusive` when it has no
    such run, or when its repeats disagree in sign;
  - `refuted` when some world is conclusive and its value is below `-BAND`;
  - else `supported` when every compatible world is conclusive and the smallest value is at least `+BAND`;
  - else `unresolved`.
  `margin_robust` is the smallest value over the conclusive worlds (null when there is none). The entry gains `worlds_missing`
  (the compatible worlds without a conclusive value). `recoverable_in_library` is unchanged: true when any entry is supported,
  false when every entry is refuted, else null.
- **`split` for `teammate_rcx` is assigned per matched decision history, not per scene.** Two scenes that are hidden worlds of
  one history have the same model input; putting them in different splits would leak. The build assigns `split` for this source
  after the histories are known, with `split_group = "<CASE>:<history_id>"`. `split_strict` (per base scenario) is unchanged.
- **What "library" means for a searched source.** For `teammate_search` and `teammate_rcx` the policies are the candidates that
  were executed (a few per scene, chosen by a search that knew the scene's hidden values), not a fixed library shared by all
  histories. `recoverable_in_library = false` there means "none of the executed candidates recovered", which the PDF calls
  no witness found, not a library-exhaustive refutation. The card and `feature_spec.json` (`library_kind`: `fixed` for
  `fred_scenariorunner`, `searched_candidates` for the two teammate sources) say so.
- **Which target to train on.** `margin_signed` on a run is the margin in that run's world. Where a history has hidden worlds,
  the same input has several run-level margins; the history-level target is the entry's `margin_robust` with its `status`.
  The card's loading example shows both.

### Amendment 2026-11-17 (d): pending commands in history alignment

The world-model owner's brief asks that matched histories agree "including timing and pending commands", and the PDF (section 1)
says two states with equal poses but different queued commands are not equivalent. For `teammate_rcx`:

- `rcx.read_pending(root, run, step) -> numpy array [P, 4] | None`: the `pending_commands` of the run's `decisions.jsonl` record
  at tick `step` (`throttle`, `brake`, `steer`, `hand_brake` per pending command, in order); None when the file or record is absent.
- `profiles.history_diff` takes the two runs' pending arrays as optional arguments and adds `pending_commands` to its result: the
  largest absolute difference, or infinity when the counts differ. The tolerance is the action tolerance (0.05). It also adds
  `dt` (the difference of the two runs' tick lengths; any difference is a mismatch).
- `alignment.max_abs_diff` therefore reports `pending_commands` and `dt`, and they count for `matched` / `mismatched` and for the
  hidden-parameter test. A run without a pending record is compared on the other quantities only, and the profile's `alignment`
  gains `n_runs_with_pending`.
- The build reads each run's pending record at its `decision_step` once, in the same pass as its tables, and hands
  `{run_id: array}` to `profiles.hidden_params` and `profiles.build_profiles`.

### Amendment 2026-11-17 (e): a run that ends at a contact

Clarifies amendment (b). An end condition is **evaluated** only when the run reached the phase in which it is tested. A run
that ends at a contact never reaches its hold or settle phase, so its end conditions are not evaluated:

- `margin_signed` is the measured margin (the contact caps the clearance at 0, so a clearance with a required reserve of 2.0 m
  gives -0.4). It is not -1.0. This keeps the margin continuous as the clearance goes to zero, and matches the
  `fred_scenariorunner` source, where a run with a contact keeps its measured negative margin.
- `terminal_ok` is false: the run did not reach a supported end state.
- `margin_signed = -1.0` therefore means exactly: the run reached its end phase and a yes-or-no end condition failed there.

For the clearances of `teammate_rcx`, the margin window starts at the cue, as the source's own metric does and as the PDF
defines it (the minimum over the time from the decision onward).

### Amendment 2026-11-17 (f): which pending record is compared

Corrects amendment (d). In `decisions.jsonl` the record of tick k holds the commands of ticks k-1 and k, and the command of
tick k is the one the policy computed after its observation at k. The record at `decision_step` therefore already contains the
policy's first response, which is not part of the history `[:decision_step]`. The pending record that belongs to the history is
the one of its last tick: **`decision_step - 1`**. The build reads `rcx.read_pending(root, run, decision_step - 1)`; a run whose
`decision_step` is 0 has no pending record. Measured on the real runs: with the record at `decision_step`, 29 of 32 RC01
histories differ in pending commands only (every observation and applied action agrees exactly); with `decision_step - 1`
all 32 agree, and the hidden-parameter results are the same under both readings.

A difference in the number of pending commands is recorded in `alignment` as `pending_count_differs: true` (JSON has no
infinity); `max_abs_diff.pending_commands` then holds the largest difference over the commands both runs have, or null.

### Amendment 2026-11-17 (g): from the whole-branch review

- **Stable splits.** `split` and `split_strict` are assigned from the group name alone:
  `["train", "test", "train", "val", "train"][int(sha1(group), 16) % 5]`, where the group is `"<source>|<case>|<split_group>"` for
  `split` and `"<source>|<base_scenario>"` for `split_strict`. A group therefore keeps its split when a later delivery adds
  scenes, histories or cases. (The version-1 rule gave the pattern by position in a sorted list, so adding one group moved every
  later group.) `data/wm_dataset_v1/` is left as built; its card describes its own rule.
- **A case without a constraint table stops the build.** For `teammate_rcx`, a case that has no entry in the constraint tables
  raises an error that names the case and the tables to fill. It never yields null margins silently. The card's "How to add a new
  delivery" lists this step.
- **A text scene value that varies within a case stops the build**, because `theta_s` holds numbers only and such scenes would
  otherwise merge.
- **Validator.** It also checks, and reports as problems: `margin_signed` within [-1, 1]; on every valid run the sign of the
  margin against the label; every entry's `policy_descriptor` equal to its member runs'; `margins_by_world` equal to a fresh
  computation; a profile's `split_strict` equal to its runs'; the scenes of one `teammate_rcx` history equal in every key that
  is not `hidden_at_decision`; no profile with `alignment.status` `mismatched`; and the amendment (e) check exempts a clipped
  margin only when its `_unclipped_min` value is below -1.
- **The clearance window starts at the cue for every `teammate_rcx` case** (amendment (e) said so; RC01 measured over the whole
  run, with no difference on the current data).
- **Observed against true position, corrected numbers.** Amendment (b) said "a steady 6 to 7 cm". Measured from the dataset:
  in RC03 the median difference is 6.6 cm and the largest before the decision point is 8.7 cm; larger values (up to 70.6 cm)
  occur only after the decision point, in runs that end at a contact. The report gives the numbers before the decision point and
  over the whole run separately.
- **`terminal_ok` in words.** True when the run reached its end phase and every evaluated end condition held (every `PASS`, and a
  `FAIL` that missed a clearance or limit without a contact); false when the run ended at a contact or an evaluated end condition
  failed; null when the run is `INVALID`, has no margin, or no end condition was evaluated. It is set for all three sources.

### Amendment 2026-11-17 (h): the stable-split rule is withdrawn

Amendment (g) assigned splits from a hash of the group name so that a group would keep its split across deliveries. Built on
the real data it gave unusable proportions wherever a case has few groups: `teammate_rcx` RC01 had 2 of 32 histories in `test`,
`fred_scenariorunner` RC14 had no `test` or `val` at all, and RC10 had 1,538 of 1,850 runs in `test`. The stability it bought is
also not real: the groups themselves change with a new delivery (a scene parameter can turn out hidden once more scene pairs
exist, which merges histories and renames them).

- `split` and `split_strict` go back to the version-1 rule: within each source and case (for `split`) or each source (for
  `split_strict`), the groups are sorted by `sha1(group)` and position `i` gets `["train", "test", "train", "val", "train"][i % 5]`.
- **Splits belong to one build.** A later build with more data can move a group to another split. Train and evaluate on the
  splits of the same build; `manifest.json` names the build (`built_utc`, `code_version`). The card and the hand-off page say so.
- `terminal_ok` is null on every `INVALID` run of every source (the Fred adapter's own value is not kept on such a run), as
  amendment (g) words it.
- Everything else in amendment (g) stands.

### Amendment 2026-11-19 (i): Yige's answers (PR #25), dataset v2.1

Yige answered Q8 to Q14 on the hand-off page (PR #25, merged 2026-11-19). This amendment turns the answers that need no new
CARLA runs into dataset changes. The dataset stays in `data/wm_dataset_v2/`; `manifest.json` names it `wm_dataset_v2.1`.
Everything not named here stands.

- **Role-free actor arrays are the default model input (Q9).** Each `teammate_rcx` sequence gains three arrays:
  `actors_free` [T, K_FREE, 7] (same seven features as `actors`), `actor_free_visible` [T, K_FREE] and `actor_free_new`
  [T, K_FREE] (1 on the tick a new actor enters the slot). K_FREE = 16 for every case (the most actors visible at one tick
  in the current data is 11, in RC01).
  - Slots are assigned tick by tick, using only that tick and earlier ones, so the assignment is causal. At each tick, every
    visible actor that holds no slot is given the lowest free slot, in order of distance `hypot(rel_s, rel_t)` at that tick,
    then `|rel_s|`, then the source name (the name only breaks exact ties).
  - An actor keeps its slot while visible and for RELEASE_S = 2.0 s after it was last visible (converted to ticks with the
    run's tick length, rounded up). Then the slot is free again. An actor seen again after its slot was released is a new
    track in a new slot, and `actor_free_new` marks it. So an index never changes within one track, and the model is never
    told an actor's role.
  - Features are 0 wherever `actor_free_visible` is 0, as in `actors`.
  - When no slot is free, the actor is left out at that tick. Run field `actor_free_excluded` lists each left-out actor with
    the first tick it was left out (reference only; empty on the current data). Run field `actor_free_tracks` lists every
    track: slot, source actor name, first and last tick (reference only, for auditing).
  - The named arrays `actors` and `actor_visible` stay in the sequence files as reference and are what the hidden-parameter
    test compares. `feature_spec.json` lists `actors_free`, `actor_free_visible` and `actor_free_new` as model inputs and
    marks `actors` and `actor_visible` as reference only (`reveals_role`).
- **A robust margin that is not established is masked (Q8, Q10).** Each profile entry gains `margin_robust_complete`: true
  when every compatible world has a conclusive value (`worlds_missing` is empty). When it is false, `margin_robust` is kept
  (Q10: keep the values) but it is only an upper bound on the robust margin: the smallest over the worlds that have a value.
  A regression loss on `margin_robust` uses `margin_robust_complete` as its mask; `status` is the classification target in
  every case.
- **The limiting constraint (Q10).** Each run gains `limiting_constraint`: the key of `constraint_margins` (keys starting with
  `_` excluded) whose margin is the smallest, which is the constraint that sets `margin_signed`; when an evaluated end
  condition failed (margin -1, `terminal_ok` false without a contact), the name of the failed yes/no condition. Ties go to
  the first such key in stored order. Null when `margin_signed` is null, and null for every `fred_scenariorunner` run,
  whose records keep only the combined margin (the field spec says so).
- **History length (Q13).** Each `teammate_rcx` run gains `history_s` (= `decision_step` × `dt_s`) and `short_history`
  (`history_s` < MIN_HISTORY_S = 5.0, Yige's preferred minimum; a flag, not an exclusion). Each profile gains `history_s`
  from its `history_ref` run. Both are null for runs without a sequence.
- **The policy descriptor is documented field by field (Q12).** `feature_spec.json` gains `policy_descriptor_fields`: for
  every descriptor name its meaning, unit, scaling ("raw, not normalized") and missing-value rule (0 with mask 0), plus the
  family one-hot. It also states that every run starts its candidate policy fresh at the decision point, so this data has no
  continuing-versus-restarting or pending-command state to record for a policy.
- **Not in v2.1, because it needs Victor:** whether the controller is actually told about the hazard, and separate times for
  hazard start, detection, delivery and notification (Q11; until then the cue stays out of the inputs); impact speed, time,
  actor and impulse at first contact, and the first violated constraint with its time (Q14); five seconds of pre-roll (Q13).
  The hand-off page asks for them.
- **Validator.** It also checks, as problems: the shapes of the three new arrays; features 0 where `actor_free_visible` is 0;
  no actor in two slots at one tick; `actor_free_new` set exactly at the first tick of each track; `margin_robust_complete`
  equal to "`worlds_missing` is empty"; `limiting_constraint`'s margin equal to `margin_signed` when both are numbers (or a
  failed yes/no condition when `margin_signed` is -1); `short_history` equal to `history_s` < 5.0.

### Amendment 2026-11-19 (j): a held slot gives way to a visible actor

Amendment (i) said K_FREE = 16 leaves no actor out because at most 11 are visible at one tick. That overlooked the hold: built
on the real data, slots held for actors that were already out of view filled all 16 slots in RC01, and every RC01 run left
some visible actors out (1,339 entries; 1.5% of the visible actor-ticks inside the histories). The rule is corrected; K_FREE,
RELEASE_S and everything else in (i) stand.

- When a visible actor needs a slot and none is free, the slot whose actor has been out of view the longest (smallest last
  visible tick; ties to the lowest slot index) is released at once and given to it. A slot whose actor is visible at that
  tick is never taken.
- An actor is therefore left out only when more than K_FREE actors are visible at the same tick. On the current data that
  never happens, so `actor_free_excluded` must be empty in every run; the report states the count.
- The assignment stays causal: it uses only the current and earlier ticks.
- An actor whose slot was taken and that is seen again is a new track, as after a normal release.

### Amendment 2026-11-22 (k): dataset v3 from the 20-RC hand-off

Victor and Kent delivered all 20 RCs in one run format (`rcx-run-1`) in the repository
`chaohsuchen/Handoff-iCEM-Search-Results` (`README.md`, `docs/RUN_SCHEMA.md`, `results_search/README.md`,
`docs/handoff/PIPELINE_HANDOFF_REPLY.md`). This amendment builds dataset v3 from it. Everything not named here stands.
Items marked **(to confirm on the data)** are checked by a scan of the delivery before the code is written; the scan
result is appended below as "Scan results" and overrides the guess.

**Inputs and output**

- `--rcx-root` is `results_search/` of a clone of that repository. `--fred-root` is unchanged. `--teammate-root` is no longer
  part of the build command: the delivery re-ran its cases (RC05, RC09, RC13) in the new format. Its code path stays.
- Output folder `data/wm_dataset_v3/`; `manifest.json` names it `wm_dataset_v3` and records the commit of the delivery
  clone (`inputs_commit`, null when the root is not inside a git checkout). `data/wm_dataset_v2/` stays until v3 is
  accepted.
- The per-tick files are gzipped (`ego_observable.csv.gz`, `ground_truth.csv.gz`, `decisions.jsonl.gz`). The readers open
  the gzipped file, or the plain file when only that exists. Videos and `.pkl` files are never opened.

**Which runs**

- The run list is `summary/carla_runs.csv` (one row per run: `case`, `batch`, `role`, `current`, `evidence_dir`, ...). A row
  whose folder has no `summary.json`, and a `summary.json` under `<rc>/carla/` that no row names, are counted in the
  manifest report; neither stops the build.
- Every row becomes a run row. `superseded` = not `current`. A label other than PASS, FAIL or INVALID stops the build.
- Sequences, pending records and table checks are made only for runs that are current and not INVALID. A superseded or
  INVALID run keeps its row (label, margin from its constraint block, provenance) without a sequence.
- New run fields, all reference (never model inputs): `engine` (`victor` or `kent`, from `pass_rule_id`), `pass_rule_id`,
  `role`, `batch`, `source_history_id`, `hidden_world`, `hidden_settings`, `source_uid`, `site`, `source_split`,
  `contact_detail`, `first_violated_constraint`, `derived_cases`.
- `theta_s` is `summary.json: scenario_params`. It may now hold text values (Kent's `wx`, `mode`, `style`); the rule of
  amendment (g) that a varying text value stops the build is dropped for this source. `theta_s` is reference only.
- `theta_p` is the numeric part of `policy_params`; `policy_family` is `<policy.name>:<family>` as before; `policy_kind`
  is `candidate_kind`.

**Margins from the delivered constraint block (R1)**

For a `teammate_rcx` run the margin comes from `summary.json: constraints` alone; the per-case constraint tables of
`wmdata/margins.py` are no longer used for this source, so a new case needs no code. For each constraint:

- `op` is `>=` or `<=`, and `measured` and `required` are numbers: slack = `measured - required` (`>=`) or
  `required - measured` (`<=`). Normalised margin by `unit`: `m` -> slack / 5.0 (Q_CLEAR_M); `m/s2` -> slack /
  `required`; `fraction of the budget` -> slack. Any other unit stops the build **(to confirm on the data)**.
- `op` is `==` (contact frames, yes/no end checks, violation or tick counts): a yes/no entry, value = `passed`.
- `measured` is null on a numeric constraint (Kent's `terminal` when the run ended early): a yes/no entry, value =
  `passed`.
- `constraint_margins` keeps one entry per constraint in the delivered order: name, kind, unit, measured, required,
  margin (numeric entries) or value (yes/no entries).
- `margin_signed`: null on an INVALID run; -1.0 when a yes/no entry failed (a contact is one); else the smallest numeric
  margin, clipped to [-1, 1]. So every crash and every failed end check has margin -1.0, as in v2 (Q14).
- The margin uses each run's own `required`, so its sign agrees with the source label under the run's own pass rule
  (`victor-v1`: clearance 0.5 m; `kent-v1`: 0.05 above the reserve, clearance 0.55 m). Labels are never recomputed. The
  report counts the `kent-v1` FAIL runs that fail only inside that 0.05 band (they would pass a 0.5 m rule).
- `terminal_ok`, `limiting_constraint`: the v2 rules, read from these entries.
- `contact` = the `no_contact` constraint failed. `min_clearance_m` = the smallest `measured` of the constraints of kind
  `clearance` whose unit is `m` and whose name starts with `clearance` (for `kent-v1` plus the reserve 0.5 m).

**Histories, hidden worlds and profiles**

- The history of a run is (`case`, `scene.history_id`); its world is `scene.hidden_world` (`default` when null). The
  measured hidden-parameter search of v2 (`profiles.hidden_params`) is not run for this source: the delivery declares the
  hidden settings (`hidden_settings`, R2) and groups the runs itself.
- What stays measured: the alignment check. Inside each history every current, valid run with a sequence is compared with
  the history reference over the pre-decision window, with the v2 tolerances; the profile records the result
  (`aligned` / `misaligned` / `unverified`, largest differences). A history whose members disagree is kept and flagged,
  not regrouped.
- `feature_spec.json: hidden_params` holds, per case, the declared `hidden_settings` and, as `varies_within_history`, the
  `scenario_params` keys that take more than one value inside at least one history. A key that varies inside a history
  but is not declared hidden is listed as `undeclared_varying` and is a validator problem.
- A run without a cue (the hazard never appears in its world, or the policy never triggered): its decision step is the
  history reference's decision step, and the run carries `decision_step_from_history: true`. When no run of the history
  has a cue, the history has no decision point: its runs carry `decision_step: null`, keep their full sequence, and the
  profile's alignment is `unverified` **(to confirm on the data: whether such runs share a history with runs that have a
  cue)**.
- Policy identity, entries, statuses, `margin_robust_complete`, history splits: the v2 rules. Repeats of one policy in one
  world (role `seeds`) are merged as in v2 (smallest margin; repeats that disagree in sign make the world inconclusive).
- Splits stay by history, per case. Kent's own `scene.split` is kept on the run as `source_split` (reference).

**Sequences**

- EGO = (`speed`, `accel_long`, `accel_lat_f`, `ego_yaw_rel`, `ego_t`). The third channel changes from `accel_lat` to
  `accel_lat_f` (0.2 s trailing mean), the lateral acceleration both engines record.
- ACTION = (`throttle`, `brake`, `steer`, `hand_brake`); `hand_brake` is 0 for an engine that records none (Kent's).
  `feature_spec.json` says so per engine.
- **Units correction.** `ego_yaw_rel` and every `yaw_rel` are in degrees, positive = nose to the right, as delivered. The
  v2 and v2.1 `feature_spec.json` named the unit `rad`; the values were degrees in those versions too (the old RC03 runs
  reach 139).
- Named actors (`actors`, `actor_visible`) from `seen_*` and the role-free slots (`actors_free`, ...) as in v2.1.
- New array `policy_obs` [T, N_case]: the numeric `obs_*` columns, the observation the policy itself was given, in a
  column order fixed per case and listed in `feature_spec.json` (`policy_obs_columns`) with the unit rule of
  `summary.json: units` (angles in degrees where the delivery converted them, rates in rad/s). True/False are 1/0; an
  empty cell is 0 with `policy_obs_valid` [T, N_case] = 0. It is a model input: Kent's engine reports nearby traffic to the
  policy through these columns, and some of that traffic has no `seen_*` column **(to confirm on the data)**.
- The cue is delivered to the controller (Q15), and the decision point is the cue tick, so `cue_delivered` is 0 over the
  whole history by construction. No array is added; the card says so.
- Pending commands: the record of `decisions.jsonl` whose `frame` is the largest one not after the frame of the
  history's last tick (Kent's engine writes a record every second tick). A missing `hand_brake` is 0.
- A case's sequences are written in files of at most 200 runs, `sequences/teammate_rcx__<CASE>__<NNN>.npz`, in run_id
  order; the build keeps one file's runs in memory at a time.
- The audit arrays (`telemetry/teammate_rcx__<CASE>.npz`) are not written for v3. The raw tables are public in the
  delivery repository; `provenance.run_dir` and `manifest.inputs_commit` locate them.

**Derived cases (RC02, RC17, RC20)**

They have no runs of their own. `views.json` holds, per derived case, the delivery's definition and rule and the run_ids
of its members; each member run lists the case in `derived_cases`. RC20's library labels are copied as delivered
**(to confirm on the data: the shape of `rc17/members.json` and `rc20/members.json`)**.

**History length**

`history_s` and `short_history` keep the v2.1 rule (below 5.0 s, Yige's preferred minimum). The delivery's own flag uses
3.0 s; it is kept as `source_short_history`. Which minimum the model needs is an open question for Yige.

**Validator, card, report**

- Validator: the v2.1 checks, read from the sharded sequence files; label equals `constraints_pass` where the delivery
  gives it; margin sign agrees with the label; `policy_obs` shapes; `undeclared_varying` empty; every `views.json` run_id
  exists.
- Card: a "Changes in v3" list (new delivery, 17 cases with runs, two engines, units correction, `accel_lat_f`,
  `policy_obs`, sharded files, no audit arrays), per-engine notes, and loading examples that read the sharded files.
- Report: per case runs, histories, worlds, statuses, alignment, history length, engine.

**Size and memory**

The build stays under 1 GB of memory. The dataset size is measured after the first build; how the sequence files are
published (in the repository or as a release file) is decided then, with the numbers.

#### Scan results (2026-11-22, delivery commit `a99e742`), which override the guesses above

Scanned: every `summary.json` (24,712; all `rcx-run-1`; labels PASS, FAIL, INVALID only; `constraints` null exactly on
the 108 INVALID runs) and the tables of 25 current runs per case. 21,471 runs are current and not INVALID.

1. **Constraint units: confirmed.** Numeric: `m` (`>=` and `<=`), `m/s2` (`<=`), `fraction of the budget` (`>=`).
   Yes/no (`==`): `frames`, `ticks`, `violations`, `bool`. `measured` is null only on Kent's `terminal` (8,287 runs, always
   `passed` false). 931 `kent-v1` FAIL runs fail only inside the 0.05 band.
2. **The delivered `history_id` is not a history key by itself.** In Kent's cases the same id is reused across batches for
   different scenes (`vsearch` against `vsearch_rear`: a rear vehicle present or not, other speeds), and in RC19 one id
   holds the look-alike variants (`scenario_params.case` A to D, S). Rule, replacing "The history of a run is (`case`,
   `scene.history_id`)":
   - the history of a run is (`case`, `scene.history_id`, V), where V is the values of the `scenario_params` keys that
     are not in the run's `hidden_settings`, are not `seed`, and take more than one value among the current valid runs
     that share (`case`, `scene.history_id`). A source id whose runs agree on all such keys gives V empty and one history.
   - `history_id` of a profile is built from these three parts; `source_history_id` keeps the delivered id.
   - `seed` (roles `seeds`, Victor's cases) never splits a history: its runs are repeats.
   - `undeclared_varying` is therefore empty by construction; `feature_spec.json: hidden_params` lists per case the keys
     that split a source id (`split_keys`) with the number of source ids they split. This gives about 818 histories, not
     721; RC19's variants are separate histories that share a `source_history_id`. Whether variants of one source id look
     the same before the decision point is not measured in v3 (a later amendment; the card says so).
3. **The decision point belongs to the history, not the run.** Inside a history the cue tick is the same for every run in
   15 cases, but differs by up to 0.2 s in RC14 and 0.9 s in RC16 (the policy decides when it triggers), and 955 runs
   have no cue. Rule, replacing the no-cue paragraph above:
   - `cue_step` is the run's own first tick with `t_since_cue` (null without a cue).
   - `decision_step` of every run of a history is the smallest `cue_step` among the history's current valid runs with
     tables. A policy that triggers later is a policy with a delay.
   - A history none of whose runs has a cue (the hazard never appears, or no policy triggered: 891 runs in RC07, RC10,
     RC11, RC12, RC18, RC19; all are Kent's): the decision step is the first tick with `sim_time` >= 0, the end of the
     pre-roll in Kent's engine. A Victor history without a cue has no decision step.
   - `decision_step_source` on the run: `cue` (its own cue tick), `history` (another member's), `preroll_end`, or null.
   - `history_s` = `decision_step` x `dt_s`, as before.
4. **Runs that end before the decision point.** Some RC12 and RC19 runs (about 15 % of a sample, site D2) leave the
   corridor during the pre-roll and end before `sim_time` 0, labelled FAIL. They say nothing about a policy. A run whose
   table has fewer ticks than its `decision_step` + 1 gets the check `ended_before_decision`, validity `invalid`, no
   sequence, and stays out of the profiles; its label is kept.
5. **Repeats are shifted starts in Kent's cases** (run names end `_x+0.60_v+0.15`; role `seeds`). Every one matches a base
   run's history, world and policy, so they merge as repeats under the v2 rule. The alignment status of a history is
   computed from its non-`seeds` runs; the `seeds` runs are compared too and their largest differences are recorded
   separately (`repeats_max_abs_diff`), because a 0.6 m shift is larger than the 0.5 m position tolerance by design.
6. **Background traffic: confirmed.** RC07, RC10, RC11, RC14, RC15 and RC19 have vehicles (`bg_*`) in `ground_truth.csv`
   that have no `seen_*` column; the policy is told about them through its neighbour slots (`obs_La0_*`, `obs_Ra1_*`,
   ...). So `policy_obs` is a model input. `policy_obs_valid` is uint8.
7. **Named actor arrays are not stored in v3.** RC09 has 348 distinct `seen_*` actors over its runs and RC01 has 69, so a
   per-case named array is mostly empty and too large. The sequence files hold the role-free arrays only
   (`actors_free`, `actor_free_visible`, `actor_free_new`); `actor_free_tracks` on the run names the source actor of
   every track. At build time the role-free arrays are still checked cell by cell against the run's own `seen_*`
   columns, and a mismatch stops the build. The alignment check compares, per actor name, the pre-decision window of the
   actors visible in it. It runs case by case inside the table pass, and the windows of a case are freed before the
   next case. The validator's comparison with the named arrays is dropped (it has nothing to read); its other
   role-free checks stay. The most actors visible at one tick in the sample is 15 (K_FREE stays 16).
8. **Text scene values: confirmed** (weather `wx`, vehicle blueprints `*_bp`, RC15 `mode` and `style`, RC19 `case`).
9. **Derived cases.** `rc02/members.json` and `rc20/members.json` list run folders per scene; `rc17/members.json` lists
   label counts per delay and `contrasts[]` with the run folder of every delay. `views.json` keeps each file's
   `definition`, `rule` and its other top-level summary keys as delivered, plus `run_ids`: every run folder named
   anywhere in the file, as our run_ids. RC20's per-scene library labels are copied with the folders replaced by run_ids.
10. **Engines.** Tick 0.05 s in both. Run length 11 to 500 ticks. Kent's `scene_seed` is an object; it is kept as
    delivered in `provenance`. Kent's own split is by site (`train` / `heldout`).

### Amendment 2026-11-22 (l): a hidden world that is visible before the decision point is a separate history

The first v3 build flagged 140 of 857 histories `misaligned` (RC14: 75 of 90, RC12: 30 of 42). Checked on the tables:
inside one hidden world the runs' pre-decision windows are identical; between worlds they differ. In RC14 the declared
hidden setting `bike_fast` changes where the motorbike is and whether it is visible 1.4 s before the decision point
(`seen_bike_rel_s` differs by 29.7 m). In RC12 the world with another `intrude` / `psi_rest` already shows the victim
turning at the last tick before the cue (`seen_victim_rel_vt` 0.31 m/s, yaw 0.93 deg). A world the history tells apart
is not a compatible hidden world (the definition: worlds compatible with what was observed), so a profile that merges
them is too pessimistic. Rule, added to "Histories, hidden worlds and profiles":

- After the decision steps are set and before the alignment check, the hidden worlds of each history are grouped by what
  was observed. Per world, its representative is the first current, valid, non-`seeds` run with a window that did not end before the
  decision point (run_id order).
  Worlds are taken in sorted order; a world joins the first group whose first world's representative its own
  representative matches within the alignment tolerances (`profiles.within_tol` on `history_diff`, pending commands not
  compared), else it starts a new group. A world without a representative stays in the first group.
- A history with one group is unchanged. A history with more groups is split: group k (from 0, in order of creation)
  becomes the history `<history_id>#obs<k>`; every current run of a world of the group, INVALID ones included (a superseded run has no history),
  gets that `history_id`. The profile keeps `source_history_id` and gains `observed_group` (k, null when the history was
  not split) and `split_from` (the history id before the split, null when not split).
- The decision step of the runs is not recomputed after a split: it stays the smallest cue step of the history before
  the split, which is at or before every cue of every group.
- The alignment check then runs on the histories after the split, as before.
- `feature_spec.json: hidden_params` gains per case `observable_before_decision`: the number of histories split, the
  number of histories after the split, and for each hidden setting whose value differs between two groups of one
  history the number of histories where it does (a setting that only ever differs together with others is listed with
  them; this is a count of co-occurrence, not proof of which setting is visible).
- The report has one table of these counts per case, and the card says in "Known limits" that the delivery's declared
  hidden settings are not all hidden before the decision point, with the two examples above.
- Validator: `observed_group` and `split_from` are both null or both set; a `#obs` history id has a `split_from` whose
  runs' `source_history_id` equals the profile's.

### Amendment 2026-11-22 (m): fixes after the independent review of the first v3 build

An independent reviewer recomputed the first v3 build from the raw delivery (all 24,712 run rows, all 21,471 current
valid runs' decision steps, 1,190 runs' sequences cell by cell, all 939 profiles) and found no difference from the
package's output. Its findings are about rules, and this amendment changes those rules.

- **`policy_obs` leaves out the copies of reference-only columns.** `obs_t` (the CARLA clock, equal to `sim_time`),
  `obs_frame` (the CARLA frame number) and `obs_s` (the absolute road position, equal to `ego_s`) are in the policy's
  observation in Victor's cases. They differ between runs of one history at the same tick (RC13: 410.57 s against
  566.36 s), so they identify the run and its batch and could leak the label. They are not `policy_obs` columns;
  `feature_spec.json: policy_obs_excluded` lists them with the reason. Kent's cases have no such column.
- **Splits are by delivered history id.** `split_group` of a `teammate_rcx` run is `<CASE>:<source_history_id>`, so
  every history cut from one delivered id is in one split: RC19's look-alike variants (measured by the reviewer: 69 of
  92 variant pairs look the same before the decision point, and 36 of those pairs were in different splits), the
  `#obs` groups of amendment (l), and Kent's batches that reuse an id. Validator: a profile's runs all carry that
  `split_group`. Not enforced: that an RC19 history is in the same split as the RC03, RC07 or RC10 scene it imitates;
  the card says so.
- **The worlds of a history are grouped by what the world shows.** `split_observed_worlds` compares only the actor
  quantities (`rel_s`, `rel_t`, `rel_vs`, `rel_vt`, visibility). The ego state and the actions belong to the policy: in
  RC13 one history was split only because one world's representative run had eased off the throttle before the cue.
- **A policy that acts before the cue sets the decision point.** 13 RC13 runs leave the phase `follow` for `yield` 3 to 4
  ticks before the first `t_since_cue` (measured on all 20,947 runs with a sequence; no other case has one). A run's
  `act_step` is its first tick whose `phase` is not a pre-decision phase (`follow` in Victor's engine; `prefix` and
  `before_trigger` in Kent's; an empty cell). The decision step of a history is the smallest `cue_step` or `act_step`
  among its current valid runs with tables. `decision_step_source` gains the value `act` (the run's own first policy
  tick, before any cue). The pre-roll-end rule for a history without either is unchanged.
- **A hidden world written as JSON text is parsed.** Victor's `scene.hidden_world` is JSON text, so `{"dart_dist": 12}`
  and `{"dart_dist": 12.0}` were two world names for one world (RC13: 48 names for 40 worlds). The text is parsed and
  named as a dict is.
- **`sim_time` is read as float64**, so `t` has no float32 jitter from Victor's large clock values.
- **`views.json`** gains `superseded_run_ids` per derived case: the delivery wrote its views before its longer pre-roll
  batches, so some members are superseded runs (RC20: 185 of 370).
- **Card.** It gives the number of histories with a profile and, separately, the histories that hold only runs that
  ended before the decision point.

Not changed, recorded in the card as known limits: Kent's pre-cue steering differs by about 0.1 between runs of one
world, above the 0.05 action tolerance, so some histories stay `misaligned` on `action` alone; the RC12 world groups
differ by a median 0.307 m/s in `rel_vt` at one tick against a tolerance of 0.3.
