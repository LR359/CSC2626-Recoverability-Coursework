# Interfaces

## Inputs
- Scene parameters `theta_s` (dict). Engine A: `SCEN` / defaults in `search/cases.py` and `rcx/scenarios.py`;
  a JSON file `{name: theta_s}` can replace the list (`tools/run_cem.py --scen-file`).
  Engine B: scene specs in `carla_rc/teachers/scenarios.py` and `rc*.py`; cases in `search/kent_cases.py`.
- Policy: a family name and parameters `theta_p` (bounds in `search/families.py`, `search/cases.py`,
  `carla_rc/teachers/options.py`).

## Search outputs
- `tools/run_cem.py` -> `results_search/<rc>/search/<batch>/{scenarios,profiles,candidates}.json`, `rollouts.pkl`.
- `search.pipeline` -> `{scenarios,profiles,candidates}_<tag>.json`, `runs_<tag>.jsonl` (every evaluated policy).
- Surrogate verdicts only rank candidates. They are never CARLA labels.

## CARLA run record (`rcx-run-1`), consumed by data processing
One folder per run: `summary.json`, `ego_observable.csv.gz`, `ground_truth.csv.gz`, `decisions.jsonl.gz`.
- Learner inputs: `ego_observable.csv.gz` and `decisions.jsonl.gz` only. `ground_truth.csv.gz` is hidden information.
- `label`: PASS (all constraints passed) / FAIL / INVALID (scene did not match its declared setup; no margin).
- IDs: `run_id`, `variation_id`, `scene.history_id`, `scene.hidden_world`. Split by scene / history, not by run.
- `constraints`: list of `{name, kind, measured, required, op, unit, passed}`.
- Units: s, m, m/s, m/s^2; angles in degrees (positive = nose right) in the CSV angle columns; tick 0.05 s.
  Use `t_since_cue` as the common clock (empty before the cue; never set if the policy did not trigger).
- `pass_rule_id` (`victor-v1` = Engine A, `kent-v1` = Engine B). The engines use different rules: Engine B applies
  a 0.05 m margin over a 0.5 m clearance reserve with look-ahead and end-state checks. Do not pool or compare labels
  across engines without this field.

`python examples/make_synthetic_run.py OUT` writes a synthetic (invented) record showing the keys.
It is a format fixture only, not experimental evidence, and does not contain every field of a real run.
