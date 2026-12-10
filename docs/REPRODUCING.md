# Reproduction commands and scopes

Run commands from the repository root using the environments in `ENVIRONMENTS.md`.

| Command | Operation |
|---|---|
| `python scripts/coursework.py quickstart` | Processor synthetic smoke, native-format/search regression, integration contracts; no GPU/CARLA |
| `python scripts/coursework.py test --suite all` | All curated processor and release tests |
| `python scripts/coursework.py train --study synthetic` | `RecoveryNetwork` debug GRU + `native_profile_loss` + AdamW finite optimizer step |
| `python scripts/coursework.py demo --study archive --mode replay` | Held-out sequence → original adapter/normalizer → T checkpoint; cached-input and saved-output parity |
| `python scripts/coursework.py demo --study motorway --mode replay` | Recurrent student and three-check reference selector |
| `python scripts/coursework.py evaluate --study archive` | Same frozen inference evaluation; no train/test reselection |
| `python scripts/coursework.py reproduce --study all --from saved-predictions` | Recompute corrected archive and controlled grouped effects/intervals |
| `python scripts/reproduce_additional.py` | Recompute newer motorway selection and structured-target accounting |
| `python scripts/check_release.py` | Offline release gates, manifest and source-syntax checks |

## Full archive training

```
python scripts/train_archive.py --data-root /path/to/accepted-assets --config configs/original/mission22_full/direct_archive_v1.json --output /path/to/new-fit --arm T --seed 11 --check-inputs
python scripts/coursework.py train --study archive --data-root /path/to/accepted-assets --config configs/original/mission22_full/direct_archive_v1.json --output /path/to/new-fit --arm T --seed 11
```

The second command calls the corrected `lineage_direct_study_v1.train_fit`, including role-guarded candidate masks, paired schedule, original architecture, AdamW, gradient clipping, warmup, and validation selection. It executes the **initial 30-pass fit**, not an entire 20-fit completed study. Repeat all G/T/L/C × 11/23/47/71/101 in their own fresh outputs. The retained `extension_required` function makes the shared paired 30→100-pass decision; a per-fit request to extend is refused. Add `--campaign` to the direct `scripts/train_archive.py` command to execute all 20 paired fits, compute the original shared extension rule, extend all fits to 100 passes if required, and freeze every best checkpoint before test access. The retained evaluator supplies the corresponding held-evaluation logic; the portable command reports training completion separately from evaluation. Saved final 100-pass results are already reproducible without fitting. No fresh full campaign was run for packaging.

## Full controlled training

```
python scripts/train_controlled.py --data-root /path/to/frozen-motorway-inputs --output /path/to/new-motorway-fit --arm equal_label_causal --seed 17
```

This executes the 600-update motorway learner, preserving the original data/config/source gates in a separate workspace. Source registrations include some otherwise unused support modules: they are retained because original gate hashes depend on them. The pedestrian `course_pedestrian_belief` model, `learning.fit`, registered campaign and evaluation remain in the source tree; full pedestrian recollection/training additionally needs its external development datasets, registration and checkpoints. Its accepted numeric results are covered by offline reproduction.

## Source index and copy normalization

```
python components/policy_search/tools/index_runs.py --root /path/to/results_search --output /path/to/new-index --status-manifest /path/to/rc_status.json
python components/policy_search/tools/check_all.py --root /path/to/results_search --expected-count 100 --header-sample 1.0
python components/policy_search/tools/unify_runs.py --root /path/to/raw --output /path/to/new-normalized --unresolved unknown-v1
python scripts/coursework.py build --input /path/to/team-handoff --output /path/to/new-dataset
```

`evidence_dir` is relative to the parent of the indexed results root, matching the handoff convention. An empty supersession manifest is allowed only with explicit `--new-collection`. Empty runs or worker failures return nonzero. Outputs must be fresh; raw inputs are never normalized in place. The unknown compatibility sidecar is preserved separately from the legacy processor schema.

## Optional CARLA collection

Prepare the source-declared simulator and a running server in an independent process. The compact example configuration specifies the candidate file, fresh output directory and server port for the retained native verifier:

```
python scripts/coursework.py collect --component policy-search --case rc01 --config configs/collection_rc01.json
```

The wrapper rejects a missing CARLA module/config before invoking `tools/verify_carla.py`; it does not treat the surrogate as physical evidence. Specify existing surrogate `candidates` and a fresh external `output` in the JSON for production collection. The server/map/environment requirements remain in the component README. This command has not been physically executed as part of the release validation.
