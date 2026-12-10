# Data-processing reproduction

Run from `components/data_processing` or set `PYTHONPATH=components/data_processing` from the project root. Python 3.12 or 3.13 with NumPy is sufficient. See [project commands](../REPRODUCING.md) for the integrated pipeline.

## Level 1: smoke (synthetic, seconds)

```
python -m wmdata.smoke
python -m wmdata.smoke --keep /path/to/empty/folder --summary-json /path/to/summary.json
```

Input: the SYNTHETIC fixture from `wmdata/fixtures.py` (a copy is in `examples/synthetic_rcx_fixture_results_search/`).
Output: printed summary; with `--keep`, the fixture in `<folder>/input/results_search/` and the built dataset in
`<folder>/wm_dataset_smoke/`. Expected: `examples/expected_smoke_output.txt` and `examples/expected_smoke_summary.json`
(the summary JSON has no time stamps or paths and should match exactly). Acceptance: exit code 0, last line
`RESULT: PASS (validator problems 0, smoke checks failed 0)`.

The committed example dataset can also be re-validated directly:

```
python -m wmdata.validate release/data_processing/examples/synthetic_smoke_dataset
```

## Level 2: one real case (bounded, needs the delivery)

Build one case from the real delivery into a scratch folder and compare it with the frozen v3 dataset:

```
python -m wmdata.build --rcx-root <clone of the delivery at a99e742>/results_search --out /path/to/scratch/rc01_build --cases RC01
python -m wmdata.validate /path/to/scratch/rc01_build
```

`--cases` takes a comma-separated list (`RC01,RC10`). For this release RC01 was built this way (402 runs, about 40 s,
peak working set 161 MB on Fred's laptop) and compared with `data/wm_dataset_v3` and its sequence files: run rows,
profiles, scene rows and 3,312 sequence arrays were identical, except that the family one-hot at the end of
`policy_descriptor` is shorter in a one-case build (it spans the families of the whole build). The comparison script
is `release_out/logs/helpers/compare_case.py` on branch `fred-release` (a log helper, not part of the component).

## Level 3: the full dataset `wm_dataset_v3`

### Inputs

| input | where | how to get it |
| --- | --- | --- |
| the hand-off delivery | `<clone>/results_search` | clone `chaohsuchen/Handoff-iCEM-Search-Results` (private to the team; ask its owners for access) and check out `a99e742` (`a99e7428500eda601a0f340042fb0834ae980fde`, `manifest.json` `inputs_commit`) |
| Fred's ScenarioRunner records | `mining/results/carla_scenariorunner/` | tracked in Fred's repository (14 MB); not in this release ZIP |

No other input, no config file, no seed: the build is deterministic (splits use sha1 of the group names).

### Commands

```
python -m wmdata.build --rcx-root <clone>/results_search --fred-root mining/results/carla_scenariorunner --out data/wm_dataset_v3
python -m wmdata.validate data/wm_dataset_v3
python -m wmdata.report data/wm_dataset_v3 --out docs/dataset
```

- `build` writes the dataset folder and prints the manifest counts. Any root may be left out, but not all;
  `--teammate-root` reads the older `teammate_search` layout (not used for v3).
- `build` refuses to overwrite a folder that holds files other than dataset files; it deletes and rewrites a folder
  that holds only dataset files. There is no resume: a stopped build is started again.
- `validate` prints one problem per line and exits 1 when there is any; on a clean folder it prints
  `<folder>: no problems` and exits 0.
- `report` writes `WM_DATASET_V3.md` (the card) and `WM_COVERAGE_REPORT_V3.md` into `--out`.

### Resources (measured once on Fred's laptop, not re-measured for this release)

About 15 minutes, about 700 MB peak memory, single process. Output 722 MB, of which 688 MB are the sequence files
(110 shards). CPU only.

### Outputs

`data/wm_dataset_v3/` (section 3 of `INTERFACES.md`). In Fred's repository everything except `sequences/` is tracked
(about 33 MB). The sequence files are a GitHub release asset of Fred's repository (private): tag `wm-dataset-v3`,
`wm_dataset_v3_sequences.zip`, sha256 `bc75049b9e1d63d53f9d3d05f5358b87a383e822645f3bf7d705839ffea5ce14`; extract it
into `data/wm_dataset_v3/` so that the files sit in `data/wm_dataset_v3/sequences/`. Access depends on the owner
sharing the repository; do not assume a public download.

### Acceptance

- `python -m wmdata.validate data/wm_dataset_v3` prints `data/wm_dataset_v3: no problems` (exit 0).
- The counts match `results/wm_dataset_v3_counts_by_case.csv` and `results/wm_dataset_v3_reconciliation.json`;
  `python release/data_processing/tools/count_summary.py data/wm_dataset_v3 --out <folder>` recomputes both and checks
  them against `manifest.json` (exit 1 on a mismatch).
- `built_utc` and `code_version` in `manifest.json` differ from the frozen build; every count should be equal.

## Count reconciliation (v3, verified from `manifest.json` and `runs.jsonl.gz` for this release)

| step | runs |
| --- | ---: |
| run folders in the delivery index (`summary/carla_runs.csv`) | 24,712 |
| current (not superseded); the team's "21,577 runs" | 21,577 |
| current and not INVALID (default set) | 21,471 |
| with a sequence (524 end before the decision point: RC12 256, RC19 254, RC18 14) | 20,947 |
| histories with a profile | 938 |
| profile entries: 2,634 supported, 5,277 refuted, 1,205 unresolved | 9,116 |
| plus Fred's ScenarioRunner source (`fred_scenariorunner`; 2,993 current, 316 profiles, no sequences) | 5,351 |

Per case: `results/wm_dataset_v3_counts_by_case.csv`.

These counts describe the broader delivery dataset. They are a different programme from the 3,096 controlled
finite-controller executions the team used to train and evaluate its models; this release does not connect the two.
