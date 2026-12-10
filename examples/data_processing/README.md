# Examples: SYNTHETIC fixture and its smoke output

Everything in this folder is **synthetic**: invented values written in the delivery's run format (`rcx-run-1`) by
`wmdata/fixtures.py`. It is not CARLA output and not experimental evidence. It exists to show the input and output
formats and to check the code paths.

| path | what |
| --- | --- |
| `synthetic_rcx_fixture_results_search/` | the fixture input: a fake `results_search/` root with 13 runs of RC01 (Victor's engine) and RC10 (Kent's engine), the index `summary/carla_runs.csv`, and a view `rc02/members.json`. One RC01 run has plain (not gzipped) tables |
| `synthetic_smoke_dataset/` | what `wmdata.build` writes from it (`runs.jsonl.gz`, `profiles.jsonl`, `scenes.jsonl`, `sequences/*.npz`, `feature_spec.json`, `views.json`, `telemetry_meta.json`, `manifest.json`) |
| `expected_smoke_summary.json` | `python -m wmdata.smoke --summary-json ...` |
| `expected_smoke_output.txt` | the printed output of `python -m wmdata.smoke` |

What the fixture contains on purpose: three policies in one history with a seeds repeat and a later-cueing run
(`h01`); a superseded run and an INVALID re-run (`h02`); a Victor history without a cue (`h03`); a Kent history in two
hidden worlds, the same delivered id with a rear car in another batch (a separate history), a shifted-start repeat,
and a history without a cue with a run that ends in the pre-roll (`B_benign`).

Regenerate (the fixture and the summary are deterministic; `manifest.json` has a build time and a code version):

```
python -m wmdata.smoke --keep /path/to/empty/folder --summary-json /path/to/summary.json
```

Check the committed dataset copy:

```
python -m wmdata.validate release/data_processing/examples/synthetic_smoke_dataset
```

The built copy has no empty `telemetry/` folder (git does not keep empty folders); the validator does not need it.
