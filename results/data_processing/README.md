# Results: compact counts of `wm_dataset_v3`

Measured from the built dataset `data/wm_dataset_v3` (built 2026-11-22T23:47:41Z from code `1488f61`, delivery commit
`a99e7428500eda601a0f340042fb0834ae980fde`) with

```
python release/data_processing/tools/count_summary.py data/wm_dataset_v3 --out release/data_processing/results
```

which reads `manifest.json`, streams `runs.jsonl.gz` and `profiles.jsonl`, and checks the streamed counts against
`manifest.json` (they matched).

| file | content |
| --- | --- |
| `wm_dataset_v3_counts_by_case.csv` | per source and case: runs, superseded, current, INVALID, default set (PASS / FAIL), ended before the decision point, with a sequence, histories with a profile, entries by status, histories by `recoverable_in_library` and by split |
| `wm_dataset_v3_reconciliation.json` | the run-count chain from the delivery index to the profile entries |

These are real counts of the real dataset (not synthetic). The dataset itself is not in this release.
