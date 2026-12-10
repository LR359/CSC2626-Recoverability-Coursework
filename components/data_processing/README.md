# Recovery-supervision data processing

`wmdata` transforms labelled CARLA policy runs into recovery profiles, causal observation histories and model-input sequences. It computes signed constraint margins, preserves validity and missing-evidence masks, and records provenance-aware splits.

## Pipeline

1. Load native run records and evaluator outcomes.
2. Check physical validity, terminal conditions and observation alignment.
3. Construct policy-conditioned recovery profiles across recorded worlds.
4. Export role-free actor features, action histories, target masks and split metadata.
5. Validate the resulting dataset and generate coverage summaries.

Unresolved evidence remains unknown; it is never converted into a negative recovery label. Archive prediction and controlled motorway/pedestrian experiments use distinct datasets and target contracts.

## Run from the project root

```bash
python -m pip install -r requirements/offline.txt
python scripts/coursework.py quickstart
python -m pytest tests/data_processing -q -p no:cacheprovider
python scripts/coursework.py build --input /path/to/run-records --output /path/to/new-dataset
```

Quickstart processes a synthetic fixture. Full dataset construction requires the native inputs described in the reproduction guide. Seven optional tests require external datasets.

## Implementation

| Module | Purpose |
|---|---|
| `rcx.py`, `fred.py`, `teammate.py` | Native record adapters; module names preserve source compatibility |
| `margins.py`, `checks.py` | Constraint margins and evidence validity |
| `profiles.py`, `sequences.py` | Recovery profiles and causal input sequences |
| `descriptors.py`, `splits.py` | Policy descriptors and split construction |
| `build.py`, `validate.py`, `report.py` | Dataset construction, validation and reporting |
| `mining/contract.py` | Recovery classification contract |

See [dataset documentation](../../docs/data_processing/dataset/WM_DATASET_V3.md), [interfaces](../../docs/data_processing/INTERFACES.md), [asset instructions](../../docs/DATA.md), and the [project reproduction guide](../../docs/REPRODUCING.md). Historical dataset specifications retain their original source identifiers for traceability.
