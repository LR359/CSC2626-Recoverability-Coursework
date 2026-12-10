# Release manifest
Source: internal research repository, commit a99e74285.

## Adapted
- Notebook: cells not loaded at run time blanked; all outputs and metadata removed. Loaded cells unchanged.
- New: `README.md`, `docs/`, `scripts/smoke.py`, `tests/`, `examples/`, `requirements*.txt`, `.gitignore`.
- All other files are unmodified copies.

## Left out
Generated candidates, CARLA runs, videos, result summaries, internal notes, cluster scripts, one-off batch builders,
dataset-delivery tools, the free-form policy pilot and the experimental program search.
Consequence: Engine A's pilot family `free` (not part of the structured searches) is not available.
`tools/unify_runs.py` and some docstrings may mention files or tools that are not included.

## Tested (Python 3.10, clean copy, no simulator)
| command | result |
|---|---|
| `python -m pytest -q tests` | 6 passed, exit 0 |
| `python scripts/smoke.py` | exit 0; 17 evaluations, surrogate verdict PASS |
| `python tools/run_cem.py --case rc01 --pop 8 --iters 2 --seeds 1 --scen-file one.json --out smoke_out/cem` (`one.json` = `{"baseline": {}}`) | exit 0; 105 rollouts, 6 candidates |
| `python -m search.pipeline rc07 --stage random --n 8 --limit 1 --workers 1 --out <dir>` | exit 0; 1 variation in 609 s; 5 candidates plus 15 hidden-world entries |
| `tools/run_cem.py --help`, `tools/run_boundary.py --help` | exit 0 |

These are surrogate results with reduced budgets, not CARLA labels. The Engine B test is slow (about 10 minutes
on one worker) even for one variation.

## Not tested
- Any CARLA execution from this release (Engine A, Engine B, calibration).
- `tools/run_boundary.py` beyond `--help`; `search/rc19_batch.py`; `tools/unify_runs.py` / `index_runs.py` on real runs.
- Installation in a new environment on another machine.
- Reproduction of any reported number.

## Before publishing
- Team approval of contents and license; check redistribution terms of any third-party material.
- Source comments and identifiers still contain two team members' given names (e.g. `kent_cases.py`, `victor-v1`).
