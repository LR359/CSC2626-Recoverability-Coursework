# Recovery-condition scenarios and constrained policy search (CARLA 0.9.15)

Scenario generation and constrained policy search for *Recoverability-Preserving World Models
for Safety-Critical Imitation Learning*. It contains source code, the small configurations it needs and tests.
**The generated dataset (candidates, CARLA runs, videos) is not part of this repository.**

## Layout
| path | content |
|---|---|
| `search/` | CEM / iCEM / MPPI (`cem.py`), surrogate simulators, cases, search pipeline |
| `rcx/`, `rc01/` | Engine A: CARLA scenes, policies, controller, evaluation, run records (RC01, 03, 04, 05, 06, 09, 13) |
| `carla_rc/` | Engine B: CARLA environment, scenes, event-driven policies, surrogate, verification |
| `RC_scenarios_HighwayEnv_CARLA.ipynb` | only the code cells Engine B loads at run time; other cells are blank |
| `tools/` | search and CARLA entry points, boundary configs, run-format conversion and check |
| `results_v3/` | small CARLA calibration files loaded by the surrogates |
| `scripts/`, `tests/`, `examples/` | smoke test, tests, synthetic fixture |

The original package paths are kept so imports and behaviour are unchanged (they map to `src/scenarios` and
`src/policy_search` of a shared layout).

## Quick start (no simulator)
Python 3.10, from this component directory:

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest -q tests
    python scripts/smoke.py

See `docs/reproduction.md` for full runs, `docs/interfaces.md` for inputs and outputs, and `docs/release_manifest.md`
for what was and was not tested.

No license has been chosen yet; all rights are reserved by the authors.
