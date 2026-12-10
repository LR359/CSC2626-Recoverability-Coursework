# Reproduction
Run everything from the repository root. Outputs go to `results_search/` (ignored by git).

## Surrogate search (CPU, no simulator)
Engine A (RC01, 03, 04, 05, 06, 09, 13):

    python tools/run_cem.py --case rc01 --pop 48 --iters 8 --seeds 2
    python tools/run_boundary.py --case rc01 --batch boundary_r1

Engine B (RC03, 07, 08, 10, 11, 12, 14, 15, 16):

    python -m search.pipeline rc07 --stage random --n 288 --seed 73 --batch vsearch --workers 9
    python -m search.pipeline rc07 --stage presets --batch vsearch --workers 9
    python -m search.pipeline rc07 --stage boundary --round 1 --k 6 --batch vsearch --workers 9

The Engine B pipeline checkpoints to `partial_*.jsonl` and resumes. A bounded run: add `--n 8 --limit 1 --workers 1`.
These commands are the documented examples; budgets and seeds of every published batch are not listed here.

## CARLA verification
Needs CARLA 0.9.15 running with rendering, `pip install -r requirements-carla.txt`, and for Engine B ScenarioRunner
v0.9.15 (set `CARLA_ROOT`, `SCENARIO_RUNNER_ROOT`). Some scenes need CARLA AdditionalMaps.

    # physics settings used for the project's runs
    export RC_SUBSTEP=0.002 RC_BRAKE_SCALE=3.0 RC_BRAKE_CAP_MAX=0.85
    # Engine A
    python tools/verify_carla.py --case rc01 --batch baseline --port 2000 --shard 0 --nshards 1
    # Engine B
    python carla_rc/teachers/carla_verify.py select --rc rc07 --batch vsearch
    python carla_rc/teachers/carla_verify.py run --rc rc07 --batch vsearch --port 2000 --shard 0 --of 1
    # common record format and check
    See ../../../docs/REPRODUCING.md for the copy-only normalization, explicit status index, and nonzero-population checker commands.

Note: `RC_BRAKE_SCALE=3.0` increases the simulated vehicle's brake torque (default 1.0).
Finished candidates are skipped on restart. `RC_RESTART` may point to your own server-restart script
(`restart_srv.sh PORT TOWN`); none is shipped. `run_v2.py` is the legacy driver that produced `results_v3/`.
