"""Simulator-free tests of the released code."""
import json, os, subprocess, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "examples")]
from search.cem import cem, icem, mppi  # noqa: E402
from search.families import FAMILIES, decode_spec  # noqa: E402


def quad(u):
    return float(((u - 0.7) ** 2).sum())


def test_optimisers_stay_in_unit_box_and_improve():
    for opt in (cem, icem, mppi):
        log = []
        u, c, hist = opt(quad, 2, np.random.default_rng(0), pop=32, iters=8, log=log)
        assert all((x >= 0).all() and (x <= 1).all() for x, _ in log)
        assert c < 0.02 and all(b <= a for a, b in zip(hist, hist[1:]))


def test_icem_same_seed_same_result():
    a, b = (icem(quad, 3, np.random.default_rng(5), pop=16, iters=4) for _ in range(2))
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]


def test_icem_early_stop():
    assert len(icem(quad, 2, np.random.default_rng(0), pop=16, iters=9, stop=lambda h: True)[2]) == 1


def test_decode_respects_bounds_and_clips():
    for spec in FAMILIES.values():
        n = len(spec["names"])
        for u, bound in ((np.full(n, -1.0), spec["lo"]), (np.full(n, 2.0), spec["hi"])):
            assert [decode_spec(spec, u)[k] for k in spec["names"]] == bound


def test_surrogate_smoke_is_deterministic():
    from smoke import run
    a, b = run(), run()
    assert a == b and a["evaluations"] > 0 and np.isfinite(a["robust_cost"])
    json.dumps(a, default=float)


def test_synthetic_record_passes_format_check(tmp_path):
    from make_synthetic_run import write
    write(str(tmp_path))
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "check_all.py"), "--root", str(tmp_path),
                        "--header-sample", "1.0", "--expected-count", "1"], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
