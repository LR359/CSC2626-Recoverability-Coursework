"""wmdata.smoke: the simulator-free smoke run on the SYNTHETIC fixture (wmdata/fixtures.py) passes every check."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wmdata import smoke  # noqa: E402


def test_smoke_run_on_the_synthetic_fixture(tmp_path):
    s = smoke.run(tmp_path)
    assert s["validator_problems"] == [] and s["smoke_check_problems"] == []
    assert all(s["checks"].values()), s["checks"]
    assert s["runs"]["total"] == 13 and s["entries_by_status"] == {"refuted": 2, "supported": 5, "unresolved": 1}
    invalid = {x["run_id"]: x for x in s["missing_evidence_kept"]["invalid_runs"]}
    assert invalid["teammate_rcx:RC01:rerun_invalid:000_g15_brake_best"]["margin_signed"] is None
    assert not invalid["teammate_rcx:RC10:vsearch:003_B_benign_brake_best"]["in_a_profile_entry"]


def test_smoke_main_exit_code_and_json(tmp_path, capsys):
    out = tmp_path / "summary.json"
    assert smoke.main(["--keep", str(tmp_path / "work"), "--summary-json", str(out)]) == 0
    assert out.is_file() and "RESULT: PASS" in capsys.readouterr().out
