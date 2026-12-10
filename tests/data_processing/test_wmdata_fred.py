"""wmdata Fred adapter: ScenarioRunner ExecutionRecords (spec: "Rules for the Fred source")."""
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wmdata import fred, schema  # noqa: E402

REAL_ROOT = os.environ.get("WMDATA_FRED_ROOT", os.path.join(ROOT, "mining", "results", "carla_scenariorunner"))
CMD = [{"decision_t": 0.0, "effective_t": 0.25, "long": "brake", "lat_target": None}]
TICKS = {"dt": 0.05, "t": [3.0, 3.05, 3.1],
         "ego": [[0.0, 0.1, 20.0, 0.0], [1.0, 0.2, 19.0, 0.01], [2.0, 0.3, 18.0, 0.02]],
         "cmd": [[0.0, 1.0, 0.0], [0.0, 0.9, 0.1], [0.0, 0.8, 0.2]],
         "others": {"lead": [[10.0, 0.0, 5.0], [10.5, 0.5, 5.0], [11.0, 1.0, 5.0]]}}


def _record(case_id, theta, policies, worlds, r_norm, tok, situation, town="Town06", invalid=(), ticks=None,
            code_version="abc1234"):
    """One ExecutionRecord (schema 0.2) with the fields the adapter reads. R_raw is "-inf" where tok is False."""
    r_raw = [[("-inf" if t is False else v) for v, t in zip(rn, tk)] for rn, tk in zip(r_norm, tok)]
    runtime = {"map": f"Carla/Maps/{town}", "situation": situation}
    if town is not None:
        runtime["town"] = town
    timestamps, events, traces = {}, {}, {}
    for j, p in enumerate(policies):
        for w, world in enumerate(worlds):
            key = f"{p}/{world}"
            hit = isinstance(r_norm[j][w], float) and r_norm[j][w] < 0
            timestamps[key] = {"observations": [], "commands": CMD}
            events[key] = {"termination": "collision" if hit else "horizon",
                           "events": [{"type": "collision", "other": "a", "k": 3, "source": "obb"}] if hit else []}
            traces[key] = {"final": [1.0, 2.0, 0.0, 0.0, 0.0],
                           "margin": {"G_raw": r_norm[j][w], "min_clearance_m": {"a": 1.5 + j, "b": 0.7 + w}}}
    if ticks is not None:
        traces[f"{policies[0]}/{worlds[0]}"]["ticks"] = ticks
    return {"case_id": case_id, "split_group": f"realistic_{situation}", "theta": theta, "policies": policies,
            "worlds": worlds, "R_raw": r_raw, "R_norm": r_norm, "terminal_ok": tok,
            "margin_config": {"eps": 0.0, "reserve_m": 1.0},
            "policy_descriptors": [{"name": p, "version": "0.1", "params": {"k": float(j)} if j else {}}
                                   for j, p in enumerate(policies)],
            "runtime": runtime, "timestamps": timestamps, "events": events, "traces": traces,
            "invalid_reasons": list(invalid), "code_version": code_version, "evidence_class": "stored"}


def _write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")


def build_fred_fixture(root):
    """A tiny fake carla_scenariorunner root under `root` (a pathlib.Path). Returns `root`."""
    a = _record("RC02x", {"v_mps": 20.0, "gap_m": 30}, ["p_pass", "p_mix"], ["w1", "w2"],
                [[0.1, 0.05], [-0.2, 0.1]], [[True, True], [True, False]], "RC02x", ticks=TICKS)
    b = _record("RC02x", {"v_mps": 25.0, "gap_m": 30}, ["p_null", "p_band"], ["w1", "w2"],
                [[None, -0.3], [0.02, -0.1]], [[None, True], [False, True]], "RC02x")
    check = {"_key": "check", "flag": "ok", "ticks": 10, "v_start": 20.0}  # a plant-check line, not a record
    _write(root / "Town06" / "RC02x.jsonl", [a, b, check])
    inv = _record("RC02y", {"v_mps": 20.0}, ["p_pass"], ["w1"], [[0.1]], [[True]], "RC02y", town=None,
                  invalid=["p_pass/w1:scripted_vehicle_crash"])
    _write(root / "Town06" / "RC02y.jsonl", [inv])
    # a repeat pair: the invalid record would refute, the valid repeat passes
    z_bad = _record("RC02z", {"v_mps": 20.0}, ["p_pass"], ["w1"], [[-0.5]], [[True]], "RC02z",
                    invalid=["p_pass/w1:scripted_vehicle_crash"])
    z_ok = _record("RC02z", {"v_mps": 20.0}, ["p_pass"], ["w1"], [[0.2]], [[True]], "RC02z")
    _write(root / "Town06" / "RC02z.jsonl", [z_bad, z_ok])
    old = _record("RC02x", {"v_mps": 20.0, "gap_m": 30}, ["p_pass"], ["w1"], [[-0.5]], [[True]], "RC02x")
    _write(root / "Town06" / "RC02x_prev_old.jsonl", [old])
    (root / "Town06" / "RC02x_corrected_verdict_2026-11-05.json").write_text(json.dumps({"situation": "RC02x"}))
    (root / "Town06" / "RC02x_summary.json").write_text(json.dumps({"not": "a record file"}))
    (root / "band_relabel_2026-11-05.json").write_text(json.dumps(
        {"band": 0.03, "record_changes": [{"file": "Town06/RC02y.jsonl", "situation": "RC02y", "key": "1"}],
         "shown_scene_impact": [{"situation": "RC02z"}], "shown_after_band": ["RC02z"]}))
    return root


SCENE_A = "fred_scenariorunner:Town06:RC02x@gap_m=30,v_mps=20"
SCENE_B = "fred_scenariorunner:Town06:RC02x@gap_m=30,v_mps=25"
SCENE_Y = "fred_scenariorunner:Town06:RC02y@v_mps=20"
SCENE_Z = "fred_scenariorunner:Town06:RC02z@v_mps=20"
SCENE_OLD ="fred_scenariorunner:Town06:RC02x_prev_old@gap_m=30,v_mps=20"


def _rid(stem, line, key):
    return f"fred_scenariorunner:RC02:Town06:{stem}:{line}:{key}"


@pytest.fixture
def loaded(tmp_path):
    return fred.load(str(build_fred_fixture(tmp_path)))


def _by_id(runs):
    return {r["run_id"]: r for r in runs}


def test_one_run_per_policy_world(loaded):
    runs, tel, report, notes, evidence = loaded
    a = [r for r in runs if r["scene_id"] == SCENE_A]
    assert len(a) == 4
    assert {(r["policy_name"], r["world"]) for r in a} == {(p, w) for p in ("p_pass", "p_mix") for w in ("w1", "w2")}
    r = _by_id(runs)[_rid("RC02x", 0, "p_mix/w1")]
    assert tuple(r) == schema.RUN_FIELDS
    assert r["source"] == "fred_scenariorunner" and r["case"] == "RC02" and r["town"] == "Town06"
    assert r["scenario"] == "RC02x@gap_m=30,v_mps=20" and r["theta_s"] == {"v_mps": 20.0, "gap_m": 30}
    assert r["policy_family"] == "p_mix" and r["policy_kind"] == "library" and r["theta_p"] == {"k": 1.0}
    assert r["label"] == "FAIL" and r["fail_reason"] == "collision" and r["contact"] is True
    assert r["margin_norm"] == -0.2 and r["terminal_ok"] is True and r["metrics"] == {"margin_raw": -0.2}
    assert r["min_clearance_m"] == 0.7  # the smallest per-actor clearance
    assert r["commands"] == CMD and r["superseded"] is False and r["in_default_set"] is True
    assert r["split_group"] == "realistic_RC02x" and r["split"] is None
    assert r["telemetry_file"] is None and r["telemetry_key"] is None
    assert r["provenance"] == {"raw_path": "Town06/RC02x.jsonl", "row_index": 0, "code_version": "abc1234"}
    p = _by_id(runs)[_rid("RC02x", 0, "p_pass/w2")]
    assert p["theta_p"] == {} and p["contact"] is False and p["fail_reason"] is None
    assert p["has_telemetry"] is False and p["n_steps"] is None and p["dt_s"] is None
    assert _by_id(runs)[_rid("RC02y", 0, "p_pass/w1")]["town"] == "Town06"  # no runtime.town: the folder name
    assert report["files_read"] == 4 and report["records_read"] == 6 and report["other_lines"] == 1
    assert report["runs"] == len(runs) == 12
    for row in runs:
        assert schema.check_run(dict(row, split="train")) == [], row["run_id"]


def test_label_rule(loaded):
    runs, tel, report, notes, evidence = loaded
    by = _by_id(runs)
    assert by[_rid("RC02x", 0, "p_pass/w1")]["label"] == "PASS"     # terminal ok, margin 0.1
    assert by[_rid("RC02x", 0, "p_mix/w1")]["label"] == "FAIL"      # margin -0.2
    tok_false = by[_rid("RC02x", 0, "p_mix/w2")]                     # terminal failed, margin 0.1
    assert tok_false["label"] == "FAIL" and tok_false["terminal_ok"] is False and tok_false["fail_reason"] == "horizon"
    null = by[_rid("RC02x", 1, "p_null/w1")]
    assert null["label"] == "INVALID" and null["margin_norm"] is None and null["in_default_set"] is False
    inv = by[_rid("RC02y", 0, "p_pass/w1")]
    assert inv["label"] == "INVALID" and inv["margin_norm"] == 0.1
    assert inv["fail_reason"] == "p_pass/w1:scripted_vehicle_crash"
    assert report["invalid_runs"] == 3


def test_neg_inf_string_handled(loaded):
    runs, tel, report, notes, evidence = loaded
    r = _by_id(runs)[_rid("RC02x", 0, "p_mix/w2")]
    assert r["metrics"] == {"margin_raw": "-inf"} and r["margin_norm"] == 0.1
    json.dumps(runs, allow_nan=False)


def test_noise_band_flag(loaded):
    runs, tel, report, notes, evidence = loaded
    by = _by_id(runs)
    assert by[_rid("RC02x", 1, "p_band/w1")]["in_noise_band"] is True     # 0.02
    assert by[_rid("RC02x", 0, "p_pass/w2")]["in_noise_band"] is False    # 0.05
    assert by[_rid("RC02x", 1, "p_null/w1")]["in_noise_band"] is None


def test_prev_files_are_superseded(loaded):
    runs, tel, report, notes, evidence = loaded
    old = [r for r in runs if r["scene_id"] == SCENE_OLD]
    assert len(old) == 1 and old[0]["superseded"] is True and old[0]["in_default_set"] is False
    assert old[0]["label"] == "FAIL" and old[0]["provenance"]["raw_path"] == "Town06/RC02x_prev_old.jsonl"
    assert all(not r["superseded"] for r in runs if r["scene_id"] != SCENE_OLD)
    assert report["superseded_files"] == 1


def test_evidence_class_matches_contract(loaded):
    runs, tel, report, notes, evidence = loaded
    assert evidence[SCENE_A] == "R_REF"       # p_pass passes both worlds
    assert evidence[SCENE_B] == "U_LIBRARY"   # every policy has a refuting world
    assert evidence[SCENE_Y] == "INVALID_RUN"  # every record of the scene has invalid_reasons
    assert evidence[SCENE_Z] == "R_REF"        # the invalid repeat is left out; the valid one passes
    assert evidence[SCENE_OLD] == "U_LIBRARY"
    assert set(evidence) == {r["scene_id"] for r in runs}


def test_corrected_verdict_note_attached(loaded):
    runs, tel, report, notes, evidence = loaded
    note = "corrected verdict file: RC02x_corrected_verdict_2026-11-05.json"
    assert notes[SCENE_A] == [note] and notes[SCENE_B] == [note] and notes[SCENE_OLD] == [note]
    assert notes[SCENE_Y] == ["band relabel 2026-11-05: see band_relabel_2026-11-05.json"]
    assert SCENE_Z not in notes  # named in the band file, but not under record_changes


def test_ticks_to_channels():
    ch = fred.ticks_to_channels(TICKS)
    for name in ("t", "ego_s", "speed", "brake"):
        assert len(ch[name]) == 3 and ch[name].dtype == np.float32
    np.testing.assert_allclose(ch["t"], [0.0, 0.05, 0.1], atol=1e-5)
    np.testing.assert_allclose(ch["ego_t"], [0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(ch["ego_yaw_rel"], [0.0, 0.01, 0.02], atol=1e-6)
    np.testing.assert_allclose(ch["speed"], [20.0, 19.0, 18.0])
    np.testing.assert_allclose(ch["steer"], [0.0, 0.1, 0.2], atol=1e-6)
    np.testing.assert_allclose(ch["x_lead_dx"], [10.0, 9.5, 9.0])
    np.testing.assert_allclose(ch["x_lead_dlat"], [-0.1, 0.3, 0.7], atol=1e-6)
    np.testing.assert_allclose(ch["x_lead_v"], [5.0, 5.0, 5.0])
    assert np.isnan(ch["gap_front"]).all() and np.isnan(ch["gap_rear"]).all() and len(ch["gap_rear"]) == 3
    for name in ("contact", "phase_id", "a_req", "accel_long", "t_since_cue"):
        assert name not in ch
    no_cmd = fred.ticks_to_channels({k: v for k, v in TICKS.items() if k != "cmd"})
    assert "brake" not in no_cmd and "speed" in no_cmd


def test_ticks_fill_run_and_telemetry(loaded):
    runs, tel, report, notes, evidence = loaded
    rid = _rid("RC02x", 0, "p_pass/w1")
    r = _by_id(runs)[rid]
    assert r["has_telemetry"] is True and r["n_steps"] == 3 and r["dt_s"] == 0.05
    assert set(tel) == {rid} and report["runs_with_ticks"] == 1
    np.testing.assert_allclose(tel[rid]["x_lead_dx"], [10.0, 9.5, 9.0])


@pytest.mark.needs_local_data
@pytest.mark.skipif(not os.path.isdir(REAL_ROOT), reason="raw Fred ScenarioRunner records are not on this machine")
def test_real_data_smoke():
    runs, tel, report, notes, evidence = fred.load(REAL_ROOT)
    current = [r for r in runs if not r["superseded"]]
    current_records = {(r["provenance"]["raw_path"], r["provenance"]["row_index"]) for r in current}
    current_files = {path for path, _ in current_records}
    assert len(current_files) == 31
    # 2026-11-14: 482 non-empty lines in the current files = 419 ExecutionRecords + 63 plant-check lines (no policies)
    assert len(current_records) == 419 and len(current) == 2993
    assert report["runs"] == len(runs) and report["records_read"] >= 419
    assert len({r["run_id"] for r in runs}) == len(runs)
    assert set(evidence) == {r["scene_id"] for r in runs}
    for r in runs:
        assert schema.check_run(dict(r, split="train")) == [], r["run_id"]
    json.dumps(runs, allow_nan=False)
    assert not any(isinstance(r["margin_norm"], float) and not math.isfinite(r["margin_norm"]) for r in runs)
