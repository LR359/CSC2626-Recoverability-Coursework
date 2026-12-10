"""wmdata teammate adapter: policy-search results with CARLA runs (spec: "Rules for the teammate source")."""
import builtins
import io
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wmdata import schema, teammate  # noqa: E402

REAL_ROOT = os.environ.get("WMDATA_TEAMMATE_ROOT", "")  # the old teammate_search results_search/ folder; unset: skip
SHARED_COLS = ["frame", "sim_time", "t_since_cue", "phase", "ego_s", "ego_t", "ego_yaw_rel", "speed", "a_req",
               "a_req_clipped", "t_des", "throttle", "brake", "steer", "hand_brake", "accel_long", "accel_lat",
               "accel_long_f", "accel_lat_f", "accel_planar_f", "contact", "contact_actor"]
CASE_COLS = {"RC01": ["gap", "van_moved_m"], "RC05": ["lead_gap", "rl_gap"], "RC09": ["front_gap", "rear_gap"],
             "RC13": ["ped_gap_s", "ped_lat"]}


def _row(rid, scenario, family, kind, theta_p, label="PASS", min_front=3.0, min_rear=None, theta_s=None):
    return {"id": rid, "scenario": scenario, "family": family, "kind": kind, "theta_s": theta_s or {},
            "theta_p": theta_p, "surrogate": {"verdict": "PASS", "min_front": 3.1, "min_rear": 99.0},
            "carla": {"label": label, "reason": f"reason {rid}", "min_front": min_front, "min_rear": min_rear,
                      "stopping_gap": 2.5, "min_wall": 1.0}}


def _csv(case, phases=("follow", "follow", "brake", "brake", "hold"), contact_frames=()):
    """Five ticks at 20 Hz; the cue is at tick 2; tick 3 leaves the first case column empty."""
    cols = SHARED_COLS + CASE_COLS[case]
    lines = [",".join(cols)]
    for i in range(5):
        vals = {c: str(0.5 * i) for c in cols}
        vals.update(frame=str(100 + i), sim_time=str(50.0 + 0.05 * i), phase=phases[i], contact="0", contact_actor="",
                    t_since_cue="" if i < 2 else str(0.05 * (i - 2)))
        vals[CASE_COLS[case][0]] = "" if i == 3 else str(10.0 + i)
        vals[CASE_COLS[case][1]] = str(20.0 + i)
        if i in contact_frames:
            vals.update(contact="1", contact_actor="vehicle.van")
        lines.append(",".join(vals[c] for c in cols))
    return "\n".join(lines) + "\n"


def _summary(town, frames=()):
    return {"scenario": {"map": town}, "policy": {"version": "pol-v1"}, "contact": {"frames": list(frames)},
            "metrics": {"min_gap": 4.5, "van_blocks_route": True, "max_filtered_accel": {"brake": 6.6}}}


def _folder(root, name, rows, case, town="Town01", skip_runs=(), contact_ids=()):
    d = root / name
    (d / "runs").mkdir(parents=True)
    with open(d / "results_shard0.jsonl", "w", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for r in rows:
        if r["id"] in skip_runs:
            continue
        run = d / "runs" / r["id"]
        run.mkdir()
        hit = r["id"] in contact_ids
        (run / "summary.json").write_text(json.dumps(_summary(town, [3] if hit else [])))
        (run / "telemetry.csv").write_text(_csv(case, contact_frames=(3,) if hit else ()), newline="\n")


def build_teammate_fixture(root):
    """A tiny fake results_search root under `root` (a pathlib.Path). Returns `root`."""
    tp = {"d0": 1.0, "a1": 5.0}
    _folder(root, "rc01_carla", [_row("000_g12_brake_best", "g12", "brake", "best", tp, min_front=4.8, min_rear=99.0,
                                      theta_s={"gap": 12.0}),
                                 _row("001_g12_brake_boundary", "g12", "brake", "boundary", tp, label="FAIL",
                                      min_front=-0.2, theta_s={"gap": 12.0})],
            "RC01", contact_ids=("001_g12_brake_boundary",))
    _folder(root, "rc01_carla_v1_old", [_row("000_g12_brake_best", "g12", "brake", "best", tp, theta_s={"gap": 12.0}),
                                        {"id": "001_g12_brake_boundary", "scenario": "g12", "family": "brake",
                                         "kind": "boundary", "error": "KeyError('x')"}],
            "RC01", skip_runs=("001_g12_brake_boundary",))
    _folder(root, "rc05_carla", [_row("000_baseline_abort_best", "baseline", "abort", "best", tp, min_rear=1.5),
                                 _row("001_baseline_abort_boundary", "baseline", "abort", "boundary", tp,
                                      min_rear=0.9)], "RC05", town="Town04", skip_runs=("001_baseline_abort_boundary",))
    _folder(root, "rc09_carla", [_row("000_baseline_brake_best", "baseline", "brake", "best", tp, label="INVALID"),
                                 _row("001_baseline_brake_boundary", "baseline", "brake", "boundary", tp)],
            "RC09", town="Town04")
    _folder(root, "rc09_carla_fix", [_row("000_baseline_brake_best", "baseline", "brake", "best", tp)],
            "RC09", town="Town04")
    same = {"pad": 0.4}
    _folder(root, "rc13_carla", [
        _row("000_dart2@20_react_best", "dart2@20", "react", "best", same, theta_s={"dart_speed": 2.0}),
        _row("001_dart2@20__benign_react_best", "dart2@20__benign", "react", "best", dict(same),
             theta_s={"dart_speed": 0.0}),
        _row("002_dart3@15_react_best", "dart3@15", "react", "best", {"pad": 0.4}),
        _row("003_dart3@15__benign_react_best", "dart3@15__benign", "react", "best", {"pad": 0.9}),
    ], "RC13", town="Town03")
    (root / "rc01").mkdir()
    (root / "rc01" / "rollouts.pkl").write_bytes(b"\x80\x05not a pickle\xff\xfe")
    (root / "rc01_carla" / "rollouts.pkl").write_bytes(b"\x80\x05not a pickle\xff\xfe")
    return root


def _by_id(runs):
    return {r["run_id"]: r for r in runs}


@pytest.fixture
def loaded(tmp_path):
    return teammate.load(str(build_teammate_fixture(tmp_path)))


def test_row_maps_to_run_fields(loaded):
    runs, tel, report = loaded
    rid = "teammate_search:RC01:rc01_carla:000_g12_brake_best"
    r = _by_id(runs)[rid]
    assert tuple(r) == schema.RUN_FIELDS
    assert r["source"] == "teammate_search" and r["case"] == "RC01" and r["scenario"] == "g12"
    assert r["policy_family"] == "brake" and r["policy_kind"] == "best" and r["policy_name"] == "brake:best"
    assert r["theta_s"] == {"gap": 12.0} and r["theta_p"] == {"d0": 1.0, "a1": 5.0}
    assert r["label"] == "PASS" and r["fail_reason"] is None
    assert r["min_clearance_m"] == 4.8  # min_rear 99.0 means "no such object"
    assert r["town"] == "Town01" and r["contact"] is False and r["world"] == "default"
    assert r["scene_id"] == "teammate_search:RC01:g12" and r["split_group"] == "RC01:g12"
    assert r["surrogate"]["verdict"] == "PASS"
    assert r["metrics"]["min_front"] == 4.8 and r["metrics"]["min_gap"] == 4.5 and "min_rear" in r["metrics"]
    assert "van_blocks_route" not in r["metrics"] and "label" not in r["metrics"]
    assert r["provenance"] == {"raw_path": "rc01_carla/results_shard0.jsonl", "row_index": 0,
                               "code_version": "pol-v1"}
    assert r["split"] is None and r["telemetry_file"] is None and r["telemetry_key"] is None
    assert r["has_telemetry"] is True and r["n_steps"] == 5 and r["dt_s"] == 0.05 and r["cue_step"] == 2
    fail = _by_id(runs)["teammate_search:RC01:rc01_carla:001_g12_brake_boundary"]
    assert fail["fail_reason"] == "reason 001_g12_brake_boundary" and fail["contact"] is True
    assert fail["min_clearance_m"] == -0.2
    for row in runs:
        problems = schema.check_run(dict(row, split="train"))
        assert problems == [], (row["run_id"], problems)
    json.dumps([dict(row) for row in runs], allow_nan=False)


def test_telemetry_channels_and_empty_cells(loaded):
    runs, tel, report = loaded
    ch = tel["teammate_search:RC01:rc01_carla:000_g12_brake_best"]
    np.testing.assert_allclose(ch["t"], [0, 0.05, 0.1, 0.15, 0.2], atol=1e-5)
    assert ch["t"].dtype == np.float32 and ch["t"][0] == 0
    assert np.isnan(ch["t_since_cue"][:2]).all() and ch["t_since_cue"][2] == 0
    np.testing.assert_allclose(ch["gap_front"], [10, 11, 12, np.nan, 14])
    assert np.isnan(ch["gap_rear"]).all()
    np.testing.assert_allclose(ch["x_van_moved_m"], [20, 21, 22, 23, 24])
    np.testing.assert_allclose(ch["speed"], [0, 0.5, 1.0, 1.5, 2.0])
    assert "x_t_des" in ch and "x_frame" in ch
    for name in ("x_gap", "x_sim_time", "x_phase", "x_contact_actor", "contact_actor", "x_speed"):
        assert name not in ch
    assert ch["contact"].dtype == np.uint8 and ch["phase_id"].dtype == np.int8
    vocab = report["phase_vocab"]
    assert vocab == sorted(vocab) and {"follow", "brake", "hold"} <= set(vocab)
    assert [vocab[i] for i in ch["phase_id"]] == ["follow", "follow", "brake", "brake", "hold"]
    hit = tel["teammate_search:RC01:rc01_carla:001_g12_brake_boundary"]["contact"]
    assert hit.tolist() == [0, 0, 0, 1, 0]
    for channels in tel.values():
        assert all(len(v) == 5 for v in channels.values())


def test_gap_mapping_per_case(loaded):
    runs, tel, report = loaded
    rc05 = tel["teammate_search:RC05:rc05_carla:000_baseline_abort_best"]
    np.testing.assert_allclose(rc05["gap_front"], [10, 11, 12, np.nan, 14])
    np.testing.assert_allclose(rc05["gap_rear"], [20, 21, 22, 23, 24])
    rc09 = tel["teammate_search:RC09:rc09_carla_fix:000_baseline_brake_best"]
    np.testing.assert_allclose(rc09["gap_front"], [10, 11, 12, np.nan, 14])
    np.testing.assert_allclose(rc09["gap_rear"], [20, 21, 22, 23, 24])
    rc13 = tel["teammate_search:RC13:rc13_carla:000_dart2@20_react_best"]
    np.testing.assert_allclose(rc13["gap_front"], [10, 11, 12, np.nan, 14])
    assert np.isnan(rc13["gap_rear"]).all() and "x_ped_lat" in rc13
    for key in ("x_lead_gap", "x_rl_gap"):
        assert key not in rc05


def test_v1_old_rows_are_superseded(loaded):
    runs, tel, report = loaded
    old = [r for r in runs if ":rc01_carla_v1_old:" in r["run_id"]]
    assert len(old) == 2 and all(r["superseded"] and not r["in_default_set"] for r in old)
    err = _by_id(runs)["teammate_search:RC01:rc01_carla_v1_old:001_g12_brake_boundary"]
    assert err["label"] == "INVALID" and err["fail_reason"] == "KeyError('x')" and err["theta_s"] == {"gap": 12.0}
    assert err["theta_p"] == {} and err["has_telemetry"] is False
    current = [r for r in runs if ":rc01_carla:" in r["run_id"]]
    assert all(not r["superseded"] for r in current)


def test_rc09_fix_supersedes_same_id(loaded):
    runs, tel, report = loaded
    by = _by_id(runs)
    assert by["teammate_search:RC09:rc09_carla:000_baseline_brake_best"]["superseded"] is True
    assert by["teammate_search:RC09:rc09_carla:001_baseline_brake_boundary"]["superseded"] is False
    assert by["teammate_search:RC09:rc09_carla_fix:000_baseline_brake_best"]["superseded"] is False
    assert report["rows_read"] == 13 and report["superseded"] == 3


def test_missing_run_folder_keeps_row_without_telemetry(loaded):
    runs, tel, report = loaded
    rid = "teammate_search:RC05:rc05_carla:001_baseline_abort_boundary"
    r = _by_id(runs)[rid]
    assert r["label"] == "PASS" and r["has_telemetry"] is False and rid not in tel
    assert r["town"] is None and r["contact"] is None and r["provenance"]["code_version"] is None
    assert r["n_steps"] is None and r["dt_s"] is None and r["cue_step"] is None
    assert r["min_clearance_m"] == 0.9
    assert report["no_telemetry"] == 2
    assert set(tel) == {x["run_id"] for x in runs if x["has_telemetry"]}


def test_rc13_benign_merged_when_theta_p_equal_else_separate(loaded):
    runs, tel, report = loaded
    by = _by_id(runs)
    dart = by["teammate_search:RC13:rc13_carla:000_dart2@20_react_best"]
    benign = by["teammate_search:RC13:rc13_carla:001_dart2@20__benign_react_best"]
    assert dart["scene_id"] == benign["scene_id"] == "teammate_search:RC13:dart2@20"
    assert (dart["world"], benign["world"]) == ("dart", "benign")
    assert dart["policy_name"] == benign["policy_name"] == "react:best"
    assert benign["scenario"] == "dart2@20__benign"
    a = by["teammate_search:RC13:rc13_carla:002_dart3@15_react_best"]
    b = by["teammate_search:RC13:rc13_carla:003_dart3@15__benign_react_best"]
    assert a["scene_id"] == "teammate_search:RC13:dart3@15"
    assert b["scene_id"] == "teammate_search:RC13:dart3@15__benign"
    assert a["world"] == b["world"] == "default"
    assert dart["split_group"] == benign["split_group"] == "RC13:dart2@20"
    assert a["split_group"] == b["split_group"] == "RC13:dart3@15"
    assert report["rc13_pairs_merged"] == 1 and report["rc13_pairs_separate"] == 1


def test_rc13_merged_scene_runs_carry_the_scene_theta_s(loaded):
    runs, tel, report = loaded
    by = _by_id(runs)
    dart = by["teammate_search:RC13:rc13_carla:000_dart2@20_react_best"]
    benign = by["teammate_search:RC13:rc13_carla:001_dart2@20__benign_react_best"]
    assert benign["theta_s"] == dart["theta_s"] == {"dart_speed": 2.0}
    assert benign["metrics"]["raw_theta_s.dart_speed"] == 0.0
    assert dart["metrics"]["raw_theta_s.dart_speed"] == 2.0
    separate = by["teammate_search:RC13:rc13_carla:003_dart3@15__benign_react_best"]
    assert not any(k.startswith("raw_theta_s.") for k in separate["metrics"])
    rc01 = by["teammate_search:RC01:rc01_carla:000_g12_brake_best"]
    assert not any(k.startswith("raw_theta_s.") for k in rc01["metrics"])


def test_read_csv_rejects_a_row_of_the_wrong_length(tmp_path):
    path = tmp_path / "telemetry.csv"
    path.write_text("a,b,c\n1,2,3\n4,5\n6,7,8\n", newline="\n")
    with pytest.raises(ValueError) as err:
        teammate._read_csv(str(path))
    assert str(path) in str(err.value) and "line 3" in str(err.value)


def test_pkl_files_are_never_opened(tmp_path, monkeypatch):
    root = build_teammate_fixture(tmp_path)
    real_open, real_io_open = builtins.open, io.open

    def guard(opener):
        def wrapped(file, *a, **kw):
            if str(file).endswith(".pkl"):
                raise AssertionError(f"opened {file}")
            return opener(file, *a, **kw)
        return wrapped

    monkeypatch.setattr(builtins, "open", guard(real_open))
    monkeypatch.setattr(io, "open", guard(real_io_open))
    runs, tel, report = teammate.load(str(root))
    assert report["rows_read"] == 13


@pytest.mark.needs_local_data
@pytest.mark.skipif(not os.path.isdir(REAL_ROOT), reason="raw teammate results are not on this machine")
def test_real_data_smoke():
    runs, tel, report = teammate.load(REAL_ROOT)
    assert report["rows_read"] == 249 == len(runs)
    rc01 = [r for r in runs if ":rc01_carla:" in r["run_id"] and not r["superseded"]]
    assert len(rc01) == 39 and all(r["has_telemetry"] for r in rc01)
    assert len({r["run_id"] for r in runs}) == len(runs)
    for r in runs:
        assert schema.check_run(dict(r, split="train")) == [], r["run_id"]
        if r["has_telemetry"]:
            assert all(len(v) == r["n_steps"] for v in tel[r["run_id"]].values())
