"""wmdata teammate_rcx adapter: the 20-RC hand-off in one run format (spec 2026-11-15, "Amendment 2026-11-22 (k)")."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wmdata import rcx, schema, splits  # noqa: E402

# <clone of the hand-off delivery>/results_search; unset: the real-data tests skip
REAL_ROOT = os.environ.get("WMDATA_RCX_ROOT", "")
from wmdata.fixtures import (CUE_TICK, INPUT_COLUMNS, K_PREROLL, K_TICKS, N_TICKS,  # noqa: E402,F401
                             build_rcx_fixture, kent_constraints, victor_constraints)


def _by_id(runs):
    return {r["run_id"]: r for r in runs}


V0 = "teammate_rcx:RC01:baseline:000_g20_brake_best"
V1 = "teammate_rcx:RC01:baseline:001_g20_brake_boundary"
V2 = "teammate_rcx:RC01:baseline:002_g20_two_stage_best"
V3 = "teammate_rcx:RC01:baseline:003_g30_brake_best"
VSEED = "teammate_rcx:RC01:r6_seeds:000_g20_brake_best_s8"
VOLD = "teammate_rcx:RC01:old_batch:000_g15_brake_best"
VINV = "teammate_rcx:RC01:rerun_invalid:000_g15_brake_best"
K0 = "teammate_rcx:RC10:vsearch:000_A_p_benign_brake_best"
K1 = "teammate_rcx:RC10:vsearch:001_A_p_benign~hidden1_brake_best"
KREAR = "teammate_rcx:RC10:vsearch_rear:000_A_p_benign_brake_best"
KREP = "teammate_rcx:RC10:vsearch/repeats:000_A_p_benign_brake_best_x+0.60_v+0.15"
KB = "teammate_rcx:RC10:vsearch:002_B_benign_keep_best"
KEND = "teammate_rcx:RC10:vsearch:003_B_benign_brake_best"


@pytest.fixture
def loaded(tmp_path):
    root = build_rcx_fixture(tmp_path)
    return (str(root),) + rcx.load(str(root))


def test_run_rows_from_the_index_and_summaries(loaded):
    root, runs, report = loaded
    by = _by_id(runs)
    assert sorted(by) == sorted([V0, V1, V2, V3, VSEED, VOLD, VINV, K0, K1, KREAR, KREP, KB, KEND])
    r = by[V0]
    assert tuple(r) == schema.RUN_FIELDS
    assert (r["source"], r["case"], r["scenario"], r["batch"]) == ("teammate_rcx", "RC01", "baseline/g20", "baseline")
    assert r["scene_id"] == "teammate_rcx:RC01:baseline/g20" and r["split_group"] == "RC01:baseline/g20"
    assert r["base_scenario"] == "teammate_rcx:RC01" == splits.base_scenario(r)
    assert (r["engine"], r["pass_rule_id"], r["role"]) == ("victor", "victor-v1", "baseline")
    assert r["world"] == "default" and r["town"] == "Town01" and r["hidden_world"] is None
    assert r["theta_s"] == {"gap": 20.0, "v_ego": 8.0, "delay_s": 0.0}
    assert r["theta_p"] == {"a0": 0.0, "t1": 99.0, "d0": 1.1, "a1": 5.7}
    assert (r["policy_family"], r["policy_kind"], r["policy_name"]) == ("profile_policy:brake", "best",
                                                                        "profile_policy:brake:best")
    assert r["metrics"]["policy.v_target"] == 8.0 and r["metrics"]["max_filtered_accel.brake"] == 6.6
    assert r["label"] == "PASS" and r["fail_reason"] is None and r["contact"] is False
    assert r["min_clearance_m"] == 4.5 and r["surrogate"]["verdict"] == "PASS"
    assert r["superseded"] is False and r["in_default_set"] is True
    assert r["source_history_id"] == "h01" and r["source_split"] is None and r["source_short_history"] is True
    assert r["derived_cases"] == [] and r["hidden_settings"] == []
    assert r["provenance"]["run_dir"] == "rc01/carla/baseline/runs/000_g20_brake_best"
    assert r["provenance"]["scene_seed"] == 7 and r["provenance"]["raw_path"] == rcx.INDEX
    assert r["split"] is None and r["decision_step"] is None and r["has_sequence"] is False
    k = by[K0]
    assert (k["engine"], k["town"], k["site"], k["source_split"], k["source_uid"]) == ("kent", "Town06", "A",
                                                                                      "train", "A_p_benign")
    assert k["theta_s"]["wx"] == "dry"  # text scene values are kept (reference only)
    assert k["policy_family"] == "options.brake:brake" and k["hidden_settings"] == ["spin", "t_reveal"]
    assert k["provenance"]["scene_seed"] == {"seed": 7, "index": 0, "how": "preset"}
    assert k["min_clearance_m"] == pytest.approx(1.7)  # kent-v1: measured above the 0.5 m reserve
    assert by[K1]["world"] == "hidden1" and by[K1]["hidden_world"] == "hidden1"
    rep = by[KREP]
    assert rep["batch"] == "vsearch/repeats" and rep["role"] == "seeds" and rep["scene_id"] == k["scene_id"]
    assert by[VOLD]["superseded"] is True and by[VOLD]["in_default_set"] is False
    inv = by[VINV]
    assert inv["label"] == "INVALID" and inv["margin_signed"] is None and inv["constraint_margins"] == {}
    assert inv["contact"] is None and inv["in_default_set"] is False and inv["validity"] == "invalid"
    assert report["rows_read"] == 13 and report["no_summary"] == 0 and report["unindexed_summaries"] == 0
    assert report["labels"]["RC10"]["vsearch"] == {"PASS": 2, "FAIL": 2}
    for row in runs:
        assert schema.check_run(dict(row, split="train")) == [], row["run_id"]
    json.dumps(runs, allow_nan=False)


def test_load_counts_unindexed_summaries_and_rows_without_one(tmp_path):
    root = build_rcx_fixture(tmp_path)
    (root / "rc01" / "carla" / "baseline" / "runs" / "000_g20_brake_best" / "summary.json").unlink()
    extra = root / "rc01" / "carla" / "baseline" / "runs" / "999_x_brake_best"
    extra.mkdir()
    (extra / "summary.json").write_text("{}")
    runs, report = rcx.load(str(root))
    assert report["no_summary"] == 1 and report["unindexed_summaries"] == 1 and len(runs) == 13
    r = _by_id(runs)[V0]
    assert r["label"] == "PASS" and r["margin_signed"] is None  # from the index alone


def test_an_unknown_label_stops_the_load(tmp_path):
    root = build_rcx_fixture(tmp_path)
    path = root / "rc10" / "carla" / "vsearch" / "runs" / "002_B_benign_keep_best" / "summary.json"
    s = json.loads(path.read_text())
    s["label"] = "UNRESOLVED"
    path.write_text(json.dumps(s))
    with pytest.raises(ValueError, match="UNRESOLVED"):
        rcx.load(str(root))


def test_load_one_case(tmp_path):
    root = build_rcx_fixture(tmp_path)
    runs, report = rcx.load(str(root), cases=["rc10"])
    assert {r["case"] for r in runs} == {"RC10"} and report["rows_read"] == 6


def test_steps_read_gzipped_and_plain_tables(loaded):
    root, runs, report = loaded
    by = _by_id(runs)
    s = rcx.steps(root, by[V0])
    assert (s["n_steps"], s["dt_s"], s["cue_step"], s["preroll_step"]) == (N_TICKS, 0.05, CUE_TICK, 0)
    assert rcx.steps(root, by[V2])["cue_step"] == CUE_TICK  # plain csv
    assert rcx.steps(root, by[V1])["cue_step"] == CUE_TICK + 1
    k = rcx.steps(root, by[KB])
    assert (k["n_steps"], k["cue_step"], k["preroll_step"]) == (K_TICKS, None, K_PREROLL)
    end = rcx.steps(root, by[KEND])  # ended in the pre-roll: where its own clock would reach 0
    assert (end["n_steps"], end["preroll_step"]) == (3, K_PREROLL)
    assert "obs_La0_dx" in k["header"]


def test_read_run_blanks_are_nan_and_flags_are_numbers(loaded):
    root, runs, report = loaded
    tables = rcx.read_run(root, _by_id(runs)[V0])
    obs = tables["observed"]
    assert all(a.dtype == np.float32 and len(a) == N_TICKS for k, a in obs.items() if k not in ("frame", "sim_time"))
    assert obs["frame"].dtype == np.int64 and obs["frame"][0] == 500  # frames stay exact
    assert np.isnan(obs["t_since_cue"][:CUE_TICK]).all() and obs["t_since_cue"][CUE_TICK] == 0
    assert obs["obs_cue"].tolist() == [0, 0, 1, 1, 1, 1]
    assert np.isnan(obs["seen_parked_rel_s"][1]) and obs["seen_parked_visible"][1] == 0
    assert "phase" not in obs and tables["phase"] == ["follow"] * N_TICKS


def test_read_pending_takes_the_last_record_not_after_the_frame(loaded):
    root, runs, report = loaded
    by = _by_id(runs)
    p = rcx.read_pending(root, by[V0], 501)
    assert p.shape == (1, 4) and p[0, 0] == pytest.approx(0.01 * 501 % 1)
    k = by[K0]  # Kent: records at frames 899, 902, 904, ... (every second tick); hand_brake missing -> 0
    p = rcx.read_pending(root, k, 903)
    assert p[0, 0] == pytest.approx(0.01 * 902 % 1) and p[0, 3] == 0.0
    assert rcx.read_pending(root, k, 898) is None and rcx.read_pending(root, k, None) is None


def test_world_names():
    assert rcx.world_of(None) == "default" and rcx.world_of("hidden2") == "hidden2"
    assert rcx.world_of({"intrude": 0.3, "crash": 1}) == "crash=1;intrude=0.3"
    assert rcx.world_of({"dart_dist": 12}) == rcx.world_of({"dart_dist": 12.0}) == "dart_dist=12"


def test_unknown_pass_rule_stops():
    with pytest.raises(ValueError, match="pass_rule_id"):
        rcx.engine_of("other-v9")


def test_views_name_the_member_runs(loaded):
    root, runs, report = loaded
    views = rcx.views(root, runs)
    assert sorted(views) == ["RC02"]
    v = views["RC02"]
    assert v["definition"].startswith("RC02") and v["rule"] == "no policy passes"
    assert v["run_ids"] == sorted([V1, VOLD]) and v["unknown_dirs"] == []
    assert v["scenes"][0]["runs"] == [V1, VOLD]
    by = _by_id(runs)
    assert by[V1]["derived_cases"] == ["RC02"] and by[V0]["derived_cases"] == []


def test_supersede_marks_old_runs_of_shared_cases_only(loaded):
    root, runs, report = loaded
    old = [schema.make_run(run_id=f"teammate_search:{case}:f:{i}", source="teammate_search", case=case,
                           label=label, superseded=sup)
           for i, (case, label, sup) in enumerate([("RC01", "PASS", False), ("RC01", "FAIL", True),
                                                   ("RC10", "PASS", False), ("RC05", "PASS", False)])]
    every = runs + old
    assert rcx.supersede(every) == 2
    assert [r["superseded"] for r in old] == [True, True, True, False]
    assert rcx.supersede(every) == 0


@pytest.mark.needs_local_data
@pytest.mark.skipif(not os.path.isdir(REAL_ROOT), reason="the hand-off delivery is not on this machine")
def test_real_data_rcx_loads_one_case():
    runs, report = rcx.load(REAL_ROOT, cases=["RC04"])
    assert report["no_summary"] == 0 and len(runs) == report["rows_read"] > 0
    assert len({r["run_id"] for r in runs}) == len(runs)
    for r in runs:
        assert schema.check_run(dict(r, split="train")) == [], r["run_id"]
    live = [r for r in runs if not r["superseded"] and r["label"] != "INVALID"]
    s = rcx.steps(REAL_ROOT, live[0])
    assert s["n_steps"] > 0 and s["cue_step"] is not None


def test_a_hidden_world_written_as_json_text_is_one_world_whatever_its_number_format():
    """Spec amendment (m): Victor's engine writes scene.hidden_world as JSON text."""
    a = rcx.world_of('{"dart_dist": 12, "dart_speed": 4.0}')
    assert a == rcx.world_of('{"dart_speed": 4.0, "dart_dist": 12.0}') == rcx.world_of({"dart_dist": 12, "dart_speed": 4})
    assert a == "dart_dist=12;dart_speed=4"
    assert rcx.world_of("hidden1") == "hidden1" and rcx.world_of(None) == "default"
