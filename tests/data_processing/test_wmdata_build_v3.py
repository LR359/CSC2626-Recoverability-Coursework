"""wmdata v3 build and validator: the hand-off source with the Fred source, sharded sequences, views, feature spec and
manifest (spec 2026-11-15, "Amendment 2026-11-22 (k)")."""
import json
import os
import sys

import numpy as np
import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS)
for p in (ROOT, TESTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_wmdata_fred import build_fred_fixture  # noqa: E402
from test_wmdata_rcx import K0, K1, KEND, KREP, V0, V1, V3, VINV, VOLD, build_rcx_fixture  # noqa: E402
from wmdata import DATASET_VERSION, build, schema, sequences, validate  # noqa: E402
from wmdata import io as wio  # noqa: E402


@pytest.fixture
def built(tmp_path):
    f_root = str(build_fred_fixture(tmp_path / "fred"))
    r_root = str(build_rcx_fixture(tmp_path / "rcx"))
    out = tmp_path / "out"
    manifest = build.build(None, f_root, str(out), rcx_root=r_root)
    return out, manifest


def _rewrite_lines(path, edit):
    with wio.open_text(str(path)) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    edit(rows)
    with wio.open_text(str(path), "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))


def _edit_run(out, run_id, **fields):
    def edit(rows):
        for r in rows:
            if r["run_id"] == run_id:
                r.update(fields)
    _rewrite_lines(out / wio.RUNS_FILE, edit)


def _rewrite_npz(path, edit):
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    edit(arrays)
    np.savez_compressed(path, **arrays)


def _runs(out):
    return {r["run_id"]: r for r in wio.load_runs(out)}


def test_build_v3_writes_all_files_and_validates_clean(built):
    out, manifest = built
    for name in validate.FILES:
        assert (out / name).is_file(), name
    assert sorted(os.listdir(out / "sequences")) == ["teammate_rcx__RC01__000.npz", "teammate_rcx__RC10__000.npz"]
    assert not any(n.startswith("teammate_rcx") for n in os.listdir(out / "telemetry"))  # no audit arrays
    assert validate.validate(str(out)) == []
    assert manifest["dataset_version"] == DATASET_VERSION == "wm_dataset_v3"
    assert manifest["inputs"]["teammate_rcx"] == "results_search" and manifest["inputs_commit"] is None
    runs = _runs(out)
    r = runs[V0]
    assert r["has_sequence"] and r["sequence_file"] == "sequences/teammate_rcx__RC01__000.npz"
    assert r["telemetry_file"] is None and r["has_telemetry"] is True
    assert (r["decision_step"], r["decision_step_source"], r["history_s"]) == (2, "cue", 0.1)
    assert r["split_group"] == f"RC01:{r['source_history_id']}"  # spec amendment (m)
    seq = wio.load_sequence(out, r)
    assert sorted(seq) == sorted(sequences.SEQUENCE_ARRAYS) and seq["policy_obs"].shape == (6, 2)
    assert runs[V1]["decision_step_source"] == "history" and runs[V1]["decision_step"] == 2
    assert runs[V3]["decision_step"] is None and runs[V3]["has_sequence"] and runs[V3]["history_s"] is None
    end = runs[KEND]
    assert "ended_before_decision" in end["checks"] and end["validity"] == "invalid" and not end["has_sequence"]
    assert end["label"] == "FAIL" and end["history_id"] == "teammate_rcx:RC10:B_benign"
    for rid in (VOLD, VINV):
        assert not runs[rid]["has_sequence"] and runs[rid]["n_steps"] is None
    assert runs[VOLD]["history_id"] is None and runs[VINV]["validity"] == "invalid"
    c = manifest["counts"]
    assert c["decision_step_sources"]["teammate_rcx"]["RC10"] == {"cue": 4, "preroll_end": 2}
    assert c["engines"]["teammate_rcx"] == {"RC01": {"victor": 7}, "RC10": {"kent": 6}}
    assert c["runs_with_sequence"]["teammate_rcx"] == {"RC01": 5, "RC10": 5}


def test_profiles_worlds_repeats_and_alignment(built):
    out, _ = built
    profiles = {p["history_id"]: p for p in wio.load_profiles(out) if p["source"] == "teammate_rcx"}
    assert sorted(profiles) == ["teammate_rcx:RC01:h01", "teammate_rcx:RC01:h02", "teammate_rcx:RC01:h03",
                                "teammate_rcx:RC10:A_p_benign:rear=0", "teammate_rcx:RC10:A_p_benign:rear=1",
                                "teammate_rcx:RC10:B_benign"]
    a = profiles["teammate_rcx:RC10:A_p_benign:rear=0"]
    assert a["worlds_compatible"] == ["default", "hidden1"] and a["hidden_params"]["spin"] == [0, 1]
    (entry,) = a["entries"]
    assert sorted(entry["run_ids"]) == sorted([K0, K1, KREP]) and entry["n_repeats"] == 2
    assert a["alignment"]["status"] == "aligned" and a["alignment"]["repeats_max_abs_diff"] is not None
    assert profiles["teammate_rcx:RC01:h01"]["alignment"]["status"] == "misaligned"  # flagged, not a problem
    b = profiles["teammate_rcx:RC10:B_benign"]
    assert [rid for e in b["entries"] for rid in e["run_ids"]] == ["teammate_rcx:RC10:vsearch:002_B_benign_keep_best"]


def test_feature_spec_views_and_hidden_params(built):
    out, manifest = built
    spec = json.loads((out / "feature_spec.json").read_text())
    assert spec["policy_obs_columns"]["RC01"] == ["obs_v", "obs_cue"]  # obs_t is excluded (amendment (m))
    assert spec["policy_obs_columns"]["RC10"] == ["obs_ego_v", "obs_hazard", "obs_La0_present", "obs_La0_dx"]
    h = spec["hidden_params"]["RC10"]
    assert h["split_keys"] == {"rear": 1} and h["undeclared_varying"] == []
    assert set(h["varies_within_history"]) == {"spin", "t_reveal"}
    assert spec["hidden_params"]["RC01"]["varies_within_history"] == ["seed"]
    assert "actor_slots" not in spec and "unstated_thresholds" not in spec
    views = wio.load_views(out)
    assert views["RC02"]["run_ids"] == sorted([V1, VOLD])
    assert _runs(out)[V1]["derived_cases"] == ["RC02"]


def test_sequence_files_hold_at_most_runs_per_file(tmp_path, monkeypatch):
    monkeypatch.setattr(sequences, "RUNS_PER_FILE", 2)
    out = tmp_path / "out"
    build.build(None, None, str(out), rcx_root=str(build_rcx_fixture(tmp_path / "rcx")))
    names = sorted(os.listdir(out / "sequences"))
    assert names == ["teammate_rcx__RC01__000.npz", "teammate_rcx__RC01__001.npz", "teammate_rcx__RC01__002.npz",
                     "teammate_rcx__RC10__000.npz", "teammate_rcx__RC10__001.npz", "teammate_rcx__RC10__002.npz"]
    runs = [r for r in wio.load_runs(out) if r["has_sequence"]]
    files = sorted(r["sequence_file"] for r in runs)
    assert files.count("sequences/teammate_rcx__RC01__000.npz") == 2
    assert sorted(r["run_id"] for r in runs if r["sequence_file"].endswith("RC01__000.npz")) == sorted(
        r["run_id"] for r in runs if r["case"] == "RC01")[:2]
    assert validate.validate(str(out)) == []
    for r in runs:
        assert wio.load_sequence(out, r)["t"].shape == (r["n_steps"],)


def test_build_one_case(tmp_path):
    out = tmp_path / "out"
    manifest = build.build(None, str(build_fred_fixture(tmp_path / "f")), str(out),
                           rcx_root=str(build_rcx_fixture(tmp_path / "rcx")), cases=["rc10"])
    assert {r["case"] for r in wio.load_runs(out) if r["source"] == "teammate_rcx"} == {"RC10"}
    assert manifest["cases"] == ["RC10"] and validate.validate(str(out)) == []


def test_terminal_ok_is_null_on_every_invalid_run(built):
    out, _ = built
    invalid = [r for r in wio.load_runs(out) if r["label"] == "INVALID"]
    assert {r["source"] for r in invalid} >= {"teammate_rcx"}
    assert all(r["terminal_ok"] is None for r in invalid)


def test_nan_in_an_input_column_is_a_sequence_error_not_an_abort(tmp_path):
    import gzip
    r_root = build_rcx_fixture(tmp_path / "rcx")
    path = r_root / "rc10" / "carla" / "vsearch" / "runs" / "000_A_p_benign_brake_best" / "ego_observable.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    head = lines[0].split(",")
    row = lines[2].split(",")
    row[head.index("speed")] = ""
    lines[2] = ",".join(row)
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    out = tmp_path / "out"
    manifest = build.build(None, None, str(out), rcx_root=str(r_root))
    assert "speed" in manifest["sequence_errors"][K0]
    assert not _runs(out)[K0]["has_sequence"] and validate.validate(str(out)) == []


def test_a_slot_mismatch_stops_the_build(tmp_path, monkeypatch):
    def broken(*args):
        raise ValueError("actor_free slot 0 features differ")
    monkeypatch.setattr(sequences, "check_free_against_named", broken)
    with pytest.raises(ValueError, match="features differ"):
        build.build(None, None, str(tmp_path / "out"), rcx_root=str(build_rcx_fixture(tmp_path / "rcx")))


# ---- the validator ----

def test_validator_catches_a_label_against_its_constraint_block(built):
    out, _ = built
    _edit_run(out, V0, label="FAIL", fail_reason="x", in_default_set=True)
    problems = validate.validate(str(out))
    assert any(V0 in p and "constraint block" in p for p in problems), problems


def test_validator_catches_a_wrong_policy_obs_shape(built):
    out, _ = built

    def poke(arrays):
        arrays[f"{V0}/policy_obs"] = arrays[f"{V0}/policy_obs"][:, :1]
    _rewrite_npz(out / "sequences" / "teammate_rcx__RC01__000.npz", poke)
    problems = validate.validate(str(out))
    assert any(V0 in p and "policy_obs" in p for p in problems), problems


def test_validator_catches_a_policy_obs_value_under_an_invalid_cell(built):
    out, _ = built

    def poke(arrays):
        arrays[f"{K0}/policy_obs"][1, 3] = 5.0  # obs_La0_dx is empty at tick 1
    _rewrite_npz(out / "sequences" / "teammate_rcx__RC10__000.npz", poke)
    problems = validate.validate(str(out))
    assert any(K0 in p and "policy_obs_valid is 0" in p for p in problems), problems


def test_validator_catches_undeclared_varying(built):
    out, _ = built
    spec = json.loads((out / "feature_spec.json").read_text())
    spec["hidden_params"]["RC10"]["undeclared_varying"] = ["v"]
    (out / "feature_spec.json").write_text(json.dumps(spec))
    problems = validate.validate(str(out))
    assert any("undeclared" in p or "without being declared" in p for p in problems), problems


def test_validator_catches_a_history_that_differs_in_an_undeclared_key(built):
    out, _ = built
    r = _runs(out)[K1]
    _edit_run(out, K1, theta_s=dict(r["theta_s"], v=30.0))
    problems = validate.validate(str(out))
    assert any("differ in v" in p for p in problems), problems


def test_validator_catches_a_view_naming_an_unknown_run(built):
    out, _ = built
    views = wio.load_views(out)
    views["RC02"]["run_ids"].append("teammate_rcx:RC01:nowhere")
    (out / "views.json").write_text(json.dumps(views))
    problems = validate.validate(str(out))
    assert any("nowhere" in p and "does not exist" in p for p in problems), problems


def test_validator_catches_an_ended_run_listed_in_a_profile(built):
    out, _ = built

    def add(rows):
        for p in rows:
            if p["history_id"] == "teammate_rcx:RC10:B_benign":
                p["entries"][0]["run_ids"].append(KEND)
    _rewrite_lines(out / "profiles.jsonl", add)
    problems = validate.validate(str(out))
    assert any(KEND in p for p in problems), problems


def test_validator_catches_value_under_an_invisible_free_slot(built):
    out, _ = built

    def poke(arrays):
        vis = arrays[f"{V0}/actor_free_visible"]
        t, k = np.argwhere(vis == 0)[0]
        arrays[f"{V0}/actors_free"][t, k, 0] = 3.0
    _rewrite_npz(out / "sequences" / "teammate_rcx__RC01__000.npz", poke)
    problems = validate.validate(str(out))
    assert any(V0 in p and "not visible" in p for p in problems), problems


def test_validator_catches_actor_free_new_off_the_first_tick(built):
    out, _ = built

    def poke(arrays):
        arrays[f"{V0}/actor_free_new"][:] = 0
    _rewrite_npz(out / "sequences" / "teammate_rcx__RC01__000.npz", poke)
    problems = validate.validate(str(out))
    assert any(V0 in p and "actor_free_new" in p for p in problems), problems


def test_validator_catches_wrong_entry_status(built):
    out, _ = built

    def flip(rows):
        for p in rows:
            for e in p["entries"]:
                if e["status"] == "supported":
                    e["status"] = "refuted"
                    p["n_supported"] -= 1
                    p["n_refuted"] += 1
                    statuses = [x["status"] for x in p["entries"]]
                    p["recoverable_in_library"] = (True if "supported" in statuses else
                                                   False if all(x == "refuted" for x in statuses) else None)
                    return
    _rewrite_lines(out / "profiles.jsonl", flip)
    problems = validate.validate(str(out))
    assert any("status" in p and "recomputed" in p for p in problems), problems


def test_validator_catches_decision_step_out_of_range(built):
    out, _ = built
    _edit_run(out, V0, decision_step=40)
    problems = validate.validate(str(out))
    assert any(V0 in p and "decision_step" in p for p in problems), problems


def test_validator_catches_dangling_history_id(built):
    out, _ = built
    _edit_run(out, V0, history_id="teammate_rcx:RC01:hnowhere")
    problems = validate.validate(str(out))
    assert any(V0 in p and "hnowhere" in p for p in problems), problems


def test_validator_catches_a_wrong_limiting_constraint(built):
    out, _ = built
    _edit_run(out, V1, limiting_constraint="envelope_braking")  # a contact run: no_contact sets -1
    problems = validate.validate(str(out))
    assert any(V1 in p and "limiting_constraint" in p for p in problems), problems


def test_validator_catches_a_wrong_short_history(built):
    out, _ = built
    _edit_run(out, V0, short_history=False)
    problems = validate.validate(str(out))
    assert any(V0 in p and "short_history" in p for p in problems), problems


def test_validator_catches_margin_outside_the_clip_range(built):
    out, _ = built
    _edit_run(out, V0, margin_signed=1.5)
    problems = validate.validate(str(out))
    assert any(V0 in p and "outside [-1, 1]" in p for p in problems), problems


def test_validator_catches_a_file_with_too_many_runs(built, monkeypatch):
    out, _ = built
    monkeypatch.setattr(sequences, "RUNS_PER_FILE", 2)
    problems = validate.validate(str(out))
    assert any("more than 2" in p for p in problems), problems


def test_every_run_row_passes_check_run(built):
    out, _ = built
    for r in wio.load_runs(out):
        assert schema.check_run(r) == [], r["run_id"]
