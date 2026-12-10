"""wmdata build and validator: write the dataset folder, then re-check it (spec: "Files")."""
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
from test_wmdata_teammate import build_teammate_fixture  # noqa: E402
from wmdata import build, validate  # noqa: E402
from wmdata import io as wio  # noqa: E402

SPEC_FILES = (wio.RUNS_FILE, "scenes.jsonl", "telemetry_meta.json", "manifest.json")


@pytest.fixture
def built(tmp_path):
    t_root = str(build_teammate_fixture(tmp_path / "teammate"))
    f_root = str(build_fred_fixture(tmp_path / "fred"))
    out = tmp_path / "out"
    manifest = build.build(t_root, f_root, str(out))
    return out, manifest


def _rewrite_lines(path, edit):
    with wio.open_text(str(path)) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    edit(rows)
    with wio.open_text(str(path), "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))


def test_build_writes_all_files_and_validates_clean(built):
    out, manifest = built
    for name in SPEC_FILES:
        assert (out / name).is_file(), name
    assert sorted(os.listdir(out / "telemetry")) == ["fred_scenariorunner__RC02.npz", "teammate_search__RC01.npz",
                                                     "teammate_search__RC05.npz", "teammate_search__RC09.npz",
                                                     "teammate_search__RC13.npz"]
    assert validate.validate(str(out)) == []
    runs, scenes = wio.load_runs(out), wio.load_scenes(out)
    counts = manifest["counts"]
    assert counts["total_runs"] == len(runs) == 13 + 12
    assert counts["total_scenes"] == len(scenes)
    assert counts["runs"]["teammate_search"]["RC01"] == {"FAIL": 1, "INVALID": 1, "PASS": 2}
    assert counts["runs"]["fred_scenariorunner"]["RC02"] == {"FAIL": 6, "INVALID": 3, "PASS": 3}
    assert counts["runs_with_telemetry"] == {"fred_scenariorunner": {"RC02": 1},
                                             "teammate_search": {"RC01": 3, "RC05": 1, "RC09": 3, "RC13": 4}}
    assert counts["superseded_runs"] == {"fred_scenariorunner": 1, "teammate_search": 3}
    assert counts["default_set_runs"] == {k: sum(r["in_default_set"] for r in runs if r["source"] == k)
                                          for k in ("fred_scenariorunner", "teammate_search")}
    assert sum(sum(c.values()) for c in counts["splits"]["runs"].values()) == len(runs)
    assert json.loads((out / "manifest.json").read_text()) == manifest
    assert manifest["dataset_version"] == "wm_dataset_v3" and manifest["built_utc"].endswith("Z")
    assert set(manifest["inputs"]) == {"teammate_search", "fred_scenariorunner", "teammate_rcx"}
    assert manifest["inputs"]["teammate_rcx"] is None
    assert manifest["reports"]["teammate_search"]["rows_read"] == 13
    assert manifest["reports"]["fred_scenariorunner"]["runs"] == 12
    by_scene = {s["scene_id"]: s for s in scenes}
    assert by_scene["fred_scenariorunner:Town06:RC02x@gap_m=30,v_mps=25"]["evidence_class"] == "U_LIBRARY"
    assert by_scene["teammate_search:RC01:g12"]["evidence_class"] is None
    assert all(r["split"] in ("train", "val", "test") for r in runs)
    meta = json.loads((out / "telemetry_meta.json").read_text())
    assert {"t", "speed", "contact", "phase_id", "gap_front", "gap_rear"} <= set(meta["channels"])
    assert meta["channels"]["speed"]["unit"] == "m/s"
    assert {"follow", "brake", "hold"} <= set(meta["phase_vocab"])
    assert meta["gap_columns"]["teammate_search"]["RC05"] == {"gap_front": "lead_gap", "gap_rear": "rl_gap"}
    assert meta["gap_columns"]["teammate_search"]["RC01"] == {"gap_front": "gap", "gap_rear": None}


def test_build_with_one_source_only(tmp_path):
    out = tmp_path / "out"
    manifest = build.build(None, str(build_fred_fixture(tmp_path / "fred")), str(out))
    assert validate.validate(str(out)) == []
    assert manifest["inputs"]["teammate_search"] is None
    assert set(manifest["counts"]["runs"]) == {"fred_scenariorunner"}
    assert "teammate_search" not in manifest["reports"]
    assert os.listdir(out / "telemetry") == ["fred_scenariorunner__RC02.npz"]
    assert json.loads((out / "telemetry_meta.json").read_text())["phase_vocab"] == []


def test_rebuild_clears_old_files_and_refuses_foreign_folder(built, tmp_path):
    out, _ = built
    build.build(None, str(tmp_path / "fred"), str(out))
    assert os.listdir(out / "telemetry") == ["fred_scenariorunner__RC02.npz"]
    assert validate.validate(str(out)) == []
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("keep me")
    with pytest.raises(ValueError):
        build.build(None, str(tmp_path / "fred"), str(foreign))
    assert (foreign / "notes.txt").read_text() == "keep me"


@pytest.mark.parametrize("which", ["teammate", "fred"])
def test_build_refuses_a_root_without_runs(tmp_path, which):
    empty = tmp_path / "empty"
    empty.mkdir()
    roots = {"teammate": (str(empty), None), "fred": (None, str(empty))}[which]
    with pytest.raises(ValueError) as err:
        build.build(*roots, str(tmp_path / "out"))
    assert str(empty) in str(err.value)
    assert not (tmp_path / "out").exists()


def test_validator_catches_duplicate_run_id(built):
    out, _ = built
    _rewrite_lines(out / wio.RUNS_FILE, lambda rows: rows.append(dict(rows[0])))
    problems = validate.validate(str(out))
    assert any(p.startswith("duplicate run_id ") for p in problems), problems


def test_validator_catches_run_without_scene_row(built):
    out, _ = built
    target = "teammate_search:RC01:g12"
    _rewrite_lines(out / "scenes.jsonl", lambda rows: rows.remove(next(r for r in rows if r["scene_id"] == target)))
    problems = validate.validate(str(out))
    assert any(f"scene_id {target} has no scene row" in p for p in problems), problems


def test_validator_catches_n_steps_mismatch(built):
    out, _ = built
    target = "teammate_search:RC01:rc01_carla:000_g12_brake_best"

    def stretch(rows):
        for r in rows:
            if r["run_id"] == target:
                r["n_steps"] += 1
    _rewrite_lines(out / wio.RUNS_FILE, stretch)
    problems = validate.validate(str(out))
    assert any(target in p and "n_steps" in p for p in problems), problems


def test_validator_catches_orphan_telemetry_key(built):
    out, _ = built
    path = out / "telemetry" / "teammate_search__RC01.npz"
    with np.load(path) as z:
        kept = {k: z[k] for k in z.files}
    kept["teammate_search:RC01:nobody/t"] = np.zeros(3, dtype=np.float32)
    np.savez_compressed(path, **kept)
    problems = validate.validate(str(out))
    assert any("teammate_search:RC01:nobody has no run" in p for p in problems), problems


def test_validator_catches_manifest_count_mismatch(built):
    out, _ = built
    path = out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["counts"]["total_runs"] += 1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    problems = validate.validate(str(out))
    assert problems == ["manifest.json: counts.total_runs does not match the files"], problems


def test_validator_catches_split_leak(built):
    out, _ = built
    target = "teammate_search:RC13:rc13_carla:001_dart2@20__benign_react_best"

    def leak(rows):
        for r in rows:
            if r["run_id"] == target:
                r["split"] = {"train": "test", "test": "train", "val": "train"}[r["split"]]
    _rewrite_lines(out / wio.RUNS_FILE, leak)
    problems = validate.validate(str(out))
    assert any("split_group RC13:dart2@20" in p for p in problems), problems


def test_validator_catches_wrong_scene_label(built):
    out, _ = built
    target = "teammate_search:RC01:g12"

    def relabel(rows):
        for r in rows:
            if r["scene_id"] == target:
                r["scene_label"] = "UNRESOLVED"
    _rewrite_lines(out / "scenes.jsonl", relabel)
    problems = validate.validate(str(out))
    assert any(target in p and "scene_label" in p for p in problems), problems


def test_validator_catches_missing_telemetry_key(built):
    out, _ = built
    target = "teammate_search:RC01:rc01_carla:000_g12_brake_best"
    path = out / "telemetry" / "teammate_search__RC01.npz"
    with np.load(path) as z:
        kept = {k: z[k] for k in z.files if not k.startswith(target + "/")}
    np.savez_compressed(path, **kept)
    problems = validate.validate(str(out))
    assert any(target in p and "telemetry" in p for p in problems), problems


def test_validator_catches_nan_text(built):
    out, _ = built
    path = out / wio.RUNS_FILE
    with wio.open_text(str(path)) as f:
        lines = f.read().splitlines()
    assert '"margin_norm": null' in lines[0]
    lines[0] = lines[0].replace('"margin_norm": null', '"margin_norm": NaN')
    with wio.open_text(str(path), "w") as f:
        f.write("\n".join(lines) + "\n")
    problems = validate.validate(str(out))
    assert any("runs.jsonl" in p and "NaN" in p for p in problems), problems
