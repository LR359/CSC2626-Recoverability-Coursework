"""wmdata core: schema, scene labels, splits and IO."""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wmdata import io as wio  # noqa: E402
from wmdata import labels, schema, splits  # noqa: E402


def _run(policy, world, label, scene="S1", case="RC01", source="teammate_search", **kw):
    fields = dict(run_id=f"{source}:{case}:{scene}:{policy}:{world}", source=source, case=case, scene_id=scene,
                  scenario="scn", theta_s={"a": 1.0}, world=world, town="Town10HD", policy_family="fam",
                  policy_name=policy, policy_kind="library", theta_p={}, label=label, split_group=f"{case}:{scene}",
                  provenance={"raw_path": "x", "row_index": 0, "code_version": "abc"})
    fields.update(kw)
    return schema.make_run(**fields)


def test_make_run_fills_all_fields_and_default_set():
    r = schema.make_run(run_id="a:RC01:x", source="teammate_search", case="RC01", scene_id="s", label="PASS")
    assert tuple(r) == schema.RUN_FIELDS
    assert r["superseded"] is False and r["has_telemetry"] is False and r["metrics"] == {}
    assert r["in_default_set"] is True
    assert schema.make_run(label="INVALID")["in_default_set"] is False
    assert schema.make_run(label="PASS", superseded=True)["in_default_set"] is False


def test_make_run_rejects_unknown_field_and_label():
    with pytest.raises(ValueError):
        schema.make_run(label="PASS", foo=1)
    with pytest.raises(ValueError):
        schema.make_run(label="OK")


def test_check_run_and_scene_report_problems():
    good = _run("A", "w", "PASS", split="train")
    assert schema.check_run(good) == []
    bad = dict(good, case="RC1", in_default_set=False)
    bad.pop("town")
    problems = " ".join(schema.check_run(bad))
    assert "case" in problems and "town" in problems and "in_default_set" in problems
    scene = labels.scene_rows([good])[0]
    assert schema.check_scene(scene) == []
    assert schema.check_scene(dict(scene, scene_label="MAYBE"))


def test_scene_recoverable_needs_pass_in_every_world():
    runs = [_run("A", "dart", "PASS"), _run("A", "benign", "FAIL"), _run("B", "dart", "PASS"),
            _run("B", "benign", "PASS")]
    s = labels.scene_rows(runs)[0]
    assert s["scene_label"] == "RECOVERABLE" and s["policies_passing"] == ["B"]
    assert s["worlds"] == ["benign", "dart"] and s["policies"] == ["A", "B"] and s["n_runs"] == 4


def test_scene_policy_missing_a_world_does_not_pass():
    runs = [_run("A", "dart", "PASS"), _run("B", "dart", "FAIL"), _run("B", "benign", "PASS")]
    s = labels.scene_rows(runs)[0]
    assert s["worlds"] == ["benign", "dart"]
    assert s["policies_passing"] == [] and s["scene_label"] != "RECOVERABLE"


def test_scene_unrecoverable_when_every_policy_fails_somewhere():
    runs = [_run("A", "dart", "FAIL"), _run("A", "benign", "PASS"), _run("B", "dart", "PASS"),
            _run("B", "benign", "FAIL")]
    s = labels.scene_rows(runs)[0]
    assert s["scene_label"] == "UNRECOVERABLE_IN_LIBRARY" and s["policies_passing"] == []


def test_scene_unresolved_when_non_failing_policy_is_invalid():
    s = labels.scene_rows([_run("A", "w", "FAIL"), _run("B", "w", "INVALID")])[0]
    assert s["scene_label"] == "UNRESOLVED" and s["n_invalid"] == 1


def test_scene_ignores_superseded_runs():
    runs = [_run("A", "w", "PASS", superseded=True), _run("A", "w", "FAIL")]
    s = labels.scene_rows(runs, notes={"S1": ["note"]})[0]
    assert s["scene_label"] == "UNRECOVERABLE_IN_LIBRARY" and s["n_runs"] == 1
    assert s["in_default_set"] is True and s["label_notes"] == ["note"] and s["evidence_class"] is None


def test_scene_all_superseded_is_labelled_but_not_default():
    s = labels.scene_rows([_run("A", "w", "PASS", superseded=True)])[0]
    assert s["scene_label"] == "RECOVERABLE" and s["in_default_set"] is False and s["label_notes"] == []


def test_splits_follow_the_pattern_and_never_split_a_group():
    runs = []
    for g in range(7):
        for pol in ("A", "B"):
            runs.append(_run(pol, "w", "PASS", scene=f"s{g}", split_group=f"RC01:g{g}"))
    other = [_run("A", "w", "PASS", scene="o", case="RC05", split_group="RC05:only")]
    splits.assign_splits(runs + other)
    order = sorted({r["split_group"] for r in runs}, key=lambda g: hashlib.sha1(g.encode()).hexdigest())
    pattern = ["train", "test", "train", "val", "train"]
    for r in runs:
        assert r["split"] == pattern[order.index(r["split_group"]) % 5]
    assert other[0]["split"] == "train"


def test_two_split_calls_agree():
    runs = [_run("A", "w", "PASS", scene=f"s{g}", split_group=f"RC01:g{g}") for g in range(20)]
    splits.assign_splits(runs)
    splits.assign_strict(runs)
    before = {r["split_group"]: (r["split"], r["split_strict"]) for r in runs}
    again = [dict(r) for r in reversed(runs)]
    splits.assign_splits(again)
    splits.assign_strict(again)
    assert {r["split_group"]: (r["split"], r["split_strict"]) for r in again} == before


def test_clean_json_replaces_nan_and_inf():
    out = wio.clean_json({"a": float("nan"), "b": [float("inf"), -math.inf, np.float32(1.5), np.int64(3)],
                          "c": np.float64("nan"), "d": np.bool_(True)})
    assert out == {"a": None, "b": [None, None, 1.5, 3], "c": None, "d": True}
    assert type(out["b"][3]) is int
    json.dumps(out, allow_nan=False)


def test_write_and_load_round_trip(tmp_path):
    r1 = _run("A", "w", "PASS", split="train", margin_norm=float("nan"))
    r2 = _run("B", "w", "FAIL", split="val", scene="S2")
    tel = {r1["run_id"]: {"t": np.array([0, 0.05], dtype=np.float32),
                          "t_since_cue": np.array([np.nan, 0.0], dtype=np.float32),
                          "contact": np.array([0, 1], dtype=np.uint8)}}
    scenes = labels.scene_rows([r1, r2])
    wio.write_dataset(tmp_path, [r1, r2], scenes, tel, {"channels": {}}, {"version": "v1"})
    for name in (wio.RUNS_FILE, "scenes.jsonl", "telemetry_meta.json", "manifest.json"):
        assert (tmp_path / name).is_file()
    with wio.open_text(str(tmp_path / wio.RUNS_FILE)) as f:
        text = f.read()
    assert "NaN" not in text and "Infinity" not in text
    runs = wio.load_runs(tmp_path)
    assert [r["run_id"] for r in runs] == [r1["run_id"], r2["run_id"]]
    assert runs[0]["telemetry_file"] == "telemetry/teammate_search__RC01.npz"
    assert runs[0]["telemetry_key"] == r1["run_id"] and runs[0]["has_telemetry"] is True
    assert runs[0]["margin_norm"] is None
    assert runs[1]["telemetry_file"] is None and runs[1]["has_telemetry"] is False
    assert len(wio.load_scenes(tmp_path)) == 2
    got = wio.load_telemetry(tmp_path, runs[0])
    assert set(got) == set(tel[r1["run_id"]])
    for k, v in tel[r1["run_id"]].items():
        assert got[k].dtype == v.dtype
        np.testing.assert_array_equal(got[k], v)
    assert wio.load_telemetry(tmp_path, runs[1]) == {}
