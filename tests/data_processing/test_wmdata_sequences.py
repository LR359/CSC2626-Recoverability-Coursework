"""wmdata v3 sequences: model-ready arrays of teammate_rcx runs, policy_obs, the role-free slots and the feature spec
(spec 2026-11-15, "Amendment 2026-11-17" "Sequences", amendments (i), (j) and (k))."""
import collections
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TESTS = os.path.dirname(os.path.abspath(__file__))
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)

from test_wmdata_rcx import (CUE_TICK, INPUT_COLUMNS, K0, K_TICKS, N_TICKS, REAL_ROOT, V0, V1,  # noqa: E402
                             build_rcx_fixture)
from wmdata import descriptors, rcx, schema, sequences  # noqa: E402


@pytest.fixture
def fixture(tmp_path):
    root = str(build_rcx_fixture(tmp_path))
    runs, _ = rcx.load(root)
    return root, {r["run_id"]: r for r in runs}


def _seq(root, run, cols=None):
    observed = rcx.read_run(root, run)["observed"]
    cols = sequences.policy_obs_columns([list(observed)]) if cols is None else cols
    return sequences.from_rcx(observed, cols, 0.05), observed


def test_shapes_and_dtypes(fixture):
    root, by = fixture
    (arrays, tracks, excluded, named), _ = _seq(root, by[V1])
    assert sorted(arrays) == sorted(sequences.SEQUENCE_ARRAYS)
    n = N_TICKS
    assert arrays["t"].shape == (n,) and arrays["t"].dtype == np.float32
    np.testing.assert_allclose(arrays["t"], 0.05 * np.arange(n), atol=1e-5)
    assert arrays["ego"].shape == (n, 5) and arrays["action"].shape == (n, 4)
    assert arrays["actors_free"].shape == (n, 16, 7) and arrays["actor_free_visible"].dtype == np.uint8
    assert arrays["policy_obs"].shape == (n, 2) and arrays["policy_obs_valid"].dtype == np.uint8
    assert arrays["valid"].tolist() == [1] * n
    assert named[0] == ["parked", "van"] and named[1].shape == (n, 2) and named[2].shape == (n, 2, 7)
    assert excluded == [] and {t["actor"] for t in tracks} == {"parked", "van"}
    sequences.check_free_against_named(arrays, tracks, excluded, *named)


def test_ego_uses_accel_lat_f_and_kent_hand_brake_is_zero(fixture):
    root, by = fixture
    assert sequences.EGO == ("speed", "accel_long", "accel_lat_f", "ego_yaw_rel", "ego_t")
    (arrays, *_), observed = _seq(root, by[V0])
    np.testing.assert_array_equal(arrays["ego"][:, 2], observed["accel_lat_f"])
    (karrays, *_), kobs = _seq(root, by[K0])
    assert "hand_brake" not in kobs and karrays["action"][:, 3].tolist() == [0.0] * K_TICKS
    np.testing.assert_array_equal(karrays["action"][:, 0], kobs["throttle"])


def test_policy_obs_columns_flags_and_empty_cells(fixture):
    root, by = fixture
    kobs = rcx.read_run(root, by[K0])["observed"]
    vobs = rcx.read_run(root, by[V0])["observed"]
    cols = sequences.policy_obs_columns([list(vobs), list(kobs)])
    assert cols == ["obs_v", "obs_cue", "obs_ego_v", "obs_hazard", "obs_La0_present", "obs_La0_dx"]
    values, valid = sequences.policy_obs(kobs, cols)
    assert valid[:, :2].sum() == 0 and values[:, :2].sum() == 0  # Kent's run has none of Victor's columns
    j = cols.index("obs_La0_dx")
    assert valid[1, j] == 0 and values[1, j] == 0 and valid[0, j] == 1 and values[0, j] == 80.0
    v, ok = sequences.policy_obs(vobs, cols)
    assert v[:, cols.index("obs_cue")].tolist() == [0, 0, 1, 1, 1, 1] and ok[:, 1].all()


def test_no_ground_truth_or_reference_column_reaches_an_input():
    assert set(sequences.EGO) | set(sequences.ACTION) | {"sim_time"} == INPUT_COLUMNS
    assert not set(sequences.EGO) & set(sequences.REFERENCE_ONLY_EGO_COLUMNS)
    assert "accel_lat" in sequences.REFERENCE_ONLY_EGO_COLUMNS


def test_nan_in_ego_or_action_raises(fixture):
    root, by = fixture
    observed = rcx.read_run(root, by[V0])["observed"]
    observed["speed"][3] = np.nan
    with pytest.raises(ValueError, match="speed"):
        sequences.from_rcx(observed, [], 0.05)
    del observed["throttle"]
    with pytest.raises(ValueError, match="throttle"):
        sequences.from_rcx(dict(observed, speed=np.zeros(N_TICKS, dtype=np.float32)), [], 0.05)


def test_the_cell_check_catches_a_wrong_slot(fixture):
    root, by = fixture
    (arrays, tracks, excluded, named), _ = _seq(root, by[V1])
    bad = dict(arrays, actors_free=arrays["actors_free"].copy())
    t = tracks[0]
    bad["actors_free"][t["first_tick"], t["slot"], 0] += 1.0
    with pytest.raises(ValueError, match="features differ"):
        sequences.check_free_against_named(bad, tracks, excluded, *named)
    with pytest.raises(ValueError, match="outside every track"):
        sequences.check_free_against_named(arrays, tracks[1:], excluded, *named)


def test_window_keeps_the_actors_visible_before_the_decision(fixture):
    root, by = fixture
    (arrays, _, _, named), _ = _seq(root, by[V1])
    w = sequences.window(arrays, named, CUE_TICK)
    assert len(w["t"]) == CUE_TICK and w["ego"].shape == (CUE_TICK, 5)
    assert sorted(w["actors"]) == ["parked", "van"]
    vis, feats = w["actors"]["van"]
    assert vis.tolist() == [0, 1] and feats.shape == (CUE_TICK, 7)


def test_feature_spec_roles_and_names():
    spec = sequences.feature_spec(["escape:lane_change", "options.brake:brake"],
                                  {"escape:lane_change": ["a_lc"]}, {"RC10": ["obs_ego_v"]}, [{"name": "X"}])
    arrays = spec["arrays"]
    assert sorted(arrays) == sorted(sequences.SEQUENCE_ARRAYS)
    assert "actors" not in arrays and "truth" not in arrays
    for name in ("t", "ego", "actors_free", "actor_free_visible", "actor_free_new", "action", "valid", "policy_obs"):
        assert arrays[name]["role"] == "input", name
    assert arrays["policy_obs_valid"]["role"] == "mask"
    assert arrays["ego"]["channels"] == list(sequences.EGO) and arrays["ego"]["unit"][3] == "deg"
    assert arrays["actors_free"]["unit"][4] == "deg" and "rad" in spec["units_note"]
    assert spec["policy_obs_columns"] == {"RC10": ["obs_ego_v"]}
    assert spec["engine_notes"]["kent"]["action"].startswith("hand_brake is 0")
    assert "cue_delivered" in spec["cue_note"] and "200" in spec["sequence_files"]
    rf = spec["run_fields"]
    assert tuple(rf) == schema.RUN_FIELDS and tuple(spec["profile_fields"]) == schema.PROFILE_FIELDS
    for k in ("theta_s", "label", "engine", "pass_rule_id", "hidden_world", "source_split", "decision_step_source"):
        assert rf[k]["role"] in ("reference_only", "target"), k
    assert rf["policy_descriptor"]["role"] == "input" and rf["decision_step"]["role"] == "input"
    assert spec["policy_descriptor"]["names"][-2:] == ["family=escape:lane_change", "family=options.brake:brake"]
    assert spec["margin_definition"]["teammate_rcx"] == "delivered_constraints"
    assert "accel_lat" in spec["reference_only_columns"]["ego_observable.csv"]
    assert spec["reference_only_columns"]["ground_truth.csv"] == ["*"]


def test_feature_spec_needs_a_unit_for_every_field(monkeypatch):
    monkeypatch.setattr(schema, "RUN_FIELDS", schema.RUN_FIELDS + ("brand_new",))
    with pytest.raises(ValueError, match="brand_new"):
        sequences.feature_spec([], {}, {}, [])


def test_describe_requires_param_names():
    run = schema.make_run(run_id="teammate_rcx:RC01:x", source="teammate_rcx", case="RC01", label="PASS",
                          policy_family="profile_policy:brake", theta_p={"d0": 1.0})
    with pytest.raises(TypeError):
        descriptors.describe(run, ["profile_policy:brake"])


@pytest.mark.needs_local_data
@pytest.mark.skipif(not os.path.isdir(REAL_ROOT), reason="the hand-off delivery is not on this machine")
def test_real_data_sequences_of_two_runs_per_engine():
    for case in ("RC04", "RC10"):
        runs, _ = rcx.load(REAL_ROOT, cases=[case])
        live = [r for r in runs if not r["superseded"] and r["label"] != "INVALID"][:2]
        for r in live:
            observed = rcx.read_run(REAL_ROOT, r)["observed"]
            cols = sequences.policy_obs_columns([list(observed)])
            arrays, tracks, excluded, named = sequences.from_rcx(observed, cols, 0.05)
            sequences.check_free_against_named(arrays, tracks, excluded, *named)
            assert np.isfinite(arrays["ego"]).all() and excluded == []
            assert arrays["policy_obs"].shape[1] == len(cols) > 0


# ---- role-free actor slots (spec amendment (i)) ----

def _scene(tracks, n, k=None):
    """Hand-built named arrays: `tracks` maps an actor index to {tick: (rel_s, rel_t)}; every other cell is not
    visible. Feature 2 (rel_vs) holds 100 * actor + tick so a value can be traced back to its actor."""
    k = k if k is not None else max(tracks) + 1
    visible = np.zeros((n, k), dtype=np.uint8)
    actors = np.zeros((n, k, len(sequences.FEATURES)), dtype=np.float32)
    for a, ticks in tracks.items():
        for t, (s, lat) in ticks.items():
            visible[t, a] = 1
            actors[t, a, :3] = (s, lat, 100 * a + t)
            actors[t, a, 5:] = (4.5, 1.8)
    return visible, actors


def _slot_of(arrays, actor, t):
    """The slot that holds `actor` (traced through rel_vs) at tick t, or None."""
    hits = np.flatnonzero((arrays["actor_free_visible"][t] == 1)
                          & (arrays["actors_free"][t, :, 2] == 100 * actor + t))
    return int(hits[0]) if len(hits) else None


def test_free_slot_constants():
    assert sequences.K_FREE == 16 and sequences.RELEASE_S == 2.0 and sequences.MIN_HISTORY_S == 5.0
    assert sequences.release_ticks(0.05) == 40 and sequences.release_ticks(0.5) == 4
    assert sequences.release_ticks(0.3) == 7  # 6.67 ticks, rounded up


def test_free_slots_shapes_and_order_by_distance_then_rel_s_then_name():
    names = ["far", "b", "c", "a"]
    # far: 10 m; b: (3, 4) and a: (-3, 4) both 5 m with |rel_s| 3, tie broken by the name; c: (4, 3), 5 m, |rel_s| 4
    vis, act = _scene({0: {0: (10.0, 0.0)}, 1: {0: (3.0, 4.0)}, 2: {0: (4.0, 3.0)}, 3: {0: (-3.0, 4.0)}}, n=1)
    arrays, tracks, excluded = sequences.free_slots(vis, act, names, 0.05)
    assert set(arrays) == {"actors_free", "actor_free_visible", "actor_free_new"}
    assert arrays["actors_free"].shape == (1, 16, 7) and arrays["actors_free"].dtype == np.float32
    assert arrays["actor_free_visible"].shape == (1, 16) and arrays["actor_free_visible"].dtype == np.uint8
    assert arrays["actor_free_new"].shape == (1, 16) and arrays["actor_free_new"].dtype == np.uint8
    assert [_slot_of(arrays, a, 0) for a in (3, 1, 2, 0)] == [0, 1, 2, 3]
    assert [(x["slot"], x["actor"]) for x in tracks] == [(0, "a"), (1, "b"), (2, "c"), (3, "far")]
    assert excluded == []
    assert arrays["actor_free_new"][0].tolist() == [1, 1, 1, 1] + [0] * 12
    np.testing.assert_array_equal(arrays["actors_free"][0, 1], act[0, 1])


def test_free_slots_gives_the_lowest_free_slot():
    # dt 0.5 s: a slot is held 4 ticks after its actor was last visible. Actor 0 (slot 0) leaves after tick 0,
    # actor 1 (slot 1) stays; actor 2 appears at tick 6, after slot 0 was freed at tick 5
    vis, act = _scene({0: {0: (5.0, 0.0)}, 1: {t: (8.0, 0.0) for t in range(8)}, 2: {6: (2.0, 0.0), 7: (2.0, 0.0)}},
                      n=8)
    arrays, tracks, _ = sequences.free_slots(vis, act, ["x", "y", "z"], 0.5)
    assert _slot_of(arrays, 0, 0) == 0 and _slot_of(arrays, 1, 7) == 1
    assert _slot_of(arrays, 2, 6) == 0 and _slot_of(arrays, 2, 7) == 0
    assert tracks[-1] == {"slot": 0, "actor": "z", "first_tick": 6, "last_tick": 7}
    # while the slot is held, nobody else takes it: an actor arriving at tick 2 gets slot 2
    vis, act = _scene({0: {0: (5.0, 0.0)}, 1: {t: (8.0, 0.0) for t in range(8)}, 2: {2: (1.0, 0.0)}}, n=8)
    arrays, _, _ = sequences.free_slots(vis, act, ["x", "y", "z"], 0.5)
    assert _slot_of(arrays, 2, 2) == 2


def test_free_slots_keeps_a_slot_through_a_short_gap_and_starts_a_new_track_after_a_long_one():
    # dt 0.5 s, hold 4 ticks. Actor 0: seen at 0, unseen 1-3 (1.5 s), seen at 4: same track.
    # Actor 1: seen at 0, unseen 1-4 (2.0 s), seen at 5: a new track, marked new.
    vis, act = _scene({0: {0: (5.0, 0.0), 4: (5.0, 0.0)}, 1: {0: (6.0, 0.0), 5: (6.0, 0.0)},
                       2: {2: (7.0, 0.0)}}, n=6)
    arrays, tracks, _ = sequences.free_slots(vis, act, ["p", "q", "r"], 0.5)
    assert _slot_of(arrays, 0, 0) == 0 and _slot_of(arrays, 0, 4) == 0
    assert arrays["actor_free_new"][4, 0] == 0
    assert _slot_of(arrays, 1, 0) == 1 and _slot_of(arrays, 1, 5) == 1  # slot 1 was free again: the lowest
    assert arrays["actor_free_new"][5, 1] == 1
    assert [t for t in tracks if t["actor"] == "q"] == [{"slot": 1, "actor": "q", "first_tick": 0, "last_tick": 0},
                                                       {"slot": 1, "actor": "q", "first_tick": 5, "last_tick": 5}]
    assert [t for t in tracks if t["actor"] == "p"] == [{"slot": 0, "actor": "p", "first_tick": 0, "last_tick": 4}]
    # new marks exactly the first tick of every track
    want = np.zeros_like(arrays["actor_free_new"])
    for t in tracks:
        want[t["first_tick"], t["slot"]] = 1
    np.testing.assert_array_equal(arrays["actor_free_new"], want)


def test_free_slots_features_are_zero_where_not_visible():
    vis, act = _scene({0: {0: (5.0, 1.0), 3: (4.0, 1.0)}, 1: {1: (9.0, 0.0)}}, n=5)
    arrays, _, _ = sequences.free_slots(vis, act, ["p", "q"], 0.5)
    hidden = arrays["actor_free_visible"] == 0
    assert hidden.any() and (arrays["actors_free"][hidden] == 0).all()
    assert arrays["actor_free_visible"][:, 0].tolist() == [1, 0, 0, 1, 0]  # held through ticks 1-2, not visible
    assert int(arrays["actor_free_visible"].sum()) == int(vis.sum())


def test_free_slots_excludes_an_actor_only_when_more_than_k_free_are_visible():
    n_act = 17
    vis, act = _scene({a: {0: (float(a + 1), 0.0), 1: (float(a + 1), 0.0)} for a in range(n_act)}, n=2)
    names = [f"a{a:02d}" for a in range(n_act)]
    arrays, tracks, excluded = sequences.free_slots(vis, act, names, 0.05)
    assert excluded == [{"actor": "a16", "first_tick": 0}]  # the farthest, listed once
    assert len(tracks) == 16 and "a16" not in {t["actor"] for t in tracks}
    assert int(arrays["actor_free_visible"].sum()) == 32


def test_free_slots_is_causal():
    rng = np.random.default_rng(3)
    n, k = 40, 20
    vis = (rng.random((n, k)) < 0.4).astype(np.uint8)
    act = np.where(vis[:, :, None] == 1, rng.normal(0, 20, (n, k, 7)), 0).astype(np.float32)
    names = [f"n{i}" for i in range(k)]
    full, _, _ = sequences.free_slots(vis, act, names, 0.2)
    for cut in (1, 7, 23, 39):
        part, _, _ = sequences.free_slots(vis[:cut], act[:cut], names, 0.2)
        for name, a in part.items():
            np.testing.assert_array_equal(a, full[name][:cut], err_msg=f"{name} at cut {cut}")


def test_free_slots_never_puts_one_actor_in_two_slots():
    rng = np.random.default_rng(5)
    n, k = 60, 25
    vis = (rng.random((n, k)) < 0.5).astype(np.uint8)
    act = np.where(vis[:, :, None] == 1, rng.normal(0, 20, (n, k, 7)), 0).astype(np.float32)
    act[:, :, 2] = np.where(vis == 1, 100 * np.arange(k)[None, :] + np.arange(n)[:, None], 0)
    arrays, tracks, excluded = sequences.free_slots(vis, act, [f"n{i}" for i in range(k)], 0.2)
    for t in range(n):
        held = arrays["actors_free"][t, :, 2][arrays["actor_free_visible"][t] == 1]
        assert len(held) == len(set(held.tolist())), t
    by_actor = collections.defaultdict(list)
    for x in tracks:
        by_actor[x["actor"]].append((x["first_tick"], x["last_tick"]))
    for spans in by_actor.values():
        spans.sort()
        assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))
    # amendment (j): an actor is left out only at a tick with more than 16 visible actors
    crowded = {int(t) for t in np.flatnonzero(vis.sum(1) > 16)}
    assert {x["first_tick"] for x in excluded} <= crowded
    assert bool(excluded) == bool(crowded)
    assert sequences.free_slots(vis, act, [f"n{i}" for i in range(k)], 0.2)[1] == tracks  # deterministic


def test_feature_spec_fields_of_amendment_i():
    spec = sequences.feature_spec(["escape:lane_change", "profile_policy:brake"], {}, {}, [])
    assert "policy_obs_columns" in spec
    rf, pf, ef = spec["run_fields"], spec["profile_fields"], spec["entry_fields"]
    assert ef["margin_robust_complete"]["role"] == "mask" and "upper bound" in ef["margin_robust_complete"]["note"]
    assert rf["limiting_constraint"]["role"] == "target"
    assert "fred_scenariorunner" in rf["limiting_constraint"]["note"]
    assert rf["history_s"]["role"] == "reference_only" and rf["history_s"]["unit"] == "s"
    assert pf["history_s"]["unit"] == "s" and "history_ref" in pf["history_s"]["note"]
    assert rf["short_history"]["role"] == "reference_only" and "5.0" in rf["short_history"]["note"]
    for k in ("actor_free_excluded", "actor_free_tracks"):
        assert rf[k]["role"] == "reference_only" and rf[k]["note"]
    fields = spec["policy_descriptor_fields"]
    assert list(fields["names"]) == list(descriptors.NAMES)
    for name in descriptors.NAMES:
        f = fields["names"][name]
        assert f["meaning"] and "unit" in f, name
        assert f["scaling"] == "raw, not normalized" and f["missing"] == "0 with mask 0", name
    assert "brake_unit_is_fraction" in fields["names"]["brake_1"]["unit"]
    assert "family=" in fields["family_one_hot"]["meaning"] and fields["family_one_hot"]["missing"]
    assert "fresh at the decision point" in fields["note"]


# ---- amendment (j): a held slot gives way to a visible actor ----

def _held_out_of_view(n_ticks=4):
    """16 actors visible at tick 0 only (actor a at distance a + 1, so in slot a), with a different last visible tick
    each: actor a is also visible at tick a // 4 (ticks 0-3), so slots 0-3 were out of view longest."""
    tracks = {a: {0: (float(a + 1), 0.0), a // 4: (float(a + 1), 0.0)} for a in range(16)}
    return tracks, n_ticks


def test_a_full_set_of_held_slots_gives_way_to_a_new_visible_actor():
    tracks, _ = _held_out_of_view()
    # tick 4: actors 0-3 last seen at 0, 4-7 at 1, 8-11 at 2, 12-15 at 3; every slot is held (hold 40 ticks)
    tracks[16] = {4: (30.0, 0.0), 5: (30.0, 0.0)}
    tracks[0] = {0: (1.0, 0.0)}
    tracks[1] = {0: (2.0, 0.0), 1: (2.0, 0.0)}  # actor 1 now last seen at 1, so slot 0 (last seen 0) is the oldest
    tracks[2] = {0: (3.0, 0.0), 1: (3.0, 0.0)}
    tracks[3] = {0: (4.0, 0.0), 1: (4.0, 0.0)}
    vis, act = _scene(tracks, n=6)
    names = [f"a{a:02d}" for a in range(17)]
    arrays, tr, excluded = sequences.free_slots(vis, act, names, 0.05)
    assert excluded == []
    assert _slot_of(arrays, 16, 4) == 0 and _slot_of(arrays, 16, 5) == 0
    assert arrays["actor_free_new"][4, 0] == 1
    assert [t for t in tr if t["slot"] == 0] == [{"slot": 0, "actor": "a00", "first_tick": 0, "last_tick": 0},
                                                 {"slot": 0, "actor": "a16", "first_tick": 4, "last_tick": 5}]


def test_a_tie_on_the_last_visible_tick_gives_the_lowest_slot():
    tracks = {a: {0: (float(a + 1), 0.0)} for a in range(16)}  # all last seen at tick 0
    tracks[16] = {2: (50.0, 0.0)}
    tracks[17] = {2: (60.0, 0.0)}
    vis, act = _scene(tracks, n=3)
    arrays, _, excluded = sequences.free_slots(vis, act, [f"a{a:02d}" for a in range(18)], 0.05)
    assert excluded == []
    assert _slot_of(arrays, 16, 2) == 0 and _slot_of(arrays, 17, 2) == 1


def test_a_slot_whose_actor_is_visible_is_never_taken():
    # 15 actors stay visible; actor 15 is out of view after tick 0; two newcomers arrive at tick 2
    tracks = {a: {t: (float(a + 1), 0.0) for t in range(3)} for a in range(15)}
    tracks[15] = {0: (16.0, 0.0)}
    tracks[16] = {2: (40.0, 0.0)}
    tracks[17] = {2: (45.0, 0.0)}
    vis, act = _scene(tracks, n=3)
    arrays, _, excluded = sequences.free_slots(vis, act, [f"a{a:02d}" for a in range(18)], 0.05)
    assert _slot_of(arrays, 16, 2) == 15  # the only slot whose actor is out of view
    assert excluded == [{"actor": "a17", "first_tick": 2}]  # 17 visible at tick 2: the farthest is left out
    for a in range(15):
        assert _slot_of(arrays, a, 2) == a
    # 17 visible at one tick from the start: exactly one left out, the farthest
    vis, act = _scene({a: {0: (float(a + 1), 0.0)} for a in range(17)}, n=1)
    _, _, excluded = sequences.free_slots(vis, act, [f"a{a:02d}" for a in range(17)], 0.05)
    assert excluded == [{"actor": "a16", "first_tick": 0}]


def test_eviction_is_causal():
    rng = np.random.default_rng(11)
    n, k = 60, 40
    vis = (rng.random((n, k)) < 0.25).astype(np.uint8)  # about 10 visible per tick, many held: evictions
    act = np.where(vis[:, :, None] == 1, rng.normal(0, 20, (n, k, 7)), 0).astype(np.float32)
    names = [f"n{i:02d}" for i in range(k)]
    full, tracks, _ = sequences.free_slots(vis, act, names, 0.2)
    hold = sequences.release_ticks(0.2)
    by_slot = collections.defaultdict(list)
    for t in tracks:
        by_slot[t["slot"]].append(t)
    evicted = sum(1 for ts in by_slot.values() for a, b in zip(ts, ts[1:]) if b["first_tick"] <= a["last_tick"] + hold)
    assert evicted > 0
    for cut in (1, 13, 31, 59):
        part, _, _ = sequences.free_slots(vis[:cut], act[:cut], names, 0.2)
        for name, a in part.items():
            np.testing.assert_array_equal(a, full[name][:cut], err_msg=f"{name} at cut {cut}")


def test_an_evicted_actor_seen_again_is_a_new_track():
    tracks = {a: {0: (float(a + 1), 0.0)} for a in range(16)}
    tracks[16] = {2: (50.0, 0.0)}  # takes slot 0 from actor 0
    tracks[0] = {0: (1.0, 0.0), 3: (1.0, 0.0)}  # actor 0 back at tick 3, well inside its old 2.0 s hold
    vis, act = _scene(tracks, n=4)
    arrays, tr, excluded = sequences.free_slots(vis, act, [f"a{a:02d}" for a in range(17)], 0.05)
    assert excluded == []
    assert _slot_of(arrays, 16, 2) == 0
    back = _slot_of(arrays, 0, 3)
    assert back == 1  # slot 1 (actor 1, last seen at 0) is now the oldest held slot
    assert arrays["actor_free_new"][3, back] == 1
    assert [(t["slot"], t["first_tick"], t["last_tick"]) for t in tr if t["actor"] == "a00"] == [(0, 0, 0), (1, 3, 3)]
