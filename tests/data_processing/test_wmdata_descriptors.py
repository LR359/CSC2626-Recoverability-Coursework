"""wmdata v2: run fields, profile rows, policy descriptors and strict splits (spec 2026-11-15, "New run fields",
"Policy descriptor", "History alignment and recovery profiles")."""
import collections
import hashlib
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wmdata import descriptors, schema, splits  # noqa: E402

TEAMMATE_ROOT = os.environ.get("WMDATA_TEAMMATE_ROOT", "")  # the old teammate_search results_search/ folder; unset: skip
FRED_ROOT = os.environ.get("WMDATA_FRED_ROOT", os.path.join(ROOT, "mining", "results", "carla_scenariorunner"))
SLOTS = ("t_intervene_s", "brake_1", "stage_1_s", "brake_2", "surge_accel", "lat_target_m", "lc_time_s",
         "trigger_ttc_s", "trigger_gap_m", "speed_target_mps")
FAMILY_PARAMS = tuple(f"family_param_{i}" for i in range(1, 11))  # spec amendment (k): 10 family slots
EMPTY = dict.fromkeys(SLOTS + FAMILY_PARAMS + ("brake_unit_is_fraction",))


def _run(source="teammate_search", case="RC01", family="brake", name=None, theta_p=None, commands=None, **kw):
    fields = dict(run_id=f"{source}:{case}:{family}:{kw.pop('rid', 0)}", source=source, case=case, scene_id="S",
                  policy_family=family, policy_name=name or family, theta_p=theta_p or {}, commands=commands,
                  label="PASS", split_group=kw.pop("split_group", f"{case}:g"), scenario="scn", theta_s={},
                  world="w", policy_kind="library", provenance={"raw_path": "x", "row_index": 0})
    fields.update(kw)
    return schema.make_run(**fields)


def _describe(run, fams, names=None):
    """descriptors.describe with the run's own family parameter names unless `names` is given."""
    return descriptors.describe(run, fams, descriptors.family_param_names([run]) if names is None else names)


def _slots(desc):
    """{slot: value or None when masked} over NAMES."""
    return {n: (v if m else None) for n, v, m in zip(descriptors.NAMES, desc["values"], desc["mask"])}


def _cmd(t, long, lat=None):
    return {"decision_t": t, "effective_t": t + 0.25, "long": long, "lat_target": lat}


def test_profile_policy_maps_slots_and_masks_t1_99():
    fams = ["brake", "surge_brake", "two_stage"]
    one = _slots(_describe(_run(family="brake", theta_p={"a0": 0.0, "d0": 0.4, "a1": 5.5, "t1": 99.0}),
                                      fams))
    assert one == EMPTY | {"t_intervene_s": 0.4, "brake_1": 5.5, "brake_unit_is_fraction": 0.0}
    surge = _slots(_describe(
        _run(family="surge_brake", theta_p={"a0": 0.6, "d0": 0.8, "a1": 5.7, "t1": 99.0, "a2": 5.7}), fams))
    assert surge["surge_accel"] == 0.6 and surge["stage_1_s"] is None and surge["brake_2"] is None
    two = _slots(_describe(
        _run(family="two_stage", theta_p={"a0": 0.0, "d0": 1.3, "a1": 4.8, "t1": 2.1, "a2": 6.3, "v_target": 8.0}),
        fams))
    assert (two["stage_1_s"], two["brake_2"], two["speed_target_mps"], two["surge_accel"]) == (2.1, 6.3, 8.0, None)


def test_lane_change_family_maps_lc_and_triggers():
    fams = ["abort", "abort_surge", "commit_surge"]
    tp = {"mode": "abort", "surge_acc": 1.6, "surge_dur": 2.3, "ttc_abort": 6.1, "gap_abort": 14.2, "t_ret": 2.6}
    d = _slots(_describe(_run(case="RC05", family="abort_surge", theta_p=tp), fams))
    assert d == EMPTY | {"surge_accel": 1.6, "trigger_ttc_s": 6.1, "trigger_gap_m": 14.2,
                         "lc_time_s": 2.6, "family_param_1": 2.3, "brake_unit_is_fraction": 0.0}
    # a commit policy never aborts: the abort settings summary.json records for it are read by no slot
    commit = _slots(_describe(
        _run(case="RC05", family="commit_surge", theta_p={"mode": "commit", "surge_acc": 4.4, "t_lc": 4.0,
                                                          "t_ret": 2.5, "ttc_abort": 4.5, "gap_abort": 8.0,
                                                          "lane_w": 3.5}), fams))
    assert commit == EMPTY | {"surge_accel": 4.4, "lc_time_s": 4.0, "brake_unit_is_fraction": 0.0}
    rs = _slots(_describe(_run(case="RC13", family="reachable_set", theta_p={
        "v_ped_max": 3.1, "horizon": 1.7, "pad": 0.4, "a_max": 2.0, "v_target": 8.0, "ped_r": 0.3,
        "ego_half_w": 1.08, "ego_half_l": 2.4, "lane_half": 1.75}), ["reachable_set"]))
    assert rs == EMPTY | {"brake_1": 2.0, "speed_target_mps": 8.0, "family_param_1": 1.7, "family_param_2": 0.4,
                          "family_param_3": 3.1, "brake_unit_is_fraction": 0.0}
    ps = _slots(_describe(_run(case="RC13", family="pre_slow", theta_p={
        "v_slow": 7.3, "zone": 27.0, "a_react": 4.4}), ["pre_slow"]))
    assert (ps["speed_target_mps"], ps["trigger_gap_m"], ps["brake_1"]) == (7.3, 27.0, 4.4)


def test_fred_commands_give_timing_brake_and_lateral():
    fams = ["brake_0.5s_then_left", "brake_steer_left_lc1.2", "bypass_left_lc3", "brake_in_grip_0.293",
            "shared_slowdown_then_branch", "enter_at_7s", "brake_change_left"]
    src = "fred_scenariorunner"
    then_left = _slots(_describe(_run(
        source=src, case="RC02", family="brake_0.5s_then_left", theta_p={"prefix_s": 1.0},
        commands=[_cmd(1.0, "brake"), _cmd(1.5, "keep", -3.5)]), fams))
    # only the first command is read: the later "keep, left" is issued only when the run lasts that long
    assert then_left == EMPTY | {"t_intervene_s": 1.0, "brake_1": 1.0, "stage_1_s": 0.5,
                                                "brake_unit_is_fraction": 1.0}
    cut = _slots(_describe(_run(source=src, case="RC02", family="brake_0.5s_then_left",
                                           commands=[_cmd(1.0, "brake")]), fams))
    assert cut == then_left
    change = [_cmd(3.0, "brake", -3.5), _cmd(4.2, "keep", -3.5)]
    lasted = _slots(_describe(_run(source=src, case="RC14", family="brake_change_left",
                                              theta_p={"prefix_s": 3.0}, commands=change), fams))
    short = _slots(_describe(_run(source=src, case="RC14", family="brake_change_left",
                                             theta_p={"prefix_s": 3.0}, commands=change[:1]), fams))
    assert lasted == short and lasted["stage_1_s"] is None and lasted["lat_target_m"] == -3.5
    steer = _slots(_describe(_run(source=src, case="RC02", family="brake_steer_left_lc1.2",
                                             theta_p={"prefix_s": 1.3}, commands=[_cmd(1.3, "brake", -4.0)]), fams))
    assert (steer["lc_time_s"], steer["lat_target_m"], steer["brake_1"], steer["stage_1_s"]) == (1.2, -4.0, 1.0, None)
    bypass = _slots(_describe(_run(source=src, case="RC18", family="bypass_left_lc3",
                                              theta_p={"brake_s": 0.0, "lc_time": 3.0, "side": -1},
                                              commands=[_cmd(0.0, "keep", -3.5)]), fams))
    assert (bypass["lc_time_s"], bypass["brake_1"], bypass["stage_1_s"], bypass["lat_target_m"]) == (3.0, None, None,
                                                                                                    -3.5)
    assert bypass["family_param_1"] == -1.0  # side
    grip = _slots(_describe(_run(source=src, case="RC18", family="brake_in_grip_0.293",
                                            theta_p={"brake_frac": 0.293}, commands=[_cmd(0.0, "brake")]), fams))
    assert grip["brake_1"] == 0.293
    tp = {"blind": None, "branch_brake": 1.0, "lc_time": 2.0, "memory": True, "trunk_brake": 0.8, "v_floor": 8.0}
    cmds = [_cmd(0.0, "brake", 0.0), _cmd(1.25, "brake", -4.0), _cmd(1.8, "keep", -4.0)]
    branch = _slots(_describe(_run(source=src, case="RC10", family="shared_slowdown_then_branch",
                                              theta_p=tp, commands=cmds), fams))
    # no second stage: branch_brake stays a family parameter
    assert branch == EMPTY | {"t_intervene_s": 0.0, "brake_1": 0.8, "lc_time_s": 2.0, "speed_target_mps": 8.0,
                              "family_param_1": 1.0, "brake_unit_is_fraction": 1.0}
    assume = _slots(_describe(_run(source=src, case="RC10", family="branch_or_assume_left_0.5",
                                              theta_p=dict(tp, assume_left_after=0.5), commands=cmds), fams + [
                                                  "branch_or_assume_left_0.5"]))
    assert (assume["stage_1_s"], assume["brake_2"]) == (0.5, 1.0)
    enter = _slots(_describe(_run(source=src, case="RC06", family="enter_at_7s",
                                             theta_p={"prefix_s": 7.0}, commands=[]), fams))
    entered = _slots(_describe(_run(source=src, case="RC06", family="enter_at_7s",
                                               theta_p={"prefix_s": 7.0}, commands=[_cmd(7.0, "keep", -3.5)]), fams))
    assert enter["t_intervene_s"] == 7.0 and entered == enter


def test_fred_no_commands_all_masked_but_family():
    fams = ["fixed_right", "lane_follow"]
    d = _describe(_run(source="fred_scenariorunner", case="RC02", family="lane_follow",
                                  theta_p={"prefix_s": 1.0}, commands=[]), fams)
    n = len(descriptors.NAMES)
    assert d["mask"][:n] == [0] * (n - 1) + [1] and d["values"][n - 1] == 1.0
    assert d["values"][n:] == [0.0, 1.0] and d["mask"][n:] == [1, 1]
    none = _describe(_run(source="fred_scenariorunner", case="RC10", family="fixed_right", commands=None),
                                fams)
    assert none["mask"][:n - 1] == [0] * (n - 1) and none["values"][n:] == [1.0, 0.0]


def test_family_one_hot_and_length():
    runs = [_run(family="two_stage"), _run(family="brake"), _run(family="brake", rid=1),
            _run(source="fred_scenariorunner", case="RC02", family="lane_follow", commands=[])]
    fams = descriptors.families(runs)
    assert fams == ["brake", "lane_follow", "two_stage"]
    assert descriptors.NAMES == SLOTS + FAMILY_PARAMS + ("brake_unit_is_fraction",)
    for r in runs:
        d = _describe(r, fams)
        assert len(d["values"]) == len(d["mask"]) == len(descriptors.NAMES) + len(fams)
        hot = d["values"][len(descriptors.NAMES):]
        assert hot == [1.0 if f == r["policy_family"] else 0.0 for f in fams]
        assert d["mask"][len(descriptors.NAMES):] == [1] * len(fams)
        json.dumps(d, allow_nan=False)
    with pytest.raises(ValueError):
        _describe(_run(family="unknown"), fams)


def test_masked_slots_are_zero():
    fams = ["brake", "surge_brake"]
    for r in (_run(family="brake", theta_p={"a0": 0.0, "d0": 0.4, "a1": 5.5, "t1": 99.0, "a2": 5.5}),
              _run(family="surge_brake", theta_p={}),
              _run(source="fred_scenariorunner", case="RC02", family="brake", commands=[_cmd(1.0, "brake")])):
        d = _describe(r, fams)
        assert all(v == 0.0 for v, m in zip(d["values"], d["mask"]) if m == 0)
        assert set(d["mask"]) <= {0, 1} and all(isinstance(v, float) for v in d["values"])


def test_reactive_lateral_target_is_masked():
    src, fams = "fred_scenariorunner", sorted(descriptors.REACTIVE_LATERAL | {"side_current_latched_left"})
    for fam in descriptors.REACTIVE_LATERAL:
        left = _describe(_run(source=src, case="RC14", family=fam, theta_p={"prefix_s": 3.0},
                                         commands=[_cmd(3.0, "brake", -3.5)]), fams)
        right = _describe(_run(source=src, case="RC14", family=fam, theta_p={"prefix_s": 3.0},
                                          commands=[_cmd(3.0, "brake", 3.5)]), fams)
        assert left == right and _slots(left)["lat_target_m"] is None, fam
    # a policy whose side is fixed keeps its lateral target
    fixed = _describe(_run(source=src, case="RC14", family="side_current_latched_left",
                                      commands=[_cmd(3.0, "brake", -3.5)]), fams)
    assert _slots(fixed)["lat_target_m"] == -3.5


def test_family_params_fill_sorted_and_mask_unused():
    runs = [_run(case="RC05", family="abort", rid=0, theta_p={"mode": "abort", "t_ret": 2.0, "surge_dur": 0.0,
                                                               "acc_d0": 6.0, "acc_headway": 1.0, "t_lc": 4.0,
                                                               "lane_w": 3.5}),
            _run(case="RC13", family="react", rid=1, theta_p={"thr": 1.1, "a_react": 4.6, "lane_half": 1.75})]
    names = descriptors.family_param_names(runs)
    assert names == {"abort": ["acc_d0", "acc_headway", "surge_dur", "t_lc"], "react": ["thr"]}
    fams = descriptors.families(runs)
    a = _slots(_describe(runs[0], fams, names))
    assert [a[k] for k in FAMILY_PARAMS] == [6.0, 1.0, 0.0, 4.0] + [None] * 6 and a["lc_time_s"] == 2.0
    r = _slots(_describe(runs[1], fams, names))
    assert [r[k] for k in FAMILY_PARAMS] == [1.1] + [None] * 9
    # a run missing one of its family's keys keeps the slot order and masks that slot
    gap = _run(case="RC05", family="abort", rid=2, theta_p={"mode": "abort", "acc_headway": 1.0, "t_lc": 4.0})
    g = _slots(_describe(gap, fams, names))
    assert [g[k] for k in FAMILY_PARAMS] == [None, 1.0, None, 4.0] + [None] * 6
    with pytest.raises(ValueError):
        _describe(runs[0], fams, {"abort": ["acc_d0"], "react": ["thr"]})
    too_many = _run(case="RC13", family="react", theta_p={f"p{i}": float(i) for i in range(1, 12)})
    with pytest.raises(ValueError):
        descriptors.family_param_names([too_many])
    with pytest.raises(ValueError):
        _describe(too_many, ["react"])


def test_teammate_theta_p_takes_summary_policy_params():
    from wmdata import teammate

    row = {"theta_p": {"a1": 5.0, "d0": 1.0}}
    summary = {"policy": {"name": "profile_policy", "params": {"v_target": 8.0, "a1": 9.9, "a2": 5.0,
                                                               "label": "x", "flag": True}}}
    assert teammate._theta_p(row, summary) == {"a1": 5.0, "d0": 1.0, "v_target": 8.0, "a2": 5.0}
    assert teammate._theta_p(row, None) == {"a1": 5.0, "d0": 1.0}
    assert teammate._theta_p({}, {"policy": {}}) == {}


def test_assign_strict_groups_by_base_scenario():
    runs = []
    for case in ("RC01", "RC05", "RC09", "RC13", "RC20", "RC21", "RC22"):
        for scen in ("baseline", "g12"):
            runs.append(_run(case=case, rid=scen, split_group=f"{case}:{scen}"))
    for g in range(6):
        for w in ("dart", "benign"):
            runs.append(_run(source="fred_scenariorunner", case="RC02", family="lane_follow", commands=[],
                             rid=f"{g}{w}", split_group=f"RC02:grp{g}"))
    splits.assign_strict(runs)
    by_base = collections.defaultdict(set)
    for r in runs:
        by_base[r["base_scenario"]].add(r["split_strict"])
        if r["source"] == "teammate_search":
            assert r["base_scenario"] == f"teammate_search:{r['case']}"
        else:
            assert r["base_scenario"] == r["split_group"]
    assert all(len(s) == 1 for s in by_base.values())
    pattern = ["train", "test", "train", "val", "train"]
    for source in ("teammate_search", "fred_scenariorunner"):
        bases = sorted({r["base_scenario"] for r in runs if r["source"] == source},
                       key=lambda b: hashlib.sha1(b.encode()).hexdigest())
        for r in runs:
            if r["source"] == source:
                assert r["split_strict"] == pattern[bases.index(r["base_scenario"]) % 5]
    assert {r["split_strict"] for r in runs} == {"train", "val", "test"}


def test_new_run_fields_default_and_check():
    new = ("base_scenario", "split_strict", "policy_descriptor", "margin_signed", "constraint_margins", "validity",
           "checks", "has_sequence", "sequence_file", "sequence_key", "decision_step", "history_id")
    v21 = ("limiting_constraint", "history_s", "short_history", "actor_free_excluded", "actor_free_tracks")
    v3 = ("engine", "pass_rule_id", "role", "batch", "source_history_id", "hidden_world", "hidden_settings",
          "source_uid", "site", "source_split", "contact_detail", "first_violated_constraint", "derived_cases",
          "decision_step_source", "source_short_history")
    assert schema.RUN_FIELDS[-len(new) - len(v21) - len(v3):] == new + v21 + v3
    new = new + v21
    r = _run(split="train")
    assert (r["constraint_margins"], r["checks"], r["has_sequence"]) == ({}, [], False)
    assert all(r[k] is None for k in new if k not in ("constraint_margins", "checks", "has_sequence"))
    assert schema.check_run(r) == []
    full = dict(r, base_scenario="teammate_search:RC01", split_strict="val",
                policy_descriptor={"values": [0.0, 1.0], "mask": [0, 1]}, margin_signed=-0.2,
                constraint_margins={"front": {"value": 0.8, "required": 1.0, "margin": -0.2, "unit": "m"}},
                validity="inconsistent", checks=["margin_sign_vs_label"], has_sequence=True,
                sequence_file="sequences/teammate_search__RC01.npz", sequence_key=r["run_id"], decision_step=12,
                history_id="h1")
    assert schema.check_run(full) == []
    for bad in ({"validity": "maybe"}, {"split_strict": "dev"}, {"checks": "x"}, {"has_sequence": None},
                {"margin_signed": True}, {"policy_descriptor": {"values": [0.0], "mask": [0, 1]}},
                {"policy_descriptor": {"values": [0.0], "mask": [2]}}, {"constraint_margins": None}):
        assert schema.check_run(dict(full, **bad)), bad
    assert schema.VALIDITY == ("valid", "invalid", "inconsistent")


def _profile(**kw):
    entry = {"policy_name": "A", "policy_family": "fam", "policy_descriptor": {"values": [1.0], "mask": [1]},
             "margins_by_world": {"dart": 0.2}, "margin_robust": 0.2, "status": "supported", "run_ids": ["r1"],
             "n_repeats": 1, "worlds_missing": [], "margin_robust_complete": True}
    row = {"history_id": "h1", "source": "teammate_search", "case": "RC01", "scene_id": "S", "scene_ids": ["S"],
           "hidden_params": {}, "base_scenario": "teammate_search:RC01", "worlds_compatible": ["dart"],
           "decision_time_s": 1.5,
           "alignment": {"status": "aligned", "max_abs_diff": {"speed": 0.0}, "n_runs_compared": 2,
                         "n_runs_with_pending": 0, "window_ticks": 10, "pending_count_differs": None,
                         "repeats_max_abs_diff": None},
           "history_ref": "r1", "entries": [entry], "n_supported": 1, "n_refuted": 0, "n_unresolved": 0,
           "recoverable_in_library": True, "split": "train", "split_strict": "test", "history_s": 1.5,
           "source_history_id": None, "observed_group": None, "split_from": None}
    row.update(kw)
    return row


def test_check_profile_rejects_bad_status():
    assert tuple(_profile()) == schema.PROFILE_FIELDS
    assert schema.PROFILE_STATUSES == ("supported", "refuted", "unresolved")
    assert schema.check_profile(_profile()) == []
    assert schema.check_profile(_profile(decision_time_s=None, history_ref=None, recoverable_in_library=None,
                                         n_supported=0, n_unresolved=1,
                                         entries=[dict(_profile()["entries"][0], status="unresolved",
                                                       margin_robust=None)])) == []
    bad_entry = dict(_profile()["entries"][0], status="maybe")
    assert schema.check_profile(_profile(entries=[bad_entry]))
    assert schema.check_profile(_profile(alignment={"status": "close", "max_abs_diff": {}, "n_runs_compared": 0,
                                                    "n_runs_with_pending": 0, "window_ticks": None,
                                                    "pending_count_differs": None}))
    assert schema.check_profile(_profile(n_supported=2))
    assert schema.check_profile(_profile(recoverable_in_library=False))
    assert schema.check_profile(_profile(case="RC1", extra=1))


@pytest.mark.needs_local_data
@pytest.mark.skipif(not (os.path.isdir(TEAMMATE_ROOT) and os.path.isdir(FRED_ROOT)),
                    reason="raw teammate or Fred records are not on this machine")
def test_real_data_every_run_has_descriptor():
    from wmdata import fred, teammate

    runs = teammate.load(TEAMMATE_ROOT)[0] + fred.load(FRED_ROOT)[0]
    fams = descriptors.families(runs)
    names = descriptors.family_param_names(runs)
    policies_by_descriptor = collections.defaultdict(set)
    descriptors_by_policy = collections.defaultdict(set)
    for r in runs:
        d = _describe(r, fams, names)
        assert len(d["values"]) == len(descriptors.NAMES) + len(fams)
        assert schema.check_run(dict(r, split="train", policy_descriptor=d)) == [], r["run_id"]
        # every theta_p key is read by a slot, is a family parameter, a scene constant or categorical
        assert descriptors.unaccounted_keys(r) == [], r["run_id"]
        if not r["superseded"]:
            policies_by_descriptor[(r["scene_id"], json.dumps(d))].add(r["policy_name"])
            descriptors_by_policy[(r["scene_id"], r["policy_name"])].add(json.dumps(d))
    # two different current policies of one scene never look the same to the model
    assert [k for k, p in policies_by_descriptor.items() if len(p) > 1] == []
    # one policy has one descriptor in every world and repeat of a scene. Superseded rows are left out: the
    # teammate's re-searched v1_old rows reuse the scene and policy names for different parameters.
    assert [k for k, d in descriptors_by_policy.items() if len(d) > 1] == []
    for fam, keys in names.items():
        if keys:
            print(f"family params {fam}: {keys}")
