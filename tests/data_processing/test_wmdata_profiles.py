"""wmdata v3 profiles: entry status, the history alignment over pre-decision windows, the teammate_rcx history key and
decision point, recovery profiles and history splits (spec 2026-11-15, "History alignment and recovery profiles",
amendments (c), (d), (f), (i) and (k))."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wmdata import profiles, schema  # noqa: E402

DESC = {"values": [1.0], "mask": [1]}
STEP = 8


def _win(n=STEP, rel_s=20.0, speed=8.0, action=0.1, visible=1, dt=0.05, actor="lead", extra=None):
    """A pre-decision window of `n` ticks: speed falls 0.1 per tick, `actor` closes 0.5 m per tick from `rel_s`."""
    ego = np.zeros((n, 5), dtype=np.float32)
    ego[:, 0] = speed - 0.1 * np.arange(n)
    act = np.zeros((n, 4), dtype=np.float32)
    act[:, 0] = action
    feats = np.zeros((n, 7), dtype=np.float32)
    feats[:, 0] = rel_s - 0.5 * np.arange(n)
    actors = {actor: (np.full(n, visible, dtype=np.uint8), feats * visible)} if visible else {}
    actors.update(extra or {})
    return {"t": (dt * np.arange(n)).astype(np.float32), "ego": ego, "action": act, "actors": actors}


def _run(rid, history="h1", margin=0.2, validity="valid", family="options.brake:brake", theta_p=None, kind="best",
         case="RC10", source="teammate_rcx", world="default", step=STEP, superseded=False, role="search",
         checks=(), scene="S1", hidden=(), theta_s=None):
    theta_p = {"a": 1.0} if theta_p is None else theta_p
    label = "INVALID" if validity == "invalid" else ("PASS" if margin is None or margin >= 0 else "FAIL")
    return schema.make_run(
        run_id=f"{source}:{case}:{rid}", source=source, case=case, scene_id=f"{source}:{case}:{scene}",
        scenario=scene, theta_s=dict(theta_s or {}), world=world, policy_family=family,
        policy_name=f"{family}:{kind}", policy_kind=kind, theta_p=theta_p, label=label, margin_signed=margin,
        validity=validity, policy_descriptor=DESC, decision_step=step, dt_s=0.05, split="train",
        split_strict="test", split_group=f"{case}:{scene}", base_scenario=f"{source}:{case}", superseded=superseded,
        history_id=None if superseded or source != "teammate_rcx" else f"teammate_rcx:{case}:{history}",
        role=role, checks=list(checks), hidden_settings=list(hidden), history_s=0.4)


def _checked(rows):
    for p in rows:
        assert schema.check_profile(p) == [], (p["history_id"], schema.check_profile(p))
        assert tuple(p) == schema.PROFILE_FIELDS
        json.dumps(p, allow_nan=False)
    return rows


def _by_hist(rows):
    return {p["history_id"]: p for p in rows}


def _profiles(runs, windows=None, pending=None):
    return _checked(profiles.build_profiles(runs, profiles.rcx_alignments(runs, windows or {}, pending)))


# ---- entry status (amendment (c)) ----

def test_entry_supported_refuted():
    assert profiles.entry_status({"w": [0.2]}, ["w"]) == ("supported", 0.2, [])
    assert profiles.entry_status({"w": [-0.2]}, ["w"]) == ("refuted", -0.2, [])
    assert profiles.entry_status({"a": [0.2], "b": [0.5]}, ["a", "b"]) == ("supported", 0.2, [])


def test_one_failing_world_refutes_even_when_another_world_is_missing():
    assert profiles.entry_status({"a": [-0.5]}, ["a", "b"]) == ("refuted", -0.5, ["b"])
    assert profiles.entry_status({"a": [0.5]}, ["a", "b"]) == ("unresolved", 0.5, ["b"])


def test_entry_unresolved_in_noise_band():
    assert profiles.entry_status({"w": [0.02]}, ["w"]) == ("unresolved", 0.02, [])
    assert profiles.entry_status({"w": [0.03]}, ["w"])[0] == "supported"
    assert profiles.entry_status({"w": [-0.03]}, ["w"]) == ("unresolved", -0.03, [])


def test_world_with_disagreeing_repeats_is_inconclusive():
    assert profiles.entry_status({"a": [0.2, -0.1]}, ["a"]) == ("unresolved", None, ["a"])
    assert profiles.entry_status({"a": [0.2, -0.2], "b": [-0.5]}, ["a", "b"]) == ("refuted", -0.5, ["a"])
    assert profiles.entry_status({"a": [0.5, 0.3], "b": [0.2], "c": []}, ["a", "b", "c"]) == ("unresolved", 0.2, ["c"])


# ---- history_diff over pre-decision windows ----

def test_history_diff_aligns_on_the_end_of_the_windows():
    a, b = _win(), {k: (v[3:] if k != "actors" else {n: (x[3:], f[3:]) for n, (x, f) in v.items()})
                    for k, v in _win().items()}
    d = profiles.history_diff(a, b)
    assert set(d) == {"speed", "ego_t", "rel_s", "rel_t", "rel_vs", "rel_vt", "visibility", "action", "dt",
                      "window_ticks"}
    assert d["window_ticks"] == STEP - 3 and all(v == 0.0 for q, v in d.items() if q != "window_ticks")
    assert profiles.within_tol(d)
    d = profiles.history_diff(_win(), _win(rel_s=21.0))
    assert d["rel_s"] == pytest.approx(1.0) and not profiles.within_tol(d)


def test_actors_are_compared_by_name():
    d = profiles.history_diff(_win(actor="lead"), _win(actor="rear"))
    assert d["visibility"] == 1.0 and not profiles.within_tol(d)
    assert profiles.history_diff(_win(visible=0), _win(visible=0))["visibility"] == 0.0


def test_within_tol_per_quantity():
    zero = profiles.history_diff(_win(), _win())
    for key, ok, bad in (("speed", 0.3, 0.31), ("rel_vt", 0.3, 0.31), ("ego_t", 0.5, 0.51), ("action", 0.05, 0.06),
                         ("visibility", 0.0, 1.0), ("dt", 0.0, 0.01)):
        assert profiles.within_tol(dict(zero, **{key: ok})), key
        assert not profiles.within_tol(dict(zero, **{key: bad})), key
    assert not profiles.within_tol(dict(zero, window_ticks=0))
    assert profiles.TOL == {"speed": 0.3, "position": 0.5, "action": 0.05} and profiles.BAND == 0.03


def test_pending_commands_in_the_diff():
    pa = np.zeros((2, 4), dtype=np.float32)
    d = profiles.history_diff(_win(), _win(), pa, pa + 0.1)
    assert d["pending_commands"] == pytest.approx(0.1) and not profiles.within_tol(d)
    d = profiles.history_diff(_win(), _win(), pa, pa[:1])
    assert d["pending_count_differs"] is True and not profiles.within_tol(d)
    with pytest.raises(ValueError):
        bad = _win()
        bad["ego"][0, 0] = np.nan
        profiles.history_diff(bad, _win())


def test_pending_step_is_the_last_history_tick():
    assert profiles.pending_step({"decision_step": 8}) == 7
    assert profiles.pending_step({"decision_step": 0}) is None and profiles.pending_step({}) is None


# ---- alignment and profiles of teammate_rcx ----

def test_alignment_aligned_misaligned_unverified():
    runs = [_run("a"), _run("b", theta_p={"a": 2.0}), _run("c", history="h2")]
    rows = _by_hist(_profiles(runs, {runs[0]["run_id"]: _win(), runs[1]["run_id"]: _win(speed=8.1),
                                     runs[2]["run_id"]: _win()}))
    al = rows["teammate_rcx:RC10:h1"]["alignment"]
    assert al["status"] == "aligned" and al["n_runs_compared"] == 2 and al["window_ticks"] == STEP
    assert al["max_abs_diff"]["speed"] == pytest.approx(0.1, abs=1e-5) and al["repeats_max_abs_diff"] is None
    assert rows["teammate_rcx:RC10:h2"]["alignment"]["status"] == "unverified"
    p = _profiles(runs, {runs[0]["run_id"]: _win(), runs[1]["run_id"]: _win(rel_s=25.0)})[0]
    assert p["alignment"]["status"] == "misaligned"  # kept and flagged, not regrouped
    assert p["history_ref"] == runs[0]["run_id"] and p["decision_time_s"] == pytest.approx(0.4)


def test_repeats_are_compared_but_do_not_set_the_status():
    runs = [_run("a"), _run("b", theta_p={"a": 2.0}), _run("a_x+0.60", role="seeds")]
    windows = {runs[0]["run_id"]: _win(), runs[1]["run_id"]: _win(), runs[2]["run_id"]: _win(rel_s=20.6)}
    (p,) = _profiles(runs, windows)
    al = p["alignment"]
    assert al["status"] == "aligned" and al["n_runs_compared"] == 2
    assert al["repeats_max_abs_diff"]["rel_s"] == pytest.approx(0.6, abs=1e-5)
    (e1, e2) = p["entries"]
    assert len(e1["run_ids"]) == 2 and e1["n_repeats"] == 2  # the repeat merges with its base run


def test_pending_reference_is_the_first_run_with_a_record():
    pa = np.zeros((2, 4), dtype=np.float32)
    runs = [_run("a"), _run("b", theta_p={"a": 2.0}), _run("c", theta_p={"a": 3.0})]
    windows = {r["run_id"]: _win() for r in runs}
    pending = {runs[1]["run_id"]: pa, runs[2]["run_id"]: pa + 0.5}
    (p,) = _profiles(runs, windows, pending)
    al = p["alignment"]
    assert p["history_ref"] == runs[0]["run_id"] and al["n_runs_with_pending"] == 2
    assert al["status"] == "misaligned" and al["max_abs_diff"]["pending_commands"] == pytest.approx(0.5)
    assert al["pending_count_differs"] is False


def test_one_history_with_two_hidden_worlds():
    runs = [_run("a", world="default", margin=0.4, hidden=["spin"], theta_s={"spin": 0}),
            _run("b", world="hidden1", margin=-0.3, hidden=["spin"], theta_s={"spin": 1}, scene="S2"),
            _run("c", world="default", margin=0.5, theta_p={"a": 2.0}, hidden=["spin"], theta_s={"spin": 0})]
    (p,) = _profiles(runs)
    assert p["worlds_compatible"] == ["default", "hidden1"] and p["hidden_params"] == {"spin": [0, 1]}
    assert p["scene_ids"] == ["teammate_rcx:RC10:S1", "teammate_rcx:RC10:S2"]
    e1, e2 = p["entries"]
    assert e1["margins_by_world"] == {"default": 0.4, "hidden1": -0.3} and e1["status"] == "refuted"
    assert e2["status"] == "unresolved" and e2["worlds_missing"] == ["hidden1"]
    assert e2["margin_robust_complete"] is False and e1["margin_robust_complete"] is True


def test_invalid_is_a_member_without_margin_and_an_ended_run_is_left_out():
    runs = [_run("a", margin=0.4), _run("b", validity="invalid", margin=None, theta_p={"a": 2.0}),
            _run("c", margin=-1.0, validity="invalid", theta_p={"a": 3.0}, checks=["ended_before_decision"]),
            _run("d", superseded=True)]
    (p,) = _profiles(runs)
    assert [e["status"] for e in p["entries"]] == ["supported", "unresolved"]
    assert {rid for e in p["entries"] for rid in e["run_ids"]} == {runs[0]["run_id"], runs[1]["run_id"]}
    assert runs[2]["history_id"] == p["history_id"] and runs[3]["history_id"] is None
    assert p["history_s"] is None  # no window: no history_ref


def test_other_sources_one_profile_per_scene_unverified():
    f = "fred_scenariorunner"
    runs = [_run("x:1", source=f, case="RC05", world="dry", margin=0.3, kind="p1"),
            _run("x:2", source=f, case="RC05", world="wet", margin=0.2, kind="p1"),
            _run("x:3", source=f, case="RC05", world="wet", margin=-0.1, kind="p2"),
            _run("x:4", source=f, case="RC05", world="dry", margin=-0.5, kind="p2", scene="S2")]
    rows = _by_hist(_profiles(runs))
    s1 = rows[f"{f}:RC05:S1:h"]
    assert s1["worlds_compatible"] == ["dry", "wet"] and s1["alignment"]["status"] == "unverified"
    assert s1["alignment"]["repeats_max_abs_diff"] is None and s1["hidden_params"] == {}
    assert [e["status"] for e in s1["entries"]] == ["supported", "refuted"]


def test_assign_history_splits_keeps_a_history_together_and_touches_only_rcx():
    runs = [_run(f"r{i}", history=f"h{i // 2}", scene=f"S{i}") for i in range(10)]
    other = _run("y:1", source="teammate_search", case="RC09")
    other["split"] = "val"
    runs.append(other)
    rows = _profiles(runs)
    profiles.assign_history_splits(runs, rows)
    for p in rows:
        if p["source"] == "teammate_rcx":
            assert {r["split"] for r in runs if r["history_id"] == p["history_id"]} == {p["split"]}
    assert other["split"] == "val"
    assert runs[0]["split_group"] == "RC10:teammate_rcx:RC10:h0"


# ---- teammate_rcx v3: history key and decision point (spec amendment (k), scan results 2 to 4) ----

def _v3(rid, sid, theta_s, hidden=(), engine="kent", label="PASS", superseded=False, case="RC10"):
    return schema.make_run(
        run_id=f"teammate_rcx:{case}:{rid}", source="teammate_rcx", case=case, scene_id=f"teammate_rcx:{case}:b/{sid}",
        scenario=f"b/{sid}", theta_s=dict(theta_s), world="default", policy_family="options.brake:brake",
        policy_name="options.brake:brake:best", policy_kind="best", theta_p={"b": 1.0}, label=label,
        source_history_id=sid, hidden_settings=list(hidden), engine=engine, superseded=superseded)


def test_a_source_history_id_is_split_by_the_observable_keys_that_vary():
    runs = [_v3("a", "A", {"v": 24.0, "rear": 0, "spin": 0}, hidden=["spin"]),
            _v3("b", "A", {"v": 24.0, "rear": 0, "spin": 1}, hidden=["spin"]),
            _v3("c", "A", {"v": 24.0, "rear": 1, "spin": 0}, hidden=["spin"]),
            _v3("d", "A", {"v": 24.0, "rear": 0, "spin": 0, "seed": 8}, hidden=["spin"]),
            _v3("e", "B", {"v": 20.0}),
            _v3("f", "A", {"v": 24.0, "rear": 5, "spin": 0}, hidden=["spin"], label="INVALID"),
            _v3("g", "A", {"v": 24.0, "rear": 0, "spin": 0}, hidden=["spin"], superseded=True)]
    summary = profiles.assign_rcx_histories(runs)
    h = {r["run_id"].rsplit(":", 1)[1]: r["history_id"] for r in runs}
    assert h["a"] == h["b"] == h["d"] == "teammate_rcx:RC10:A:rear=0"  # spin is hidden, seed never splits
    assert h["c"] == "teammate_rcx:RC10:A:rear=1" and h["e"] == "teammate_rcx:RC10:B"
    assert h["f"] == "teammate_rcx:RC10:A:rear=5" and h["g"] is None  # INVALID does not split; superseded has none
    assert summary == {"RC10": {"split_keys": {"rear": 1}}}
    s = profiles.history_param_summary(runs)["RC10"]
    assert s["varies_within_history"] == ["seed", "spin"] and s["undeclared_varying"] == []
    assert s["hidden_settings"] == [[], ["spin"]]


def _steps(cue, pre, n=20):
    return {"n_steps": n, "dt_s": 0.05, "cue_step": cue, "preroll_step": pre}


def test_the_decision_step_belongs_to_the_history():
    runs = [_v3("a", "A", {}), _v3("b", "A", {}), _v3("c", "A", {}), _v3("d", "B", {}), _v3("e", "B", {}),
            _v3("f", "C", {}, engine="victor", case="RC10"), _v3("x", "A", {})]
    profiles.assign_rcx_histories(runs)
    steps = {runs[0]["run_id"]: _steps(12, 3), runs[1]["run_id"]: _steps(14, 3), runs[2]["run_id"]: _steps(None, 3),
             runs[3]["run_id"]: _steps(None, 4), runs[4]["run_id"]: _steps(None, None, n=3),
             runs[5]["run_id"]: _steps(None, 0)}
    profiles.assign_decision_steps(runs, steps)
    got = [(r["cue_step"], r["decision_step"], r["decision_step_source"]) for r in runs]
    assert got == [(12, 12, "cue"), (14, 12, "history"), (None, 12, "history"), (None, 4, "preroll_end"),
                   (None, 4, "preroll_end"), (None, None, None), (None, None, None)]


# ---- hidden worlds that are visible before the decision point (spec amendment (l)) ----

def test_a_world_the_window_tells_apart_becomes_its_own_history():
    """Three worlds: `hidden1` looks like `default` before the decision, `hidden2` shows the actor 30 m nearer. The
    history splits into {default, hidden1} and {hidden2}; a policy that fails only in hidden2 is no longer refuted
    in the first group."""
    kw = dict(hidden=["spin", "bike"])
    runs = [_run("a", world="default", margin=0.4, theta_s={"spin": 0, "bike": 0}, **kw),
            _run("b", world="hidden1", margin=0.3, theta_s={"spin": 1, "bike": 0}, **kw),
            _run("c", world="hidden2", margin=-0.5, theta_s={"spin": 0, "bike": 1}, **kw),
            _run("d", world="hidden2", margin=-0.6, theta_s={"spin": 0, "bike": 1}, role="seeds", **kw),
            _run("e", world="hidden3", margin=0.2, validity="invalid", theta_s={"spin": 1, "bike": 1}, **kw)]
    ids = [r["run_id"] for r in runs]
    windows = {ids[0]: _win(), ids[1]: _win(rel_s=20.2), ids[2]: _win(rel_s=50.0), ids[3]: _win(rel_s=50.5)}
    groups, summary = profiles.split_observed_worlds(runs, windows)
    old = "teammate_rcx:RC10:h1"
    assert groups == {f"{old}#obs0": (0, old), f"{old}#obs1": (1, old)}
    # hidden3 has no representative (its only run is invalid and has no window): it stays in the first group
    assert [r["history_id"] for r in runs] == [f"{old}#obs0", f"{old}#obs0", f"{old}#obs1", f"{old}#obs1",
                                               f"{old}#obs0"]
    # `bike` differs between the groups ({0} against {1}); `spin` does too ({0, 1} against {0})
    assert summary == {"histories_split": 1, "histories_after_split": 2, "settings": {"bike": 1, "spin": 1}}
    rows = _by_hist(_checked(profiles.build_profiles(runs, profiles.rcx_alignments(runs, windows), groups)))
    first, second = rows[f"{old}#obs0"], rows[f"{old}#obs1"]
    assert (first["observed_group"], first["split_from"]) == (0, old)
    assert (second["observed_group"], second["split_from"]) == (1, old)
    assert first["worlds_compatible"] == ["default", "hidden1", "hidden3"]
    assert second["worlds_compatible"] == ["hidden2"]
    assert first["entries"][0]["margins_by_world"]["default"] == 0.4
    assert second["entries"][0]["status"] == "refuted"


def test_a_history_whose_worlds_look_the_same_is_not_split():
    runs = [_run("a", world="default", hidden=["spin"], theta_s={"spin": 0}),
            _run("b", world="hidden1", hidden=["spin"], theta_s={"spin": 1})]
    windows = {runs[0]["run_id"]: _win(), runs[1]["run_id"]: _win(rel_s=20.3)}
    groups, summary = profiles.split_observed_worlds(runs, windows)
    assert groups == {} and summary == {"histories_split": 0, "histories_after_split": 0, "settings": {}}
    (p,) = _profiles(runs, windows)
    assert p["history_id"] == "teammate_rcx:RC10:h1" and p["observed_group"] is None and p["split_from"] is None


# ---- review fixes (spec amendment (m)) ----

def test_a_policy_that_acts_before_the_cue_sets_the_decision_step():
    runs = [_v3("a", "A", {}), _v3("b", "A", {}), _v3("c", "A", {})]
    profiles.assign_rcx_histories(runs)
    steps = {runs[0]["run_id"]: dict(_steps(12, 3), act_step=12), runs[1]["run_id"]: dict(_steps(12, 3), act_step=9),
             runs[2]["run_id"]: dict(_steps(None, 3), act_step=None)}
    profiles.assign_decision_steps(runs, steps)
    assert [(r["decision_step"], r["decision_step_source"]) for r in runs] == [(9, "history"), (9, "act"),
                                                                             (9, "history")]


def test_worlds_are_grouped_by_what_the_world_shows_not_by_the_policys_actions():
    """Two worlds whose representatives differ only in the action (a policy that eased off early) stay one history."""
    runs = [_run("a", world="default", hidden=["spin"], theta_s={"spin": 0}),
            _run("b", world="hidden1", hidden=["spin"], theta_s={"spin": 1})]
    windows = {runs[0]["run_id"]: _win(action=0.36), runs[1]["run_id"]: _win(action=0.05)}
    groups, summary = profiles.split_observed_worlds(runs, windows)
    assert groups == {} and summary["histories_split"] == 0


def test_every_history_cut_from_one_delivered_id_is_in_one_split():
    runs = [_v3("a", "A", {"case": "A"}), _v3("b", "A", {"case": "B"}), _v3("c", "Z", {})]
    profiles.assign_rcx_histories(runs)
    assert runs[0]["history_id"] != runs[1]["history_id"]
    for r in runs:
        r.update(split="train", split_group="x")
    profiles.assign_history_splits(runs, [])
    assert runs[0]["split_group"] == runs[1]["split_group"] == "RC10:A" and runs[0]["split"] == runs[1]["split"]
    assert runs[2]["split_group"] == "RC10:Z"
