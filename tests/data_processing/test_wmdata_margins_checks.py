"""wmdata v2: signed margins and independent checks (spec 2026-11-15, "Signed margin" and "Independent checks")."""
import collections
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wmdata import checks, fred, margins, schema, teammate  # noqa: E402

TEAMMATE_ROOT = os.environ.get("WMDATA_TEAMMATE_ROOT", "")  # the old teammate_search results_search/ folder; unset: skip
FRED_ROOT = os.environ.get("WMDATA_FRED_ROOT", os.path.join(ROOT, "mining", "results", "carla_scenariorunner"))
RC09_SCENARIO = {"min_clear": 1.0, "v_ego": 8.0, "speed_tol": 0.5, "front_gap": 24.0, "rear_gap": 18.0,
                 "gap_tol": 1.5, "closing": 4.0, "closing_tol": 0.5, "wall_tol": 0.05}


def _run(source="teammate_search", case="RC09", label="PASS", rid="r0", **kw):
    fields = dict(run_id=f"{source}:{case}:{rid}", source=source, case=case, scene_id=kw.pop("scene_id", "S"),
                  scenario="scn", theta_s={}, world=kw.pop("world", "default"), policy_family="brake",
                  policy_name=kw.pop("policy_name", "brake:best"), policy_kind="best", theta_p={}, label=label,
                  split_group=f"{case}:g", provenance={"raw_path": "x", "row_index": 0})
    fields.update(kw)
    return schema.make_run(**fields)


def _rc09(label="PASS", fail_reason=None, scenario=None, **kw):
    """An RC09 teammate run with telemetry: cue at tick 2, 0.05 s ticks."""
    metrics = {f"scenario.{k}": v for k, v in dict(RC09_SCENARIO, **(scenario or {})).items()}
    return _run(case="RC09", label=label, fail_reason=fail_reason, metrics=metrics, has_telemetry=True, n_steps=10,
                dt_s=0.05, cue_step=2, **kw)


def _rc09_channels(front_min=3.0, rear_min=2.0, v_cue=8.0, v_end=0.0, contact_ticks=(), t_jump=False):
    """Front gap falls from 24 m at the cue to front_min; rear gap from 18 m to rear_min; the ego stops (v_end)."""
    n = 10
    t = np.arange(n) * 0.05
    if t_jump:
        t[6:] += 0.15  # three ticks missing
    speed = np.concatenate([[v_cue, v_cue], np.linspace(v_cue, v_end, n - 2)])
    front = np.concatenate([[30.0, 27.0], np.linspace(24.0, front_min, n - 2)])
    rear = np.concatenate([[20.0, 19.0], np.linspace(18.0, rear_min, n - 2)])
    contact = np.zeros(n, dtype=np.uint8)
    contact[list(contact_ticks)] = 1
    f32 = np.float32
    return {"t": t.astype(f32), "speed": speed.astype(f32), "gap_front": front.astype(f32),
            "gap_rear": rear.astype(f32), "contact": contact, "x_closing": np.full(n, 4.0, f32),
            "x_wall_clear": np.full(n, 0.6, f32), "accel_long": np.full(n, -3.0, f32),
            "x_accel_long_f": np.full(n, -3.0, f32), "x_accel_planar_f": np.full(n, 3.0, f32),
            "ego_t": np.zeros(n, f32)}


def _fred(label="PASS", margin_norm=0.3, terminal_ok=True, contact=False, rid="f0", **kw):
    return _run(source="fred_scenariorunner", case="RC02", label=label, rid=rid, margin_norm=margin_norm,
                terminal_ok=terminal_ok, contact=contact,
                in_noise_band=abs(margin_norm) < schema.NOISE_BAND if margin_norm is not None else None,
                metrics={"margin_raw": margin_norm}, **kw)


def test_fred_margin_terminal_ok_and_refuted_and_invalid():
    assert margins.fred_margin(_fred())[0] == 0.3
    assert margins.fred_margin(_fred(label="FAIL", margin_norm=-0.1))[0] == -0.1
    assert margins.fred_margin(_fred(label="FAIL", margin_norm=0.4, terminal_ok=False))[0] == -0.4
    assert margins.fred_margin(_fred(label="FAIL", margin_norm=-0.4, terminal_ok=False))[0] == -0.4
    assert margins.fred_margin(_fred(label="FAIL", margin_norm=None, terminal_ok=False))[0] == -1.0
    m, cm = margins.fred_margin(_fred(label="INVALID", margin_norm=0.2, terminal_ok=None))
    assert m is None
    m, cm = margins.fred_margin(_fred())
    assert cm["pdf_margin"] == {"value": 0.3, "required": 0.0, "margin": 0.3, "unit": "1"}
    assert cm["terminal_ok"] == {"value": True, "required": True, "margin": None, "unit": "bool"}


def test_teammate_margin_smallest_constraint_wins():
    m, cm = margins.teammate_margin(_rc09(), _rc09_channels(front_min=3.0, rear_min=1.5))
    assert set(cm) == {"clearance_front", "clearance_rear", "stopped"}
    assert cm["clearance_front"] == {"value": pytest.approx(3.0), "required": 1.0, "margin": pytest.approx(0.4),
                                     "unit": "m"}
    assert cm["clearance_rear"]["margin"] == pytest.approx(0.1)
    assert cm["stopped"] == {"value": True, "required": True, "margin": None, "unit": "bool"}
    assert m == pytest.approx(0.1)
    json.dumps(cm, allow_nan=False)


def test_contact_caps_clearance_value_at_zero():
    # contact at the last tick, where the front gap (0.5 m) is the smallest: the front clearance is capped at 0.0
    m, cm = margins.teammate_margin(_rc09(label="FAIL"), _rc09_channels(front_min=0.5, rear_min=2.0,
                                                                        contact_ticks=(9,)))
    assert cm["clearance_front"]["value"] == 0.0
    assert cm["clearance_front"]["margin"] == pytest.approx(-0.2)
    assert cm["clearance_rear"]["value"] == pytest.approx(2.0)  # not the contacted object
    assert m == pytest.approx(-0.2)
    # no contact: the same gap keeps its measured value
    m, cm = margins.teammate_margin(_rc09(label="FAIL"), _rc09_channels(front_min=0.5, rear_min=2.0))
    assert cm["clearance_front"]["value"] == pytest.approx(0.5)


def test_clearance_margin_uses_q_clear_5():
    assert margins.Q_CLEAR_M == 5.0
    m, cm = margins.teammate_margin(_rc09(), _rc09_channels(front_min=3.5, rear_min=9.0))
    assert cm["clearance_front"]["margin"] == pytest.approx((3.5 - 1.0) / 5.0)
    assert m == pytest.approx(0.5)


def test_limit_and_floor_margins():
    assert margins.limit_margin(9.0, 10.0) == pytest.approx(0.1)
    assert margins.floor_margin(6.0, 7.2) == pytest.approx(-1.2 / 7.2)


def test_definitions_are_separate_from_the_current_layout_readers():
    # every definition has a reader for the current layout, and nothing else
    # (teammate_rcx has no per-case table since spec amendment (k): its margin comes from each run's constraint block)
    assert set(margins.CONSTRAINTS) == {"teammate_search"}
    for source, readers in (("teammate_search", margins.READERS),):
        assert set(readers) == {(case, c.name) for case, cs in margins.CONSTRAINTS[source].items() for c in cs}
    # a definition needs only scenario thresholds: another adapter can reuse it without the v1 channels or metrics
    search = margins.CONSTRAINTS["teammate_search"]
    rc13 = {c.name: c for c in search["RC13"]}
    assert rc13["speed_at_pass"].kind == "floor"
    assert rc13["speed_at_pass"].required({"min_speed_ratio": 0.9, "v_ego": 8.0}) == pytest.approx(7.2)
    rc09 = {c.name: c for c in search["RC09"]}
    assert rc09["clearance_front"].required({"min_clear": 1.0}) == 1.0 and rc09["stopped"].kind == "end"
    entries = [{"kind": "clearance", "value": 3.0, "margin": margins.constraint_margin("clearance", 3.0, 1.0)},
               {"kind": "end", "value": False, "margin": None}]
    assert margins.signed_margin(entries, "FAIL") == -1.0  # a failed end condition: the clip floor
    assert margins.signed_margin(entries[:1], "PASS") == pytest.approx(0.4)
    assert margins.signed_margin(entries, "INVALID") is None


def test_assumed_thresholds_are_listed():
    listed = {a["name"]: a for a in margins.assumptions()}
    assert set(listed) == {"PHYSICS_ENVELOPE_CAP_MPS2", "STOP_SPEED_MPS", "RC05_IN_LANE_FRACTION"}
    assert listed["PHYSICS_ENVELOPE_CAP_MPS2"]["value"] == 9.81
    assert listed["PHYSICS_ENVELOPE_CAP_MPS2"]["cases"] == ["RC01", "RC05"]
    assert listed["STOP_SPEED_MPS"]["cases"] == ["RC09"] and listed["RC05_IN_LANE_FRACTION"]["cases"] == ["RC05"]
    for a in listed.values():
        assert set(a) == {"name", "value", "unit", "cases", "origin", "status"}
        assert a["status"] == "assumed, unconfirmed with the teammate"
    json.dumps(margins.assumptions(), allow_nan=False)
    margins.assumptions()[0]["value"] = 0.0  # a copy: the module's constants stay as they are
    assert margins.ASSUMED_CONSTANTS[0]["value"] == 9.81


def test_partial_evidence_gives_null_margin_and_no_blame():
    # a FAIL without telemetry: the "stopped" end condition cannot be evaluated, and both clearances hold
    metrics = {"scenario.min_clear": 1.0, "min_front_gap": 3.0, "min_rear_gap": 6.0}
    run = _run(case="RC09", label="FAIL", fail_reason="did not stop", metrics=metrics)
    m, cm = margins.teammate_margin(run, None)
    assert m is None and set(cm) == {"clearance_front", "clearance_rear"}
    failed = checks.run_checks(run, None)
    assert "partial_evidence" in failed and "margin_sign_vs_label" not in failed
    assert checks.validity(run, failed) == "valid"
    # a negative evaluated constraint explains the FAIL: the margin stands
    short = _run(case="RC09", label="FAIL", metrics=dict(metrics, min_front_gap=0.5))
    assert margins.teammate_margin(short, None)[0] == pytest.approx(-0.1)
    assert "partial_evidence" not in checks.run_checks(short, None)
    # a PASS with the same partial evidence is not flagged
    assert margins.teammate_margin(_run(case="RC09", metrics=metrics), None)[0] == pytest.approx(0.4)


def test_margin_signed_is_clipped_and_unclipped_kept():
    m, cm = margins.teammate_margin(_rc09(label="FAIL"), _rc09_channels(front_min=-6.0, rear_min=2.0))
    assert m == -1.0
    assert cm["clearance_front"]["margin"] == pytest.approx(-1.4)
    assert cm["_unclipped_min"]["margin"] == pytest.approx(-1.4)
    m, cm = margins.teammate_margin(_rc09(), _rc09_channels(front_min=9.0, rear_min=9.0))
    assert m == 1.0 and cm["_unclipped_min"]["margin"] == pytest.approx(1.6)
    m, cm = margins.teammate_margin(_rc09(), _rc09_channels(front_min=3.0, rear_min=2.0))
    assert "_unclipped_min" not in cm
    m, cm = margins.fred_margin(_fred(label="FAIL", margin_norm=1.3, terminal_ok=False))
    assert m == -1.0 and cm["_unclipped_min"]["margin"] == -1.3
    m, cm = margins.fred_margin(_fred(margin_norm=0.3))
    assert m == 0.3 and "_unclipped_min" not in cm


def test_failed_end_condition_gives_minus_one_whatever_the_other_margins():
    # spec amendment (b): a failed, evaluated yes-or-no end condition gives the clip floor
    for front_min in (3.0, -1.0, 0.5):
        run = _rc09(label="FAIL")
        m, cm = margins.teammate_margin(run, _rc09_channels(front_min=front_min, rear_min=2.0, v_end=2.0))
        assert cm["stopped"]["value"] is False and m == -1.0, front_min
        assert margins.terminal_ok(run, m, cm) is False
    assert not hasattr(margins, "END_FAIL_MARGIN")
    # a missed clearance with the end condition met keeps its own measured margin
    run = _rc09(label="FAIL")
    m, cm = margins.teammate_margin(run, _rc09_channels(front_min=0.5, rear_min=2.0))
    assert m == pytest.approx(-0.1) and margins.terminal_ok(run, m, cm) is True


def test_contact_run_keeps_its_measured_margin_teammate_search():
    # spec amendment (e): a run that ends at a contact never reaches its stop phase, so "stopped" is not evaluated
    run = _rc09(label="FAIL")
    m, cm = margins.teammate_margin(run, _rc09_channels(front_min=0.5, rear_min=2.0, v_end=2.0, contact_ticks=(9,)))
    assert "stopped" not in cm and cm["_ended_at_contact"]["value"] is True
    assert m == pytest.approx(-0.2)  # the contact-capped front clearance, not -1.0
    assert margins.terminal_ok(run, m, cm) is False
    assert "partial_evidence" not in checks.run_checks(run, _rc09_channels(front_min=0.5, v_end=2.0,
                                                                           contact_ticks=(9,)))


def test_terminal_ok_rules_teammate_search():
    run = _rc09()
    m, cm = margins.teammate_margin(run, _rc09_channels())
    assert margins.terminal_ok(run, m, cm) is True
    inv = _rc09(label="INVALID")
    assert margins.terminal_ok(inv, *margins.teammate_margin(inv, _rc09_channels())) is None
    # no end condition evaluated (no telemetry for "stopped"), a missed clearance: null
    short = _run(case="RC09", label="FAIL", metrics={"scenario.min_clear": 1.0, "min_front_gap": 0.5,
                                                     "min_rear_gap": 6.0})
    m, cm = margins.teammate_margin(short, None)
    assert m == pytest.approx(-0.1) and margins.terminal_ok(short, m, cm) is None
    # partial evidence (null margin): null
    part = _run(case="RC09", label="FAIL", metrics={"scenario.min_clear": 1.0, "min_front_gap": 3.0,
                                                    "min_rear_gap": 6.0})
    assert margins.terminal_ok(part, *margins.teammate_margin(part, None)) is None


def test_invalid_run_margin_is_null():
    m, cm = margins.teammate_margin(_rc09(label="INVALID"), _rc09_channels())
    assert m is None and cm["clearance_front"]["value"] == pytest.approx(3.0)
    # a run with no evidence at all: no telemetry, no metrics
    m, cm = margins.teammate_margin(_run(case="RC09"), None)
    assert m is None and cm == {}


def test_teammate_margin_falls_back_to_metrics_without_telemetry():
    run = _run(case="RC09", metrics={"scenario.min_clear": 1.0, "min_front_gap": 2.0, "min_rear_gap": 6.0})
    m, cm = margins.teammate_margin(run, None)
    assert set(cm) == {"clearance_front", "clearance_rear"}  # "stopped" has no metric fallback
    assert m == pytest.approx(0.2)
    ev = {e["name"]: e for e in margins.evidence(run, None)}
    assert ev["clearance_front"]["source"] == "metrics"


def test_margin_sign_disagreement_is_reported_not_fixed():
    run = _rc09(label="PASS")
    ch = _rc09_channels(front_min=0.8, rear_min=2.0)
    m, cm = margins.teammate_margin(run, ch)
    failed = checks.run_checks(run, ch)
    assert "margin_sign_vs_label" in failed and "clearance_vs_label" in failed
    assert checks.validity(run, failed) == "inconsistent"
    assert m == pytest.approx(-0.04)  # left as computed


def test_contact_vs_label():
    ch = _rc09_channels(front_min=2.0, contact_ticks=(9,))
    assert "contact_vs_label" in checks.run_checks(_rc09(label="PASS"), ch)
    assert "contact_vs_label" not in checks.run_checks(_rc09(label="FAIL", fail_reason="contact: front impact"), ch)
    no_contact = _rc09_channels(front_min=2.0)
    failed = checks.run_checks(_rc09(label="FAIL", fail_reason="contact: front impact with queue0"), no_contact)
    assert "contact_vs_label" in failed
    assert "contact_vs_label" not in checks.run_checks(_rc09(label="PASS"), no_contact)


def test_clearance_and_stop_vs_label_for_fail_reasons():
    ok = _rc09_channels(front_min=3.0, rear_min=3.0)
    assert "clearance_vs_label" in checks.run_checks(_rc09(label="FAIL", fail_reason="front clearance 0.4 m < 1.0 m"),
                                                     ok)
    assert "hold_or_stop_vs_label" in checks.run_checks(_rc09(label="PASS"), _rc09_channels(v_end=2.0))
    assert "hold_or_stop_vs_label" not in checks.run_checks(_rc09(label="PASS"), ok)


def test_setup_vs_spec_makes_invalid():
    run = _rc09(label="PASS")
    ch = _rc09_channels(v_cue=8.6)
    failed = checks.run_checks(run, ch)
    assert "setup_vs_spec" in failed and checks.validity(run, failed) == "invalid"
    assert "setup_vs_spec" not in checks.run_checks(run, _rc09_channels(v_cue=8.4))
    wall = _rc09_channels()
    wall["x_wall_clear"][5] = -0.3
    assert "setup_vs_spec" in checks.run_checks(run, wall)
    # an INVALID label is invalid whatever the checks say
    assert checks.validity(_rc09(label="INVALID"), []) == "invalid"


def test_telemetry_gap_listed_but_valid():
    run = _rc09(label="PASS")
    failed = checks.run_checks(run, _rc09_channels(t_jump=True))
    assert failed == ["telemetry_contiguous"]
    assert checks.validity(run, failed) == "valid"


def test_fred_events_vs_label():
    run = _fred(label="PASS", contact=True)
    failed = checks.run_checks(run, None)
    assert "events_vs_label" in failed and checks.validity(run, failed) == "inconsistent"
    assert checks.run_checks(_fred(label="PASS"), None) == []
    assert "events_vs_label" not in checks.run_checks(_fred(label="FAIL", margin_norm=-0.2, contact=True), None)


def test_fred_label_vs_margin_and_terminal_and_noise_band():
    bad = _fred(label="PASS", margin_norm=0.2, terminal_ok=False)
    failed = checks.run_checks(bad, None)
    assert "label_vs_margin_and_terminal" in failed and checks.validity(bad, failed) == "inconsistent"
    assert "label_vs_margin_and_terminal" in checks.run_checks(_fred(label="FAIL", margin_norm=0.2), None)
    near = _fred(label="PASS", margin_norm=0.01)
    failed = checks.run_checks(near, None)
    assert failed == ["in_noise_band"] and checks.validity(near, failed) == "valid"


def test_repeat_sign_flip():
    runs = [_fred(rid="a", label="PASS", margin_norm=0.2), _fred(rid="b", label="FAIL", margin_norm=-0.1),
            _fred(rid="c", label="INVALID", margin_norm=None, terminal_ok=None),
            _fred(rid="d", label="PASS", margin_norm=0.2, world="other"),
            _fred(rid="e", label="PASS", margin_norm=0.3, world="other"),
            _run(rid="t", case="RC09")]
    flips = checks.repeat_sign_flips(runs)
    by = {k.split(":")[-1]: v for k, v in flips.items()}
    assert by == {"a": True, "b": True, "c": False, "d": False, "e": False}
    failed = checks.run_checks(runs[0], None, flips=flips)
    assert "repeat_sign_flip" in failed and checks.validity(runs[0], failed) == "valid"


def test_teammate_adapter_carries_scenario_thresholds(tmp_path):
    d = tmp_path / "rc09_carla"
    (d / "runs" / "000_a").mkdir(parents=True)
    row = {"id": "000_a", "scenario": "baseline", "family": "brake", "kind": "best", "theta_s": {}, "theta_p": {},
           "carla": {"label": "PASS", "reason": "ok", "min_front": 3.0, "min_rear": 2.0}}
    (d / "results_shard0.jsonl").write_text(json.dumps(row) + "\n")
    summary = {"scenario": {"map": "Town04", "min_clear": 1.0, "speed_tol": 0.5, "queue_bps": ["a"], "flag": True,
                            "nested": {"x": 2.0}},
               "metrics": {"min_front_gap": 3.0}, "contact": {"frames": []}}
    (d / "runs" / "000_a" / "summary.json").write_text(json.dumps(summary))
    runs, _, _ = teammate.load(str(tmp_path))
    m = runs[0]["metrics"]
    assert m["scenario.min_clear"] == 1.0 and m["scenario.speed_tol"] == 0.5 and m["scenario.nested.x"] == 2.0
    assert "scenario.map" not in m and "scenario.flag" not in m and "scenario.queue_bps" not in m


def _report_teammate(runs, tel):
    """Per case: runs, valid runs, sign disagreements, failed checks, telemetry-vs-metrics differences."""
    out = collections.defaultdict(lambda: {"runs": 0, "valid": 0, "disagree": [], "checks": collections.Counter(),
                                           "validity": collections.Counter(), "max_diff": {}, "clipped": 0,
                                           "disagree_with_telemetry": 0})
    for r in runs:
        ch = tel.get(r["run_id"])
        m, cm = margins.teammate_margin(r, ch)
        failed = checks.run_checks(r, ch)
        v = checks.validity(r, failed)
        rep = out[r["case"]]
        rep["runs"] += 1
        rep["validity"][v] += 1
        rep["checks"].update(failed)
        rep["clipped"] += "_unclipped_min" in cm
        at_floor = m == -1.0 and margins.terminal_ok(r, m, cm) is False and margins.ENDED_AT_CONTACT not in cm
        rep["at_floor"] = rep.get("at_floor", 0) + at_floor
        rep["ended_at_contact"] = rep.get("ended_at_contact", 0) + (margins.ENDED_AT_CONTACT in cm)
        rep.setdefault("dist", collections.defaultdict(list))[r["label"]].append(m)
        if "margin_sign_vs_label" in failed and v != "invalid":
            rep["disagree"].append((abs(m), r["run_id"], r["label"], m))
            rep["disagree_with_telemetry"] += r["has_telemetry"]
        for e in margins.evidence(r, ch):
            if isinstance(e["telemetry"], float) and isinstance(e["metric"], (int, float)):
                d = abs(e["telemetry"] - e["metric"])
                rep["max_diff"][e["name"]] = max(rep["max_diff"].get(e["name"], 0.0), d)
        json.dumps([m, margins.teammate_margin(r, ch)[1]], allow_nan=False)
    return out


@pytest.mark.needs_local_data
@pytest.mark.skipif(not (os.path.isdir(TEAMMATE_ROOT) and os.path.isdir(FRED_ROOT)),
                    reason="raw results are not on this machine")
def test_real_data_margins_and_checks():
    runs, tel, _ = teammate.load(TEAMMATE_ROOT)
    report = _report_teammate(runs, tel)
    for case, rep in sorted(report.items()):
        top = sorted(rep["disagree"], reverse=True)[:3]
        print(f"\nteammate {case}: runs {rep['runs']} validity {dict(rep['validity'])} "
              f"sign disagreements {len(rep['disagree'])} clipped {rep['clipped']} checks {dict(rep['checks'])}")
        print(f"  largest telemetry-vs-metrics difference: { {k: round(v, 4) for k, v in rep['max_diff'].items()} }")
        print(f"  at -1.0 by a failed end condition: {rep['at_floor']}; ended at a contact: {rep['ended_at_contact']}")
        for label, ms in sorted(rep["dist"].items()):
            nums = sorted(x for x in ms if x is not None)
            print(f"  {label}: n {len(ms)} null {len(ms) - len(nums)} "
                  f"(min, median, max) {(nums[0], nums[len(nums) // 2], nums[-1]) if nums else None}")
        for _, rid, label, m in top:
            print(f"  {rid} {label} margin {m:.3f}")
    # every valid teammate run with telemetry has a margin whose sign agrees with its label (measured 2026-11-15)
    assert {case: rep["disagree_with_telemetry"] for case, rep in report.items()} == dict.fromkeys(report, 0)
    del tel
    fruns, _, _, _, _ = fred.load(FRED_ROOT)
    flips = checks.repeat_sign_flips(fruns)
    by_case = collections.defaultdict(collections.Counter)
    for r in fruns:
        m, cm = margins.fred_margin(r)
        failed = checks.run_checks(r, None, flips=flips)
        by_case[r["case"]][checks.validity(r, failed)] += 1
        by_case[r["case"]].update(f"check:{c}" for c in failed)
        by_case[r["case"]]["clipped"] += "_unclipped_min" in cm
        if r["label"] == "INVALID":
            assert m is None
        else:
            assert (m >= 0) == (r["label"] == "PASS") or "margin_sign_vs_label" in failed
        json.dumps([m, cm], allow_nan=False)
    for case, counts in sorted(by_case.items()):
        print(f"fred {case}: {dict(counts)}")
