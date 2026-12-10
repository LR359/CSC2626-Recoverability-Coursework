"""wmdata v3 for the teammate_rcx source: policy descriptors, margins from the delivered constraint block and the
generic checks (spec 2026-11-15, "Amendment 2026-11-17" "Policy descriptor"; "Amendment 2026-11-22 (k)")."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from test_wmdata_rcx import REAL_ROOT, kent_constraints, victor_constraints  # noqa: E402
from wmdata import checks, descriptors, margins, rcx, schema  # noqa: E402

EMPTY = dict.fromkeys(descriptors.NAMES)
RC03_SCENARIO = {"min_clear": 0.5, "settle_tol": 0.6, "v_ego": 18.0, "lane_w": 3.5}


def _run(case="RC01", label="PASS", family="profile_policy:brake", theta_p=None, metrics=None, rid="r0",
         source="teammate_rcx", fail_reason=None, scenario="b/s", **kw):
    fields = dict(run_id=f"{source}:{case}:{rid}", source=source, case=case, scene_id=f"{source}:{case}:{scenario}",
                  scenario=scenario, theta_s={}, world="default", policy_family=family,
                  policy_name=f"{family}:best", policy_kind="best", theta_p=theta_p or {}, label=label,
                  fail_reason=fail_reason, metrics=metrics or {}, split_group=f"{case}:{scenario}",
                  provenance={"raw_path": "x", "row_index": 0})
    fields.update(kw)
    return schema.make_run(**fields)


def _slots(run, names=None):
    names = descriptors.family_param_names([run]) if names is None else names
    d = descriptors.describe(run, [run["policy_family"]], names)
    return {n: (v if m else None) for n, v, m in zip(descriptors.NAMES, d["values"], d["mask"])}


ESCAPE_POLICY = {"policy.v_target": 18.0, "policy.esc_dir": -1.0, "policy.lane_w": 3.5, "policy.a_brake": 6.0,
                 "policy.shift": 0.0, "policy.t_lc": 2.5, "policy.t_react": 0.3, "policy.a_lc": 0.0,
                 "policy.a_post": 0.0}


def _escape(family, theta_p, **metrics):
    m = {k: v for k, v in ESCAPE_POLICY.items() if k[len("policy."):] not in theta_p}
    m.update({f"scenario.{k}": v for k, v in RC03_SCENARIO.items()}, **metrics)
    return _run(case="RC03", family=f"escape:{family}", theta_p=theta_p, metrics=m)


# ----------------------------------------------------------------------------- descriptors
def test_escape_lane_change_descriptor_slots():
    run = _escape("lane_change", {"a_lc": 2.0, "a_post": 1.0, "t_lc": 2.2, "t_react": 0.4})
    assert descriptors.family_param_names([run]) == {"escape:lane_change": ["a_lc", "a_post"]}
    assert _slots(run) == EMPTY | {"t_intervene_s": 0.4, "lc_time_s": 2.2, "lat_target_m": -3.5,
                                   "speed_target_mps": 18.0, "family_param_1": 2.0, "family_param_2": 1.0,
                                   "brake_unit_is_fraction": 0.0}
    assert descriptors.unaccounted_keys(run) == []


def test_escape_brake_and_keep_descriptors():
    brake = _escape("brake", {"a_brake": 6.5, "shift": 0.4, "t_react": 0.3}, **{"policy.v_target": 22.0})
    assert descriptors.family_param_names([brake]) == {"escape:brake": ["shift"]}
    # a brake escape has no lateral target, even though its fixed parameters hold esc_dir and lane_w
    assert _slots(brake) == EMPTY | {"t_intervene_s": 0.3, "brake_1": 6.5, "speed_target_mps": 22.0,
                                     "family_param_1": 0.4, "brake_unit_is_fraction": 0.0}
    keep = _escape("keep", {})
    # keep has no searched number: its fixed t_react and a_brake are not read (values come from theta_p only)
    assert _slots(keep) == EMPTY | {"speed_target_mps": 18.0, "brake_unit_is_fraction": 0.0}


def test_profile_policy_families_map_like_the_old_source():
    # the old source's theta_p held the fixed parameters too (v_target, a2); the new one keeps them in metrics
    cases = [("brake", {"a0": 0.0, "d0": 1.1, "a1": 5.7, "t1": 99.0}, {"v_target": 8.0, "a2": 5.7}),
             ("surge_brake", {"a0": 0.6, "d0": 0.8, "a1": 5.2, "t1": 99.0}, {"v_target": 9.5, "a2": 5.2}),
             ("two_stage", {"a0": 0.0, "d0": 1.3, "a1": 4.8, "t1": 2.1, "a2": 6.3}, {"v_target": 8.1})]
    for family, searched, fixed in cases:
        old = _run(source="teammate_search", family=family, theta_p=dict(searched, **fixed))
        new = _run(family=f"profile_policy:{family}", theta_p=searched,
                   metrics={f"policy.{k}": v for k, v in fixed.items()})
        assert _slots(new) == _slots(old), family
        assert descriptors.family_param_names([new]) == {f"profile_policy:{family}": []}
    two = _slots(_run(family="profile_policy:two_stage", theta_p=cases[2][1], metrics={"policy.v_target": 8.1}))
    assert (two["stage_1_s"], two["brake_2"], two["speed_target_mps"]) == (2.1, 6.3, 8.1)


def test_one_descriptor_per_policy_across_scenes():
    tp = {"a_lc": 2.0, "a_post": 1.0, "t_lc": 2.2, "t_react": 0.4}
    a = _escape("lane_change", tp)
    b = _escape("lane_change", tp, **{"scenario.lane_w": 4.0, "scenario.intrude": 0.8})
    b["run_id"], b["scene_id"] = "teammate_rcx:RC03:other", "teammate_rcx:RC03:b/other"
    names = descriptors.family_param_names([a, b])
    fams = descriptors.families([a, b])
    assert descriptors.describe(a, fams, names) == descriptors.describe(b, fams, names)
    assert _slots(b)["lat_target_m"] == -3.5  # the policy's own lane_w, not the scene's


def test_victor_rc05_and_rc13_policies_map_by_the_old_rule():
    abort = _run(case="RC05", family="lane_change_family:abort",
                 theta_p={"gap_abort": 20.0, "surge_acc": 1.5, "surge_dur": 0.8, "t_ret": 2.5, "ttc_abort": 3.0},
                 metrics={"policy.v_target": 10.0})
    assert descriptors.family_param_names([abort]) == {"lane_change_family:abort": ["surge_dur"]}
    assert _slots(abort) == EMPTY | {"surge_accel": 1.5, "lc_time_s": 2.5, "trigger_ttc_s": 3.0,
                                     "trigger_gap_m": 20.0, "speed_target_mps": 10.0, "family_param_1": 0.8,
                                     "brake_unit_is_fraction": 0.0}
    slow = _run(case="RC13", family="pre_slow:pre_slow", theta_p={"a_react": 4.0, "v_slow": 5.0, "zone": 30.0})
    assert _slots(slow) == EMPTY | {"brake_1": 4.0, "trigger_gap_m": 30.0, "speed_target_mps": 5.0,
                                    "brake_unit_is_fraction": 0.0}


def test_kent_options_fill_the_family_slots_in_key_order():
    tp = {f"p{i:02d}": float(i) for i in range(10)}
    run = _run(case="RC15", family="options.watch_merge:watch_merge", theta_p=tp)
    names = descriptors.family_param_names([run])
    assert names == {"options.watch_merge:watch_merge": sorted(tp)}
    slots = _slots(run, names)
    assert [slots[f"family_param_{i}"] for i in range(1, 11)] == [float(i) for i in range(10)]
    assert slots["t_intervene_s"] is None and slots["brake_unit_is_fraction"] == 0.0
    assert len(descriptors.NAMES) == 10 + 10 + 1


def test_an_unknown_rcx_policy_has_no_descriptor_rule():
    with pytest.raises(ValueError, match="no descriptor rules"):
        _slots(_run(family="mystery:brake", theta_p={"x": 1.0}))


# ----------------------------------------------------------------------------- margins from the constraint block
def test_numeric_margins_by_unit_and_op():
    cons = victor_constraints("PASS", clearance=4.5) + [
        {"name": "stays_on_road", "kind": "clearance", "measured": 1.25, "required": 5.25, "op": "<=", "unit": "m",
         "passed": True}]
    cm, m = margins.rcx_constraint_margins(cons, "PASS")
    assert list(cm) == ["no_contact", "clearance_during_hold", "stop_and_hold", "envelope_braking", "stays_on_road"]
    assert cm["clearance_during_hold"] == {"kind": "clearance", "unit": "m", "measured": 4.5, "required": 2.0,
                                           "margin": pytest.approx((4.5 - 2.0) / 5.0)}
    assert cm["envelope_braking"]["margin"] == pytest.approx((9.81 - 6.6) / 9.81)
    assert cm["stays_on_road"]["margin"] == pytest.approx((5.25 - 1.25) / 5.0)
    assert cm["no_contact"] == {"kind": "contact", "unit": "frames", "measured": 0.0, "required": 0.0, "value": True}
    assert cm["stop_and_hold"]["value"] is True and margins.is_yes_no(cm["stop_and_hold"])
    assert m == pytest.approx(min(0.5, (9.81 - 6.6) / 9.81, 0.8))
    kcm, km = margins.rcx_constraint_margins(kent_constraints("PASS", clearance=1.2), "PASS")
    assert kcm["friction"]["margin"] == pytest.approx(0.4 - 0.05)  # fraction of the budget: the slack itself
    assert kcm["clearance"]["margin"] == pytest.approx((1.2 - 0.05) / 5.0)
    assert km == pytest.approx(min((1.2 - 0.05) / 5, (3.0 - 0.05) / 5, 0.35, (0.6 - 0.05) / 5))


def test_a_failed_yes_no_entry_gives_minus_one_and_a_contact_is_one():
    cm, m = margins.rcx_constraint_margins(victor_constraints("FAIL", contact=True, clearance=0.0), "FAIL")
    assert m == margins.FAILED_END_MARGIN and margins.rcx_contact(cm) is True
    run = _run(label="FAIL", constraint_margins=cm, margin_signed=m)
    assert margins.limiting_constraint(run) == "no_contact"
    assert margins.terminal_ok(run, m, cm) is False
    # Kent's terminal not reached (measured null): a yes/no entry that failed
    cm, m = margins.rcx_constraint_margins(kent_constraints("FAIL", clearance=0.8, terminal=None), "FAIL")
    assert m == -1.0 and cm["terminal"]["value"] is False and "margin" not in cm["terminal"]
    run = _run(label="FAIL", constraint_margins=cm, margin_signed=m)
    assert margins.limiting_constraint(run) == "terminal" and margins.terminal_ok(run, m, cm) is False


def test_a_missed_clearance_keeps_its_margin_and_terminal_ok():
    cm, m = margins.rcx_constraint_margins(kent_constraints("FAIL", clearance=0.02), "FAIL")
    assert m == pytest.approx((0.02 - 0.05) / 5.0) and m < 0
    run = _run(label="FAIL", constraint_margins=cm, margin_signed=m)
    assert margins.limiting_constraint(run) == "clearance" and margins.terminal_ok(run, m, cm) is True
    assert margins.fails_only_in_band(kent_constraints("FAIL", clearance=0.02))
    assert not margins.fails_only_in_band(kent_constraints("FAIL", clearance=-0.1))


def test_invalid_and_clipping():
    assert margins.rcx_constraint_margins(None, "INVALID") == ({}, None)
    cons = [{"name": "clearance_x", "kind": "clearance", "measured": -20.0, "required": 0.5, "op": ">=", "unit": "m",
             "passed": False}]
    cm, m = margins.rcx_constraint_margins(cons, "FAIL")
    assert m == -1.0 and cm["_unclipped_min"]["value"] == pytest.approx(-20.5 / 5.0)
    assert margins.limiting_constraint(_run(label="FAIL", constraint_margins=cm, margin_signed=m)) == "clearance_x"


def test_unknown_unit_or_op_stops():
    bad = [{"name": "x", "kind": "clearance", "measured": 1.0, "required": 0.5, "op": ">=", "unit": "ft",
            "passed": True}]
    with pytest.raises(ValueError, match="unknown unit"):
        margins.rcx_constraint_margins(bad, "PASS")
    with pytest.raises(ValueError, match="unknown op"):
        margins.rcx_constraint_margins([dict(bad[0], op="<", measured=None)], "PASS")
    with pytest.raises(ValueError, match="two constraints"):
        margins.rcx_constraint_margins(victor_constraints("PASS") * 2, "PASS")


def test_min_clearance_adds_the_kent_reserve():
    assert margins.rcx_min_clearance(victor_constraints("PASS", clearance=3.0), "victor") == 3.0
    assert margins.rcx_min_clearance(kent_constraints("PASS", clearance=1.2), "kent") == pytest.approx(1.7)
    assert margins.rcx_min_clearance([], "kent") is None


# ----------------------------------------------------------------------------- generic checks
def _checked(label, cons, tables=None, decision_step=None, meta=None):
    cm, m = margins.rcx_constraint_margins(cons, label)
    run = _run(label=label, constraint_margins=cm, margin_signed=m, contact=margins.rcx_contact(cm),
               decision_step=decision_step, provenance={"evidence_meta": meta or {}})
    return checks.run_checks(run, tables), run


def _tables(n=6, contact_tick=None):
    contact = np.zeros(n, dtype=np.float32)
    if contact_tick is not None:
        contact[contact_tick:] = 1
    return {"observed": {"sim_time": np.arange(n, dtype=np.float32) * 0.05, "contact": contact}}


def test_label_against_the_constraint_block():
    assert _checked("PASS", victor_constraints("PASS"))[0] == []
    failed, run = _checked("FAIL", victor_constraints("PASS"))
    assert "label_vs_constraints_pass" in failed and "margin_sign_vs_label" in failed
    assert checks.validity(run, failed) == "inconsistent"


def test_contact_column_against_the_no_contact_constraint():
    assert _checked("PASS", victor_constraints("PASS"), _tables(contact_tick=3))[0] == ["contact_vs_label"]
    # a footprint contact without the sensor bit is fine
    assert _checked("FAIL", victor_constraints("FAIL", contact=True, clearance=0.0), _tables())[0] == []


def test_ended_before_decision_makes_the_run_invalid():
    failed, run = _checked("FAIL", kent_constraints("FAIL", clearance=-0.3), _tables(n=3), decision_step=3)
    assert "ended_before_decision" in failed and checks.validity(run, failed) == "invalid"
    assert "ended_before_decision" not in _checked("FAIL", kent_constraints("FAIL", clearance=-0.3), _tables(n=4),
                                                   decision_step=3)[0]


def test_source_evidence_flag_and_gaps():
    failed, run = _checked("PASS", victor_constraints("PASS"), meta={"collision_sensor_ok": False})
    assert failed == ["source_evidence_flag"] and checks.validity(run, failed) == "invalid"
    t = _tables()
    t["observed"]["sim_time"][3:] += 0.2
    assert _checked("PASS", victor_constraints("PASS"), t)[0] == ["telemetry_contiguous"]


@pytest.mark.needs_local_data
@pytest.mark.skipif(not os.path.isdir(REAL_ROOT), reason="the hand-off delivery is not on this machine")
def test_real_data_margin_sign_agrees_with_every_label():
    runs, _ = rcx.load(REAL_ROOT, cases=["RC10"])
    for r in runs:
        if r["label"] == "INVALID":
            assert r["margin_signed"] is None
            continue
        assert (r["margin_signed"] >= 0) == (r["label"] == "PASS"), r["run_id"]
        assert "label_vs_constraints_pass" not in r["checks"], r["run_id"]
        assert margins.limiting_constraint(r) in r["constraint_margins"]
