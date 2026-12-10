"""Signed recovery margins. Spec: docs/design/specs/2026-11-15-wm-dataset-v2-design.md, "Signed margin".

Fred: the record's PDF margin (`margin_norm`), refuted when the terminal test failed. Teammate: this dataset's proposal
(`margin_definition: "proposed"`), recomputed per constraint on the PDF margin's scale (mining/margin.py,
MarginConfigV2):
    clearance  (value - required) / Q_CLEAR_M      (a contact caps the contacted object's clearance at 0.0)
    limit      (limit - value) / limit
    floor      (value - required) / required
    end        yes or no, no margin of its own; when an evaluated one fails the run is refuted with
               margin_signed = FAILED_END_MARGIN (-1.0, the clip floor), whatever the other margins are (spec
               amendment (b), after the project PDF section 2.1: a failed terminal test is negative infinity, not a
               distance). A missed clearance or limit with no failed end condition keeps its own measured margin.
               An end condition is evaluated only when the run reached the phase it tests: a run that ended at a
               contact never did, so its end conditions are not evaluated, it keeps its measured (contact-capped)
               margin and its terminal test is false (amendment (e)).
`terminal_ok(run, margin_signed, constraint_margins)` gives the run's terminal test for both teammate sources.
margin_signed (both sources) is clipped to [-1, +1]; `constraint_margins` keep the unclipped values. A FAIL whose
evaluated constraints all hold while a constraint of its case could not be evaluated gets a null margin
(`partial_evidence`). Thresholds this module assumes are listed in ASSUMED_CONSTANTS.

The module has three parts:
- the per-case DEFINITIONS of the old teammate_search layout (`CONSTRAINTS[source][case]`): which constraint, which kind
  of margin, and its required value as a function of the scenario thresholds {key: value};
- the READERS of that layout: `READERS` / `evidence` / `teammate_margin` (values from the v1 telemetry channels, falling
  back to the `summary.json` `metrics` the run row carries);
- teammate_rcx (spec amendment (k)): `rcx_constraint_margins` reads each run's own delivered constraint block, so no
  per-case table exists for that source.
"""
import math
from collections import namedtuple

import numpy as np

Q_CLEAR_M = 5.0  # mining/margin.py MarginConfigV2.q_clear
FRED_NO_MARGIN = -1.0  # a refuted Fred run whose margin_norm is not a number
NO_OBJECT_M = 90.0  # the teammate source writes 99.0 for "no such object" (wmdata/teammate.py NO_OBJECT)
# Required values that appear only in label reasons, with the run they were read from:
RC13_PED_CLEARANCE_M = 0.5  # rc13_carla/000_dart2@20_reachable_set_best: "[CLEARANCE] pedestrian clearance -0.21 m < 0.5 m"
RC13_BRAKE_CAP_MPS2 = 9.81  # rc13_carla/004_dart2@20_pre_slow_best: "[PHYSICS] braking 9.88 > cap 9.81 m/s2"
MARGIN_CLIP = 1.0  # margin_signed is clipped to [-MARGIN_CLIP, +MARGIN_CLIP]; constraint_margins keep the raw values
FAILED_END_MARGIN = -MARGIN_CLIP  # an evaluated yes-or-no end condition failed (spec amendment (b))
ASSUMED = "assumed, unconfirmed with the teammate"
# ASSUMED (see ASSUMED_CONSTANTS): RC01 and RC05 reasons say "physics envelope exceeded" with no number
# (rc01_carla/038_g8_v9.5_surge_brake_best, rc05_carla/019_c4.5_commit_surge_best). We use the same source's only stated
# cap, 9.81 m/s2, on the peak filtered planar acceleration after the cue.
PHYSICS_ENVELOPE_CAP_MPS2 = RC13_BRAKE_CAP_MPS2
# ASSUMED: RC09 "stopped between queue and truck" states no speed threshold. We use mining/margin.py stop_speed, which
# is also RC01's scenario hold_speed.
STOP_SPEED_MPS = 0.1
# ASSUMED: RC05 "returned to its original lane, stable" states no tolerance. We take "in its lane" as
# abs(final lateral offset) < RC05_IN_LANE_FRACTION * scenario lane_w; stability is not recomputed.
RC05_IN_LANE_FRACTION = 0.5

ASSUMED_CONSTANTS = (
    {"name": "PHYSICS_ENVELOPE_CAP_MPS2", "value": PHYSICS_ENVELOPE_CAP_MPS2, "unit": "m/s2", "cases": ["RC01", "RC05"],
     "origin": "RC13's stated braking cap (rc13_carla/004_dart2@20_pre_slow_best), applied to the peak filtered planar "
               "acceleration after the cue; RC01/RC05 reasons name a physics envelope without a number",
     "status": ASSUMED},
    {"name": "STOP_SPEED_MPS", "value": STOP_SPEED_MPS, "unit": "m/s", "cases": ["RC09"],
     "origin": "mining/margin.py MarginConfigV2.stop_speed (also RC01 scenario hold_speed); the final speed must be at "
               "or below it for 'stopped'",
     "status": ASSUMED},
    {"name": "RC05_IN_LANE_FRACTION", "value": RC05_IN_LANE_FRACTION, "unit": "lane_w", "cases": ["RC05"],
     "origin": "returned_to_lane holds when abs(final ego_t) < this fraction of scenario lane_w (the lane half-width); "
               "the source's own tolerance and its stability test are unknown",
     "status": ASSUMED},
)


def assumptions():
    """The thresholds this module assumes rather than reads from the source (for feature_spec.json)."""
    return [dict(a) for a in ASSUMED_CONSTANTS]


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


# ----------------------------------------------------------------------------- definitions (no file layout)
def clearance_margin(value, required):
    return (value - required) / Q_CLEAR_M


def limit_margin(value, limit):
    return (limit - value) / limit


def floor_margin(value, required):
    return (value - required) / required


MARGIN_BY_KIND = {"clearance": clearance_margin, "limit": limit_margin, "floor": floor_margin}

# kind: clearance | limit | floor | end. required(thresholds) -> number or None, from the scenario thresholds
# {key: value}; None for an end condition (it is a yes or no, required True).
Constraint = namedtuple("Constraint", "name kind unit required")


def _threshold(key):
    return lambda th: _num(th.get(key))


def _const(v):
    return lambda th: v


def _speed_floor(th):
    """RC13: the required share of the target speed at the pass."""
    ratio, target = _num(th.get("min_speed_ratio")), _num(th.get("v_ego"))
    return None if ratio is None or target is None else ratio * target


_SEARCH_CONSTRAINTS = {
    "RC01": (
        Constraint("clearance_van", "clearance", "m", _threshold("min_clearance")),
        # ASSUMED cap (ASSUMED_CONSTANTS: PHYSICS_ENVELOPE_CAP_MPS2)
        Constraint("physics_envelope", "limit", "m/s2", _const(PHYSICS_ENVELOPE_CAP_MPS2)),
        # stopped below hold_speed for hold_time, completed within time_limit of the cue
        Constraint("held_stopped", "end", "bool", None),
    ),
    "RC05": (
        Constraint("clearance_lead", "clearance", "m", _threshold("min_lead_clear")),
        Constraint("clearance_rear_left", "clearance", "m", _threshold("min_rear_clear")),
        # ASSUMED cap (ASSUMED_CONSTANTS: PHYSICS_ENVELOPE_CAP_MPS2)
        Constraint("physics_envelope", "limit", "m/s2", _const(PHYSICS_ENVELOPE_CAP_MPS2)),
        # ASSUMED test (ASSUMED_CONSTANTS: RC05_IN_LANE_FRACTION): the ego ends in its original lane,
        # abs(final lateral offset) < lane_w / 2; stability is not recomputed
        Constraint("returned_to_lane", "end", "bool", None),
    ),
    "RC09": (
        Constraint("clearance_front", "clearance", "m", _threshold("min_clear")),
        Constraint("clearance_rear", "clearance", "m", _threshold("min_clear")),
        # ASSUMED threshold (ASSUMED_CONSTANTS: STOP_SPEED_MPS): final speed <= STOP_SPEED_MPS
        Constraint("stopped", "end", "bool", None),
    ),
    "RC13": (
        Constraint("clearance_pedestrian", "clearance", "m", _const(RC13_PED_CLEARANCE_M)),
        Constraint("braking_cap", "limit", "m/s2", _const(RC13_BRAKE_CAP_MPS2)),
        # applies only when the pedestrian never entered the lane (the [SLOWING] reason)
        Constraint("speed_at_pass", "floor", "m/s", _speed_floor),
    ),
}

# {source: {case: (Constraint, ...)}}; teammate_rcx takes its constraints from each run's summary.json (amendment (k))
CONSTRAINTS = {"teammate_search": _SEARCH_CONSTRAINTS}


def constraint_margin(kind, value, required):
    """The margin of one constraint; None for an end condition."""
    f = MARGIN_BY_KIND.get(kind)
    return f(value, required) if f else None


def signed_margin(entries, label):
    """margin_signed from [{"kind", "value", "margin"}] (values already capped on contact): FAILED_END_MARGIN when an
    end condition failed, else the smallest margin. None when the label is INVALID or there is no entry."""
    numeric = [e["margin"] for e in entries if e["kind"] != "end"]
    ends = [e["value"] for e in entries if e["kind"] == "end"]
    if label == "INVALID" or not numeric and not ends:
        return None
    if not all(ends):
        return FAILED_END_MARGIN
    return min(numeric) if numeric else None


ENDED_AT_CONTACT = "_ended_at_contact"  # constraint_margins entry of a run that ended at a contact (amendment (e))


def terminal_ok(run, margin_signed, constraint_margins):
    """The terminal test of a teammate run (spec amendments (b), (e) and (k)), from its margin and
    `constraint_margins`, in this order: None when margin_signed is None (INVALID, no evidence, or partial evidence: a
    FAIL that only an unevaluated condition can explain); True on a PASS; False when the run ended at a contact (the
    `_ended_at_contact` marker, or a failed `no_contact` entry of kind `contact`): it never reached a supported end
    state; None when no yes/no end condition was evaluated; else whether every one held (e.g. True for a FAIL by a
    missed clearance)."""
    if margin_signed is None:
        return None
    if run.get("label") == "PASS":
        return True
    entries = {k: c for k, c in constraint_margins.items() if not k.startswith("_")}
    if ENDED_AT_CONTACT in constraint_margins or any(
            c.get("kind") == "contact" and is_yes_no(c) and not c.get("value") for c in entries.values()):
        return False
    ends = [c["value"] for c in entries.values() if is_yes_no(c) and c.get("kind") != "contact"]
    if not ends:
        return None
    return all(ends)


NO_LIMITING_SOURCES = ("fred_scenariorunner",)  # its records keep only the combined margin


def limiting_constraint(run):
    """The constraint that sets a run's margin_signed (spec amendment (i)): when margin_signed is FAILED_END_MARGIN
    and an evaluated yes/no end condition failed, the first failed one; else the `constraint_margins` key with the
    smallest numeric margin (keys starting with "_" excluded; ties go to the first key in stored order). None when
    margin_signed is None, and for every fred_scenariorunner run."""
    m = run.get("margin_signed")
    if m is None or run.get("source") in NO_LIMITING_SOURCES:
        return None
    cm = {k: c for k, c in (run.get("constraint_margins") or {}).items() if not k.startswith("_")}
    if m == FAILED_END_MARGIN:
        failed = [k for k, c in cm.items() if is_yes_no(c) and not c.get("value")]
        if failed:
            return failed[0]
    numeric = [(c["margin"], k) for k, c in cm.items() if not is_yes_no(c) and _num(c.get("margin")) is not None]
    if not numeric:
        return None
    lowest = min(v for v, _ in numeric)
    return next(k for v, k in numeric if v == lowest)


# ----------------------------------------------------------------------------- readers (current layout)
def _ch(ch, name):
    return None if ch is None or name not in ch else np.asarray(ch[name], dtype=np.float64)


def thresholds(run):
    """The scenario thresholds of a teammate run: the `scenario.<key>` entries wmdata/teammate.py puts in `metrics`."""
    return {k[len("scenario."):]: v for k, v in (run.get("metrics") or {}).items() if k.startswith("scenario.")}


def _min_channel(name):
    def f(run, ch):
        x = _ch(ch, name)
        if x is None or not np.isfinite(x).any():
            return None
        v = float(np.nanmin(x))
        return v if v < NO_OBJECT_M else None
    return f


def _peak_after_cue(name, sign):
    """Largest sign * channel from the cue tick on (the source measures its filtered peaks after the cue)."""
    def f(run, ch):
        x = _ch(ch, name)
        if x is None:
            return None
        x = sign * x[int(run.get("cue_step") or 0):]
        return float(np.nanmax(x)) if np.isfinite(x).any() else None
    return f


def _metric(key):
    return lambda run: _num((run.get("metrics") or {}).get(key))


def _always(run, ch):
    return True


def _none(*_):
    return None


def _rc01_held(run, ch):
    return _held(run, _ch(ch, "speed"))


def _held(run, speed):
    """RC01: the speed stays below hold_speed for hold_time, the hold completing within time_limit of the cue."""
    th = thresholds(run)
    dt = _num(run.get("dt_s"))
    v_hold, t_hold, t_limit = (_num(th.get(k)) for k in ("hold_speed", "hold_time", "time_limit"))
    if speed is None or dt is None or None in (v_hold, t_hold, t_limit):
        return None
    cue, n = int(run.get("cue_step") or 0), int(round(t_hold / dt))
    below = speed < v_hold
    for k in range(cue, len(speed) - n + 1):
        if (k + n - cue) * dt > t_limit + 1e-6:
            break
        if below[k:k + n].all():
            return True
    return False


def _rc05_in_lane(final_lateral, run):
    lane_w = _num(thresholds(run).get("lane_w"))
    return None if final_lateral is None or lane_w is None else abs(final_lateral) < RC05_IN_LANE_FRACTION * lane_w


def _rc05_returned_tel(run, ch):
    x = _ch(ch, "ego_t")
    return None if x is None or not np.isfinite(x[-1]) else _rc05_in_lane(float(x[-1]), run)


def _rc05_returned_metric(run):
    return _rc05_in_lane(_num((run.get("metrics") or {}).get("final_lateral")), run)


def _rc09_stopped(run, ch):
    x = _ch(ch, "speed")
    return None if x is None or not np.isfinite(x[-1]) else bool(x[-1] <= STOP_SPEED_MPS)


def _rc13_never_in_lane(run, ch):
    x = _ch(ch, "x_ped_in_lane")
    if x is None or not np.isfinite(x).any():
        return None
    return not bool(np.nanmax(x) > 0)


def _rc13_speed_at_pass(run, ch):
    """Ego speed at the first tick where the longitudinal gap to the pedestrian is <= 0."""
    gap, speed = _ch(ch, "gap_front"), _ch(ch, "speed")
    if gap is None or speed is None:
        return None
    passed = np.where(gap <= 0.0)[0]
    return float(speed[passed[0]]) if len(passed) else None


# telemetry(run, ch) and metric(run) give the measured value (or None); applies(run, ch) False skips the constraint,
# None means unknown (skipped); channel: the telemetry channel of a clearance, used to find the contacted object.
Reader = namedtuple("Reader", "telemetry metric applies channel")
READERS = {
    ("RC01", "clearance_van"): Reader(_min_channel("gap_front"), _metric("min_gap"), _always, "gap_front"),
    ("RC01", "physics_envelope"): Reader(_peak_after_cue("x_accel_planar_f", 1.0),
                                         _metric("max_filtered_accel.planar"), _always, None),
    ("RC01", "held_stopped"): Reader(_rc01_held, _none, _always, None),
    ("RC05", "clearance_lead"): Reader(_min_channel("x_lead_clear"), _metric("min_clearance_lead"), _always,
                                       "x_lead_clear"),
    ("RC05", "clearance_rear_left"): Reader(_min_channel("x_rl_clear"), _metric("min_clearance_rear_left"), _always,
                                            "x_rl_clear"),
    ("RC05", "physics_envelope"): Reader(_peak_after_cue("x_accel_planar_f", 1.0),
                                         _metric("max_filtered_accel.planar"), _always, None),
    ("RC05", "returned_to_lane"): Reader(_rc05_returned_tel, _rc05_returned_metric, _always, None),
    ("RC09", "clearance_front"): Reader(_min_channel("gap_front"), _metric("min_front_gap"), _always, "gap_front"),
    ("RC09", "clearance_rear"): Reader(_min_channel("gap_rear"), _metric("min_rear_gap"), _always, "gap_rear"),
    ("RC09", "stopped"): Reader(_rc09_stopped, _none, _always, None),
    # the 2-D pedestrian distance is not in the telemetry (only the longitudinal gap and the lateral position)
    ("RC13", "clearance_pedestrian"): Reader(_none, _metric("min_ped_dist"), _always, None),
    ("RC13", "braking_cap"): Reader(_peak_after_cue("x_accel_long_f", -1.0), _metric("peak_decel_filtered"),
                                    _always, None),
    ("RC13", "speed_at_pass"): Reader(_rc13_speed_at_pass, _metric("speed_at_pass"), _rc13_never_in_lane, None),
}


def _contacted(run, ch, channels_by_name):
    """Names of the clearances whose object was hit. Per contact tick, the object is the clearance channel with the
    smallest value at that tick; when no channel locates it (or there is no telemetry), every clearance."""
    names = list(channels_by_name)
    contact = _ch(ch, "contact")
    if contact is None:
        return set(names) if run.get("contact") else set()
    ticks = np.where(contact > 0)[0]
    series = {n: _ch(ch, c) for n, c in channels_by_name.items() if c is not None}
    series = {n: x for n, x in series.items() if x is not None}
    hit = set()
    for k in ticks:
        at = [(float(x[k]), n) for n, x in series.items() if math.isfinite(x[k])]
        if at:
            hit.add(min(at)[1])
        else:
            hit.update(names)
    return hit


def _collect(run, data, constraints, readers, data_name):
    """(entries with their `channel`, names of the constraints that apply or may apply but could not be evaluated).
    `data` is what the readers recompute from (v1 telemetry channels or rcx tables), or None."""
    th = thresholds(run)
    out, missing = [], []
    for c in constraints:
        reader = readers[(run["case"], c.name)]
        applies = reader.applies(run, data)
        if applies is False:
            continue
        tel = reader.telemetry(run, data) if data is not None else None
        met = reader.metric(run)
        value, source = (tel, data_name) if tel is not None else (met, "metrics")
        required = True if c.kind == "end" else c.required(th)
        if applies is not True or value is None or required is None:
            missing.append(c.name)
            continue
        out.append({"name": c.name, "kind": c.kind, "unit": c.unit, "value": value, "required": required,
                    "source": source, "telemetry": tel, "metric": met,
                    "channel": reader.channel})
    return out, missing


def _cap_and_score(entries, hit):
    """Cap the contacted clearances at 0.0 and compute every entry's margin (drops the reader `channel`)."""
    for e in entries:
        e.pop("channel")
        if e["kind"] == "clearance" and e["name"] in hit:
            e["value"] = min(e["value"], 0.0)
        e["margin"] = constraint_margin(e["kind"], e["value"], e["required"])
    return entries


def _evaluate(run, channels):
    """(evidence entries, names of the case's constraints that apply or may apply but could not be evaluated)."""
    out, missing = _collect(run, channels, _SEARCH_CONSTRAINTS.get(run.get("case"), ()), READERS, "telemetry")
    clearances = {e["name"]: e["channel"] for e in out if e["kind"] == "clearance"}
    hit = _contacted(run, channels, clearances) if clearances else set()
    flag = _ch(channels, "contact")
    contact = bool(np.any(flag > 0)) if flag is not None else bool(run.get("contact"))
    return _skip_ends_on_contact(_cap_and_score(out, hit), missing, contact,
                                 _SEARCH_CONSTRAINTS.get(run.get("case"), ()))


def _skip_ends_on_contact(entries, missing, contact, constraints):
    """(entries, missing, contact): a run that ended at a contact never reached the phase its end conditions test, so
    they are not evaluated (spec amendment (e)) and do not count as missing either."""
    if not contact:
        return entries, missing, False
    ends = {c.name for c in constraints if c.kind == "end"}
    return [e for e in entries if e["name"] not in ends], [n for n in missing if n not in ends], True


def evidence(run, channels):
    """Every constraint of the run's case that has a value and a required value, as dicts {name, kind, unit, value,
    required, margin, source, telemetry, metric}: `value` is the telemetry value where the telemetry carries it, else
    the `metrics` value (`source` says which); `telemetry` and `metric` are both raw values, for comparison."""
    return _evaluate(run, channels)[0]


def _partial(label, entries, missing):
    """A FAIL whose evaluated constraints all hold while some constraint of its case could not be evaluated: the
    evidence cannot say why it failed, so the data is not blamed (margin null, check "partial_evidence")."""
    return (label == "FAIL" and bool(missing) and all(e["margin"] >= 0 for e in entries if e["kind"] != "end")
            and all(e["value"] for e in entries if e["kind"] == "end"))


def partial_evidence(run, channels):
    entries, missing, _ = _evaluate(run, channels)
    return _partial(run.get("label"), entries, missing)


def clip_margin(raw, constraint_margins):
    """margin_signed clipped to [-MARGIN_CLIP, +MARGIN_CLIP]. When clipping changes it, `constraint_margins` gets an
    entry "_unclipped_min" holding the unclipped smallest margin."""
    if raw is None:
        return None
    clipped = min(max(raw, -MARGIN_CLIP), MARGIN_CLIP)
    if clipped != raw:
        constraint_margins["_unclipped_min"] = {"value": raw, "required": None, "margin": raw, "unit": "1"}
    return clipped


def _margin_from(run, ev, missing, contact):
    cm = {e["name"]: {"value": e["value"], "required": e["required"], "margin": e["margin"], "unit": e["unit"]}
          for e in ev}
    if contact:
        cm[ENDED_AT_CONTACT] = {"value": True, "required": False, "margin": None, "unit": "bool"}
    if _partial(run.get("label"), ev, missing):
        return None, cm
    return clip_margin(signed_margin(ev, run.get("label")), cm), cm


def teammate_margin(run, channels):
    """(margin_signed, constraint_margins) of a teammate run; `channels` is its v1 telemetry dict or None."""
    return _margin_from(run, *_evaluate(run, channels))


# ----------------------------------------------------------------------------- teammate_rcx (spec amendment (k))
# A teammate_rcx run's margin comes from its own summary.json `constraints` alone (R1), so a new case needs no code.
UNIT_SCALE = {"m": Q_CLEAR_M, "fraction of the budget": 1.0}  # m/s2 divides by the constraint's own `required`
LIMIT_UNIT = "m/s2"
YES_NO_OPS = ("==",)
KENT_BAND = 0.05  # kent-v1 needs a margin of 0.05 above each reserve; the margin itself is `measured`
KENT_CLEARANCE_RESERVE_M = 0.5  # kent-v1 `clearance`: measured = clearance - reserve (reserve_m), capped at 2 m


def is_yes_no(c):
    """A constraint_margins entry that is a yes or no (no margin of its own): a teammate_rcx entry without a `margin`
    key, or an older entry whose unit is `bool`."""
    return isinstance(c, dict) and ("margin" not in c or c.get("unit") == "bool")


def _rcx_entry(c):
    """One constraint_margins entry {kind, unit, measured, required, margin | value} from one delivered constraint
    {name, kind, measured, required, op, unit, passed}. A numeric entry (op >= or <=, measured and required numbers)
    carries `margin` (it passed exactly when margin >= 0); any other (op ==, or measured null) carries `value` =
    passed. An op or unit outside the known ones stops the build."""
    name, op, unit = c.get("name"), c.get("op"), c.get("unit")
    measured, required, passed = c.get("measured"), c.get("required"), c.get("passed")
    out = {"kind": c.get("kind"), "unit": unit, "measured": measured, "required": required}
    if op in YES_NO_OPS or _num(measured) is None:
        if op not in YES_NO_OPS + (">=", "<="):
            raise ValueError(f"teammate_rcx constraint {name!r}: unknown op {op!r}")
        out["value"] = bool(passed)
        return out
    if op not in (">=", "<=") or _num(required) is None:
        raise ValueError(f"teammate_rcx constraint {name!r}: op {op!r} with required {required!r} has no margin rule")
    slack = measured - required if op == ">=" else required - measured
    if unit == LIMIT_UNIT:
        if not required:
            raise ValueError(f"teammate_rcx constraint {name!r}: a {LIMIT_UNIT} limit of 0 has no margin")
        out["margin"] = slack / required
    elif unit in UNIT_SCALE:
        out["margin"] = slack / UNIT_SCALE[unit]
    else:
        raise ValueError(f"teammate_rcx constraint {name!r}: unknown unit {unit!r} (spec amendment (k))")
    return out


def rcx_constraint_margins(constraints, label):
    """(constraint_margins, margin_signed) of a teammate_rcx run from its `summary.json: constraints` (spec amendment
    (k)): one entry per constraint in the delivered order, keyed by name; margin_signed null on an INVALID run or
    without constraints, -1.0 when a yes/no entry failed (a contact is one), else the smallest numeric margin clipped
    to [-1, 1] (`_unclipped_min` keeps the raw value when clipping changed it). Two constraints with one name stop the
    build."""
    cm = {}
    for c in constraints or []:
        if c.get("name") in cm:
            raise ValueError(f"teammate_rcx: two constraints named {c.get('name')!r}")
        cm[c.get("name")] = _rcx_entry(c)
    if label == "INVALID" or not cm:
        return cm, None
    if any(is_yes_no(e) and not e["value"] for e in cm.values()):
        return cm, FAILED_END_MARGIN
    numeric = [e["margin"] for e in cm.values() if not is_yes_no(e)]
    return cm, clip_margin(min(numeric), cm) if numeric else None


def rcx_passed(c):
    """Whether one teammate_rcx constraint_margins entry passed: its value (yes/no) or margin >= 0."""
    return bool(c.get("value")) if is_yes_no(c) else c["margin"] >= 0


def rcx_contact(constraint_margins):
    """The run had a contact: its `no_contact` constraint failed; None without that constraint."""
    c = (constraint_margins or {}).get("no_contact")
    return None if c is None else not rcx_passed(c)


def rcx_min_clearance(constraints, engine):
    """The smallest `measured` of the constraints of kind `clearance`, unit `m`, whose name starts with `clearance`;
    for kent-v1 plus the reserve (the constraint's `reserve_m`, else 0.5 m). None when there is none."""
    values = []
    for c in constraints or []:
        if (c.get("kind") == "clearance" and c.get("unit") == "m" and str(c.get("name", "")).startswith("clearance")
                and _num(c.get("measured")) is not None):
            reserve = 0.0
            if engine == "kent":
                reserve = _num(c.get("reserve_m"))
                reserve = KENT_CLEARANCE_RESERVE_M if reserve is None else reserve
            values.append(c["measured"] + reserve)
    return min(values) if values else None


def fails_only_in_band(constraints):
    """A kent-v1 FAIL that fails only inside the 0.05 band: every failed constraint is numeric with op >=, a
    `required` of 0.05 and a `measured` margin of at least 0 (it would pass a rule without the band)."""
    failed = [c for c in constraints or [] if not c.get("passed")]
    return bool(failed) and all(c.get("op") == ">=" and _num(c.get("measured")) is not None
                                and _num(c.get("required")) is not None and abs(c["required"] - KENT_BAND) < 1e-9
                                and 0.0 <= c["measured"] < c["required"] for c in failed)


def fred_margin(run):
    """(margin_signed, constraint_margins) of a Fred run. The record keeps only the PDF margin (already the smallest
    over its constraints) and the terminal test, so those are the two constraint entries."""
    mn, ok = _num(run.get("margin_norm")), run.get("terminal_ok")
    cm = {"pdf_margin": {"value": mn, "required": 0.0, "margin": mn, "unit": "1"},
          "terminal_ok": {"value": ok, "required": True, "margin": None, "unit": "bool"}}
    if run.get("label") == "INVALID" or ok is None:
        return None, cm
    raw = mn if ok is True else (-abs(mn) if mn is not None else FRED_NO_MARGIN)
    return clip_margin(raw, cm), cm
