"""Independent checks and run validity. Spec: docs/design/specs/2026-11-15-wm-dataset-v2-design.md, "Independent
checks" and "Signed margin" (the sign rule). Every check is recomputed from telemetry, scenario thresholds and record
fields, then compared with the label; none copies it.
"""
import re
from collections import defaultdict

import numpy as np

from . import margins
from .schema import NOISE_BAND

EPS = 0.0  # Fred label threshold: margin_config.eps is 0.0 in every record
INVALIDATING = ("setup_vs_spec", "source_evidence_flag", "ended_before_decision")
INCONSISTENT = ("contact_vs_label", "clearance_vs_label", "hold_or_stop_vs_label", "label_vs_margin_and_terminal",
                "events_vs_label", "margin_sign_vs_label", "label_vs_constraints_pass")
# telemetry_contiguous, repeat_sign_flip, in_noise_band and partial_evidence are listed but do not change validity

_CONTACT = re.compile(r"\bcontact\b", re.IGNORECASE)
_NO_CONTACT = re.compile(r"\bno contact\b", re.IGNORECASE)
_CLEARANCE = re.compile(r"clearance", re.IGNORECASE)
_NOT_ENDED = re.compile(r"did not (stop|hold|return)", re.IGNORECASE)


_num = margins._num


def _tick_cue(run, ch):
    return int(run.get("cue_step") or 0)


def _tick_hazard(run, ch):
    """RC05: the hazard cue is the first tick with hazard == 1 (`cue_step` is the lane-change start)."""
    hz = margins._ch(ch, "x_hazard")
    idx = np.where(hz == 1)[0] if hz is not None else []
    return int(idx[0]) if len(idx) else None


# Setup quantities per case: (name, channel, tick, metric fallback, scenario target key, scenario tolerance key).
# The same tolerances the source uses for its own "setup mismatch" / "start speed ... outside" INVALID labels.
SETUP = {
    "RC01": (("start_speed", "speed", _tick_cue, "start_speed", "v_ego", "speed_tol"),
             ("start_gap", "gap_front", _tick_cue, "start_gap", "gap", "gap_tol")),
    "RC05": (("speed", "speed", _tick_hazard, "cue.speed", "v_ego", "speed_tol"),
             ("rear_gap", "gap_rear", _tick_hazard, "cue.rear_gap", "rear_gap", "gap_tol"),
             ("closing_speed", "x_rl_closing", _tick_hazard, "cue.closing_speed", "closing", "closing_tol"),
             ("lane_change_progress", "x_lc_progress_meas", _tick_hazard, "cue.lane_change_progress",
              "hazard_progress", "progress_tol")),
    "RC09": (("speed", "speed", _tick_cue, "cue.speed", "v_ego", "speed_tol"),
             ("front_gap", "gap_front", _tick_cue, "cue.front_gap", "front_gap", "gap_tol"),
             ("rear_gap", "gap_rear", _tick_cue, "cue.rear_gap", "rear_gap", "gap_tol"),
             ("closing_speed", "x_closing", _tick_cue, "cue.closing_speed", "closing", "closing_tol")),
    "RC13": (("start_speed", "speed", _tick_cue, None, "v_ego", "speed_tol"),),
}
WALL = {"RC09": ("x_wall_clear", "min_wall_clearance", "wall_tol")}  # no vehicle inside the tunnel wall


def setup_values(run, channels):
    """[(name, measured, target, tolerance)] of the run's setup quantities that can be measured."""
    m = run.get("metrics") or {}
    out = []
    for name, channel, tick, metric, target, tol in SETUP.get(run.get("case"), ()):
        target, tol = _num(m.get(f"scenario.{target}")), _num(m.get(f"scenario.{tol}"))
        value = None
        x = margins._ch(channels, channel)
        k = tick(run, channels) if x is not None else None
        if k is not None and k < len(x) and np.isfinite(x[k]):
            value = float(x[k])
        elif metric is not None:
            value = _num(m.get(metric))
        if None not in (value, target, tol):
            out.append((name, value, target, tol))
    return out


def _setup_ok(run, channels):
    for name, value, target, tol in setup_values(run, channels):
        if abs(value - target) > tol:
            return False
    wall = WALL.get(run.get("case"))
    if wall:
        m = run.get("metrics") or {}
        channel, metric, tol = wall
        value = margins._min_channel(channel)(run, channels)
        value = value if value is not None else _num(m.get(metric))
        tol = _num(m.get(f"scenario.{tol}"))
        if value is not None and tol is not None and value < -tol:
            return False
    return True


def _contiguous(run, channels):
    t = margins._ch(channels, "t")
    if t is None or len(t) < 2:
        return True
    dt = _num(run.get("dt_s")) or float(np.median(np.diff(t)))
    return bool(np.max(np.diff(t)) <= 2.0 * dt + 1e-6)


def _says_contact(reason):
    return bool(reason) and bool(_CONTACT.search(_NO_CONTACT.sub("", reason)))


def _sign_disagrees(label, margin):
    return margin is not None and ((label == "PASS" and margin < 0) or (label == "FAIL" and margin >= 0))


def _evidence_vs_label(label, reason, ev, contact):
    """contact_vs_label, clearance_vs_label and hold_or_stop_vs_label from the recomputed evidence entries and the
    recomputed contact (None when unknown)."""
    failed = []
    if contact is not None and ((contact and label == "PASS") or
                                (not contact and label == "FAIL" and _says_contact(reason))):
        failed.append("contact_vs_label")
    clear = [e for e in ev if e["kind"] == "clearance"]
    if clear:
        short = any(e["value"] < e["required"] for e in clear)
        if (short and label == "PASS") or (not short and label == "FAIL" and _CLEARANCE.search(reason)):
            failed.append("clearance_vs_label")
    ends = [e for e in ev if e["kind"] == "end"]
    if ends:
        ended = all(e["value"] for e in ends)
        if (not ended and label == "PASS") or (ended and label == "FAIL" and _NOT_ENDED.search(reason)):
            failed.append("hold_or_stop_vs_label")
    return failed


def _teammate_checks(run, channels):
    label, reason = run.get("label"), run.get("fail_reason") or ""
    ev = margins.evidence(run, channels)
    contact = margins._ch(channels, "contact")
    contact = bool(np.any(contact > 0)) if contact is not None else run.get("contact")
    failed = _evidence_vs_label(label, reason, ev, contact)
    if not _setup_ok(run, channels):
        failed.append("setup_vs_spec")
    if channels is not None and not _contiguous(run, channels):
        failed.append("telemetry_contiguous")
    if margins.partial_evidence(run, channels):
        failed.append("partial_evidence")  # its margin is null, so no sign check
    elif _sign_disagrees(label, margins.teammate_margin(run, channels)[0]):
        failed.append("margin_sign_vs_label")
    return failed


# ----------------------------------------------------------------------------- teammate_rcx (spec amendment (k))
# The margin comes from each run's own constraint block, so the checks that recomputed it from per-case tables are gone;
# what can still be checked from a run's summary and its ego_observable table is generic.
EVIDENCE_FLAGS = ("frames_contiguous", "collision_sensor_ok")  # summary.json evidence_meta; video_frames_match is not


def _observed(tables, name):
    x = None if tables is None else (tables.get("observed") or {}).get(name)
    return None if x is None else np.asarray(x, dtype=np.float64)


def ended_before_decision(run, n_ticks):
    """Scan result 4: the run's table has fewer ticks than its decision_step + 1 (it left the corridor in the pre-roll);
    it says nothing about a policy."""
    ds = run.get("decision_step")
    return ds is not None and n_ticks is not None and n_ticks < ds + 1


def _rcx_checks(run, tables):
    """Generic teammate_rcx checks: `label_vs_constraints_pass` (PASS exactly when every delivered constraint passed),
    `source_evidence_flag` (a false frames_contiguous or collision_sensor_ok in summary.json evidence_meta),
    `margin_sign_vs_label`; with the run's ego_observable table also `contact_vs_label` (the ego's contact column is
    set while the run's no_contact constraint passed), `telemetry_contiguous` and `ended_before_decision`."""
    label, failed = run.get("label"), []
    entries = {k: c for k, c in (run.get("constraint_margins") or {}).items() if not k.startswith("_")}
    if label != "INVALID" and entries and (label == "PASS") != all(margins.rcx_passed(c) for c in entries.values()):
        failed.append("label_vs_constraints_pass")
    meta = (run.get("provenance") or {}).get("evidence_meta") or {}
    if any(meta.get(k) is False for k in EVIDENCE_FLAGS):
        failed.append("source_evidence_flag")
    if tables is not None:
        flag = _observed(tables, "contact")
        if flag is not None and bool(np.any(np.nan_to_num(flag) > 0)) and run.get("contact") is False:
            failed.append("contact_vs_label")
        t = _observed(tables, "sim_time")
        if t is not None and not _contiguous(run, {"t": t}):
            failed.append("telemetry_contiguous")
        if t is not None and ended_before_decision(run, len(t)):
            failed.append("ended_before_decision")
    if _sign_disagrees(label, run.get("margin_signed")):
        failed.append("margin_sign_vs_label")
    return failed


def _fred_checks(run, flips):
    failed = []
    label, mn, ok = run.get("label"), _num(run.get("margin_norm")), run.get("terminal_ok")
    if label != "INVALID":
        expect_pass = ok is True and mn is not None and mn >= EPS
        if expect_pass != (label == "PASS"):
            failed.append("label_vs_margin_and_terminal")
        if run.get("contact") and label == "PASS":
            failed.append("events_vs_label")
        if (flips or {}).get(run["run_id"]):
            failed.append("repeat_sign_flip")
        if mn is not None and abs(mn) < NOISE_BAND:
            failed.append("in_noise_band")
    if _sign_disagrees(label, margins.fred_margin(run)[0]):
        failed.append("margin_sign_vs_label")
    return failed


def run_checks(run, channels, flips=None):
    """Names of the failed checks of one run, for its source. `channels` is the v1 telemetry dict (teammate_search),
    `rcx.read_run`'s tables (teammate_rcx) or None. `flips` is `repeat_sign_flips(...)` over the Fred runs (repeats
    need more than one run, so the caller computes them once)."""
    if run.get("source") == "fred_scenariorunner":
        return _fred_checks(run, flips)
    if run.get("source") == "teammate_rcx":
        return _rcx_checks(run, channels)
    return _teammate_checks(run, channels)


def repeat_sign_flips(runs):
    """{run_id: bool} for the Fred runs: True when the repeats of its policy x world in its scene (same superseded
    status, INVALID runs left out) include both a PASS and a FAIL."""
    groups = defaultdict(list)
    out = {}
    for r in runs:
        if r.get("source") != "fred_scenariorunner":
            continue
        out[r["run_id"]] = False
        if r.get("label") in ("PASS", "FAIL"):
            groups[(r["scene_id"], r["policy_name"], r["world"], r["superseded"])].append(r)
    for members in groups.values():
        if len({r["label"] for r in members}) > 1:
            for r in members:
                out[r["run_id"]] = True
    return out


def validity(run, failed):
    if run.get("label") == "INVALID" or any(c in failed for c in INVALIDATING):
        return "invalid"
    if any(c in failed for c in INCONSISTENT):
        return "inconsistent"
    return "valid"
