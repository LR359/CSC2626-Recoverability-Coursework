"""Model-ready observation/action sequences and the feature spec.

Spec: docs/design/specs/2026-11-15-wm-dataset-v2-design.md, "Amendment 2026-11-17", "Sequences", amendment (i)
(role-free actor slots, the v2.1 fields, the policy descriptor fields) and amendment (k) (v3: `accel_lat_f`,
`policy_obs`, no named actor arrays, files of at most 200 runs). Sequences are built for `teammate_rcx` runs only,
from ego_observable.csv only: `sim_time`, the EGO and ACTION columns, the `seen_<actor>_*` columns (through the
role-free slots) and the numeric `obs_*` columns (`policy_obs`). Every other raw column (`phase`, `t_since_cue`, ...,
all of ground_truth.csv and decisions.jsonl) is reference only and never reaches an input array.
"""
import math
import re

import numpy as np

from . import descriptors, schema

FEATURES = ("rel_s", "rel_t", "rel_vs", "rel_vt", "yaw_rel", "length", "width")
EGO = ("speed", "accel_long", "accel_lat_f", "ego_yaw_rel", "ego_t")
ACTION = ("throttle", "brake", "steer", "hand_brake")
ZERO_WHEN_MISSING = ("hand_brake",)  # Kent's engine records no hand_brake: 0 (spec amendment (k))
SEQUENCE_SOURCE = "teammate_rcx"
# spec amendment (i): role-free actor slots and the history-length flag
K_FREE = 16  # role-free slots per tick, every case (the most actors visible at one tick in the v3 sample is 15)
RELEASE_S = 2.0  # an actor keeps its slot this long after it was last visible
MIN_HISTORY_S = 5.0  # the world-model owner's preferred shortest decision history; short_history flags less
FREE_ARRAYS = ("actors_free", "actor_free_visible", "actor_free_new")
OBS_ARRAYS = ("policy_obs", "policy_obs_valid")
SEQUENCE_ARRAYS = ("t", "ego", "action", "valid") + FREE_ARRAYS + OBS_ARRAYS
RUNS_PER_FILE = 200  # spec amendment (k): sequences/teammate_rcx__<CASE>__<NNN>.npz
OBS_PREFIX = "obs_"

_SEEN_RE = re.compile(rf"^seen_(.+?)_(visible|{'|'.join(FEATURES)})$")

FEATURE_UNITS = {"rel_s": "m", "rel_t": "m", "rel_vs": "m/s", "rel_vt": "m/s", "yaw_rel": "deg", "length": "m",
                 "width": "m"}
EGO_UNITS = {"speed": "m/s", "accel_long": "m/s2", "accel_lat_f": "m/s2", "ego_yaw_rel": "deg", "ego_t": "m"}
ACTION_UNITS = {"throttle": "command [0, 1]", "brake": "command [0, 1]", "steer": "command [-1, 1]",
                "hand_brake": "0 or 1"}
UNITS_NOTE = ("spec amendment (k), units correction: ego_yaw_rel and every yaw_rel are in degrees, positive = nose to "
              "the right of the road direction, as delivered. The v2 and v2.1 feature_spec.json named the unit rad; "
              "the values were degrees in those versions too")

# ego_observable.csv columns that are reference only; ground_truth.csv and decisions.jsonl are reference only as a whole
REFERENCE_ONLY_EGO_COLUMNS = ("frame", "phase", "a_req", "a_req_clipped", "t_des", "t_since_cue", "contact",
                              "ego_s", "accel_lat", "accel_long_f", "accel_planar_f", "yaw_rate", "r_req")

SEQUENCE_MISSING = {
    "teammate_search": "old run format: what the ego observed and the true state are not separated in telemetry.csv; "
                       "the teammate re-ran these cases in the new format (teammate_rcx)",
    "fred_scenariorunner": "the records store no per-tick data",
    "teammate_rcx": "superseded and INVALID runs, runs without tables and runs that end before the decision point "
                    "(check ended_before_decision) have no sequence",
}
MARGIN_DEFINITION = {"teammate_search": "proposed", "teammate_rcx": "delivered_constraints",
                     "fred_scenariorunner": "pdf_margin"}


# spec amendment (m): obs_* columns that copy a reference-only column and would identify the run or the batch
POLICY_OBS_EXCLUDED = {"obs_t": "the CARLA clock (sim_time)", "obs_frame": "the CARLA frame number (frame)",
                       "obs_s": "the absolute road position (ego_s)"}


def policy_obs_columns(headers):
    """The case's `policy_obs` columns: the `obs_*` columns in first-appearance order, reading the headers
    (ego_observable column lists) in run_id order and each header left to right, without POLICY_OBS_EXCLUDED."""
    out, seen = [], set()
    for header in headers:
        for c in header:
            if c.startswith(OBS_PREFIX) and c not in seen and c not in POLICY_OBS_EXCLUDED:
                seen.add(c)
                out.append(c)
    return out


def named_actors(observed):
    """(names, visible [T, K] uint8, actors [T, K, 7] float32) of one run's own `seen_<actor>_*` columns, in header
    order; features are 0 where the actor is not visible."""
    names = []
    for col in observed:
        m = _SEEN_RE.match(col)
        if m and m.group(1) not in names:
            names.append(m.group(1))
    n = len(observed["sim_time"])
    visible = np.zeros((n, len(names)), dtype=np.uint8)
    actors = np.zeros((n, len(names), len(FEATURES)), dtype=np.float32)
    for k, name in enumerate(names):
        flag = observed.get(f"seen_{name}_visible")
        if flag is None:
            continue
        seen = np.nan_to_num(flag) > 0.5
        visible[:, k] = seen
        for j, f in enumerate(FEATURES):
            col = observed.get(f"seen_{name}_{f}")
            if col is not None:
                actors[:, k, j] = np.where(seen, np.nan_to_num(col), 0.0)
    return names, visible, actors


def _finite_stack(observed, columns):
    """[T, len(columns)] float32; a column of ZERO_WHEN_MISSING that the run lacks is 0; a missing column or a NaN
    raises ValueError naming the column (and the first such tick)."""
    n = len(observed["sim_time"])
    out = []
    for c in columns:
        x = observed.get(c)
        if x is None and c in ZERO_WHEN_MISSING:
            x = np.zeros(n, dtype=np.float32)
        if x is None:
            raise ValueError(f"column {c!r} is missing: a model input must be recorded")
        bad = np.flatnonzero(np.isnan(x))
        if len(bad):
            raise ValueError(f"column {c!r} is NaN at tick {int(bad[0])} ({len(bad)} ticks): a model input "
                             f"must not hold a missing value")
        out.append(x)
    return np.stack(out, axis=1).astype(np.float32)


def policy_obs(observed, columns):
    """(policy_obs [T, N] float32, policy_obs_valid [T, N] uint8) from the run's `obs_*` columns in the case's order:
    True/False are 1/0 (as read); an empty cell, or a column the run does not have, is 0 with valid 0."""
    n = len(observed["sim_time"])
    values = np.zeros((n, len(columns)), dtype=np.float32)
    valid = np.zeros((n, len(columns)), dtype=np.uint8)
    for j, c in enumerate(columns):
        x = observed.get(c)
        if x is None:
            continue
        ok = np.isfinite(x)
        values[:, j] = np.where(ok, x, 0.0)
        valid[:, j] = ok
    return values, valid


def from_rcx(observed, obs_columns, dt_s):
    """Model-ready arrays of one run from its ego_observable.csv columns ({column: float32}, as rcx.read_run gives)
    and the case's `policy_obs` columns. Returns (arrays, tracks, excluded, named): arrays as SEQUENCE_ARRAYS; tracks
    and excluded as `free_slots`; named = `named_actors(observed)` (reference for the alignment, never written). The
    role-free arrays are checked cell by cell against the run's own seen_* columns (`check_free_against_named`). A
    NaN in an EGO or ACTION column, or a mismatch of the role-free arrays, raises ValueError."""
    sim_time = np.asarray(observed["sim_time"], dtype=np.float64)
    n = len(sim_time)
    named = named_actors(observed)
    names, visible, actors = named
    free, tracks, excluded = free_slots(visible, actors, names, dt_s)
    obs, obs_valid = policy_obs(observed, obs_columns)
    arrays = {"t": (sim_time - sim_time[0]).astype(np.float32), "ego": _finite_stack(observed, EGO),
              "action": _finite_stack(observed, ACTION), "valid": np.ones(n, dtype=np.uint8),
              **free, "policy_obs": obs, "policy_obs_valid": obs_valid}
    return arrays, tracks, excluded, named


def check_free_against_named(free, tracks, excluded, names, visible, actors):
    """Scan result 7: the role-free arrays agree with the run's own named actors cell by cell. Inside each track the
    slot is visible exactly where its actor is and holds that actor's features; a slot is visible only inside one of
    its tracks; every visible actor-tick is in a track unless the actor is listed in `excluded` and the tick has more
    than K_FREE actors visible. Raises ValueError on the first mismatch."""
    vis = np.asarray(visible).astype(bool)
    fvis = np.asarray(free["actor_free_visible"]).astype(bool)
    covered = np.zeros_like(vis)
    inside = np.zeros_like(fvis)
    for t in tracks:
        j, s, f, last = names.index(t["actor"]), t["slot"], t["first_tick"], t["last_tick"]
        ticks = np.arange(f, last + 1)
        inside[ticks, s] = True
        if np.any(fvis[ticks, s] != vis[ticks, j]):
            raise ValueError(f"actor_free slot {s} visibility differs from actor {t['actor']} inside its track")
        both = ticks[vis[ticks, j]]
        if not np.array_equal(free["actors_free"][both, s], actors[both, j]):
            raise ValueError(f"actor_free slot {s} features differ from actor {t['actor']} inside its track")
        covered[ticks, j] |= vis[ticks, j]
    if np.any(fvis & ~inside):
        raise ValueError("actor_free_visible is 1 outside every track of its slot")
    crowded = vis.sum(axis=1) > K_FREE
    left = {x["actor"] for x in excluded}
    for t, j in np.argwhere(vis & ~covered):
        if names[int(j)] not in left or not crowded[int(t)]:
            raise ValueError(f"visible actor {names[int(j)]} at tick {int(t)} is in no actor_free slot")


def window(arrays, named, step):
    """The pre-decision window `[:step]` of one run, all that the history alignment reads: t, ego and action, and per
    actor name visible in the window its (visible [w], features [w, 7])."""
    names, visible, actors = named
    out = {k: np.ascontiguousarray(arrays[k][:step]) for k in ("t", "ego", "action")}
    out["actors"] = {name: (visible[:step, j].copy(), actors[:step, j].copy())
                     for j, name in enumerate(names) if visible[:step, j].any()}
    return out


def release_ticks(dt_s):
    """RELEASE_S in ticks of length `dt_s`, rounded up. A tick length that is not a positive number raises
    ValueError."""
    if not isinstance(dt_s, (int, float)) or isinstance(dt_s, bool) or not math.isfinite(dt_s) or dt_s <= 0:
        raise ValueError(f"tick length {dt_s!r} is not a positive number")
    return int(math.ceil(round(RELEASE_S / dt_s, 9)))


def free_slots(visible, actors, names, dt_s, k_free=K_FREE):
    """Role-free actor slots (spec amendments (i) and (j)) from the named arrays of one run: `visible` [T, K],
    `actors` [T, K, 7] (0 where not visible) and the K slot names. Tick by tick, using that tick and earlier ones
    only: an actor last visible at tick L keeps its slot through tick L + release_ticks(dt_s) and the slot is free
    after that; every visible actor that holds no slot gets the lowest free slot, in order of hypot(rel_s, rel_t),
    then |rel_s|, then name. When no slot is free, the slot whose actor has been out of view the longest (smallest
    last visible tick, ties to the lowest slot) is released at once and given to it; a slot whose actor is visible
    at that tick is never taken. An actor seen again after its slot was freed or taken is a new track. An actor is
    left out at a tick only when every slot holds an actor visible at that tick (more than k_free visible).

    Returns (arrays, tracks, excluded): arrays {"actors_free" [T, k_free, 7] float32, "actor_free_visible" and
    "actor_free_new" [T, k_free] uint8} (features 0 where not visible; new is 1 on a track's first tick); tracks
    [{"slot", "actor", "first_tick", "last_tick"}] (last_tick: the track's last visible tick) in order of creation;
    excluded [{"actor", "first_tick"}], each left-out actor once, with the first tick it was left out."""
    visible = np.asarray(visible) > 0
    actors = np.asarray(actors, dtype=np.float32)
    n = visible.shape[0]
    hold = release_ticks(dt_s)
    out = {"actors_free": np.zeros((n, k_free, actors.shape[2]), dtype=np.float32),
           "actor_free_visible": np.zeros((n, k_free), dtype=np.uint8),
           "actor_free_new": np.zeros((n, k_free), dtype=np.uint8)}
    holder, last_seen, track_of = [None] * k_free, [0] * k_free, [None] * k_free
    slot_of, tracks, excluded, left_out = {}, [], [], set()
    for t in range(n):
        for s in range(k_free):  # free the slots whose actor was last visible more than `hold` ticks ago
            if holder[s] is not None and t - last_seen[s] > hold:
                del slot_of[holder[s]]
                holder[s] = track_of[s] = None
        seen = np.flatnonzero(visible[t]).tolist()
        arriving = sorted((a for a in seen if a not in slot_of),
                          key=lambda a: (math.hypot(float(actors[t, a, 0]), float(actors[t, a, 1])),
                                         abs(float(actors[t, a, 0])), names[a]))
        visible_now = set(seen)
        for a in arriving:
            s = next((s for s in range(k_free) if holder[s] is None), None)
            if s is None:  # amendment (j): take the slot whose actor has been out of view the longest
                s = min((s for s in range(k_free) if holder[s] not in visible_now),
                        key=lambda s: (last_seen[s], s), default=None)
                if s is not None:
                    del slot_of[holder[s]]
                    holder[s] = track_of[s] = None
            if s is None:
                if a not in left_out:
                    left_out.add(a)
                    excluded.append({"actor": names[a], "first_tick": t})
                continue
            holder[s], slot_of[a], track_of[s] = a, s, len(tracks)
            tracks.append({"slot": s, "actor": names[a], "first_tick": t, "last_tick": t})
            out["actor_free_new"][t, s] = 1
        for a in seen:
            s = slot_of.get(a)
            if s is None:
                continue
            last_seen[s] = t
            tracks[track_of[s]]["last_tick"] = t
            out["actor_free_visible"][t, s] = 1
            out["actors_free"][t, s] = actors[t, a]
    return out, tracks, excluded


def history_seconds(decision_step, dt_s):
    """(history_s, short_history) of a run with a sequence: decision_step x dt_s rounded to 6 decimals, and whether
    it is below MIN_HISTORY_S; (None, None) when either is missing."""
    if decision_step is None or not isinstance(dt_s, (int, float)) or isinstance(dt_s, bool):
        return None, None
    h = round(decision_step * dt_s, 6)
    return h, h < MIN_HISTORY_S


def _f(unit, role, note=None):
    out = {"unit": unit, "role": role}
    if note:
        out["note"] = note
    return out


TERMINAL_OK_NOTE = ("set for all three sources (spec amendment (g)): true when the run reached its end phase and every "
                    "evaluated end condition held (every PASS, and a FAIL that missed a clearance or limit without a "
                    "contact); false when the run ended at a contact or an evaluated end condition failed; null when "
                    "the run is INVALID, has no margin, or no end condition was evaluated")
CONSTRAINT_MARGINS_NOTE = ("per constraint. teammate_rcx (spec amendment (k)): one entry per delivered constraint "
                           "in the delivered order: kind, unit, measured, required as delivered, and either margin "
                           "(numeric: slack = measured - required for >=, required - measured for <=; m: slack / 5.0, "
                           "m/s2: slack / required, fraction of the budget: slack; it passed when margin >= 0) or "
                           "value (yes/no: passed). Other sources: value, required, margin (unclipped), unit. Keys "
                           "that start with '_' are markers, not constraints: _unclipped_min holds the unclipped "
                           "smallest margin when margin_signed was clipped to [-1, 1]; _ended_at_contact marks an "
                           "older-source run that ended at a contact")
DESCRIPTOR_NOTE = ("values and mask in the order of policy_descriptor.names. The slot speed_target_mps means different "
                   "speeds per family (a slow-down or target speed, or a speed floor); on the teammate_rcx runs of "
                   "Victor's engine it equals the scene's ego speed (policy.v_target): an observable scene value, not "
                   "a searched parameter. Kent's options.* policies have no named slot: their searched parameters "
                   "fill family_param_1..10")
LIMITING_NOTE = ("spec amendment (i): the constraint_margins key (keys starting with '_' excluded) whose margin is the "
                 "smallest, the constraint that sets margin_signed (before clipping); when an evaluated yes/no end "
                 "condition failed (margin_signed -1.0, terminal_ok false without a contact), the name of the failed "
                 "condition. Ties go to the first such key in stored order. Null when margin_signed is null, and null "
                 "on every fred_scenariorunner run, whose records keep only the combined margin")
RUN_FIELD_SPEC = {
    "run_id": _f(None, "reference_only"), "source": _f(None, "reference_only"), "case": _f(None, "reference_only"),
    "scene_id": _f(None, "reference_only"), "scenario": _f(None, "reference_only"),
    "theta_s": _f("per key", "reference_only", "scene parameters: hidden simulator state, never a model input"),
    "world": _f(None, "reference_only"), "town": _f(None, "reference_only"),
    "policy_family": _f(None, "reference_only", "the policy_descriptor one-hot carries it"),
    "policy_name": _f(None, "reference_only"), "policy_kind": _f(None, "reference_only"),
    "theta_p": _f("per key", "reference_only", "raw policy parameters; the policy_descriptor carries them"),
    "label": _f(None, "target", "PASS / FAIL / INVALID, from CARLA"),
    "fail_reason": _f(None, "target", "the source's failure reason text"),
    "contact": _f(None, "target"), "margin_norm": _f("dimensionless", "target", "Fred only"),
    "terminal_ok": _f(None, "target", TERMINAL_OK_NOTE), "in_noise_band": _f(None, "reference_only"),
    "min_clearance_m": _f("m", "target"), "metrics": _f("per key", "reference_only"),
    "surrogate": _f(None, "reference_only", "the source's own prediction"), "commands": _f(None, "reference_only"),
    "superseded": _f(None, "reference_only"), "in_default_set": _f(None, "reference_only"),
    "has_telemetry": _f(None, "reference_only"), "telemetry_file": _f(None, "reference_only"),
    "telemetry_key": _f(None, "reference_only"), "n_steps": _f("ticks", "reference_only"),
    "dt_s": _f("s", "reference_only"), "cue_step": _f("tick index", "reference_only"),
    "split": _f(None, "reference_only"), "split_group": _f(None, "reference_only"),
    "provenance": _f(None, "reference_only"), "base_scenario": _f(None, "reference_only"),
    "split_strict": _f(None, "reference_only"),
    "policy_descriptor": _f("per slot", "input", DESCRIPTOR_NOTE),
    "margin_signed": _f("dimensionless", "target", "see margin_definition; >= 0 supported, < 0 refuted"),
    "constraint_margins": _f("per constraint", "target", CONSTRAINT_MARGINS_NOTE),
    "validity": _f(None, "reference_only", "filter: train on valid runs"),
    "checks": _f(None, "reference_only"), "has_sequence": _f(None, "reference_only"),
    "sequence_file": _f(None, "reference_only"), "sequence_key": _f(None, "reference_only"),
    "decision_step": _f("tick index", "input", "the decision history is [:decision_step]; teammate_rcx (spec "
                        "amendment (k)): the same for every run of a history, its smallest cue tick, else the end "
                        "of the pre-roll (Kent's engine), else null (the full sequence, no decision point)"),
    "history_id": _f(None, "reference_only"),
    # v2.1 (spec amendment (i))
    "limiting_constraint": _f(None, "target", LIMITING_NOTE),
    "history_s": _f("s", "reference_only", "decision_step x dt_s: the length of the decision history; null without "
                    "a sequence"),
    "short_history": _f(None, "reference_only", f"history_s < MIN_HISTORY_S = {MIN_HISTORY_S} s, the world-model "
                        "owner's preferred shortest history: a flag, not an exclusion; null without a sequence"),
    "actor_free_excluded": _f(None, "reference_only", "actors left out of actors_free because more than K_FREE "
                              "actors were visible at that tick (spec amendment (j)): [{actor, first_tick}], each "
                              "actor once with the first tick it was left out; null without a sequence"),
    "actor_free_tracks": _f(None, "reference_only", "every track of actors_free, for auditing: [{slot, actor, "
                            "first_tick, last_tick}] (actor: the source's actor name; last_tick: the track's last "
                            "visible tick); null without a sequence"),
    # v3 (spec amendment (k)): teammate_rcx only, null on the other sources
    "engine": _f(None, "reference_only", "victor or kent, from pass_rule_id"),
    "pass_rule_id": _f(None, "reference_only", "victor-v1: the raw limits; kent-v1: a margin of 0.05 above each "
                       "reserve (clearance reserve 0.5 m). Labels are never recomputed"),
    "role": _f(None, "reference_only", "the delivery's batch role (search, seeds, long_history, ...)"),
    "batch": _f(None, "reference_only", "the delivery's batch; repeats are <batch>/repeats"),
    "source_history_id": _f(None, "reference_only", "scene.history_id as delivered (history_id adds the keys that "
                            "split it)"),
    "hidden_world": _f(None, "reference_only", "scene.hidden_world as delivered (world is its name)"),
    "hidden_settings": _f(None, "reference_only", "the scene parameters the delivery declares hidden at the decision"),
    "source_uid": _f(None, "reference_only"), "site": _f(None, "reference_only"),
    "source_split": _f(None, "reference_only", "Kent's own split by site (train / heldout); not used for split"),
    "contact_detail": _f(None, "reference_only", "the delivery's first-contact record (R9)"),
    "first_violated_constraint": _f(None, "reference_only", "the delivery's first violated constraint (R9)"),
    "derived_cases": _f(None, "reference_only", "the derived cases (RC02, RC17, RC20) that list this run "
                        "(views.json)"),
    "decision_step_source": _f(None, "reference_only", "cue (the run's own cue tick), act (the run's own first policy "
                               "tick, before any cue), history (another run's of its history), preroll_end (no run of the history has a cue: the end of the pre-roll), "
                               "or null"),
    "source_short_history": _f(None, "reference_only", "the delivery's own flag (recorded history before the cue "
                               "< 3.0 s); short_history uses 5.0 s"),
}
PROFILE_FIELD_SPEC = {
    "history_id": _f(None, "reference_only"), "source": _f(None, "reference_only"), "case": _f(None, "reference_only"),
    "scene_id": _f(None, "reference_only", "the first of scene_ids"),
    "scene_ids": _f(None, "reference_only", "every scene of the matched decision history"),
    "base_scenario": _f(None, "reference_only"), "worlds_compatible": _f(None, "reference_only"),
    "hidden_params": _f("per key", "reference_only", "the declared hidden settings of the history's runs that "
                        "vary in it: key to its sorted values"),
    "decision_time_s": _f("s", "reference_only"),
    "alignment": _f(None, "reference_only", "status (aligned / misaligned / unverified, from the runs that are not "
                    "role seeds), max_abs_diff per compared quantity (speed m/s, ego_t m, rel_s m, rel_t m, rel_vs "
                    "m/s, rel_vt m/s, visibility 0 or 1, action and pending_commands command units, dt s; actors "
                    "compared per source actor name; pending_commands is over the commands both runs have, null "
                    "when none), n_runs_compared, n_runs_with_pending, window_ticks (shortest compared window in "
                    "ticks, null when unverified), pending_count_differs (null when no pending record was "
                    "compared), repeats_max_abs_diff (the same quantities over the role seeds runs, whose shifted "
                    "starts exceed the position tolerance by design; null when there is none). A history whose "
                    "hidden worlds differ before the decision point is split first (spec amendment (l)); what is "
                    "still misaligned after that is kept and flagged"),
    "history_ref": _f(None, "input", "a run whose sequence holds the decision history"),
    "entries": _f(None, "target", "per policy: policy_descriptor (input), margin_robust and status (targets)"),
    "n_supported": _f("count", "target"), "n_refuted": _f("count", "target"), "n_unresolved": _f("count", "target"),
    "recoverable_in_library": _f(None, "target", "derived, not the main target"),
    "split": _f(None, "reference_only"), "split_strict": _f(None, "reference_only"),
    "history_s": _f("s", "reference_only", "the history_ref run's history_s (spec amendment (i)); null without a "
                    "history_ref"),
    "source_history_id": _f(None, "reference_only", "the delivery's scene.history_id of the history's runs"),
    "observed_group": _f("index", "reference_only", "spec amendment (l): k when the history is group k of a history "
                         "whose hidden worlds the pre-decision window tells apart; null when it was not split"),
    "split_from": _f(None, "reference_only", "the history id before that split; null when it was not split"),
}
ENTRY_FIELD_SPEC = {
    "policy_name": _f(None, "reference_only"), "policy_family": _f(None, "reference_only"),
    "policy_descriptor": _f("per slot", "input", DESCRIPTOR_NOTE),
    "margins_by_world": _f("dimensionless", "target", "per compatible world: the smallest margin_signed over its valid "
                           "runs; null when the world is inconclusive (no such run, or repeats that disagree in "
                           "sign; the run margins stay reachable through run_ids)"),
    "margin_robust": _f("dimensionless", "target", "the history-level target: smallest over the conclusive worlds; "
                        "only an upper bound on the robust margin when margin_robust_complete is false"),
    "status": _f(None, "target", "supported / refuted / unresolved"), "run_ids": _f(None, "reference_only"),
    "n_repeats": _f("count", "reference_only", "the largest number of valid runs with a margin in one world"),
    "worlds_missing": _f(None, "target", "compatible worlds without a conclusive value"),
    "margin_robust_complete": _f(None, "mask", "spec amendment (i): true when every compatible world has a conclusive "
                                 "value (worlds_missing is empty). When false, margin_robust is kept but is only an "
                                 "upper bound on the robust margin (the smallest over the worlds that have a value): "
                                 "use this as the mask of a regression loss on margin_robust; status is the "
                                 "classification target in every case"),
}
# fields a spec amendment adds before schema.py lists them; feature_spec reports them already
PENDING_ENTRY_FIELDS = ()

FREE_SLOT_NOTE = (f"role-free slots (spec amendments (i) and (j)), assigned tick by tick from that tick and earlier "
                  f"ones only: every visible actor that holds no slot gets the lowest free slot, in order of distance "
                  f"hypot(rel_s, rel_t), then |rel_s|, then the source name; an actor keeps its slot while visible "
                  f"and for RELEASE_S = {RELEASE_S} s after it was last visible (in ticks of the run's dt_s, rounded "
                  f"up), then the slot is free; when no slot is free, the slot whose actor has been out of view the "
                  f"longest (ties to the lowest slot) is given to the visible actor, and a slot whose actor is visible "
                  f"is never taken; an actor seen again after its slot was freed or taken is a new track. A slot "
                  f"index never changes within a track and is not computed from the actor's role. 0 where not visible")
DESCRIPTOR_FIELDS_NOTE = ("every run starts its candidate policy fresh at the decision point, so this data has no "
                          "continuing-versus-restarting or pending-command state to record for a policy")
POLICY_OBS_NOTE = ("spec amendment (k): the numeric obs_* columns of ego_observable.csv, the observation the policy "
                   "itself was given, in the case's column order (policy_obs_columns), without the copies of the clock, the frame "
                   "number and the absolute road position (policy_obs_excluded). Units follow summary.json "
                   "units: angles in degrees where the delivery converted them (its angle_converted_from_rad list), "
                   "rates in rad/s, Kent's per-RC obs_* angles otherwise in rad. True/False are 1/0; an empty cell, "
                   "or a column the run does not have, is 0 with policy_obs_valid 0. Kent's engine reports nearby "
                   "traffic, some of which has no seen_* column, through these columns")
CUE_NOTE = ("the cue is delivered to the controller (Q15) and the decision point is the cue tick, so cue_delivered "
            "would be 0 over the whole history: no array is added")
ENGINE_NOTES = {
    "victor": {"action": "hand_brake as recorded", "decisions": "one decisions.jsonl record per tick",
               "sim_time": "the CARLA clock", "pass_rule_id": "victor-v1"},
    "kent": {"action": "hand_brake is 0 (the engine records none)",
             "decisions": "one decisions.jsonl record every second tick; the pending record of a history is the "
                          "one whose frame is the largest not after the frame of its last tick",
             "sim_time": "0 at the end of the pre-roll", "pass_rule_id": "kent-v1"},
}
LIBRARY_KIND = {
    "fred_scenariorunner": {"kind": "fixed", "note": "one fixed library of policies is run in every history, so "
                            "recoverable_in_library = false means every library policy was refuted"},
    "teammate_search": {"kind": "searched_candidates", "note": "the policies are the few candidates a search that "
                        "knew the scene's hidden values executed per scene, so recoverable_in_library = false means "
                        "no witness was found, not a library-exhaustive refutation"},
    "teammate_rcx": {"kind": "searched_candidates", "note": "the policies are the few candidates a search that knew "
                     "the scene's hidden values executed per scene, so recoverable_in_library = false means no "
                     "witness was found, not a library-exhaustive refutation"},
}


def _fields(field_names, spec, what):
    """{field: {"unit", "role", ...}} for every field name. A field without an entry in `spec` raises ValueError: a
    task that adds a field to schema.py registers it in RUN_FIELD_SPEC, PROFILE_FIELD_SPEC or ENTRY_FIELD_SPEC."""
    missing = [k for k in field_names if k not in spec]
    if missing:
        raise ValueError(f"feature_spec has no unit and role for {what} field(s) {missing}")
    return {k: dict(spec[k]) for k in field_names}


def policy_descriptor_fields():
    """feature_spec.json `policy_descriptor_fields` (spec amendment (i)): per descriptor name its meaning, unit,
    scaling and missing-value rule; the family one-hot; and the note that every run starts its policy fresh."""
    missing = sorted(set(descriptors.NAMES) ^ set(descriptors.SLOT_DOCS))
    if missing:
        raise ValueError(f"descriptors.SLOT_DOCS does not match descriptors.NAMES: {missing}")
    names = {n: {"meaning": descriptors.SLOT_DOCS[n][0], "unit": descriptors.SLOT_DOCS[n][1],
                 "scaling": "raw, not normalized", "missing": "0 with mask 0"} for n in descriptors.NAMES}
    one_hot = {"meaning": descriptors.FAMILY_ONE_HOT_DOC, "unit": "0 or 1", "scaling": "raw, not normalized",
               "missing": "never missing: mask 1 on every family slot"}
    return {"names": names, "family_one_hot": one_hot, "note": DESCRIPTOR_FIELDS_NOTE}


def feature_spec(family_list, family_param_names, obs_columns_by_case, assumptions):
    """The feature_spec.json content: every array and every run, profile and profile-entry field with {"unit",
    "role"}, the policy_obs columns per case, the per-engine notes, the policy descriptor's names, the family parameter
    names, the assumed thresholds, the margin definition, the library kind and the missing-sequence reason per source,
    and the reference-only raw columns. `hidden_params` and `views` are added by the build."""
    arrays = {
        "t": dict(_f("s", "input", "seconds from the first tick"), shape="[T]", columns=["sim_time"]),
        "ego": dict(_f([EGO_UNITS[c] for c in EGO], "input", "accel_lat_f is the 0.2 s trailing mean, recorded by "
                       "both engines; " + UNITS_NOTE), shape="[T, 5]", channels=list(EGO)),
        "actors_free": dict(_f([FEATURE_UNITS[c] for c in FEATURES], "input", FREE_SLOT_NOTE),
                            shape=f"[T, {K_FREE}, 7]", features=list(FEATURES), reveals_role=False),
        "actor_free_visible": dict(_f("0 or 1", "input", "1 where the slot's actor is visible at that tick"),
                                   shape=f"[T, {K_FREE}]", reveals_role=False),
        "actor_free_new": dict(_f("0 or 1", "input", "1 on the first tick of a track: a new actor entered the slot"),
                               shape=f"[T, {K_FREE}]", reveals_role=False),
        "action": dict(_f([ACTION_UNITS[c] for c in ACTION], "input", "applied at that tick; hand_brake is 0 for "
                          "Kent's engine (engine_notes)"), shape="[T, 4]", channels=list(ACTION)),
        "valid": dict(_f("0 or 1", "input", "1 for a real tick"), shape="[T]"),
        "policy_obs": dict(_f("per column (policy_obs_columns)", "input", POLICY_OBS_NOTE), shape="[T, N_case]"),
        "policy_obs_valid": dict(_f("0 or 1", "mask", "0 where the policy_obs cell was empty or the run lacks the "
                                    "column"), shape="[T, N_case]", dtype="uint8"),
    }
    return {
        "sequence_source": SEQUENCE_SOURCE,
        "sequence_files": f"sequences/{SEQUENCE_SOURCE}__<CASE>__<NNN>.npz: at most {RUNS_PER_FILE} runs each, in "
                          f"run_id order; key <run_id>/<array> (run.sequence_file, run.sequence_key)",
        "arrays": arrays,
        "units_note": UNITS_NOTE,
        "cue_note": CUE_NOTE,
        "engine_notes": {k: dict(v) for k, v in ENGINE_NOTES.items()},
        "policy_obs_columns": {case: list(c) for case, c in sorted(obs_columns_by_case.items())},
        "policy_obs_excluded": dict(POLICY_OBS_EXCLUDED),
        "run_fields": _fields(schema.RUN_FIELDS, RUN_FIELD_SPEC, "run"),
        "profile_fields": _fields(schema.PROFILE_FIELDS, PROFILE_FIELD_SPEC, "profile"),
        "entry_fields": _fields(tuple(schema.ENTRY_FIELDS) + tuple(
            f for f in PENDING_ENTRY_FIELDS if f not in schema.ENTRY_FIELDS), ENTRY_FIELD_SPEC, "profile entry"),
        "library_kind": {source: dict(v) for source, v in LIBRARY_KIND.items()},
        "policy_descriptor": {"names": list(descriptors.NAMES) + [f"family={f}" for f in family_list],
                              "families": list(family_list)},
        "policy_descriptor_fields": policy_descriptor_fields(),
        "family_param_names": {f: list(v) for f, v in family_param_names.items()},
        "assumptions": list(assumptions),
        "margin_definition": dict(MARGIN_DEFINITION),
        "sequence_missing": dict(SEQUENCE_MISSING),
        "reference_only_columns": {"ego_observable.csv": list(REFERENCE_ONLY_EGO_COLUMNS),
                                   "ground_truth.csv": ["*"], "decisions.jsonl": ["*"]},
    }
