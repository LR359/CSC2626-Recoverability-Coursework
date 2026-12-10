"""Matched decision histories, history alignment and recovery profiles.

Spec: docs/design/specs/2026-11-15-wm-dataset-v2-design.md, "History alignment and recovery profiles", and in
"Amendment 2026-11-17" the part "History alignment and profiles" and amendments (c) (entry status, history splits)
and (d) (pending commands and tick length in the alignment); amendment (i) adds `margin_robust_complete` to an entry
and `history_s` to a profile; amendment (k) (v3) replaces the measured hidden-parameter test for `teammate_rcx`.

`teammate_rcx`: the history of a run is (case, the delivered `scene.history_id`, the values of the observable keys
that split that id) (`assign_rcx_histories`); its world is the delivered `scene.hidden_world`; its decision point is
the history's (`assign_decision_steps`). What stays measured is the alignment: every member run with a sequence is
compared with the history reference over the pre-decision window (`rcx_alignments`). One entry is one policy
(`policy_family` plus equal `theta_p`) with one margin per world. `teammate_search` and `fred_scenariorunner`: one
profile per scene, worlds are the runs' `world`, entries keyed by `policy_name`, alignment `unverified`. Superseded
runs belong to no profile; runs that are not `valid` are members but give no margin; a run that ended before the
decision point (check `ended_before_decision`) keeps its history_id but stays out of the profile.
"""
import json
import math

import numpy as np

from . import schema, splits

TOL = {"speed": 0.3, "position": 0.5, "action": 0.05}
BAND = 0.03
RCX = "teammate_rcx"
SEEDS_ROLE = "seeds"  # scan result 5: repeats (Kent: shifted starts) are compared but do not set the status
ENDED = "ended_before_decision"
# tolerance of each quantity history_diff reports; visibility and the tick length must be equal
QUANTITY_TOL = {"speed": TOL["speed"], "ego_t": TOL["position"], "rel_s": TOL["position"], "rel_t": TOL["position"],
                "rel_vs": TOL["speed"], "rel_vt": TOL["speed"], "visibility": 0.0, "action": TOL["action"],
                "pending_commands": TOL["action"], "dt": 0.0}
_EGO = {"speed": 0, "ego_t": 4}  # sequences.EGO columns
_ACTORS = {"rel_s": 0, "rel_t": 1, "rel_vs": 2, "rel_vt": 3}  # sequences.FEATURES columns
DT_DECIMALS = 4  # a tick length is compared to 0.1 ms (rcx._steps rounds dt_s the same way)
KEY_DECIMALS = 9  # theta_s and theta_p values are compared rounded to this many decimals


# ---- history comparison ----

def _max_abs(a, b):
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def tick_length(seq):
    """The median tick length of a sequence or window in seconds, rounded to DT_DECIMALS; None below two ticks."""
    t = np.asarray(seq["t"], dtype=np.float64)
    return round(float(np.median(np.diff(t))), DT_DECIMALS) if len(t) > 1 else None


def pending_step(run):
    """The tick whose decisions record holds the pending commands of the decision history (spec amendment (f)):
    `decision_step - 1`, the last tick of `[:decision_step]` (the record at `decision_step` already holds the
    policy's first response). None when `decision_step` is None or 0 (an empty history has no pending record)."""
    step = run.get("decision_step")
    return None if step is None or step <= 0 else int(step) - 1


def _no_nan(arrays, what):
    for name, a in arrays:
        if np.isnan(np.asarray(a, dtype=np.float64)).any():
            raise ValueError(f"{what}: {name} holds a NaN in the compared window")


def _pending_diff(pending_a, pending_b):
    """{"pending_commands", "pending_count_differs"}: the largest difference over the commands both runs have (the
    first min(P_a, P_b), None when that is 0) and whether the counts differ."""
    pa, pb = np.asarray(pending_a, dtype=np.float64), np.asarray(pending_b, dtype=np.float64)
    _no_nan((("pending_a", pa), ("pending_b", pb)), "pending commands")
    m = min(len(pa), len(pb))
    return {"pending_commands": _max_abs(pa[:m], pb[:m]) if m else None, "pending_count_differs": len(pa) != len(pb)}


def _actor(win, name, sl, n):
    vis, feats = win["actors"].get(name, (None, None))
    if vis is None:
        return np.zeros(n), np.zeros((n, 7))
    return np.asarray(vis[sl], dtype=np.float64), np.asarray(feats[sl], dtype=np.float64)


def history_diff(win_a, win_b, pending_a=None, pending_b=None):
    """The largest absolute difference per quantity between two runs' pre-decision windows (`sequences.window`:
    t, ego, action and per actor name its visibility and features), over the common window that ends at each run's
    decision step: `speed`, `ego_t`, `rel_s`, `rel_t`, `rel_vs`, `rel_vt` and `visibility` (actors compared per
    source actor name; an actor a window lacks is never visible there), `action` (all four channels); `dt`, the
    difference of the tick lengths, when both are known; `window_ticks`; and, when both pending arrays are given,
    `pending_commands` and `pending_count_differs`. A NaN in the compared window raises ValueError."""
    la, lb = len(win_a["t"]), len(win_b["t"])
    n = min(la, lb)
    wa, wb = slice(la - n, la), slice(lb - n, lb)
    _no_nan(((k, win_a[k][wa]) for k in ("t", "ego", "action")), "window a")
    _no_nan(((k, win_b[k][wb]) for k in ("t", "ego", "action")), "window b")
    out = {q: _max_abs(win_a["ego"][wa, i], win_b["ego"][wb, i]) for q, i in _EGO.items()}
    out.update({q: 0.0 for q in _ACTORS})
    out["visibility"] = 0.0
    for name in sorted(set(win_a["actors"]) | set(win_b["actors"])):
        va, fa = _actor(win_a, name, wa, n)
        vb, fb = _actor(win_b, name, wb, n)
        out["visibility"] = max(out["visibility"], _max_abs(va, vb))
        for q, i in _ACTORS.items():
            out[q] = max(out[q], _max_abs(fa[:, i], fb[:, i]))
    out["action"] = _max_abs(win_a["action"][wa], win_b["action"][wb])
    dt_a, dt_b = tick_length(win_a), tick_length(win_b)
    if dt_a is not None and dt_b is not None:
        out["dt"] = round(abs(dt_a - dt_b), DT_DECIMALS)
    if pending_a is not None and pending_b is not None:
        out.update(_pending_diff(pending_a, pending_b))
    out["window_ticks"] = n
    return out


def within_tol(diff):
    """True when the window holds at least one tick, the pending counts are equal, and every reported quantity is
    within its tolerance (QUANTITY_TOL; a quantity reported as None is not compared). An empty window is not
    agreement."""
    if diff.get("window_ticks") == 0 or diff.get("pending_count_differs"):
        return False
    return all(v is None or v <= QUANTITY_TOL[q] for q, v in diff.items() if q in QUANTITY_TOL)


def _merge_max(acc, diff):
    """Merge the quantities of `diff` (QUANTITY_TOL keys) into `acc` by maximum; None stays only while nothing else
    is known for that quantity."""
    for q, v in diff.items():
        if q not in QUANTITY_TOL:
            continue
        if v is None:
            acc.setdefault(q, None)
        else:
            acc[q] = v if acc.get(q) is None else max(acc[q], v)
    return acc


# ---- keys and names ----

def _round(v):
    return round(float(v), KEY_DECIMALS) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def _canon(values, keys=None):
    """A stable text key of a dict of numbers (values rounded to KEY_DECIMALS, keys sorted)."""
    keys = sorted(values) if keys is None else sorted(keys)
    return json.dumps({k: _round(values.get(k)) for k in keys}, sort_keys=True)


def _fmt(v):
    if v is None:
        return "null"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        s = repr(float(_round(v)))
        return s[:-2] if s.endswith(".0") else s
    return str(v)


def world_name(theta_s, hidden_keys):
    """`"<key>=<value>;..."` over the hidden keys in sorted order (a value printed by repr(float) without a trailing
    `.0`), or `"default"` when there is no hidden key."""
    if not hidden_keys:
        return "default"
    return ";".join(f"{k}={_fmt(theta_s.get(k))}" for k in sorted(hidden_keys))


def _sorted_values(values):
    """Distinct values sorted: null first, then numbers, then any other value by its JSON text."""
    def key(v):
        if v is None:
            return (0, 0.0, "")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return (1, float(v), "")
        return (2, 0.0, json.dumps(v, sort_keys=True))
    return sorted({_value_key(v): v for v in values}.values(), key=key)


# ---- teammate_rcx histories and decision points (spec amendment (k), scan results 2 to 4) ----

SEED_KEY = "seed"  # a repeat's seed never splits a history (scan result 2)


def _live_valid(r):
    return r["source"] == RCX and not r["superseded"] and r["label"] != "INVALID"


def _value_key(v):
    return json.dumps(_round(v), sort_keys=True)


def _split_keys(members):
    """The scenario_params keys that split one source history id: not `seed`, not in any member's hidden_settings,
    and taking more than one value (a missing key counts as null) among `members` (its current valid runs)."""
    keys = sorted({k for r in members for k in r["theta_s"]})
    hidden = {k for r in members for k in (r.get("hidden_settings") or [])}
    return [k for k in keys if k != SEED_KEY and k not in hidden
            and len({_value_key(r["theta_s"].get(k)) for r in members}) > 1]


def _history_name(case, source_id, theta_s, keys):
    base = f"{RCX}:{case}:{source_id}"
    if not keys:
        return base
    return base + ":" + ";".join(f"{k}={_fmt(theta_s.get(k))}" for k in keys)


def assign_rcx_histories(runs):
    """Set `history_id` on every current teammate_rcx run (scan result 2): (case, `source_history_id`, V), V being
    the values of the keys that split the source id (`_split_keys` over its current valid runs); None on a superseded
    run. Returns {case: {"split_keys": {key: number of source ids it splits}}}."""
    groups = {}
    for r in runs:
        if r["source"] != RCX:
            continue
        if r["superseded"]:
            r["history_id"] = None
            continue
        sid = r.get("source_history_id") or f"scene:{r['scenario']}"
        groups.setdefault((r["case"], sid), []).append(r)
    out = {}
    for (case, sid), members in sorted(groups.items()):
        keys = _split_keys([r for r in members if _live_valid(r)])
        split = out.setdefault(case, {"split_keys": {}})["split_keys"]
        for k in keys:
            split[k] = split.get(k, 0) + 1
        for r in members:
            r["history_id"] = _history_name(case, sid, r["theta_s"], keys)
    return {case: {"split_keys": dict(sorted(v["split_keys"].items()))} for case, v in sorted(out.items())}


def history_param_summary(runs):
    """{case: {"hidden_settings": [the distinct declared sets], "varies_within_history": [keys with more than one
    value inside at least one history], "undeclared_varying": [those that are neither declared hidden by a run of
    that history nor `seed`]}} over the current valid teammate_rcx runs (spec amendment (k))."""
    by_hist, sets = {}, {}
    for r in runs:
        if _live_valid(r) and r.get("history_id"):
            by_hist.setdefault((r["case"], r["history_id"]), []).append(r)
            sets.setdefault(r["case"], set()).add(tuple(r.get("hidden_settings") or []))
    out = {case: {"hidden_settings": [list(s) for s in sorted(v)], "varies_within_history": set(),
                  "undeclared_varying": set()} for case, v in sets.items()}
    for (case, _), members in by_hist.items():
        hidden = {k for r in members for k in (r.get("hidden_settings") or [])}
        for k in {k for r in members for k in r["theta_s"]}:
            if len({_value_key(r["theta_s"].get(k)) for r in members}) > 1:
                out[case]["varies_within_history"].add(k)
                if k not in hidden and k != SEED_KEY:
                    out[case]["undeclared_varying"].add(k)
    return {case: {k: (sorted(v) if isinstance(v, set) else v) for k, v in d.items()} for case, d in sorted(out.items())}


def assign_decision_steps(runs, steps):
    """Scan result 3 and spec amendment (m): per history, the decision step of every run with tables (`steps`:
    {run_id: rcx.steps(...)}) is the smallest `cue_step` or `act_step` among them (a policy that leaves the
    pre-decision phases before any cue has already decided); when no run has either, the first tick with
    sim_time >= 0 (the smallest `preroll_step`) for Kent's engine and None for Victor's. Sets `cue_step`,
    `decision_step` and `decision_step_source` on those runs: `cue` (its own cue tick), `act` (its own first policy
    tick, before any cue), `history` (another member's), `preroll_end` or None."""
    by_hist = {}
    for r in runs:
        if r["run_id"] in steps:
            by_hist.setdefault(r["history_id"], []).append(r)
    for members in by_hist.values():
        cues = [steps[r["run_id"]][k] for r in members for k in ("cue_step", "act_step")
                if steps[r["run_id"]].get(k) is not None]
        pre = [steps[r["run_id"]]["preroll_step"] for r in members if steps[r["run_id"]]["preroll_step"] is not None]
        kent = all(r.get("engine") == "kent" for r in members)
        for r in members:
            own = steps[r["run_id"]]["cue_step"]
            r["cue_step"] = own
            if cues:
                r["decision_step"] = min(cues)
                acts = steps[r["run_id"]].get("act_step") == min(cues)
                r["decision_step_source"] = "cue" if own == min(cues) else ("act" if acts else "history")
            elif kent and pre:
                r["decision_step"], r["decision_step_source"] = min(pre), "preroll_end"
            else:
                r["decision_step"], r["decision_step_source"] = None, None


WORLD_QUANTITIES = ("rel_s", "rel_t", "rel_vs", "rel_vt", "visibility")  # what a hidden world can show (amendment (m))


def _same_world_view(diff):
    """True when two pre-decision windows show the same world: the actor quantities are within tolerance over a
    window of at least one tick."""
    return within_tol({q: v for q, v in diff.items() if q in WORLD_QUANTITIES or q == "window_ticks"})


OBS_SUFFIX = "#obs"  # spec amendment (l): `<history_id>#obs<k>` is group k of a history split by what was observed


def split_observed_worlds(runs, windows):
    """Spec amendment (l): a hidden world that the pre-decision window tells apart is not a compatible world. Per
    history of `runs` (one case in the build), each world's representative is its first run (run_id order) that is
    in a profile, valid, not role seeds and has a window; worlds in sorted order join the first group whose first
    world's representative theirs matches in what the world shows (`_same_world_view`: the actors' rel_s, rel_t,
    rel_vs, rel_vt and visibility within tolerance; ego state and actions belong to the policy and are not
    compared, spec amendment (m)), else start a group; a world without a representative stays in the first group. A history with more than one group is
    split: every run of a world of group k gets `history_id` `<old>#obs<k>`. Decision steps are not recomputed.

    Returns (groups, summary): {new history_id: (k, old history_id)} and {"histories_split", "histories_after_split",
    "settings": {hidden setting: number of split histories where its values differ between two groups}}."""
    by_hist = {}
    for r in sorted(runs, key=lambda r: r["run_id"]):
        if r["source"] == RCX and r.get("history_id"):
            by_hist.setdefault(r["history_id"], []).append(r)
    groups_out, summary = {}, {"histories_split": 0, "histories_after_split": 0, "settings": {}}
    for hid, members in sorted(by_hist.items()):
        reps = {}
        for r in members:
            if (r["world"] not in reps and r["run_id"] in windows and in_profile(r)
                    and r.get("role") != SEEDS_ROLE and r.get("validity") == "valid"):
                reps[r["world"]] = r
        groups, loose = [], []  # [(representative of the group's first world, [worlds])]
        for w in sorted({r["world"] for r in members}):
            rep_run = reps.get(w)
            if rep_run is None:
                loose.append(w)
                continue
            for first, worlds in groups:
                if _same_world_view(history_diff(windows[first["run_id"]], windows[rep_run["run_id"]])):
                    worlds.append(w)
                    break
            else:
                groups.append((rep_run, [w]))
        if len(groups) < 2:
            continue
        groups[0][1].extend(loose)
        group_of = {w: k for k, (_, worlds) in enumerate(groups) for w in worlds}
        for r in members:
            r["history_id"] = f"{hid}{OBS_SUFFIX}{group_of[r['world']]}"
        for k in range(len(groups)):
            groups_out[f"{hid}{OBS_SUFFIX}{k}"] = (k, hid)
        summary["histories_split"] += 1
        summary["histories_after_split"] += len(groups)
        for key in sorted({k for r in members for k in (r.get("hidden_settings") or [])}):
            values = [{_value_key(reps[w]["theta_s"].get(key)) for w in worlds if w in reps} for _, worlds in groups]
            if any(a != b for a in values for b in values):
                summary["settings"][key] = summary["settings"].get(key, 0) + 1
    summary["settings"] = dict(sorted(summary["settings"].items()))
    return groups_out, summary


# ---- entry status (amendment (c)) ----

def entry_status(margins_by_world, worlds):
    """(status, margin_robust, worlds_missing) of one policy. `margins_by_world` maps a world to the numeric margins
    of its valid runs. A world's value is its smallest margin; it is inconclusive when it has none or its repeats
    disagree in sign (>= 0 against < 0). `refuted` when a conclusive value is below -BAND; else `supported` when every
    world of `worlds` is conclusive and the smallest value is at least +BAND; else `unresolved`. margin_robust is the
    smallest conclusive value (None when there is none); worlds_missing lists the inconclusive worlds in order."""
    values, missing = {}, []
    for w in worlds:
        ms = list(margins_by_world.get(w) or [])
        if ms and (all(m >= 0 for m in ms) or all(m < 0 for m in ms)):
            values[w] = min(ms)
        else:
            missing.append(w)
    robust = min(values.values()) if values else None
    if robust is not None and robust < -BAND:
        return "refuted", robust, missing
    if robust is not None and not missing and robust >= BAND:
        return "supported", robust, missing
    return "unresolved", robust, missing


def _recoverable(statuses):
    if "supported" in statuses:
        return True
    if statuses and all(s == "refuted" for s in statuses):
        return False
    return None


def _is_margin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ---- profiles ----

def _entries(members, worlds, world_of, policy_key):
    groups = {}
    for r in members:  # members are in run_id order, so an entry's first run gives its name and descriptor
        groups.setdefault(policy_key(r), []).append(r)
    entries = []
    for rs in groups.values():
        by_world = {w: [] for w in worlds}
        for r in rs:
            if r.get("validity") == "valid" and _is_margin(r.get("margin_signed")):
                by_world[world_of(r)].append(float(r["margin_signed"]))
        status, robust, missing = entry_status(by_world, worlds)
        entry = {
            "policy_name": rs[0]["policy_name"], "policy_family": rs[0]["policy_family"],
            "policy_descriptor": rs[0].get("policy_descriptor"),
            "margins_by_world": {w: (None if w in missing else min(ms)) for w, ms in by_world.items()},
            "margin_robust": robust, "status": status, "run_ids": [r["run_id"] for r in rs],
            "n_repeats": max((len(ms) for ms in by_world.values()), default=0), "worlds_missing": missing,
            # spec amendment (i): when a world is missing, margin_robust is only an upper bound
            "margin_robust_complete": not missing,
        }
        entries.append({k: entry[k] for k in schema.ENTRY_FIELDS})
    return entries


_UNVERIFIED = {"status": "unverified", "max_abs_diff": {}, "n_runs_compared": 0, "n_runs_with_pending": 0,
               "window_ticks": None, "pending_count_differs": None, "repeats_max_abs_diff": None}


def in_profile(run):
    """A current run that a profile lists: not superseded and not ended before the decision point."""
    return not run["superseded"] and ENDED not in (run.get("checks") or [])


def _alignment(members, windows, pending):
    """(alignment, history_ref, decision_time_s) of one teammate_rcx history. Every member run with a window is
    compared with the history reference (`history_ref`: the first such run in run_id order that is not role seeds
    and not `invalid`, else the first that is not seeds, else the first); a run whose window against it is 0 ticks
    is not compared. The status comes from the runs that are not seeds: `unverified` when fewer than two are
    comparable, else `aligned` when every comparison is within tolerance, else `misaligned`; the seeds runs' largest
    differences go to `repeats_max_abs_diff` (scan result 5). Pending commands are compared with the pending
    reference: the reference run's record, or when it has none the first comparable run (run_id order) that has one.
    `window_ticks` is the shortest window compared; `pending_count_differs` is null when no pending pair was
    compared; `n_runs_with_pending` counts the member runs with a pending record."""
    pending = pending or {}
    with_win = [r for r in members if r["run_id"] in windows]
    n_pending = sum(1 for r in members if pending.get(r["run_id"]) is not None)
    if not with_win:
        return dict(_UNVERIFIED, n_runs_with_pending=n_pending), None, None
    base = [r for r in with_win if r.get("role") != SEEDS_ROLE] or with_win
    ref = next((r for r in base if r.get("validity") != "invalid"), base[0])
    compared = [(r, history_diff(windows[ref["run_id"]], windows[r["run_id"]])) for r in with_win if r is not ref]
    compared = [(r, d) for r, d in compared if d["window_ticks"] > 0]
    comparable = [ref] + [r for r, _ in compared]
    pref = next((r for r in comparable if pending.get(r["run_id"]) is not None), None)
    worst, worst_rep, ok, window, count_differs, n_base = {}, {}, True, None, None, 1
    for r, d in compared:
        if pref is not None and r is not pref and pending.get(r["run_id"]) is not None:
            d.update(_pending_diff(pending[pref["run_id"]], pending[r["run_id"]]))
        if r.get("role") == SEEDS_ROLE and ref.get("role") != SEEDS_ROLE:
            _merge_max(worst_rep, d)
            continue
        n_base += 1
        if "pending_count_differs" in d:
            count_differs = bool(count_differs) or d["pending_count_differs"]
        _merge_max(worst, d)
        ok = ok and within_tol(d)
        window = d["window_ticks"] if window is None else min(window, d["window_ticks"])
    dt = ref.get("dt_s")
    t_decision = round(ref["decision_step"] * dt, 6) if _is_margin(dt) and ref.get("decision_step") is not None \
        else None
    if n_base < 2:
        alignment = dict(_UNVERIFIED, n_runs_compared=n_base, n_runs_with_pending=n_pending)
    else:
        alignment = {"status": "aligned" if ok else "misaligned", "max_abs_diff": worst, "n_runs_compared": n_base,
                     "n_runs_with_pending": n_pending, "window_ticks": window,
                     "pending_count_differs": count_differs, "repeats_max_abs_diff": None}
    alignment["repeats_max_abs_diff"] = worst_rep or None
    return alignment, ref["run_id"], t_decision


def rcx_alignments(runs, windows, pending=None):
    """{history_id: (alignment, history_ref, decision_time_s)} for the teammate_rcx histories of `runs` (one case at
    a time in the build, so that the windows of a case are freed before the next). `windows` maps a run_id to its
    pre-decision window (`sequences.window`), `pending` to its pending commands (`rcx.read_pending`)."""
    by_hist = {}
    for r in sorted(runs, key=lambda r: r["run_id"]):
        if r["source"] == RCX and r.get("history_id") and in_profile(r):
            by_hist.setdefault(r["history_id"], []).append(r)
    return {h: _alignment(members, windows, pending) for h, members in by_hist.items()}


def _profile(history_id, members, worlds, world_of, policy_key, hidden_keys=(), aligned=None, observed=None):
    first = members[0]
    group, split_from = observed if observed is not None else (None, None)
    entries = _entries(members, worlds, world_of, policy_key)
    alignment, ref, t_decision = aligned if aligned is not None else (dict(_UNVERIFIED), None, None)
    statuses = [e["status"] for e in entries]
    scene_ids = sorted({r["scene_id"] for r in members})
    ref_run = next((r for r in members if r["run_id"] == ref), None) if ref else None
    row = {
        "history_id": history_id, "source": first["source"], "case": first["case"], "scene_id": scene_ids[0],
        "scene_ids": scene_ids,
        "hidden_params": {k: _sorted_values(_round(r["theta_s"].get(k)) for r in members) for k in hidden_keys},
        "base_scenario": first.get("base_scenario"), "worlds_compatible": list(worlds), "decision_time_s": t_decision,
        "alignment": alignment, "history_ref": ref, "entries": entries,
        "n_supported": statuses.count("supported"), "n_refuted": statuses.count("refuted"),
        "n_unresolved": statuses.count("unresolved"), "recoverable_in_library": _recoverable(statuses),
        "split": first.get("split"), "split_strict": first.get("split_strict"),
        "history_s": ref_run.get("history_s") if ref_run else None,
        "source_history_id": first.get("source_history_id"), "observed_group": group, "split_from": split_from,
    }
    for r in members:
        r["history_id"] = history_id
    return {k: row[k] for k in schema.PROFILE_FIELDS}


def _rcx_policy(r):
    return r["policy_family"], _canon(r["theta_p"])


def build_profiles(runs, alignments=None, observed=None):
    """Profile rows (schema.PROFILE_FIELDS) for every history of `runs`, sorted by (source, case, history_id).
    teammate_rcx: one per `history_id` (set by `assign_rcx_histories`) over the runs `in_profile`; worlds are the
    runs' `world`; `hidden_params` holds the members' declared hidden settings with their values; `alignments` is
    `rcx_alignments(...)` and `observed` the groups of `split_observed_worlds(...)` (both merged over the cases). Other sources: one per scene, `history_id` set on every member run
    (None on a superseded run)."""
    rows = []
    alignments, observed = alignments or {}, observed or {}
    for r in runs:
        if r["superseded"]:
            r["history_id"] = None
    hists = {}
    for r in sorted(runs, key=lambda r: r["run_id"]):
        if r["source"] == RCX and r.get("history_id") and in_profile(r):
            hists.setdefault(r["history_id"], []).append(r)
    for history_id, members in sorted(hists.items()):
        worlds = sorted({r["world"] for r in members})
        hidden = sorted({k for r in members for k in (r.get("hidden_settings") or []) if k in r["theta_s"]})
        rows.append(_profile(history_id, members, worlds, lambda r: r["world"], _rcx_policy, hidden,
                             alignments.get(history_id), observed.get(history_id)))
    scenes = {}
    for r in sorted(runs, key=lambda r: r["run_id"]):
        if r["source"] != RCX and not r["superseded"]:
            scenes.setdefault(r["scene_id"], []).append(r)
    for scene_id, members in scenes.items():
        worlds = sorted({r["world"] for r in members})
        rows.append(_profile(f"{scene_id}:h", members, worlds, lambda r: r["world"], lambda r: r["policy_name"]))
    return sorted(rows, key=lambda p: (p["source"], p["case"], p["history_id"]))


def assign_history_splits(runs, profiles):
    """Spec amendments (c) and (m): every `teammate_rcx` run with a history_id gets
    `split_group = "<CASE>:<source_history_id>"` (its history_id when it has no source id) and `split` by the v1
    pattern over those groups (per source and case, groups sorted by sha1; spec amendment (h)); each profile of that
    source takes its runs' split. So every history cut from one delivered id (look-alike variants, `#obs` groups) is
    in one split. Other runs and profiles are left as they are."""
    members = [r for r in runs if r["source"] == RCX and r.get("history_id")]
    for r in members:
        r["split_group"] = f"{r['case']}:{r.get('source_history_id') or r['history_id']}"
    splits.assign_splits(members)
    split_of = {r["history_id"]: r["split"] for r in members}
    for p in profiles:
        if p["source"] == RCX and p["history_id"] in split_of:
            p["split"] = split_of[p["history_id"]]
