"""Re-check a written dataset folder. Prints one problem per line; exit code 1 when there is any.

python -m wmdata.validate data/wm_dataset_v3
"""
import json
import math
import os
import sys

import numpy as np

from . import io as wio
from . import labels, margins, profiles, rcx, schema, sequences
from .build import counts

FILES = (wio.RUNS_FILE, "scenes.jsonl", "profiles.jsonl", "feature_spec.json", "telemetry_meta.json", "manifest.json",
         "views.json")
TEAMMATE_SOURCES = ("teammate_search", "teammate_rcx")
SEQUENCE_ARRAYS = tuple(sorted(sequences.SEQUENCE_ARRAYS))


def _read_lines(path, problems):
    """Rows of a JSON-lines file; a NaN / Infinity token is reported (the stdlib parser would accept it)."""
    name = os.path.basename(path)
    rows = []
    with wio.open_text(path) as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            found = []
            rows.append(json.loads(line, parse_constant=lambda tok: found.append(tok)))
            for tok in found:
                problems.append(f"{name} line {i}: contains {tok}")
    return rows


def _read_json(path, problems):
    found = []
    with open(path, encoding="utf-8") as f:
        obj = json.load(f, parse_constant=lambda tok: found.append(tok))
    problems += [f"{os.path.basename(path)}: contains {tok}" for tok in found]
    return obj


def _check_rows(runs, scenes, problems):
    for r in runs:
        problems += [f"{r.get('run_id')}: {p}" for p in schema.check_run(r)]
    for s in scenes:
        problems += [f"{s.get('scene_id')}: {p}" for p in schema.check_scene(s)]
    for what, rows, key in (("run_id", runs, "run_id"), ("scene_id", scenes, "scene_id")):
        seen = set()
        for row in rows:
            if row.get(key) in seen:
                problems.append(f"duplicate {what} {row.get(key)}")
            seen.add(row.get(key))


def _check_scenes(runs, scenes, problems):
    scene_ids = {s["scene_id"] for s in scenes}
    for r in runs:
        if r["scene_id"] not in scene_ids:
            problems.append(f"{r['run_id']}: scene_id {r['scene_id']} has no scene row")
    fresh = {s["scene_id"]: s for s in labels.scene_rows(runs, {s["scene_id"]: s["label_notes"] for s in scenes})}
    for s in scenes:
        want = fresh.get(s["scene_id"])
        if want is None:
            problems.append(f"scene {s['scene_id']}: no run belongs to it")
            continue
        for field, value in want.items():
            if field != "evidence_class" and s.get(field) != value:
                problems.append(f"scene {s['scene_id']}: {field} is {s.get(field)!r}, recomputed {value!r}")
    split_of = {}
    for r in runs:
        split_of.setdefault((r["source"], r["split_group"]), set()).add(r["split"])
    for (source, group), found in sorted(split_of.items()):
        if len(found) > 1:
            problems.append(f"{source} split_group {group} has runs in more than one split: {sorted(found)}")


def _check_telemetry(out_dir, runs, problems):
    """The v1 telemetry files (fred_scenariorunner, teammate_search): every file a run points to exists with its key,
    channel lengths equal n_steps and t never decreases; no orphan file or key. A teammate_rcx run points to none
    (spec amendment (k): no audit arrays)."""
    with_tel = {r["run_id"]: r for r in runs if r["has_telemetry"] and r["telemetry_file"]}
    files = {r["telemetry_file"] for r in with_tel.values()}
    tel_dir = os.path.join(out_dir, "telemetry")
    on_disk = {f"telemetry/{n}" for n in os.listdir(tel_dir)} if os.path.isdir(tel_dir) else set()
    for name in sorted(on_disk - files):
        problems.append(f"{name}: no run points to this file")
    for r in runs:
        if not r["has_telemetry"] and (r["telemetry_file"] or r["telemetry_key"]):
            problems.append(f"{r['run_id']}: has_telemetry is false but telemetry_file / telemetry_key is set")
        if r["source"] == rcx.SOURCE and r["telemetry_file"]:
            problems.append(f"{r['run_id']}: a teammate_rcx run points to a telemetry file (v3 writes none)")
    for name in sorted(files):
        runs_here = {rid: r for rid, r in with_tel.items() if r["telemetry_file"] == name}
        if name not in on_disk:
            problems += [f"{rid}: telemetry file {name} is missing" for rid in sorted(runs_here)]
            continue
        with np.load(os.path.join(out_dir, name)) as z:
            keys = {}
            for k in z.files:
                prefix, _, channel = k.rpartition("/")
                keys.setdefault(prefix, []).append(channel)
            for prefix in sorted(set(keys) - {r["telemetry_key"] for r in runs_here.values()}):
                problems.append(f"{name}: telemetry key {prefix} has no run")
            for rid, r in sorted(runs_here.items()):
                channels = keys.get(r["telemetry_key"])
                if not channels:
                    problems.append(f"{rid}: has_telemetry but no telemetry arrays under {r['telemetry_key']}")
                    continue
                lengths = {len(z[f"{r['telemetry_key']}/{c}"]) for c in channels}
                if lengths != {r["n_steps"]}:
                    problems.append(f"{rid}: telemetry lengths {sorted(lengths)}, n_steps {r['n_steps']}")
                if "t" not in channels:
                    problems.append(f"{rid}: telemetry has no t channel")
                elif np.any(np.diff(z[f"{r['telemetry_key']}/t"]) < 0):
                    problems.append(f"{rid}: telemetry t decreases")


def _check_sequences(out_dir, runs, spec, problems):
    """Every has_sequence run's arrays exist in its sharded file with the shapes of amendment (k) (N_case from
    feature_spec.json policy_obs_columns), hold no NaN or infinity, are 0 under an invisible slot, and its
    decision_step is a tick of the sequence; no orphan file or key; no file holds more than RUNS_PER_FILE runs; every
    array name in the sequence files is in feature_spec.json."""
    named = set(spec.get("arrays", {}))
    with_seq = [r for r in runs if r["has_sequence"]]
    for r in runs:
        if not r["has_sequence"] and (r["sequence_file"] or r["sequence_key"]):
            problems.append(f"{r['run_id']}: has_sequence is false but sequence_file / sequence_key is set")
        if r["has_sequence"] and r["source"] != sequences.SEQUENCE_SOURCE:
            problems.append(f"{r['run_id']}: has_sequence but its source {r['source']} has no sequences")
    files = {r["sequence_file"] for r in with_seq}
    seq_dir = os.path.join(out_dir, "sequences")
    on_disk = {f"sequences/{n}" for n in os.listdir(seq_dir)} if os.path.isdir(seq_dir) else set()
    for name in sorted(on_disk - files):
        problems.append(f"{name}: no run points to this file")
    for name in sorted(files):
        here = {r["sequence_key"]: r for r in with_seq if r["sequence_file"] == name}
        if name not in on_disk:
            problems += [f"{r['run_id']}: sequence file {name} is missing" for r in here.values()]
            continue
        with np.load(os.path.join(out_dir, name)) as z:
            keys = {}
            for k in z.files:
                prefix, _, array = k.rpartition("/")
                keys.setdefault(prefix, set()).add(array)
            for array in sorted({a for arrays in keys.values() for a in arrays} - named):
                problems.append(f"{name}: array {array} is not named in feature_spec.json")
            for prefix in sorted(set(keys) - set(here)):
                problems.append(f"{name}: sequence key {prefix} has no run")
            if len(keys) > sequences.RUNS_PER_FILE:
                problems.append(f"{name}: holds {len(keys)} runs, more than {sequences.RUNS_PER_FILE}")
            for key, r in sorted(here.items()):
                _check_one_sequence(z, key, keys.get(key, set()), r, spec, problems)


def _check_one_sequence(z, key, arrays, r, spec, problems):
    rid = r["run_id"]
    if sorted(arrays) != list(SEQUENCE_ARRAYS):
        problems.append(f"{rid}: sequence arrays {sorted(arrays)}, expected {list(SEQUENCE_ARRAYS)}")
        return
    a = {n: z[f"{key}/{n}"] for n in SEQUENCE_ARRAYS}
    cols = (spec.get("policy_obs_columns") or {}).get(r["case"])
    if cols is None:
        problems.append(f"{rid}: feature_spec.json has no policy_obs_columns for {r['case']}")
        return
    n, k = len(a["t"]), sequences.K_FREE
    want = {"t": (n,), "ego": (n, len(sequences.EGO)), "action": (n, len(sequences.ACTION)), "valid": (n,),
            "actors_free": (n, k, len(sequences.FEATURES)), "actor_free_visible": (n, k), "actor_free_new": (n, k),
            "policy_obs": (n, len(cols)), "policy_obs_valid": (n, len(cols))}
    bad = [f"{name} {a[name].shape} (expected {shape})" for name, shape in want.items() if a[name].shape != shape]
    if bad:
        problems.append(f"{rid}: sequence shapes: {'; '.join(bad)}")
        return
    if a["policy_obs_valid"].dtype != np.uint8:
        problems.append(f"{rid}: policy_obs_valid is {a['policy_obs_valid'].dtype}, expected uint8")
    if n != r["n_steps"]:
        problems.append(f"{rid}: sequence has {n} ticks, n_steps {r['n_steps']}")
    for name, arr in a.items():
        if not np.all(np.isfinite(arr.astype(np.float64))):
            problems.append(f"{rid}: sequence {name} holds NaN or infinity")
    if np.any(a["policy_obs"][a["policy_obs_valid"] == 0] != 0):
        problems.append(f"{rid}: policy_obs holds a value where policy_obs_valid is 0")
    _check_free_slots(a, r, problems)
    ds = r["decision_step"]
    if ds is not None and not 0 <= ds < n:
        problems.append(f"{rid}: decision_step {ds} is outside its sequence of {n} ticks")


def _check_free_slots(a, r, problems):
    """Spec amendment (i): actors_free is 0 where actor_free_visible is 0; no actor is in two slots at one tick and
    no slot holds two tracks at once (from `actor_free_tracks`); actor_free_new is 1 exactly at the first tick of
    each track; a slot is visible only inside one of its tracks. Amendment (j): an actor is left out
    (`actor_free_excluded`) only at a tick where every slot is visible. (Amendment (k): the files hold no named
    arrays, so the cell-by-cell comparison with the seen_* columns runs at build time.)"""
    rid, n = r["run_id"], len(a["t"])
    if np.any(a["actors_free"][a["actor_free_visible"] == 0] != 0):
        problems.append(f"{rid}: actors_free holds a value where the slot is not visible")
    tracks = r.get("actor_free_tracks")
    if not isinstance(tracks, list) or not isinstance(r.get("actor_free_excluded"), list):
        problems.append(f"{rid}: has a sequence but actor_free_tracks or actor_free_excluded is not a list")
        return
    try:
        spans = [(t["actor"], int(t["slot"]), int(t["first_tick"]), int(t["last_tick"])) for t in tracks]
    except (KeyError, TypeError, ValueError):
        problems.append(f"{rid}: actor_free_tracks entries need slot, actor, first_tick and last_tick")
        return
    if any(not 0 <= s < sequences.K_FREE or not 0 <= f <= last < n for _, s, f, last in spans):
        problems.append(f"{rid}: actor_free_tracks has a slot or tick out of range")
        return
    by_actor, by_slot = {}, {}
    for actor, s, f, last in spans:
        by_actor.setdefault(actor, []).append((f, last, s))
        by_slot.setdefault(s, []).append((f, last, actor))
    for actor, xs in sorted(by_actor.items()):
        xs.sort()
        if any(b[0] <= x[1] for x, b in zip(xs, xs[1:])):
            problems.append(f"{rid}: actor {actor} is in two slots at one tick (actor_free_tracks)")
    for s, xs in sorted(by_slot.items()):
        xs.sort()
        if any(b[0] <= x[1] for x, b in zip(xs, xs[1:])):
            problems.append(f"{rid}: slot {s} holds two tracks at one tick (actor_free_tracks)")
    new = np.zeros((n, sequences.K_FREE), dtype=np.uint8)
    inside = np.zeros((n, sequences.K_FREE), dtype=bool)
    for _, s, f, last in spans:
        new[f, s] = 1
        inside[f:last + 1, s] = True
    crowded = {int(t) for t in np.flatnonzero(np.asarray(a["actor_free_visible"]).astype(bool).sum(1)
                                              >= sequences.K_FREE)}
    late = [x for x in r["actor_free_excluded"] if not isinstance(x, dict) or x.get("first_tick") not in crowded]
    if late:
        problems.append(f"{rid}: actor_free_excluded lists {len(late)} actor(s) left out at a tick with at most "
                        f"{sequences.K_FREE} actors visible (amendment (j): a held slot gives way)")
    if not np.array_equal(a["actor_free_new"], new):
        problems.append(f"{rid}: actor_free_new is not 1 exactly at the first tick of each track")
    if np.any((a["actor_free_visible"] != 0) & ~inside):
        problems.append(f"{rid}: actor_free_visible is 1 outside every track of its slot")


def _world_of(run, hidden_keys):
    return run["world"]  # teammate_rcx: the delivered hidden_world (spec amendment (k))


def _is_margin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_history_ids(runs, profile_rows, problems):
    """Every history_id on a run names a profile that lists the run, and every listed run carries that id; a
    superseded run has none, every other run has one; a run that ended before the decision point carries its
    history's id but no profile lists it."""
    hist = {p["history_id"] for p in profile_rows}
    listed = {}
    for p in profile_rows:
        for rid in (rid for e in p["entries"] for rid in e["run_ids"]):
            if rid in listed:
                problems.append(f"{rid}: listed in more than one profile entry")
            listed[rid] = p["history_id"]
    run_ids = set()
    for r in runs:
        rid, h = r["run_id"], r["history_id"]
        run_ids.add(rid)
        ended = profiles.ENDED in (r.get("checks") or [])
        if h is not None and h not in hist and not ended:
            problems.append(f"{rid}: history_id {h} has no profile")
        elif ended:
            if rid in listed:
                problems.append(f"{rid}: ended before the decision point but profile {listed[rid]} lists it")
        elif listed.get(rid) != h:
            problems.append(f"{rid}: history_id {h} but profiles list it under {listed.get(rid)}")
        if r["superseded"] != (h is None):
            problems.append(f"{rid}: superseded {r['superseded']} with history_id {h}")
    for rid in sorted(set(listed) - run_ids):
        problems.append(f"profile {listed[rid]}: lists unknown run {rid}")


def _check_history_scenes(p, members, spec, problems):
    """Spec amendment (k): the runs of one teammate_rcx history are equal in every theta_s key that none of them
    declares hidden and that is not `seed`; feature_spec.json hidden_params lists no undeclared varying key."""
    hidden = {k for r in members for k in (r.get("hidden_settings") or [])}
    for k in sorted({k for r in members for k in r["theta_s"]} - hidden - {profiles.SEED_KEY}):
        values = {json.dumps(profiles._round(r["theta_s"].get(k)), sort_keys=True) for r in members}
        if len(values) > 1:
            problems.append(f"teammate_rcx history {p['history_id']}: its runs differ in {k}, which no run declares "
                            f"hidden ({sorted(values)})")


def _check_profiles(runs, profile_rows, problems, spec=None):
    """Profile rows pass check_profile; history ids agree; entry status, margin_robust, worlds_missing and
    margins_by_world equal a fresh computation over the member runs' margins; every entry's policy_descriptor equals
    its member runs'; a profile's split_strict equals its runs'; no profile is `mismatched`; a teammate_rcx history
    has one split, its profile's, and its scenes are equal in every key that is not hidden_at_decision."""
    seen = set()
    for p in profile_rows:
        problems += [f"profile {p.get('history_id')}: {x}" for x in schema.check_profile(p)]
        if p.get("history_id") in seen:
            problems.append(f"duplicate history_id {p.get('history_id')}")
        seen.add(p.get("history_id"))
    if any(schema.check_profile(p) for p in profile_rows):
        return  # the checks below assume well-formed rows
    _check_history_ids(runs, profile_rows, problems)
    by_id = {r["run_id"]: r for r in runs}
    for p in profile_rows:
        hidden_keys, worlds = sorted(p["hidden_params"]), p["worlds_compatible"]
        for i, e in enumerate(p["entries"]):
            by_world = {w: [] for w in worlds}
            for r in (by_id[rid] for rid in e["run_ids"] if rid in by_id):
                w = _world_of(r, hidden_keys)
                if w not in by_world:
                    problems.append(f"profile {p['history_id']}: run {r['run_id']} is in world {w}, not a "
                                    f"compatible world")
                elif r["validity"] == "valid" and _is_margin(r["margin_signed"]):
                    by_world[w].append(float(r["margin_signed"]))
            status, robust, missing = profiles.entry_status(by_world, worlds)
            by_world_want = {w: (None if w in missing else min(ms)) for w, ms in by_world.items()}
            for field, want in (("status", status), ("margin_robust", robust), ("worlds_missing", missing),
                                ("margins_by_world", by_world_want)):
                if e[field] != want:
                    problems.append(f"profile {p['history_id']} entry {i} ({e['policy_name']}): {field} is "
                                    f"{e[field]!r}, recomputed {want!r}")
            if e["margin_robust_complete"] is not (e["worlds_missing"] == []):
                problems.append(f"profile {p['history_id']} entry {i} ({e['policy_name']}): margin_robust_complete "
                                f"is {e['margin_robust_complete']!r}, but worlds_missing is {e['worlds_missing']!r}")
            for rid in e["run_ids"]:
                if rid in by_id and by_id[rid]["policy_descriptor"] != e["policy_descriptor"]:
                    problems.append(f"profile {p['history_id']} entry {i} ({e['policy_name']}): policy_descriptor "
                                    f"differs from its run {rid}")
        members = [by_id[rid] for e in p["entries"] for rid in e["run_ids"] if rid in by_id]
        ref = by_id.get(p["history_ref"]) if p["history_ref"] else None
        if p["history_s"] != (ref["history_s"] if ref else None):
            problems.append(f"profile {p['history_id']}: history_s {p['history_s']!r}, its history_ref run has "
                            f"{ref['history_s'] if ref else None!r}")
        strict = {r["split_strict"] for r in members}
        if strict and strict != {p["split_strict"]}:
            problems.append(f"profile {p['history_id']}: split_strict {p['split_strict']}, its runs {sorted(strict)}")
        if p["source"] == profiles.RCX:
            _check_history_scenes(p, members, spec or {}, problems)
            ref_run = by_id.get(p["history_ref"]) if p["history_ref"] else None
            if ref_run is not None and ref_run["run_id"] not in {r["run_id"] for r in members}:
                problems.append(f"profile {p['history_id']}: history_ref {p['history_ref']} is not a member")
            want_group = f"{p['case']}:{p['source_history_id'] or p['history_id']}"
            groups = {r["split_group"] for r in members}
            if groups and groups != {want_group}:
                problems.append(f"profile {p['history_id']}: its runs' split_group {sorted(groups)} is not "
                                f"{want_group!r} (spec amendment (m): splits are by delivered history id)")
            if (p["observed_group"] is None) != (p["split_from"] is None):
                problems.append(f"profile {p['history_id']}: observed_group {p['observed_group']!r} and split_from "
                                f"{p['split_from']!r} must both be null or both be set")
            if profiles.OBS_SUFFIX in p["history_id"]:
                want = p["history_id"].rsplit(profiles.OBS_SUFFIX, 1)
                if p["split_from"] != want[0] or str(p["observed_group"]) != want[1]:
                    problems.append(f"profile {p['history_id']}: split_from {p['split_from']!r} / observed_group "
                                    f"{p['observed_group']!r} do not match its id")
            elif p["split_from"] is not None:
                problems.append(f"profile {p['history_id']}: split_from is set on a history id without "
                                f"{profiles.OBS_SUFFIX}")
            sources = {r.get("source_history_id") for r in members}
            if sources and sources != {p["source_history_id"]}:
                problems.append(f"profile {p['history_id']}: source_history_id {p['source_history_id']!r}, its runs "
                                f"{sorted(map(str, sources))}")
            found = {by_id[rid]["split"] for e in p["entries"] for rid in e["run_ids"] if rid in by_id}
            if len(found) > 1:
                problems.append(f"teammate_rcx history {p['history_id']} has runs in more than one split: "
                                f"{sorted(found)}")
            elif found and p["split"] not in found:
                problems.append(f"profile {p['history_id']}: split {p['split']}, its runs {sorted(found)}")


def _clipped_below_floor(cm):
    """The run's margin was clipped to -1.0 from a measured value below -1 (`_unclipped_min`)."""
    v = (cm.get("_unclipped_min") or {}).get("value")
    return _is_margin(v) and v < -margins.MARGIN_CLIP


def _check_v2_runs(runs, problems):
    """One split_strict per base_scenario; margin_signed within [-1, 1]; on every valid run with a margin, its sign
    against the label (PASS >= 0, FAIL < 0); amendment (e), teammate sources: margin_signed -1.0 with terminal_ok
    false only on a run without a contact entry (unless the measured margin was clipped from below -1), and
    terminal_ok false without a contact entry gives -1.0 (an evaluated end condition failed); no teammate_search run
    of a case that teammate_rcx holds in the default set."""
    strict = {}
    for r in runs:
        strict.setdefault((r["source"], str(r["base_scenario"])), set()).add(str(r["split_strict"]))
    for (source, base), found in sorted(strict.items()):
        if len(found) > 1:
            problems.append(f"{source} base_scenario {base} has runs in more than one split_strict: {sorted(found)}")
    for r in runs:
        m = r["margin_signed"]
        if not _is_margin(m):
            continue
        if abs(m) > margins.MARGIN_CLIP:
            problems.append(f"{r['run_id']}: margin_signed {m!r} is outside [-1, 1]")
        if r["validity"] == "valid" and ((r["label"] == "PASS" and m < 0) or (r["label"] == "FAIL" and m >= 0)):
            problems.append(f"{r['run_id']}: valid {r['label']} run with margin_signed {m!r} (PASS needs >= 0, "
                            f"FAIL needs < 0)")
    for r in runs:
        if r["source"] not in TEAMMATE_SOURCES:
            continue
        cm, m, ok = r["constraint_margins"], r["margin_signed"], r["terminal_ok"]
        contact = margins.ENDED_AT_CONTACT in cm
        # a measured margin clipped to the floor (`_unclipped_min` below -1) is -1.0 too, and legitimate
        if m == margins.FAILED_END_MARGIN and ok is False and contact and not _clipped_below_floor(cm):
            problems.append(f"{r['run_id']}: margin_signed -1.0 with terminal_ok false on a run that ended at a "
                            f"contact (amendment (e): it keeps its measured margin)")
        if ok is False and not contact and m != margins.FAILED_END_MARGIN:
            problems.append(f"{r['run_id']}: terminal_ok false without a contact but margin_signed {m!r}, not -1.0")
    rcx_cases = {r["case"] for r in runs if r["source"] == rcx.SOURCE}
    for r in runs:
        if r["source"] == rcx.OLD_SOURCE and r["case"] in rcx_cases and (r["in_default_set"] or not r["superseded"]):
            problems.append(f"{r['run_id']}: case {r['case']} is held by teammate_rcx but this run is not superseded")


def _failed_end(r):
    """margin -1 from a failed yes/no end condition: terminal_ok false, no contact, a yes/no condition that is false."""
    return (r["margin_signed"] == margins.FAILED_END_MARGIN and r.get("terminal_ok") is False and not r.get("contact")
            and any(margins.is_yes_no(c) and c.get("value") is False
                    for k, c in r["constraint_margins"].items() if not k.startswith("_")))


def _check_v21_runs(runs, problems):
    """Spec amendment (i): `limiting_constraint` is null when margin_signed is null and on every fred_scenariorunner
    run; otherwise it names a constraint_margins key (not a "_" marker) whose margin, clipped, equals margin_signed,
    or a failed yes/no condition when margin_signed is -1.0. `history_s` is decision_step x dt_s on a run with a
    sequence and `short_history` equals history_s < MIN_HISTORY_S; both are null, and so are the actor_free run
    fields, on a run without a sequence."""
    for r in runs:
        rid, lc, m = r["run_id"], r["limiting_constraint"], r["margin_signed"]
        if m is None or r["source"] in margins.NO_LIMITING_SOURCES:
            if lc is not None:
                problems.append(f"{rid}: limiting_constraint {lc!r} but it must be null here (margin_signed "
                                f"{m!r}, source {r['source']})")
        elif not isinstance(lc, str) or lc.startswith("_") or lc not in r["constraint_margins"]:
            problems.append(f"{rid}: limiting_constraint {lc!r} is not a constraint of constraint_margins")
        else:
            c = r["constraint_margins"][lc]
            if margins.is_yes_no(c):
                if c.get("value") or m != margins.FAILED_END_MARGIN:
                    problems.append(f"{rid}: limiting_constraint {lc} is a yes/no condition that held or "
                                    f"margin_signed {m!r} is not {margins.FAILED_END_MARGIN}")
            elif _failed_end(r):
                problems.append(f"{rid}: limiting_constraint {lc} is numeric, but the run failed an evaluated end "
                                f"condition, which must be named (amendment (i))")
            elif not _is_margin(c.get("margin")) or abs(
                    min(max(c["margin"], -margins.MARGIN_CLIP), margins.MARGIN_CLIP) - m) > 1e-9:
                problems.append(f"{rid}: limiting_constraint {lc} has margin {c.get('margin')!r}, margin_signed "
                                f"is {m!r}")
        h = r["history_s"]
        if r["has_sequence"]:
            want, _ = sequences.history_seconds(r["decision_step"], r["dt_s"])
            if (h is None) != (want is None) or (h is not None and abs(h - want) > 1e-6):
                problems.append(f"{rid}: history_s {h!r}, decision_step x dt_s gives {want!r}")
            if r["short_history"] != (None if h is None else h < sequences.MIN_HISTORY_S):
                problems.append(f"{rid}: short_history {r['short_history']!r} with history_s {h!r} (the limit is "
                                f"{sequences.MIN_HISTORY_S} s)")
        else:
            set_fields = [k for k in ("history_s", "short_history", "actor_free_tracks", "actor_free_excluded")
                          if r[k] is not None]
            if set_fields:
                problems.append(f"{rid}: has no sequence but {', '.join(set_fields)} is set")


def _check_v3_runs(runs, spec, views, problems):
    """Spec amendment (k): on every teammate_rcx run with a constraint block, the label is PASS exactly when every
    constraint passed and the margin's sign agrees with the label; feature_spec.json hidden_params has no
    undeclared varying key; every views.json run_id is a run that lists the view in derived_cases, and every run's
    derived_cases names views that list it."""
    for r in runs:
        if r["source"] != rcx.SOURCE or r["label"] == "INVALID":
            continue
        entries = {k: c for k, c in r["constraint_margins"].items() if not k.startswith("_")}
        if entries and (r["label"] == "PASS") != all(margins.rcx_passed(c) for c in entries.values()):
            problems.append(f"{r['run_id']}: label {r['label']} disagrees with its constraint block")
        m = r["margin_signed"]
        if _is_margin(m) and (m >= 0) != (r["label"] == "PASS"):
            problems.append(f"{r['run_id']}: {r['label']} run with margin_signed {m!r}")
    for case, h in sorted((spec.get("hidden_params") or {}).items()):
        if isinstance(h, dict) and h.get("undeclared_varying"):
            problems.append(f"feature_spec.json hidden_params {case}: keys vary inside a history without being "
                            f"declared hidden: {h['undeclared_varying']}")
    by_id = {r["run_id"]: r for r in runs}
    for case, view in sorted((views or {}).items()):
        for rid in view.get("run_ids") or []:
            if rid not in by_id:
                problems.append(f"views.json {case}: run {rid} does not exist")
            elif case not in (by_id[rid].get("derived_cases") or []):
                problems.append(f"views.json {case}: run {rid} does not list {case} in derived_cases")
    for r in runs:
        for case in r.get("derived_cases") or []:
            if r["run_id"] not in ((views or {}).get(case) or {}).get("run_ids", []):
                problems.append(f"{r['run_id']}: derived_cases names {case}, whose view does not list it")


def validate(out_dir):
    """The list of problems found in a written dataset folder; empty when it is clean."""
    out_dir = str(out_dir)
    missing = [n for n in FILES if not os.path.isfile(os.path.join(out_dir, n))]
    if missing:
        return [f"missing file {n}" for n in missing]
    problems = []
    runs = _read_lines(os.path.join(out_dir, wio.RUNS_FILE), problems)
    scenes = _read_lines(os.path.join(out_dir, "scenes.jsonl"), problems)
    _check_rows(runs, scenes, problems)
    if any(schema.check_run(r) for r in runs) or any(schema.check_scene(s) for s in scenes):
        return problems  # the checks below assume well-formed rows
    profile_rows = _read_lines(os.path.join(out_dir, "profiles.jsonl"), problems)
    spec, meta, manifest, views = (_read_json(os.path.join(out_dir, n), problems)
                                   for n in ("feature_spec.json", "telemetry_meta.json", "manifest.json", "views.json"))
    _check_scenes(runs, scenes, problems)
    _check_telemetry(out_dir, runs, problems)
    _check_sequences(out_dir, runs, spec, problems)
    _check_profiles(runs, profile_rows, problems, spec)
    _check_v2_runs(runs, problems)
    _check_v21_runs(runs, problems)
    _check_v3_runs(runs, spec, views, problems)
    expected = counts(runs, scenes, profile_rows)
    for key, value in expected.items():
        if manifest.get("counts", {}).get(key) != value:
            problems.append(f"manifest.json: counts.{key} does not match the files")
    return problems


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m wmdata.validate <dataset folder>", file=sys.stderr)
        return 2
    problems = validate(args[0])
    for p in problems:
        print(p)
    if not problems:
        print(f"{args[0]}: no problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
