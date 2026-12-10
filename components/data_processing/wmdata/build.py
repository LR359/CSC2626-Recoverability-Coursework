"""Build the dataset folder from the raw sources (spec v1 "Files"; spec v2 "Output", "Amendment 2026-11-17" and
"Amendment 2026-11-22 (k)").

python -m wmdata.build --rcx-root R1 --fred-root R2 --out data/wm_dataset_v3 [--cases RC01,RC10]   (--teammate-root
for the old teammate_search layout stays available; any root may be left out, but not all)
"""
import argparse
import csv
import datetime
import json
import os
import shutil
import subprocess

from . import DATASET_VERSION, checks, descriptors, fred, labels, margins, profiles, rcx, sequences, splits, teammate
from . import io as wio

DATASET_ENTRIES = {"runs.jsonl", "runs.jsonl.gz", "scenes.jsonl", "profiles.jsonl", "telemetry", "sequences", "feature_spec.json",
                   "telemetry_meta.json", "manifest.json", "views.json"}
# channel -> (dtype, unit, meaning); spec "Telemetry channels"
CHANNELS = {
    "t": ("float32", "s", "time from the first tick"),
    "t_since_cue": ("float32", "s", "time since the cue; NaN before the cue"),
    "ego_s": ("float32", "m", "ego position along the road"),
    "ego_t": ("float32", "m", "ego lateral offset"),
    "ego_yaw_rel": ("float32", "rad", "ego yaw relative to the road"),
    "speed": ("float32", "m/s", "ego speed"),
    "a_req": ("float32", "m/s^2", "requested acceleration"),
    "throttle": ("float32", "unit range", "throttle command"),
    "brake": ("float32", "unit range", "brake command"),
    "steer": ("float32", "unit range", "steer command"),
    "accel_long": ("float32", "m/s^2", "measured longitudinal acceleration"),
    "accel_lat": ("float32", "m/s^2", "measured lateral acceleration"),
    "contact": ("uint8", "flag", "1 when the ego is in contact with another object"),
    "phase_id": ("int8", "index", "index into phase_vocab; -1 when the tick has no phase"),
    "gap_front": ("float32", "m", "gap to the object ahead; NaN when the case has none"),
    "gap_rear": ("float32", "m", "gap to the object behind; NaN when the case has none"),
}
SOURCE_NOTES = {
    teammate.SOURCE: "Every other numeric column of telemetry.csv is kept verbatim as x_<column>.",
    fred.SOURCE: ("Per-tick data only where the record holds traces[...]['ticks']. Other actors are x_<name>_dx, "
                  "x_<name>_dlat (m, relative to the ego) and x_<name>_v (m/s). gap_front / gap_rear are NaN; "
                  "contact, phase_id, a_req, accel_long, accel_lat and t_since_cue are absent."),
    rcx.SOURCE: ("No telemetry file (spec amendment (k): the audit arrays are not written for v3; the raw tables are "
                 "public in the delivery repository, and provenance.run_dir with manifest.inputs_commit locate them)."),
}


def code_version():
    """Git short SHA of HEAD, with "+dirty" when wmdata/ has uncommitted changes; None outside a git checkout."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=here, capture_output=True, text=True,
                               check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return sha + ("+dirty" if dirty else "")


def _bump(d, keys):
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = d.get(keys[-1], 0) + 1


def _sorted(d):
    return {k: _sorted(v) if isinstance(v, dict) else v for k, v in sorted(d.items())}


def counts(runs, scenes, profile_rows=()):
    """The manifest's counts; the validator recomputes them from the written files. The v2 counts are per source and
    case."""
    c = {"total_runs": len(runs), "total_scenes": len(scenes), "runs": {}, "scenes": {}, "runs_with_telemetry": {},
         "superseded_runs": {}, "default_set_runs": {}, "default_set_scenes": {},
         "splits": {"runs": {}, "default_set_runs": {}, "scenes": {}},
         "total_profiles": len(profile_rows), "validity": {}, "failed_checks": {}, "runs_with_sequence": {},
         "superseded_by_case": {}, "default_set_by_case": {}, "profiles_by_alignment": {}, "entries_by_status": {},
         "histories_by_recoverable": {}, "decision_step_sources": {}, "engines": {},
         "splits_by_case": {"runs": {}, "runs_strict": {}, "histories": {}, "histories_strict": {}}}
    for r in runs:
        src = r["source"]
        _bump(c["runs"], (src, r["case"], r["label"]))
        _bump(c["splits"]["runs"], (src, r["split"]))
        if r["has_telemetry"]:
            _bump(c["runs_with_telemetry"], (src, r["case"]))
        c["superseded_runs"][src] = c["superseded_runs"].get(src, 0) + r["superseded"]
        c["default_set_runs"][src] = c["default_set_runs"].get(src, 0) + r["in_default_set"]
        if r["in_default_set"]:
            _bump(c["splits"]["default_set_runs"], (src, r["split"]))
        key = (src, r["case"])
        _bump(c["validity"], key + (str(r.get("validity")),))
        for name in r.get("checks") or []:
            _bump(c["failed_checks"], key + (name,))
        if r.get("has_sequence"):
            _bump(c["runs_with_sequence"], key)
        if r["superseded"]:
            _bump(c["superseded_by_case"], key)
        if r["in_default_set"]:
            _bump(c["default_set_by_case"], key)
        _bump(c["splits_by_case"]["runs"], key + (r["split"],))
        _bump(c["splits_by_case"]["runs_strict"], key + (str(r.get("split_strict")),))
        if src == rcx.SOURCE:
            _bump(c["decision_step_sources"], key + (str(r.get("decision_step_source")),))
            _bump(c["engines"], key + (str(r.get("engine")),))
    for s in scenes:
        src = s["source"]
        _bump(c["scenes"], (src, s["case"], s["scene_label"]))
        _bump(c["splits"]["scenes"], (src, s["split"]))
        c["default_set_scenes"][src] = c["default_set_scenes"].get(src, 0) + s["in_default_set"]
    for p in profile_rows:
        key = (p["source"], p["case"])
        _bump(c["profiles_by_alignment"], key + (p["alignment"]["status"],))
        for e in p["entries"]:
            _bump(c["entries_by_status"], key + (e["status"],))
        _bump(c["histories_by_recoverable"], key + (json.dumps(p["recoverable_in_library"]),))
        _bump(c["splits_by_case"]["histories"], key + (p["split"],))
        _bump(c["splits_by_case"]["histories_strict"], key + (p["split_strict"],))
    return _sorted(c)


def telemetry_meta(phase_vocab):
    """telemetry_meta.json: the v1 channels (fred_scenariorunner and teammate_search telemetry files)."""
    return {
        "channels": {name: {"dtype": d, "unit": u, "meaning": m} for name, (d, u, m) in CHANNELS.items()},
        "extra_channels": "x_<name>: source-specific channels kept verbatim, float32",
        "phase_vocab": list(phase_vocab),
        "gap_columns": {teammate.SOURCE: {case: {"gap_front": f, "gap_rear": r}
                                          for case, (f, r) in sorted(teammate.GAP_COLUMNS.items())}},
        "source_notes": SOURCE_NOTES,
    }


def _reset(out_dir):
    """Start from an empty folder. Only a folder that holds nothing but dataset files is deleted."""
    if os.path.isdir(out_dir):
        foreign = sorted(set(os.listdir(out_dir)) - DATASET_ENTRIES)
        if foreign:
            raise ValueError(f"{out_dir} holds files that are not dataset files ({foreign}); not deleting it")
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)


def _root_name(path):
    """An input root by its folder name only (no absolute local path goes into the dataset); the raw paths in a run's
    `provenance` are relative to it. None when the root was not given."""
    return os.path.basename(os.path.normpath(path)) if path else None


def _require_runs(rows, source, root):
    """A given root that yields no run rows is an error (a fresh clone has the folder but not the raw files)."""
    if not rows:
        raise ValueError(f"{source} root {root} gave 0 run rows; are the raw result files there?")


def _label_old_sources(runs, telemetry):
    """margin_signed, constraint_margins, checks and validity of the teammate_search and fred_scenariorunner runs;
    terminal_ok of the teammate_search runs (a Fred run keeps the record's own, set by its adapter)."""
    flips = checks.repeat_sign_flips(runs)
    for r in runs:
        if r["source"] == teammate.SOURCE:
            ch = telemetry.get(r["run_id"])
            r["margin_signed"], r["constraint_margins"] = margins.teammate_margin(r, ch)
            r["terminal_ok"] = margins.terminal_ok(r, r["margin_signed"], r["constraint_margins"])
            r["checks"] = checks.run_checks(r, ch)
        elif r["source"] == fred.SOURCE:
            r["margin_signed"], r["constraint_margins"] = margins.fred_margin(r)
            r["checks"] = checks.run_checks(r, None, flips=flips)
        else:
            continue
        r["validity"] = checks.validity(r, r["checks"])


def _ego_header(root, run):
    path = rcx.table_path(root, run, rcx.EGO_FILE)
    with rcx.open_text(path) as f:
        return next(csv.reader(f))


def _write_chunk(out_dir, name, chunk):
    if chunk:
        wio.write_npz(out_dir, name, chunk)


def _rcx_pass(root, rcx_runs, out_dir):
    """One pass over the teammate_rcx runs, case by case in run_id order (spec amendment (k)). Only the current runs
    that are not INVALID are read. Per case: their step counts and cue ticks (`rcx.steps`), then the history decision
    steps (`profiles.assign_decision_steps`) and the case's policy_obs columns; then each run's ego_observable table
    once (`rcx.read_run`): checks and validity, and unless the run ended before the decision point its sequence
    (`sequences.from_rcx`, its role-free arrays checked cell by cell against its seen_* columns: a mismatch stops the
    build), `history_s` / `short_history`, its pre-decision window and its pending record (by frame). Sequences are
    written in files of at most RUNS_PER_FILE runs, one file's runs in memory at a time; the history alignment of a
    case is computed before the next case is read and its windows are freed. A NaN or missing input column leaves
    the run without a sequence and is listed in the returned errors.

    Before the alignment, the hidden worlds that a history's window tells apart are split into separate histories
    (`profiles.split_observed_worlds`, spec amendment (l)).

    Returns (obs_columns_by_case, alignments, sequence_errors, observed_groups, observed_by_case)."""
    obs_by_case, alignments, errors, observed, observed_by_case = {}, {}, {}, {}, {}
    by_case = {}
    for r in sorted(rcx_runs, key=lambda r: r["run_id"]):
        by_case.setdefault(r["case"], []).append(r)
    for case, rs in sorted(by_case.items()):
        live = [r for r in rs if not r["superseded"] and r["label"] != "INVALID"]
        steps = {}
        for r in live:
            st = rcx.steps(root, r)
            r["has_telemetry"] = st is not None
            if st is not None:
                steps[r["run_id"]] = st
                r["n_steps"], r["dt_s"] = st["n_steps"], st["dt_s"]
        profiles.assign_decision_steps(rs, steps)
        cols = sequences.policy_obs_columns([steps[r["run_id"]]["header"] for r in live if r["run_id"] in steps])
        obs_by_case[case] = cols
        del steps
        windows, pending, chunk, n_file = {}, {}, {}, 0
        name = f"sequences/{rcx.SOURCE}__{case}__{n_file:03d}.npz"
        for r in live:
            if not r["has_telemetry"]:
                continue
            tables = rcx.read_run(root, r)
            r["checks"] = checks.run_checks(r, tables)
            r["validity"] = checks.validity(r, r["checks"])
            if checks.ended_before_decision(r, r["n_steps"]):
                continue
            try:
                arrays, tracks, excluded, named = sequences.from_rcx(tables["observed"], cols, r["dt_s"])
            except ValueError as e:
                errors[r["run_id"]] = str(e)
                continue
            try:
                sequences.check_free_against_named(arrays, tracks, excluded, *named)
            except ValueError as e:
                raise ValueError(f"{r['run_id']}: {e}") from e
            chunk[r["run_id"]] = arrays
            r["has_sequence"], r["sequence_file"], r["sequence_key"] = True, name, r["run_id"]
            r["actor_free_tracks"], r["actor_free_excluded"] = tracks, excluded
            r["history_s"], r["short_history"] = sequences.history_seconds(r["decision_step"], r["dt_s"])
            if r["decision_step"] is not None:
                windows[r["run_id"]] = sequences.window(arrays, named, r["decision_step"])
                step = profiles.pending_step(r)
                frame = int(tables["observed"]["frame"][step]) if step is not None else None
                p = rcx.read_pending(root, r, frame)
                if p is not None:
                    pending[r["run_id"]] = p
            del tables, arrays, named
            if len(chunk) == sequences.RUNS_PER_FILE:
                _write_chunk(out_dir, name, chunk)
                chunk, n_file = {}, n_file + 1
                name = f"sequences/{rcx.SOURCE}__{case}__{n_file:03d}.npz"
        _write_chunk(out_dir, name, chunk)
        del chunk
        groups, observed_by_case[case] = profiles.split_observed_worlds(rs, windows)
        observed.update(groups)
        alignments.update(profiles.rcx_alignments(rs, windows, pending))
        del windows, pending
    return obs_by_case, alignments, errors, observed, observed_by_case


def inputs_commit(root):
    """The commit of the git checkout that holds `root` (the delivery clone), None outside a git checkout."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _hidden_params(split_keys, summary, observed_by_case=None):
    """feature_spec.json `hidden_params` (spec amendment (k), scan result 2): per case the declared hidden settings,
    the keys that split a source history id with the number of ids each splits, the keys that vary inside a history
    and, as a validator problem when not empty, those that vary without being declared hidden."""
    out = {}
    for case in sorted(set(split_keys) | set(summary)):
        s = summary.get(case, {})
        out[case] = {"hidden_settings": s.get("hidden_settings", []),
                     "split_keys": (split_keys.get(case) or {}).get("split_keys", {}),
                     "varies_within_history": s.get("varies_within_history", []),
                     "undeclared_varying": s.get("undeclared_varying", []),
                     # spec amendment (l): histories split because a hidden world was visible before the decision
                     "observable_before_decision": (observed_by_case or {}).get(case)
                     or {"histories_split": 0, "histories_after_split": 0, "settings": {}}}
    return out


def _keep_cases(rows, cases):
    return rows if not cases else [r for r in rows if r["case"] in cases]


def build(teammate_root, fred_root, out_dir, rcx_root=None, cases=None):
    """Load the given sources, label, split, build the recovery profiles and write `out_dir`. Returns the manifest.
    `cases` (e.g. ["RC01", "RC10"]) restricts every source to those cases.

    Order (spec v2, amendment (k)): adapters (teammate_rcx: margins, terminal_ok and the table-free checks from its
    summaries); views of the derived cases; supersession; scene splits; strict splits; descriptors; margins, checks
    and validity of the older sources; teammate_rcx histories; the teammate_rcx table pass (decision steps,
    sequences, pending records, alignment); the limiting constraint; profiles; history splits; scene rows (after the
    history splits, so a scene row carries its runs' final split)."""
    out_dir = str(out_dir)
    cases = {c.upper() for c in cases} if cases else None
    runs, telemetry, notes, evidence, reports = [], {}, {}, {}, {}
    phase_vocab = []
    if teammate_root:
        t_runs, t_tel, t_report = teammate.load(teammate_root)
        _require_runs(t_runs, teammate.SOURCE, teammate_root)
        t_runs = _keep_cases(t_runs, cases)
        runs += t_runs
        telemetry.update(t_tel)
        reports[teammate.SOURCE] = t_report
        phase_vocab = t_report["phase_vocab"]
    if fred_root:
        f_runs, f_tel, f_report, notes, evidence = fred.load(fred_root)
        _require_runs(f_runs, fred.SOURCE, fred_root)
        f_runs = _keep_cases(f_runs, cases)
        runs += f_runs
        telemetry.update(f_tel)
        reports[fred.SOURCE] = f_report
    rcx_runs, views = [], {}
    if rcx_root:
        rcx_runs, r_report = rcx.load(rcx_root, cases=sorted(cases) if cases else None)
        _require_runs(rcx_runs, rcx.SOURCE, rcx_root)
        views = rcx.views(rcx_root, rcx_runs)
        runs += rcx_runs
        reports[rcx.SOURCE] = r_report
    keep = {r["run_id"] for r in runs}
    telemetry = {k: v for k, v in telemetry.items() if k in keep}
    superseded_now = rcx.supersede(runs)
    if rcx_root:
        reports[rcx.SOURCE]["superseded_old_runs"] = superseded_now
    splits.assign_splits(runs)
    splits.assign_strict(runs)
    family_list, param_names = descriptors.families(runs), descriptors.family_param_names(runs)
    for r in runs:
        r["policy_descriptor"] = descriptors.describe(r, family_list, param_names)
    _label_old_sources(runs, telemetry)
    split_keys = profiles.assign_rcx_histories(rcx_runs)

    _reset(out_dir)  # the teammate_rcx pass writes its sequence files case by case
    obs_by_case, alignments, sequence_errors, observed, observed_by_case = (
        _rcx_pass(rcx_root, rcx_runs, out_dir) if rcx_root else ({}, {}, {}, {}, {}))
    for r in runs:  # spec amendment (h): no source keeps a terminal test on an INVALID run
        if r["label"] == "INVALID":
            r["terminal_ok"] = None
        r["limiting_constraint"] = margins.limiting_constraint(r)  # spec amendment (i)
    profile_rows = profiles.build_profiles(runs, alignments, observed)
    profiles.assign_history_splits(runs, profile_rows)
    del alignments
    scenes = labels.scene_rows(runs, notes)  # after the history splits: scene rows copy `split` from their runs
    for s in scenes:
        s["evidence_class"] = evidence.get(s["scene_id"])

    hidden = _hidden_params(split_keys, profiles.history_param_summary(rcx_runs), observed_by_case)
    spec = sequences.feature_spec(family_list, param_names, obs_by_case, margins.assumptions())
    spec["hidden_params"] = hidden
    manifest = {
        "dataset_version": DATASET_VERSION,
        "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_version": code_version(),
        "inputs": {teammate.SOURCE: _root_name(teammate_root), fred.SOURCE: _root_name(fred_root),
                   rcx.SOURCE: _root_name(rcx_root)},
        "inputs_commit": inputs_commit(rcx_root) if rcx_root else None,
        "inputs_note": "each input root by its folder name; the raw paths in a run's provenance are relative to it; "
                       "inputs_commit is the commit of the teammate_rcx delivery clone",
        "cases": sorted(cases) if cases else None,
        "counts": counts(runs, scenes, profile_rows),
        "hidden_params": hidden,
        "sequence_errors": dict(sorted(sequence_errors.items())),
        "reports": reports,
    }
    wio.write_dataset(out_dir, runs, scenes, telemetry, telemetry_meta(phase_vocab), manifest,
                      profiles=profile_rows, feature_spec=spec, views=views)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teammate-root")
    ap.add_argument("--fred-root")
    ap.add_argument("--rcx-root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", help="comma-separated case names (e.g. RC01,RC10): build only those cases")
    args = ap.parse_args(argv)
    if not (args.teammate_root or args.fred_root or args.rcx_root):
        ap.error("give at least one of --teammate-root, --fred-root and --rcx-root")
    cases = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
    manifest = build(args.teammate_root, args.fred_root, args.out, rcx_root=args.rcx_root, cases=cases)
    print(json.dumps({k: manifest[k] for k in ("dataset_version", "code_version", "inputs_commit", "counts")},
                     indent=2))


if __name__ == "__main__":
    main()
