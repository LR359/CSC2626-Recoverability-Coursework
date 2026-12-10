"""Adapter for the `teammate_rcx` source: the 20-RC hand-off in one run format (`schema: "rcx-run-1"`).

Spec: docs/design/specs/2026-11-15-wm-dataset-v2-design.md, "Amendment 2026-11-22 (k)" and its scan results.
Raw layout: <root>/summary/carla_runs.csv (one row per run; `evidence_dir` is relative to the parent of <root>) and the
run folders <root>/<rc>/carla/<batch>/runs/<run>/ and <root>/<rc>/carla/<batch>/repeats/runs/<run>/ with
{summary.json, ego_observable.csv.gz, ground_truth.csv.gz, decisions.jsonl.gz}. The readers open the gzipped file, or
the plain file when only that exists. Videos, ground_truth.csv and .pkl files are never read.
`load` reads the index and every summary.json; `steps` streams three columns of one ego_observable table;
`read_run` reads one run's ego_observable table; `read_pending` reads the pending commands of one decisions record.
Nothing keeps the tables of several runs in memory.
"""
import csv
import gzip
import json
import os
import re

import numpy as np

from . import checks, margins
from .io import clean_json
from .schema import RUN_LABELS, make_run
from .teammate import TEXT_COLUMNS, _is_num, _numbers

SOURCE = "teammate_rcx"
OLD_SOURCE = "teammate_search"
INDEX = "summary/carla_runs.csv"
EGO_FILE = "ego_observable.csv"
TRUTH_FILE = "ground_truth.csv"
DECISIONS_FILE = "decisions.jsonl"
PENDING_CHANNELS = ("throttle", "brake", "steer", "hand_brake")  # the order of sequences.ACTION
FLAGS = {"True": 1.0, "False": 0.0}
FRAME_COLUMN = "frame"  # kept as int64: Kent's frame numbers (55,027,803) do not fit a float32
ENGINES = {"victor-v1": "victor", "kent-v1": "kent"}  # pass_rule_id -> engine
DERIVED_CASES = ("rc02", "rc17", "rc20")  # views over other cases' runs: <root>/<rc>/members.json
REPEATS = "/repeats"  # a batch's repeat runs live in <batch>/repeats/runs/ (index batch "<batch>/repeats")

_CASE_RE = re.compile(r"^rc\d\d$")


def table_path(root, run, name):
    """The path of one per-tick file of a run (`name` without .gz): the gzipped file, else the plain one, else None."""
    base = os.path.join(root, (run.get("provenance") or {}).get("run_dir") or "", name)
    for path in (base + ".gz", base):
        if os.path.isfile(path):
            return path
    return None


def open_text(path):
    """A text handle on a plain or gzipped file."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", newline="", encoding="utf-8")
    return open(path, newline="", encoding="utf-8")


def engine_of(pass_rule_id):
    """`victor` or `kent` from a run's pass_rule_id; another rule stops the build."""
    if pass_rule_id not in ENGINES:
        raise ValueError(f"teammate_rcx: unknown pass_rule_id {pass_rule_id!r} (known: {sorted(ENGINES)})")
    return ENGINES[pass_rule_id]


def world_of(hidden_world):
    """The run's world from `scene.hidden_world`: `default` when null, the text as delivered, or for a dict
    `"<key>=<value>;..."` over its sorted keys (a number printed by repr(float) without a trailing `.0`). Victor's
    engine writes the dict as JSON text; it is parsed first, so `{"d": 12}` and `{"d": 12.0}` are one world (spec
    amendment (m))."""
    if hidden_world is None:
        return "default"
    if isinstance(hidden_world, str) and hidden_world.lstrip().startswith("{"):
        try:
            parsed = json.loads(hidden_world)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            hidden_world = parsed
    if isinstance(hidden_world, dict):
        return ";".join(f"{k}={_fmt(hidden_world[k])}" for k in sorted(hidden_world))
    return str(hidden_world)


def _fmt(v):
    if _is_num(v):
        s = repr(float(round(float(v), 9)))
        return s[:-2] if s.endswith(".0") else s
    return json.dumps(v, sort_keys=True) if not isinstance(v, str) else v


def _index_rows(root):
    with open(os.path.join(root, INDEX), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _summary_dirs(root):
    """Every folder under <root>/<rc>/carla/ that holds a summary.json, relative to root with "/"."""
    out = set()
    for rc in sorted(d for d in os.listdir(root) if _CASE_RE.match(d)):
        carla = os.path.join(root, rc, "carla")
        for dirpath, _, files in os.walk(carla):
            if "summary.json" in files:
                out.add(os.path.relpath(dirpath, root).replace(os.sep, "/"))
    return out


def _flag(v):
    return {"True": True, "False": False}.get(v)


def _scenario_name(batch, summary, folder):
    """`<batch>/<variation_id>`; a repeat batch (`<batch>/repeats`) names its base batch, so a repeat shares its base
    run's scene."""
    base = batch[:-len(REPEATS)] if batch.endswith(REPEATS) else batch
    return f"{base}/{(summary or {}).get('variation_id') or folder}"


def _run_row(i, row, run_dir, summary):
    case = row["case"].upper()
    batch = row["batch"]
    folder = run_dir.rsplit("/", 1)[-1]
    s = summary or {}
    label = s.get("label", row.get("label"))
    if label not in RUN_LABELS:
        raise ValueError(f"teammate_rcx {run_dir}: label {label!r} is not one of {RUN_LABELS}")
    pass_rule = s.get("pass_rule_id") or row.get("pass_rule_id")
    engine = engine_of(pass_rule)
    scene = s.get("scene") or {}
    policy = s.get("policy") or {}
    family = f"{policy.get('name') or 'unknown'}:{s.get('family') or row.get('family')}"
    kind = s.get("candidate_kind") or row.get("kind")
    theta_p = {k: v for k, v in (s.get("policy_params") or {}).items() if _is_num(v)}
    scenario = s.get("scenario") or {}
    # the flattened summary.metrics and the policy's fixed numeric parameters (`policy.<key>`); the full scenario is
    # in the delivery (theta_s holds scenario_params)
    metrics = _numbers(s.get("metrics"))
    metrics.update({f"policy.{k}": v for k, v in (policy.get("params") or {}).items()
                    if _is_num(v) and k not in theta_p})
    cm, margin = margins.rcx_constraint_margins(s.get("constraints"), label)
    scenario_name = _scenario_name(batch, s, folder)
    fields = dict(
        run_id=f"{SOURCE}:{case}:{batch}:{folder}", source=SOURCE, case=case,
        scene_id=f"{SOURCE}:{case}:{scenario_name}", scenario=scenario_name,
        theta_s=clean_json(dict(s.get("scenario_params") or {})), world=world_of(scene.get("hidden_world")),
        town=scenario.get("map") or scenario.get("town"),
        policy_family=family, policy_name=f"{family}:{kind}", policy_kind=kind, theta_p=clean_json(theta_p),
        label=label, fail_reason=None if label == "PASS" else s.get("reason", row.get("reason")),
        contact=margins.rcx_contact(cm), min_clearance_m=margins.rcx_min_clearance(s.get("constraints"), engine),
        metrics=clean_json(metrics), surrogate=clean_json(s.get("surrogate_prediction")),
        superseded=row.get("current") != "True", split_group=f"{case}:{scenario_name}",
        base_scenario=f"{SOURCE}:{case}",
        provenance={"raw_path": INDEX, "row_index": i, "code_version": policy.get("version"), "run_dir": run_dir,
                    "schema": s.get("schema"), "scene_seed": clean_json(s.get("scene_seed")),
                    "policy_source": clean_json(s.get("policy_source")),
                    "evidence_meta": clean_json(s.get("evidence_meta") or {})},
        constraint_margins=cm, margin_signed=margin,
        engine=engine, pass_rule_id=pass_rule, role=row.get("role") or None, batch=batch,
        source_history_id=scene.get("history_id") or row.get("history_id") or None,
        hidden_world=clean_json(scene.get("hidden_world")), hidden_settings=list(s.get("hidden_settings") or []),
        source_uid=scene.get("uid"), site=scene.get("site"), source_split=scene.get("split"),
        contact_detail=clean_json(s.get("contact_detail")),
        first_violated_constraint=clean_json(s.get("first_violated_constraint")), derived_cases=[],
        source_short_history=s.get("short_history") if summary is not None else _flag(row.get("short_history")),
    )
    run = make_run(**fields)
    run["terminal_ok"] = margins.terminal_ok(run, run["margin_signed"], run["constraint_margins"])
    run["checks"] = checks.run_checks(run, None)
    run["validity"] = checks.validity(run, run["checks"])
    return run


def load(root, cases=None):
    """Read the index and every summary.json under `root` (`cases`: optional case names, e.g. ["RC01"], to load only
    those).

    Returns (runs, report): one run row per index row, with label, margin_signed, constraint_margins, terminal_ok,
    contact, min_clearance_m and the checks that need no table (`checks.run_checks(run, None)`); without split, sequence fields and decision_step. report:
    {rows_read, no_summary, unindexed_summaries, labels: {case: {batch: {label: count}}}, kent_band_fails: {case: n}}.
    A row whose folder has no summary.json keeps a row from the index alone; neither it nor a summary.json no row
    names stops the build."""
    parent = os.path.dirname(os.path.normpath(root))
    want = {c.upper() for c in cases} if cases else None
    runs, named = [], set()
    report = {"rows_read": 0, "no_summary": 0, "unindexed_summaries": 0, "labels": {}, "kent_band_fails": {}}
    for i, row in enumerate(_index_rows(root)):
        run_dir = os.path.relpath(os.path.join(parent, row["evidence_dir"]), root).replace(os.sep, "/")
        named.add(run_dir)
        if want is not None and row["case"].upper() not in want:
            continue
        path = os.path.join(root, run_dir, "summary.json")
        summary = None
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                summary = json.load(f)
        else:
            report["no_summary"] += 1
        r = _run_row(i, row, run_dir, summary)
        if r["label"] == "FAIL" and r["engine"] == "kent" and margins.fails_only_in_band((summary or {}).get("constraints")):
            report["kent_band_fails"][r["case"]] = report["kent_band_fails"].get(r["case"], 0) + 1
        del summary
        report["rows_read"] += 1
        counts = report["labels"].setdefault(r["case"], {}).setdefault(r["batch"], {})
        counts[r["label"]] = counts.get(r["label"], 0) + 1
        runs.append(r)
    report["unindexed_summaries"] = len({d for d in _summary_dirs(root) if want is None or d[:4].upper() in want}
                                        - named)
    report["kent_band_fails"] = dict(sorted(report["kent_band_fails"].items()))
    return runs, report


# the phases an engine reports before a policy acts: Victor's `follow`, Kent's `prefix` (pre-roll) and
# `before_trigger` (armed, default driving); an empty cell is no phase (spec amendment (m))
TIME_COLUMN = "sim_time"
PRE_DECISION_PHASES = ("follow", "prefix", "before_trigger", "")


def steps(root, run):
    """{n_steps, dt_s, cue_step, act_step, preroll_step, header} of one run's ego_observable table, reading only
    `sim_time`, `t_since_cue` and `phase`: `cue_step` is the first tick with a `t_since_cue` value, `act_step` the
    first tick whose `phase` is not in PRE_DECISION_PHASES (None when there is none, or no `phase` column),
    `preroll_step` the first tick with
    `sim_time` >= 0 (the end of the pre-roll in Kent's engine); for a run that ended in the pre-roll, the tick at
    which its own clock would reach 0 (round(-sim_time[0] / dt_s), past its last tick); None when the clock never
    starts below 0 and never reaches 0. None without the table."""
    path = table_path(root, run, EGO_FILE)
    if path is None:
        return None
    with open_text(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        i_time, i_cue = header.index("sim_time"), header.index("t_since_cue")
        i_phase = header.index("phase") if "phase" in header else None
        times, cue, pre, act = [], None, None, None
        for n, row in enumerate(reader):
            t = float(row[i_time])
            times.append(t)
            if cue is None and row[i_cue] != "":
                cue = n
            if act is None and i_phase is not None and row[i_phase] not in PRE_DECISION_PHASES:
                act = n
            if pre is None and t >= 0:
                pre = n
    dt = float(round(float(np.median(np.diff(times))), 4)) if len(times) > 1 else None
    if pre is None and times and times[0] < 0 and dt:
        # the run ended in the pre-roll: the tick at which its own clock would reach 0
        pre = int(round(-times[0] / dt))
    return {"n_steps": len(times), "dt_s": dt, "cue_step": cue, "act_step": act, "preroll_step": pre,
            "header": header}


def _column(values):
    """float32 array of one raw column (empty cell -> NaN, True/False -> 1/0), or None when it holds text."""
    try:
        return np.array([float(v) if v != "" else np.nan for v in values], dtype=np.float32)
    except ValueError:
        if all(v in FLAGS or v == "" for v in values):
            return np.array([FLAGS.get(v, np.nan) for v in values], dtype=np.float32)
        return None


def _read_table(path):
    with open_text(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path} line {reader.line_num}: {len(row)} values, the header has {len(header)}")
            rows.append(row)
    cols = list(zip(*rows)) or [()] * len(header)
    return {name: list(col) for name, col in zip(header, cols)}


def read_run(root, run):
    """{"observed": {column: float32 (frame: int64)}, "phase": [str], "text": {column: [str]}} of one run's
    ego_observable table; None when the run has none. `phase` is the phase column; `text` holds any other column that does not parse as
    numbers."""
    path = table_path(root, run, EGO_FILE)
    if path is None:
        return None
    out = {"observed": {}, "phase": [], "text": {}}
    for name, values in _read_table(path).items():
        if name == "phase":
            out["phase"] = list(values)
            continue
        if name == FRAME_COLUMN:
            out["observed"][name] = np.array([int(v) for v in values], dtype=np.int64)
            continue
        if name == TIME_COLUMN:  # float64: Victor's CARLA clock reaches about 1,900 s (spec amendment (m))
            out["observed"][name] = np.array([float(v) for v in values], dtype=np.float64)
            continue
        arr = None if name in TEXT_COLUMNS else _column(values)
        if arr is not None:
            out["observed"][name] = arr
        else:
            out["text"][name] = list(values)
    return out


def read_pending(root, run, frame):
    """The pending commands of the decisions record whose `frame` is the largest one not after `frame` (spec amendment
    (k): Kent's engine writes a record every second tick): float32 [P, 4] in the order throttle, brake, steer,
    hand_brake (a missing hand_brake is 0; P may be 0). None when `frame` is None, the file is absent, no record is at
    or before that frame, or the record has no `pending_commands`. Reads the file only up to the first later record."""
    if frame is None:
        return None
    path = table_path(root, run, DECISIONS_FILE)
    if path is None:
        return None
    record = None
    with open_text(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if not _is_num(rec.get("frame")):
                continue
            if rec["frame"] > frame:
                break
            record = rec
    commands = (record or {}).get("pending_commands")
    if not isinstance(commands, list):
        return None
    values = [[float(c[k]) if _is_num(c.get(k)) or isinstance(c.get(k), bool) else
               (0.0 if k == "hand_brake" and c.get(k) is None else np.nan) for k in PENDING_CHANNELS]
              for c in commands]
    return np.array(values, dtype=np.float32).reshape(len(values), len(PENDING_CHANNELS))


def views(root, runs):
    """views.json content (spec amendment (k), scan result 9) and `derived_cases` on the member runs, in place.
    Per derived case (rc02, rc17, rc20, when its members.json exists): the file as delivered with every run entry
    (an object with a `dir`) replaced by our run_id, plus `run_ids` (every run named in the file, sorted). A `dir`
    that names no run of `runs` stays as its text and is listed under `unknown_dirs`."""
    by_dir = {}
    parent_rel = os.path.basename(os.path.normpath(root))
    for r in runs:
        if r["source"] == SOURCE:
            by_dir[f"{parent_rel}/{r['provenance']['run_dir']}"] = r
    out = {}
    for rc in DERIVED_CASES:
        path = os.path.join(root, rc, "members.json")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            content = json.load(f)
        found, unknown = set(), set()

        def swap(x):
            if isinstance(x, dict):
                if isinstance(x.get("dir"), str):
                    r = by_dir.get(x["dir"].rstrip("/"))
                    if r is None:
                        unknown.add(x["dir"])
                        return x["dir"]
                    found.add(r["run_id"])
                    return r["run_id"]
                return {k: swap(v) for k, v in x.items()}
            if isinstance(x, list):
                return [swap(v) for v in x]
            return x

        view = swap(content)
        view = dict(view) if isinstance(view, dict) else {"members": view}
        view["run_ids"] = sorted(found)
        view["unknown_dirs"] = sorted(unknown)
        # the delivery's views were written before the longer pre-roll batches: some members are superseded runs
        view["superseded_run_ids"] = sorted(r["run_id"] for r in runs if r["run_id"] in found and r["superseded"])
        out[rc.upper()] = view
        case = rc.upper()
        for r in runs:
            if r["run_id"] in found and case not in r["derived_cases"]:
                r["derived_cases"] = sorted(r["derived_cases"] + [case])
    return out


def supersede(runs):
    """Mark every `teammate_search` run of a case that `teammate_rcx` also holds as superseded (the source's README:
    a re-run in the new format replaces the old runs) and recompute its in_default_set. Returns how many runs this
    call newly marked."""
    cases = {r["case"] for r in runs if r["source"] == SOURCE}
    n = 0
    for r in runs:
        if r["source"] == OLD_SOURCE and r["case"] in cases:
            n += not r["superseded"]
            r["superseded"] = True
            r["in_default_set"] = False
    return n
