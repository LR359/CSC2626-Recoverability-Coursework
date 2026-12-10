"""Adapter for the `teammate_search` source: policy-search results with CARLA runs.

Spec: docs/design/specs/2026-11-14-wm-dataset-design.md, "Rules for the teammate source" and "Telemetry channels".
Raw layout: <root>/<case>_carla*/results_shard*.jsonl and <root>/<case>_carla*/runs/<id>/{summary.json,telemetry.csv}.
"""
import csv
import glob
import json
import os
import re

import numpy as np

from .io import clean_json
from .schema import make_run

SOURCE = "teammate_search"
BENIGN = "__benign"
FIX_FOLDER = "rc09_carla_fix"
FIXED_FOLDER = "rc09_carla"
NO_OBJECT = 90.0  # the source writes 99.0 for "no such object"; anything at or above this is not a clearance
# (gap_front column, gap_rear column) per case; None means the case has no such object
GAP_COLUMNS = {"RC01": ("gap", None), "RC05": ("lead_gap", "rl_gap"), "RC09": ("front_gap", "rear_gap"),
               "RC13": ("ped_gap_s", None)}
# named channel -> source column (float32)
FLOAT_CHANNELS = {"t_since_cue": "t_since_cue", "ego_s": "ego_s", "ego_t": "ego_t", "ego_yaw_rel": "ego_yaw_rel",
                  "speed": "speed", "a_req": "a_req", "throttle": "throttle", "brake": "brake", "steer": "steer",
                  "accel_long": "accel_long", "accel_lat": "accel_lat"}
TEXT_COLUMNS = ("phase", "contact_actor")

_FOLDER_RE = re.compile(r"^(rc\d\d)_carla")


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _numbers(d, prefix=""):
    """Numeric entries of a dict; nested dicts are flattened with dotted keys. Bools, strings and nulls are dropped."""
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_numbers(v, f"{prefix}{k}."))
        elif _is_num(v):
            out[f"{prefix}{k}"] = v
    return out


def _theta_p(row, summary):
    """The row's theta_p plus every numeric `summary.policy.params` value it does not hold (the row's own values win):
    the results rows leave out the policy's fixed parameters (v_target, t_lc, ...), which only summary.json records."""
    theta_p = dict(row.get("theta_p") or {})
    params = ((summary or {}).get("policy") or {}).get("params") or {}
    for k, v in params.items():
        if k not in theta_p and _is_num(v):
            theta_p[k] = v
    return theta_p


def _floats(values):
    return np.array([float(v) if v != "" else np.nan for v in values], dtype=np.float64)


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path} line {reader.line_num}: {len(row)} values, the header has {len(header)}")
            rows.append(row)
    cols = list(zip(*rows)) or [()] * len(header)
    return {name: list(col) for name, col in zip(header, cols)}


def _channels(table, case):
    """Telemetry channels of one run from its raw CSV columns (lists of strings).
    Returns (channels without phase_id, {n_steps, dt_s, cue_step}, phase strings)."""
    sim_time = _floats(table["sim_time"])
    n = len(sim_time)
    nan = np.full(n, np.nan, dtype=np.float32)
    ch = {"t": (sim_time - sim_time[0]).astype(np.float32)}
    for name, col in FLOAT_CHANNELS.items():
        ch[name] = _floats(table[col]).astype(np.float32) if col in table else nan.copy()
    contact = np.nan_to_num(_floats(table["contact"])) if "contact" in table else np.zeros(n)
    ch["contact"] = contact.astype(np.uint8)
    front, rear = GAP_COLUMNS.get(case, (None, None))
    ch["gap_front"] = _floats(table[front]).astype(np.float32) if front in table else nan.copy()
    ch["gap_rear"] = _floats(table[rear]).astype(np.float32) if rear in table else nan.copy()
    used = {"sim_time", "contact", front, rear, *TEXT_COLUMNS, *FLOAT_CHANNELS.values()}
    for col, values in table.items():
        if col not in used:
            ch[f"x_{col}"] = _floats(values).astype(np.float32)
    cue = [i for i, v in enumerate(table["t_since_cue"]) if v != ""]
    dt = float(round(float(np.median(np.diff(sim_time))), 4)) if n > 1 else None
    return ch, {"n_steps": n, "dt_s": dt, "cue_step": cue[0] if cue else None}, table.get("phase", [""] * n)


def _read_folder(root, folder):
    """Raw rows of one folder as (row, raw_path, row_index)."""
    out = []
    for path in sorted(glob.glob(os.path.join(root, folder, "results_shard*.jsonl"))):
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if line.strip():
                    out.append((json.loads(line), rel, i))
    return out


def _rc13_worlds(rows):
    """{row id: (world, merged)} for one RC13 folder. A `<name>__benign` row joins scene `<name>` as world `benign`
    when a `<name>` row of the same family and kind has an equal theta_p; the dart scene is then world `dart`."""
    dart = {(r["scenario"], r["family"], r["kind"]): r for r in rows if not r["scenario"].endswith(BENIGN)}
    merged, separate = set(), set()
    for r in rows:
        if not r["scenario"].endswith(BENIGN):
            continue
        partner = dart.get((r["scenario"][:-len(BENIGN)], r["family"], r["kind"]))
        ok = partner is not None and isinstance(r.get("theta_p"), dict) and r.get("theta_p") == partner.get("theta_p")
        (merged if ok else separate).add(r["id"])
    dart_scenes = {r["scenario"][:-len(BENIGN)] for r in rows if r["id"] in merged}
    worlds = {}
    for r in rows:
        if r["id"] in merged:
            worlds[r["id"]] = "benign"
        elif r["scenario"] in dart_scenes:
            worlds[r["id"]] = "dart"
        else:
            worlds[r["id"]] = "default"
    return worlds, merged, separate


def load(root):
    """Read every `<case>_carla*` folder under `root`.

    Returns (runs, telemetry, report): run rows without split / telemetry_file / telemetry_key, per-tick channels by
    run_id, and counts {rows_read, superseded, no_telemetry, rc13_pairs_merged, rc13_pairs_separate, phase_vocab}.
    """
    folders = sorted(d for d in os.listdir(root) if _FOLDER_RE.match(d) and os.path.isdir(os.path.join(root, d)))
    raw = {d: _read_folder(root, d) for d in folders}
    fixed_ids = {r["id"] for r, _, _ in raw.get(FIX_FOLDER, [])}

    steps, summaries, phase_strings = {}, {}, {}
    telemetry = {}
    for d in folders:
        case = _FOLDER_RE.match(d).group(1).upper()
        for r, _, _ in raw[d]:
            run_dir = os.path.join(root, d, "runs", r["id"])
            summary_path = os.path.join(run_dir, "summary.json")
            if os.path.isfile(summary_path):
                with open(summary_path, encoding="utf-8") as f:
                    summaries[(d, r["id"])] = json.load(f)
            csv_path = os.path.join(run_dir, "telemetry.csv")
            if os.path.isfile(csv_path):
                run_id = f"{SOURCE}:{case}:{d}:{r['id']}"
                telemetry[run_id], steps[run_id], phase_strings[run_id] = _channels(_read_csv(csv_path), case)
    phase_vocab = sorted({p for ps in phase_strings.values() for p in ps if p != ""})
    index = {p: i for i, p in enumerate(phase_vocab)}
    for run_id, ps in phase_strings.items():
        telemetry[run_id]["phase_id"] = np.array([index.get(p, -1) for p in ps], dtype=np.int8)

    runs = []
    report = {"rows_read": 0, "superseded": 0, "no_telemetry": 0, "rc13_pairs_merged": 0, "rc13_pairs_separate": 0,
              "phase_vocab": phase_vocab}
    for d in folders:
        case = _FOLDER_RE.match(d).group(1).upper()
        rows = [r for r, _, _ in raw[d]]
        if case == "RC13":
            worlds, merged, separate = _rc13_worlds(rows)
            report["rc13_pairs_merged"] += len(merged)
            report["rc13_pairs_separate"] += len(separate)
        else:
            worlds, merged = {}, set()
        theta_s_by_scenario = {r["scenario"]: r["theta_s"] for r in rows if isinstance(r.get("theta_s"), dict)}
        for r, rel, i in raw[d]:
            key = (d, r["id"])
            carla = r.get("carla") or {}
            summary = summaries.get(key)
            superseded = d.endswith("_v1_old") or (d == FIXED_FOLDER and r["id"] in fixed_ids)
            label = carla.get("label", "INVALID")
            if "carla" in r:
                fail_reason = None if label == "PASS" else carla.get("reason")
            else:
                fail_reason = r.get("error")
            clearances = [carla.get(k) for k in ("min_front", "min_rear")]
            clearances = [v for v in clearances if _is_num(v) and v < NO_OBJECT]
            metrics = _numbers((summary or {}).get("metrics"))
            metrics.update(_numbers(carla))
            # the scenario thresholds and tolerances the signed margins and the setup check need (wmdata/margins.py)
            metrics.update(_numbers((summary or {}).get("scenario"), "scenario."))
            group_scenario = r["scenario"][:-len(BENIGN)] if r["scenario"].endswith(BENIGN) else r["scenario"]
            scene_scenario = group_scenario if r["id"] in merged else r["scenario"]
            theta_s = r.get("theta_s", theta_s_by_scenario.get(r["scenario"], {}))
            if worlds.get(r["id"]) in ("dart", "benign"):
                # a merged scene: every run carries the dart scenario's theta_s, so theta_s does not reveal the world
                metrics.update(_numbers(theta_s, "raw_theta_s."))
                theta_s = theta_s_by_scenario.get(scene_scenario, {})
            run_id = f"{SOURCE}:{case}:{d}:{r['id']}"
            fields = dict(
                run_id=run_id, source=SOURCE, case=case, scene_id=f"{SOURCE}:{case}:{scene_scenario}",
                scenario=r["scenario"],
                theta_s=clean_json(theta_s),
                world=worlds.get(r["id"], "default"),
                town=summary["scenario"].get("map") if summary and summary.get("scenario") else None,
                policy_family=r["family"], policy_name=f"{r['family']}:{r['kind']}", policy_kind=r["kind"],
                theta_p=clean_json(_theta_p(r, summary)), label=label, fail_reason=fail_reason,
                contact=len(summary.get("contact", {}).get("frames", [])) > 0 if summary else None,
                min_clearance_m=min(clearances) if clearances else None, metrics=clean_json(metrics),
                surrogate=clean_json(r.get("surrogate")), superseded=superseded,
                split_group=f"{case}:{group_scenario}",
                provenance={"raw_path": rel, "row_index": i,
                            "code_version": (summary.get("policy") or {}).get("version") if summary else None},
            )
            if run_id in steps:
                fields.update(has_telemetry=True, **steps[run_id])
            else:
                report["no_telemetry"] += 1
            report["rows_read"] += 1
            report["superseded"] += superseded
            runs.append(make_run(**fields))
    return runs, telemetry, report
