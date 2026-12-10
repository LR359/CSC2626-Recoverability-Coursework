"""Adapter for the `fred_scenariorunner` source: CARLA ScenarioRunner ExecutionRecords (schema 0.2).

Spec: docs/design/specs/2026-11-14-wm-dataset-design.md, "Rules for the Fred source" and "Telemetry channels".
Raw layout: <root>/Town*/<situation>[_<variant>].jsonl, one ExecutionRecord per line (lines without `policies` are
plant-check lines and are skipped); `_prev` in a file name marks a superseded file. Corrections:
<root>/Town*/<situation>_corrected_verdict_*.json and <root>/band_relabel_2026-11-05.json, copied to scene notes only.
"""
import glob
import json
import math
import os
import sys

import numpy as np

from .io import clean_json
from .schema import NOISE_BAND, make_run

_MINING = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mining")
if _MINING not in sys.path:
    sys.path.insert(0, _MINING)
from contract import classify  # noqa: E402

SOURCE = "fred_scenariorunner"
BAND_RELABEL = "band_relabel_2026-11-05.json"
CORRECTED = "_corrected_verdict_"
INVALID_RUN = "INVALID_RUN"  # set by the run harness; classify cannot derive it (mining/contract.py)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _finite(v):
    return float(v) if _is_num(v) and math.isfinite(v) else None


def _label_grade(v, terminal_ok):
    """The label-grade margin as a float for classify: null -> NaN, "-inf" -> -inf, terminal failure -> -inf."""
    if v is None or terminal_ok is None:
        return math.nan
    if terminal_ok is False or v == "-inf":
        return -math.inf
    return float(v) if _is_num(v) else math.nan


def _fmt(v):
    """A theta value for the scenario name; 36 and 36.0 print the same."""
    if _is_num(v) and float(v).is_integer():
        return str(int(v))
    return repr(v) if _is_num(v) else str(v)


def _scenario(stem, theta):
    return f"{stem}@" + ",".join(f"{k}={_fmt(v)}" for k, v in sorted(theta.items()))


def _situation(record, stem):
    return (record.get("runtime") or {}).get("situation") or stem.split("_prev")[0]


def _min_clearance(value):
    """The smallest finite clearance; the source stores one number or one number per actor."""
    if isinstance(value, dict):
        values = [_finite(v) for v in value.values()]
        values = [v for v in values if v is not None]
        return min(values) if values else None
    return _finite(value)


def _label(record, margin, terminal_ok, eps):
    if record.get("invalid_reasons") or margin is None or terminal_ok is None:
        return "INVALID"
    if terminal_ok is True and _is_num(margin) and margin >= eps:
        return "PASS"
    return "FAIL"


def _worst(values, eps):
    """One matrix entry from the repeats of a scene: a refutation if any repeat refutes, else NaN if any repeat is
    unresolved, else the smallest margin."""
    known = [v for v in values if not math.isnan(v)]
    if known and min(known) < eps:
        return min(known)
    if not values or len(known) < len(values):
        return math.nan
    return min(known)


def ticks_to_channels(ticks):
    """Spec channels from a per-tick block {dt, t, ego [[x, lat, v, yaw]], cmd [[throttle, brake, steer]],
    others {name: [[x, lat, v]]}}. Channels the block cannot supply are left out, except gap_front / gap_rear (NaN)."""
    ego = np.asarray(ticks.get("ego") or [], dtype=np.float64).reshape(-1, 4)
    if ticks.get("t"):
        t = np.asarray(ticks["t"], dtype=np.float64)
    else:
        t = np.arange(len(ego)) * float(ticks["dt"])
    n = len(t)
    ch = {"t": (t - t[0]).astype(np.float32) if n else t.astype(np.float32)}
    if len(ego):
        ch.update(ego_s=ego[:, 0].astype(np.float32), ego_t=ego[:, 1].astype(np.float32),
                  speed=ego[:, 2].astype(np.float32), ego_yaw_rel=ego[:, 3].astype(np.float32))
    if ticks.get("cmd"):
        cmd = np.asarray(ticks["cmd"], dtype=np.float64).reshape(-1, 3)
        ch.update(throttle=cmd[:, 0].astype(np.float32), brake=cmd[:, 1].astype(np.float32),
                  steer=cmd[:, 2].astype(np.float32))
    ch["gap_front"] = np.full(n, np.nan, dtype=np.float32)
    ch["gap_rear"] = np.full(n, np.nan, dtype=np.float32)
    for name, rows in (ticks.get("others") or {}).items():
        other = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
        if len(ego):
            ch[f"x_{name}_dx"] = (other[:, 0] - ego[:, 0]).astype(np.float32)
            ch[f"x_{name}_dlat"] = (other[:, 1] - ego[:, 1]).astype(np.float32)
        ch[f"x_{name}_v"] = other[:, 2].astype(np.float32)
    return ch


def _read_records(root):
    """(record, raw_path, row_index, town folder, file stem) for every ExecutionRecord, and the count of other lines."""
    out, other = [], 0
    paths = sorted(glob.glob(os.path.join(root, "Town*", "*.jsonl")))
    for path in paths:
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        folder, stem = rel.split("/")[0], os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                record = json.loads(line)
                if "policies" in record:
                    out.append((record, rel, i, folder, stem))
                else:
                    other += 1
    return out, other, len(paths)


def _band_situations(root):
    """The situations listed under `record_changes` in the band re-label file."""
    path = os.path.join(root, BAND_RELABEL)
    if not os.path.isfile(path):
        return set()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {c["situation"] for c in data.get("record_changes") or [] if isinstance(c.get("situation"), str)}


def _corrected_files(root):
    """{(town folder, situation): [file name, ...]} of the corrected-verdict files."""
    out = {}
    for path in sorted(glob.glob(os.path.join(root, "Town*", f"*{CORRECTED}*.json"))):
        name = os.path.basename(path)
        folder = os.path.basename(os.path.dirname(path))
        out.setdefault((folder, name.split(CORRECTED)[0]), []).append(name)
    return out


def load(root):
    """Read every `Town*/*.jsonl` under `root`.

    Returns (runs, telemetry, report, notes, evidence_class): run rows without split / telemetry_file / telemetry_key,
    per-tick channels by run_id (only for runs whose trace holds `ticks`), counts {files_read, records_read,
    other_lines, superseded_files, runs, invalid_runs, runs_with_ticks}, label notes by scene_id, and
    contract.classify's evidence label (band 0) by scene_id, over the records without invalid_reasons ("INVALID_RUN"
    when there are none). Repeats of one scene setting share a scene_id; each matrix entry is then the worst repeat.
    """
    records, other_lines, n_files = _read_records(root)
    band = _band_situations(root)
    corrected = _corrected_files(root)
    runs, telemetry, notes = [], {}, {}
    entries, scene_eps = {}, {}  # scene_id -> {(policy, world): [label-grade margins]}
    report = {"files_read": n_files, "records_read": len(records), "other_lines": other_lines,
              "superseded_files": len({rel for _, rel, _, _, _ in records if "_prev" in rel}),
              "runs": 0, "invalid_runs": 0, "runs_with_ticks": 0}
    for record, rel, i, folder, stem in records:
        case = record["case_id"][:4].upper()
        town = (record.get("runtime") or {}).get("town") or folder
        scenario = _scenario(stem, record["theta"])
        scene_id = f"{SOURCE}:{town}:{scenario}"
        superseded = "_prev" in os.path.basename(rel)
        eps = float((record.get("margin_config") or {}).get("eps", 0.0))
        scene_eps.setdefault(scene_id, eps)
        cells = entries.setdefault(scene_id, {})
        situation = _situation(record, stem)
        scene_notes = [f"corrected verdict file: {name}" for name in corrected.get((folder, situation), [])]
        if situation in band:
            scene_notes.append(f"band relabel 2026-11-05: see {BAND_RELABEL}")
        for note in scene_notes:
            if note not in notes.setdefault(scene_id, []):
                notes[scene_id].append(note)
        descriptors = record.get("policy_descriptors") or []
        invalid = record.get("invalid_reasons") or []
        for j, policy in enumerate(record["policies"]):
            desc = descriptors[j] if j < len(descriptors) else {}
            for w, world in enumerate(record["worlds"]):
                key = f"{policy}/{world}"
                margin, raw = record["R_norm"][j][w], record["R_raw"][j][w]
                terminal_ok = record["terminal_ok"][j][w]
                label = _label(record, margin, terminal_ok, eps)
                if not invalid:
                    cells.setdefault((policy, world), []).append(_label_grade(margin, terminal_ok))
                margin_norm = _finite(margin)
                event_block = (record.get("events") or {}).get(key)
                trace = (record.get("traces") or {}).get(key) or {}
                if label == "FAIL":
                    fail_reason = (event_block or {}).get("termination")
                elif invalid:
                    fail_reason = "; ".join(str(x) for x in invalid)
                else:
                    fail_reason = None
                run_id = f"{SOURCE}:{case}:{folder}:{stem}:{i}:{key}"
                fields = dict(
                    run_id=run_id, source=SOURCE, case=case, scene_id=scene_id, scenario=scenario,
                    theta_s=clean_json(record["theta"]), world=world, town=town,
                    policy_family=desc.get("name") or policy, policy_name=policy, policy_kind="library",
                    theta_p=clean_json(desc.get("params") or {}), label=label, fail_reason=fail_reason,
                    contact=(any(e.get("type") == "collision" for e in event_block.get("events") or [])
                             if event_block is not None else None),
                    margin_norm=margin_norm, terminal_ok=terminal_ok,
                    in_noise_band=abs(margin_norm) < NOISE_BAND if margin_norm is not None else None,
                    min_clearance_m=_min_clearance((trace.get("margin") or {}).get("min_clearance_m")),
                    metrics={"margin_raw": clean_json(raw)},
                    commands=clean_json(((record.get("timestamps") or {}).get(key) or {}).get("commands")),
                    superseded=superseded, split_group=record["split_group"],
                    provenance={"raw_path": rel, "row_index": i, "code_version": record.get("code_version")},
                )
                if trace.get("ticks"):
                    telemetry[run_id] = ticks_to_channels(trace["ticks"])
                    fields.update(has_telemetry=True, n_steps=len(telemetry[run_id]["t"]),
                                  dt_s=_finite(trace["ticks"].get("dt")))
                    report["runs_with_ticks"] += 1
                report["runs"] += 1
                report["invalid_runs"] += label == "INVALID"
                runs.append(make_run(**fields))
    evidence = {}
    for scene_id, cells in entries.items():
        if not cells:  # every record of the scene has invalid_reasons
            evidence[scene_id] = INVALID_RUN
            continue
        eps = scene_eps[scene_id]
        policies = list(dict.fromkeys(p for p, _ in cells))
        worlds = list(dict.fromkeys(w for _, w in cells))
        matrix = [[_worst(cells.get((p, w), []), eps) for w in worlds] for p in policies]
        evidence[scene_id] = classify(np.array(matrix, dtype=float), eps=eps, band=0.0)["evidence"]
    return runs, telemetry, report, notes, evidence
