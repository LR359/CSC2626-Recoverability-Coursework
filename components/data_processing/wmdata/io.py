"""Read and write the dataset folder (spec: "Files"). Since v3 (spec amendment (k)) the run rows are gzipped
(`runs.jsonl.gz`): 30,000 rows are about 155 MB as plain text, above the repository's 100 MB file limit."""
import gzip
import json
import math
import os

import numpy as np


def clean_json(obj):
    """NaN and +/-Infinity become None; numpy scalars and arrays become Python values."""
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean_json(obj), f, indent=2, allow_nan=False)


RUNS_FILE = "runs.jsonl.gz"


def open_text(path, mode="r"):
    """A text handle on a plain or (by its .gz suffix) gzipped file."""
    if path.endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8", newline="\n" if "w" in mode else None)
    return open(path, mode, encoding="utf-8", newline="\n" if "w" in mode else None)


def _dump_lines(path, rows):
    with open_text(path, "w") as f:
        for r in rows:
            f.write(json.dumps(clean_json(r), allow_nan=False) + "\n")


def _load_lines(path):
    with open_text(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_npz(out_dir, name, arrays_by_run):
    """Write `<out_dir>/<name>` (compressed) with keys `<run_id>/<array>` from {run_id: {array: ndarray}}."""
    path = os.path.join(str(out_dir), name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **{f"{rid}/{k}": np.asarray(a) for rid, arrays in arrays_by_run.items()
                                 for k, a in arrays.items()})


def write_dataset(out_dir, runs, scenes, telemetry, telemetry_meta, manifest, profiles=None, feature_spec=None,
                  views=None):
    """Write the spec's files. Fills telemetry_file / telemetry_key / has_telemetry on `runs` in place for the runs in
    `telemetry`; a run whose arrays were written before (the build writes the teammate_rcx sequence and audit files
    case by case with `write_npz`) keeps the fields it has. `profiles`, `feature_spec` and `views` (views.json, spec
    amendment (k)) are written when given."""
    out_dir = str(out_dir)
    os.makedirs(os.path.join(out_dir, "telemetry"), exist_ok=True)
    groups = {}
    for r in runs:
        arrays = telemetry.get(r["run_id"])
        if arrays:
            name = f"telemetry/{r['source']}__{r['case']}.npz"
            r["telemetry_file"], r["telemetry_key"], r["has_telemetry"] = name, r["run_id"], True
            groups.setdefault(name, {})[r["run_id"]] = arrays
    for name, arrays_by_run in groups.items():
        write_npz(out_dir, name, arrays_by_run)
    _dump_lines(os.path.join(out_dir, RUNS_FILE), runs)
    _dump_lines(os.path.join(out_dir, "scenes.jsonl"), scenes)
    if profiles is not None:
        _dump_lines(os.path.join(out_dir, "profiles.jsonl"), profiles)
    if feature_spec is not None:
        _dump(os.path.join(out_dir, "feature_spec.json"), feature_spec)
    if views is not None:
        _dump(os.path.join(out_dir, "views.json"), views)
    _dump(os.path.join(out_dir, "telemetry_meta.json"), telemetry_meta)
    _dump(os.path.join(out_dir, "manifest.json"), manifest)


def load_runs(out_dir):
    """The run rows: runs.jsonl.gz, or runs.jsonl in a folder built before v3."""
    path = os.path.join(str(out_dir), RUNS_FILE)
    return _load_lines(path if os.path.isfile(path) else os.path.join(str(out_dir), "runs.jsonl"))


def load_scenes(out_dir):
    return _load_lines(os.path.join(str(out_dir), "scenes.jsonl"))


def load_telemetry(out_dir, run):
    """Channel arrays of one run; an empty dict when the run has none."""
    if not run.get("telemetry_file"):
        return {}
    return _load_arrays(out_dir, run["telemetry_file"], run["telemetry_key"])


def load_views(out_dir):
    """views.json (spec amendment (k)): per derived case its definition, rule and member run_ids; {} when absent."""
    path = os.path.join(str(out_dir), "views.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_profiles(out_dir):
    return _load_lines(os.path.join(str(out_dir), "profiles.jsonl"))


def _load_arrays(out_dir, file, key):
    prefix = key + "/"
    with np.load(os.path.join(str(out_dir), file)) as z:
        return {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}


def load_sequence(out_dir, run):
    """Model-ready arrays of one run (t, ego, action, valid, actors_free, actor_free_visible, actor_free_new,
    policy_obs, policy_obs_valid) from its sharded sequence file; an empty dict when it has none."""
    if not run.get("sequence_file"):
        return {}
    return _load_arrays(out_dir, run["sequence_file"], run["sequence_key"])
