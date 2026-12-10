"""Simulator-free smoke run of the real pipeline on the SYNTHETIC fixture (wmdata/fixtures.py).

python -m wmdata.smoke [--keep DIR] [--summary-json PATH]

Writes the synthetic hand-off root, runs the real `wmdata.build` and `wmdata.validate` on it, and prints a short
summary: runs by label and validity, histories, profile entries by status, sequence array shapes, and the runs and
entries whose evidence is missing (kept as INVALID / unresolved, never turned into a negative label). Exit code 0 only
when the validator reports no problems and every smoke check holds.

This module only reads what the build wrote; it changes no label, threshold or rule. Every input value is invented:
the output is not CARLA output and not experimental evidence. It does not show the full dataset (see
`python -m wmdata.build`).
"""
import argparse
import collections
import csv
import json
import os
import pathlib
import shutil
import sys
import tempfile

from . import DATASET_VERSION, build, fixtures, io, sequences, validate

FIXTURE_NOTE = ("SYNTHETIC fixture (wmdata/fixtures.py): invented values in the delivery's run format; "
                "not CARLA output, not experimental evidence")
EXPECTED_SHAPES = {  # array -> shape after the time axis T (policy_obs: N_case = len(policy_obs_columns[case]))
    "t": (), "valid": (), "ego": (len(sequences.EGO),), "action": (len(sequences.ACTION),),
    "actors_free": (sequences.K_FREE, len(sequences.FEATURES)), "actor_free_visible": (sequences.K_FREE,),
    "actor_free_new": (sequences.K_FREE,),
}


def _is_margin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _round(v):
    return round(v, 6) if isinstance(v, float) else v


def _delivered_labels(raw_root):
    """{run_id: label} as the fixture's index (summary/carla_runs.csv) delivers it, keyed like the dataset's run_id."""
    out = {}
    with open(os.path.join(raw_root, "summary", "carla_runs.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[f"teammate_rcx:{row['case'].upper()}:{row['batch']}:{row['run_id']}"] = row["label"]
    return out


def _sequence_report(out_dir, runs, obs_columns):
    """(shapes per case and array, problems): every run with a sequence has every array, one time axis T equal to
    its n_steps, and the documented shape after T."""
    shapes, problems = collections.defaultdict(lambda: collections.defaultdict(set)), []
    for r in runs:
        if not r["has_sequence"]:
            continue
        seq = io.load_sequence(out_dir, r)
        if set(seq) != set(sequences.SEQUENCE_ARRAYS):
            problems.append(f"{r['run_id']}: arrays {sorted(seq)}")
            continue
        n_obs = len(obs_columns.get(r["case"], []))
        for name, a in seq.items():
            shapes[r["case"]][name].add(tuple(a.shape))
            want = (r["n_steps"],) + EXPECTED_SHAPES.get(name, (n_obs,))
            if tuple(a.shape) != want:
                problems.append(f"{r['run_id']}: {name} has shape {a.shape}, expected {want}")
    out = {case: {name: sorted(list(s) for s in v) for name, v in sorted(arrays.items())}
           for case, arrays in sorted(shapes.items())}
    return out, problems


def summarize(raw_root, out_dir, problems):
    """The smoke summary (a JSON-ready dict) of a dataset folder built from the synthetic fixture."""
    runs = io.load_runs(out_dir)
    profile_rows = io.load_profiles(out_dir)
    with open(os.path.join(out_dir, "feature_spec.json"), encoding="utf-8") as f:
        spec = json.load(f)
    with open(os.path.join(out_dir, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    by_id = {r["run_id"]: r for r in runs}
    obs_columns = spec.get("policy_obs_columns") or {}
    shapes, shape_problems = _sequence_report(out_dir, runs, obs_columns)
    delivered = _delivered_labels(raw_root)

    entries = [(p, e) for p in profile_rows for e in p["entries"]]
    no_evidence = [(p, e) for p, e in entries
                   if not any(by_id[rid]["validity"] == "valid" and _is_margin(by_id[rid]["margin_signed"])
                              for rid in e["run_ids"] if rid in by_id)]
    invalid_runs = [r for r in runs if r["label"] == "INVALID" or r["validity"] == "invalid"]
    unresolved = [(p, e) for p, e in entries if e["status"] == "unresolved"]
    in_entries = {rid for _, e in entries for rid in e["run_ids"]}

    checks = {
        "validator_reports_no_problems": not problems,
        "run_ids_unique": len(by_id) == len(runs),
        "labels_as_delivered": all(delivered.get(r["run_id"]) == r["label"] for r in runs)
        and set(delivered) == set(by_id),
        "profile_entry_run_ids_resolve": all(rid in by_id for _, e in entries for rid in e["run_ids"]),
        "sequence_arrays_and_dimensions": not shape_problems,
        "invalid_label_runs_have_no_margin_and_are_outside_the_default_set": all(
            r["margin_signed"] is None and r["validity"] == "invalid" and not r["in_default_set"]
            for r in runs if r["label"] == "INVALID"),
        "entries_without_valid_evidence_are_unresolved_not_refuted": all(
            e["status"] == "unresolved" and e["margin_robust"] is None for _, e in no_evidence),
        "unresolved_entries_mask_margin_robust": all(not e["margin_robust_complete"] for _, e in unresolved),
        "demo_has_an_invalid_run_and_an_unresolved_entry": bool(invalid_runs) and bool(unresolved),
    }
    label_validity = collections.Counter(f"{r['label']}/{r['validity']}" for r in runs)
    return {
        "fixture": FIXTURE_NOTE,
        "dataset_version": manifest["dataset_version"],
        "validator_problems": list(problems),
        "smoke_check_problems": shape_problems,
        "checks": checks,
        "runs": {
            "total": len(runs), "by_label_and_validity": dict(sorted(label_validity.items())),
            "superseded": sum(r["superseded"] for r in runs), "in_default_set": sum(r["in_default_set"] for r in runs),
            "with_sequence": sum(r["has_sequence"] for r in runs),
            "table": [{"run_id": r["run_id"], "label": r["label"], "validity": r["validity"], "checks": r["checks"],
                       "superseded": r["superseded"], "in_default_set": r["in_default_set"],
                       "margin_signed": _round(r["margin_signed"]), "has_sequence": r["has_sequence"],
                       "history_id": r["history_id"], "decision_step": r["decision_step"], "world": r["world"],
                       "split": r["split"]} for r in runs],
        },
        "histories": [{"history_id": p["history_id"], "worlds": p["worlds_compatible"],
                       "alignment": p["alignment"]["status"], "n_supported": p["n_supported"],
                       "n_refuted": p["n_refuted"], "n_unresolved": p["n_unresolved"],
                       "recoverable_in_library": p["recoverable_in_library"], "split": p["split"]}
                      for p in profile_rows],
        "entries_by_status": dict(sorted(collections.Counter(e["status"] for _, e in entries).items())),
        "sequence_shapes": shapes,
        "policy_obs_columns": obs_columns,
        "missing_evidence_kept": {
            "invalid_runs": [{"run_id": r["run_id"], "label": r["label"], "validity": r["validity"],
                              "checks": r["checks"], "margin_signed": _round(r["margin_signed"]),
                              "in_default_set": r["in_default_set"], "has_sequence": r["has_sequence"],
                              "in_a_profile_entry": r["run_id"] in in_entries} for r in invalid_runs],
            "unresolved_entries": [{"history_id": p["history_id"], "policy_name": e["policy_name"],
                                    "status": e["status"], "margin_robust": _round(e["margin_robust"]),
                                    "margin_robust_complete": e["margin_robust_complete"],
                                    "worlds_missing": e["worlds_missing"], "run_ids": e["run_ids"],
                                    "recoverable_in_library": p["recoverable_in_library"]} for p, e in unresolved],
        },
    }


def _print(s):
    print(f"wmdata smoke ({s['dataset_version']}): {s['fixture']}")
    r = s["runs"]
    print(f"\nruns: {r['total']} (superseded {r['superseded']}, in default set {r['in_default_set']}, "
          f"with a sequence {r['with_sequence']})")
    for k, v in r["by_label_and_validity"].items():
        print(f"  {k:20s} {v}")
    print(f"\nhistories (profiles): {len(s['histories'])}")
    for h in s["histories"]:
        print(f"  {h['history_id']:42s} worlds {','.join(h['worlds']):16s} {h['alignment']:10s} "
              f"supported {h['n_supported']} refuted {h['n_refuted']} unresolved {h['n_unresolved']} "
              f"recoverable_in_library {h['recoverable_in_library']} split {h['split']}")
    print("\nprofile entries by status: " + ", ".join(f"{k} {v}" for k, v in s["entries_by_status"].items()))
    print("\nsequence array shapes ([T, ...] per case):")
    for case, arrays in s["sequence_shapes"].items():
        print(f"  {case}: " + "; ".join(f"{n} {' '.join(str(tuple(x)) for x in v)}" for n, v in arrays.items()))
    print("\nmissing evidence is kept, not turned into a negative label:")
    for x in s["missing_evidence_kept"]["invalid_runs"]:
        print(f"  run {x['run_id']}: label {x['label']}, validity {x['validity']}, checks {x['checks']}, "
              f"margin_signed {x['margin_signed']}, in_default_set {x['in_default_set']}, in a profile entry "
              f"{x['in_a_profile_entry']}")
    for x in s["missing_evidence_kept"]["unresolved_entries"]:
        print(f"  entry {x['history_id']} / {x['policy_name']}: status {x['status']}, margin_robust "
              f"{x['margin_robust']}, margin_robust_complete {x['margin_robust_complete']}, worlds_missing "
              f"{x['worlds_missing']}, recoverable_in_library {x['recoverable_in_library']}")
    print("\nsmoke checks:")
    for k, v in s["checks"].items():
        print(f"  {'ok  ' if v else 'FAIL'} {k}")
    for p in s["smoke_check_problems"]:
        print(f"  problem: {p}")
    for p in s["validator_problems"]:
        print(f"  validator: {p}")


def run(work_dir):
    """Write the fixture under `work_dir`/input, build `work_dir`/wm_dataset_smoke, validate it; the summary."""
    work = pathlib.Path(work_dir)
    raw_root = fixtures.build_rcx_fixture(work / "input")
    out_dir = work / "wm_dataset_smoke"
    build.build(None, None, out_dir, rcx_root=str(raw_root))
    problems = validate.validate(out_dir)
    return summarize(str(raw_root), str(out_dir), problems)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", metavar="DIR", help="write the fixture and the built dataset under DIR (a new or empty "
                                                   "folder) and keep them; default: a temporary folder, deleted")
    ap.add_argument("--summary-json", metavar="PATH", help="also write the summary as JSON to PATH")
    args = ap.parse_args(argv)
    if args.keep:
        if os.path.isdir(args.keep) and os.listdir(args.keep):
            ap.error(f"--keep {args.keep}: the folder is not empty")
        os.makedirs(args.keep, exist_ok=True)
        summary = run(args.keep)
    else:
        tmp = tempfile.mkdtemp(prefix="wmdata_smoke_")
        try:
            summary = run(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    assert summary["dataset_version"] == DATASET_VERSION
    _print(summary)
    if args.summary_json:
        with open(args.summary_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=2, sort_keys=False)
            f.write("\n")
    ok = not summary["validator_problems"] and all(summary["checks"].values())
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'} (validator problems {len(summary['validator_problems'])}, "
          f"smoke checks failed {sum(not v for v in summary['checks'].values())})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
