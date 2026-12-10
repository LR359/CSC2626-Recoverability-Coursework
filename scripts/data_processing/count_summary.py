"""Compact per-case counts and the run-count reconciliation of a built dataset folder (release helper, read-only).

python release/data_processing/tools/count_summary.py <dataset folder> --out <folder>

Reads manifest.json and streams runs.jsonl.gz and profiles.jsonl line by line (the sequence files are not needed).
Writes <out>/<dataset_version>_counts_by_case.csv and <out>/<dataset_version>_reconciliation.json, and checks the
streamed counts against manifest.json counts (exit code 1 on a mismatch). Changes nothing in the dataset.
"""
import argparse
import collections
import csv
import gzip
import json
import os
import sys

COLUMNS = ["source", "case", "engine", "runs", "superseded", "current", "current_invalid_label", "default_set",
           "pass_default", "fail_default", "ended_before_decision", "with_sequence", "histories_with_profile",
           "entries_supported", "entries_refuted", "entries_unresolved", "histories_recoverable_true",
           "histories_recoverable_false", "histories_recoverable_null", "histories_train", "histories_val",
           "histories_test"]


def _lines(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def summarize(dataset):
    with open(os.path.join(dataset, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    rows = collections.defaultdict(lambda: dict.fromkeys(COLUMNS[3:], 0))
    engines = collections.defaultdict(set)
    for r in _lines(os.path.join(dataset, "runs.jsonl.gz")):
        x = rows[(r["source"], r["case"])]
        if r.get("engine"):
            engines[(r["source"], r["case"])].add(r["engine"])
        x["runs"] += 1
        x["superseded"] += r["superseded"]
        x["current"] += not r["superseded"]
        x["current_invalid_label"] += (not r["superseded"]) and r["label"] == "INVALID"
        x["default_set"] += r["in_default_set"]
        x["pass_default"] += r["in_default_set"] and r["label"] == "PASS"
        x["fail_default"] += r["in_default_set"] and r["label"] == "FAIL"
        x["ended_before_decision"] += "ended_before_decision" in (r.get("checks") or [])
        x["with_sequence"] += bool(r.get("has_sequence"))
    for p in _lines(os.path.join(dataset, "profiles.jsonl")):
        x = rows[(p["source"], p["case"])]
        x["histories_with_profile"] += 1
        for e in p["entries"]:
            x["entries_" + e["status"]] += 1
        x["histories_recoverable_" + json.dumps(p["recoverable_in_library"])] += 1
        x["histories_" + p["split"]] += 1
    table = [dict(source=s, case=c, engine="/".join(sorted(engines[(s, c)])) or "", **v)
             for (s, c), v in sorted(rows.items())]
    return manifest, table


def totals(table, source):
    out = dict.fromkeys(COLUMNS[3:], 0)
    for row in table:
        if row["source"] == source:
            for k in out:
                out[k] += row[k]
    return out


def check_against_manifest(manifest, table):
    """Problems where the streamed counts differ from manifest.json counts."""
    c, problems = manifest["counts"], []
    for row in table:
        s, case = row["source"], row["case"]
        want = {
            "runs": sum(c["runs"].get(s, {}).get(case, {}).values()),
            "superseded": c["superseded_by_case"].get(s, {}).get(case, 0),
            "default_set": c["default_set_by_case"].get(s, {}).get(case, 0),
            "with_sequence": c["runs_with_sequence"].get(s, {}).get(case, 0),
            "histories_with_profile": sum(c["profiles_by_alignment"].get(s, {}).get(case, {}).values()),
        }
        for status in ("supported", "refuted", "unresolved"):
            want["entries_" + status] = c["entries_by_status"].get(s, {}).get(case, {}).get(status, 0)
        for k, v in want.items():
            if row[k] != v:
                problems.append(f"{s} {case} {k}: streamed {row[k]}, manifest {v}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    manifest, table = summarize(args.dataset)
    problems = check_against_manifest(manifest, table)
    version = manifest["dataset_version"]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{version}_counts_by_case.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    rcx, fred = totals(table, "teammate_rcx"), totals(table, "fred_scenariorunner")
    rec = {
        "dataset_version": version, "built_utc": manifest["built_utc"], "code_version": manifest["code_version"],
        "inputs_commit": manifest["inputs_commit"], "inputs": manifest["inputs"],
        "teammate_rcx": {
            "run_folders_in_upstream_index": manifest["reports"]["teammate_rcx"]["rows_read"],
            "rows_in_dataset": rcx["runs"], "superseded": rcx["superseded"], "current": rcx["current"],
            "current_with_label_INVALID": rcx["current_invalid_label"],
            "current_and_not_INVALID (default set)": rcx["default_set"],
            "ended_before_decision": rcx["ended_before_decision"], "with_a_sequence": rcx["with_sequence"],
            "histories_with_a_profile": rcx["histories_with_profile"],
            "profile_entries": rcx["entries_supported"] + rcx["entries_refuted"] + rcx["entries_unresolved"],
            "entries_supported": rcx["entries_supported"], "entries_refuted": rcx["entries_refuted"],
            "entries_unresolved": rcx["entries_unresolved"],
        },
        "fred_scenariorunner": {"runs": fred["runs"], "superseded": fred["superseded"], "current": fred["current"],
                                "default_set": fred["default_set"], "with_a_sequence": fred["with_sequence"],
                                "profiles": fred["histories_with_profile"]},
        "total_runs": manifest["counts"]["total_runs"], "total_profiles": manifest["counts"]["total_profiles"],
        "sequence_errors": len(manifest["sequence_errors"]),
        "streamed_counts_match_manifest": not problems,
    }
    with open(os.path.join(args.out, f"{version}_reconciliation.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    print(json.dumps(rec, indent=2))
    for p in problems:
        print("MISMATCH:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
