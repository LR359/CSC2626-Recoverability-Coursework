#!/usr/bin/env python
"""Write a SYNTHETIC run folder (invented numbers, no experimental data) in the rcx-run-1 layout.
python examples/make_synthetic_run.py OUTDIR   ->   OUTDIR/rc01/carla/synthetic/runs/synthetic_000/"""
import csv, gzip, io, json, os, sys

EGO = ["frame", "sim_time", "t_since_cue", "phase", "ego_s", "ego_t", "ego_yaw_rel", "speed", "a_req", "throttle", "brake", "steer", "contact"]
GT = ["frame", "sim_time", "contact_actor"]


def write(root):
    d = os.path.join(root, "rc01", "carla", "synthetic", "runs", "synthetic_000"); os.makedirs(d, exist_ok=True)
    con = dict(name="no_contact", kind="contact", measured=0.0, required=0.0, op="==", unit="frames", passed=True)
    s = dict(schema="rcx-run-1", run_id="synthetic_000", rc="RC01", label="PASS", reason="SYNTHETIC FIXTURE", end_reason="synthetic",
             scenario_params={}, policy_params={}, family="brake", candidate_kind="best", variation_id="synthetic", metrics={},
             contact={"frames": [], "actors": []}, files=["summary.json", "ego_observable.csv.gz", "ground_truth.csv.gz", "decisions.jsonl.gz"],
             scene_seed=0, scene_name="street_van", hidden_settings=[],
             scene=dict(name="street_van", uid=None, site=None, split=None, history_id="synthetic", hidden_world=None, hidden_params=[]),
             constraints=[con], constraints_pass=True, contact_detail=None, first_violated_constraint=None, history_s=3.0,
             short_history=False, units={"angle": "deg"}, pass_rule_id="victor-v1", unified=True)
    json.dump(s, open(os.path.join(d, "summary.json"), "w"), indent=2)
    for name, head, row in (("ego_observable", EGO, [0, 0.0, "", "follow"] + [0] * 9), ("ground_truth", GT, [0, 0.0, ""])):
        with gzip.open(os.path.join(d, name + ".csv.gz"), "wt", newline="") as f:
            w = csv.writer(f); w.writerow(head); w.writerow(row)
    with gzip.open(os.path.join(d, "decisions.jsonl.gz"), "wt") as f:
        f.write(json.dumps(dict(frame=0, t_since_cue=None, observation={}, policy_output={})) + "\n")
    return d


if __name__ == "__main__":
    print(write(sys.argv[1]))
