"""Portable ego trajectories and the predeclared validation braking case."""

import csv
import gzip
import json
from course_imitation.data import request
from course_interface.common import BASE, write


def main():
    jobs = json.loads((BASE / "JOBS.json").read_text())
    case = []
    fields = [
        "tag",
        "split",
        "arm",
        "pre_time_s",
        "post_time_s",
        "cue_active",
        "public_s_m",
        "public_d_m",
        "public_speed_mps",
        "requested_ax_mps2",
        "requested_target_d_m",
        "post_s_m",
        "post_d_m",
        "post_speed_mps",
        "applied_throttle",
        "applied_brake",
        "applied_steer",
    ]
    with (BASE / "EGO_TRAJECTORIES.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for job in jobs:
            folder = BASE / "runs" / job["tag"]
            ref = json.loads((folder / "reference.json").read_text())
            query = ref["query_time_s"]
            with gzip.open(str(folder / "trace.jsonl.gz"), "rt") as f:
                rows = [json.loads(line) for line in f]
            for r in rows:
                e = r["observation"]["ego"]
                p = r["actors"]["ego"]
                cmd = request(r)
                record = dict(
                    tag=job["tag"],
                    split=job["course_group"]["split"],
                    arm=job["diagnostic"]["arm"],
                    pre_time_s=r["pre_time_s"],
                    post_time_s=r["post_time_s"],
                    cue_active=int(r["pre_time_s"] >= query - 1e-8),
                    public_s_m=e["s_m"],
                    public_d_m=e["d_m"],
                    public_speed_mps=e["speed_mps"],
                    requested_ax_mps2=cmd["ax"],
                    requested_target_d_m=cmd["target_d"],
                    post_s_m=p["s_m"],
                    post_d_m=p["d_m"],
                    post_speed_mps=p["speed_mps"],
                    applied_throttle=r["applied"]["ego"]["throttle"],
                    applied_brake=r["applied"]["ego"]["brake"],
                    applied_steer=r["applied"]["ego"]["steer"],
                )
                writer.writerow(record)
                if job["course_group"]["context"] == "c06_occupied" and any(
                    abs(r["pre_time_s"] - query - offset) < 1e-8
                    for offset in [0, 0.5, 1, 1.2, 2, 3]
                ):
                    case.append(
                        dict(
                            record, seconds_after_cue=r["pre_time_s"] - query, outcome=ref["status"]
                        )
                    )
    write(
        BASE / "CRITICAL_VALIDATION_CASE.json",
        dict(
            context="c06_occupied",
            reason="Prespecified panel includes the braking demonstration identified in the user review; not selected for favorable repair outcomes",
            scope="Requested targets and public/physical ego states; target offset is not physical displacement. No teacher state is substituted into student execution.",
            rows=case,
        ),
    )
    print("EGO_TRAJECTORIES_AND_CRITICAL_CASE_EXPORTED", flush=True)


if __name__ == "__main__":
    main()
