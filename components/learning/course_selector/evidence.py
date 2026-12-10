"""Portable decision histories, complete ego traces and schematic telemetry playback."""

import csv
import gzip
import json
import math
import numpy as np
from course_selector.common import ROOT, BASE, read, sha, write
from course_selector.analyze import trace
from course_motorway.data import features
from course_imitation.data import request


def main():
    jobs = sum(
        [read(BASE / (s + "_JOBS.json")) for s in ["VALIDATION", "TEST_LIBRARY", "TEST_EXECUTION"]],
        [],
    )
    arrays = {}
    previews = {}
    n = 0
    fields = [
        "tag",
        "split",
        "context",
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
    with (BASE / "EGO_TRAJECTORIES.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for j in jobs:
            folder = BASE / "runs" / j["tag"]
            rows = trace(folder)
            ref = read(folder / "reference.json")
            q = ref["query_time_s"]
            x = []
            times = []
            last = -1e9
            preview = []
            names = list(rows[0]["actors"])
            for i, r in enumerate(rows):
                t = r["pre_time_s"]
                active = t >= q - 1e-8
                e = r["observation"]["ego"]
                p = r["actors"]["ego"]
                cmd = request(r)
                if t <= q + 1e-8 and (t - last >= 0.1 - 1e-8 or active):
                    x.append(
                        np.r_[features(r["observation"], 0.65)[0], float(active)].astype(np.float32)
                    )
                    times.append(t)
                    last = t
                w.writerow(
                    dict(
                        tag=j["tag"],
                        split=j["course_group"]["split"],
                        context=j["course_group"]["context"],
                        arm=j["selector_experiment"]["arm"],
                        pre_time_s=t,
                        post_time_s=r["post_time_s"],
                        cue_active=int(active),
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
                )
                n += 1
                if i % 10 == 0 or i == len(rows) - 1:
                    cars = []
                    for name in names:
                        a = r["actors"][name]
                        cars.append(
                            [
                                round(a["s_m"], 3),
                                round(a["d_m"], 3),
                                round(a["speed_mps"], 3),
                                round(a["yaw_rad"] - a["road_heading_rad"], 4),
                                round(a["extent"][0] * 2, 3),
                                round(a["extent"][1] * 2, 3),
                            ]
                        )
                    preview.append([round(r["post_time_s"], 3), cars])
            arrays[j["tag"] + "_x"] = np.array(x, dtype=np.float32)
            arrays[j["tag"] + "_time"] = np.array(times)
            previews[j["tag"]] = dict(
                names=names, frames=preview, result=read(folder / "ANALYSIS.json")
            )
    np.savez_compressed(str(BASE / "execution_prefixes.npz"), **arrays)
    data = dict(
        test=read(BASE / "TEST_RESULTS.json"),
        validation=read(BASE / "VALIDATION_RESULTS.json"),
        runs=previews,
    )
    template = (ROOT / "course_selector/viewer.html").read_text()
    (BASE / "index.html").write_text(
        template.replace(
            "/*PAYLOAD*/", "const DATA=" + json.dumps(data, separators=(",", ":")) + ";"
        )
    )
    write(
        BASE / "PORTABLE_EVIDENCE.json",
        dict(
            physical_runs=len(jobs),
            ego_rows=n,
            prefixes_sha256=sha(BASE / "execution_prefixes.npz"),
            ego_csv_sha256=sha(BASE / "EGO_TRAJECTORIES.csv"),
            html_sha256=sha(BASE / "index.html"),
            playback="5Hz schematic rendering of recorded CARLA actor states, all actors and all executions; road-relative geometry, not camera footage, not a new physics run; actor names are explanatory overlays, never model inputs",
        ),
    )
    print("PORTABLE_EVIDENCE", len(jobs), n)


if __name__ == "__main__":
    main()
