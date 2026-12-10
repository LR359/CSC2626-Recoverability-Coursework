"""Causal request replay, first-violation timing, and paired pre-cue diagnostics."""

import argparse
import csv
import gzip
import json
import math
import time
from collections import Counter
import numpy as np
from shapely.geometry import MultiPoint
from research_selection.engine.geometry import Route, supported_margin
from motorway_recovery_search.envelope import margins
from course_imitation.data import request
from course_motorway.data import features
from course_interface.common import ROOT, BASE, SOURCE, CONFIG, sha, write
from course_interface.policy import policy_factory


def read(p):
    return json.loads(p.read_text())


def trace(p):
    with gzip.open(str(p / "trace.jsonl.gz"), "rt") as stream:
        return [json.loads(line) for line in stream]


def ego_summary(e):
    heading = math.atan2(
        math.sin(e["yaw_rad"] - e["road_heading_rad"]),
        math.cos(e["yaw_rad"] - e["road_heading_rad"]),
    )
    return dict(
        s_m=e["s_m"],
        d_m=e["d_m"],
        speed_mps=e["speed_mps"],
        heading_error_deg=math.degrees(heading),
    )


def analyze(job):
    folder = BASE / "runs" / job["tag"]
    ref = read(folder / "reference.json")
    rows = trace(folder)
    initial = read(folder / "initial.json")
    policy = policy_factory(job["policy"], job["ego_speed_kmh"] / 3.6)
    first_cue = None
    request_delta = 0.0
    first = {}
    route = Route(read(ROOT / "configs/mission13/route.json")["points"])
    road = route.corridor(10.5)
    previous = initial["actors"]
    for r in rows:
        t = r["pre_time_s"]
        o = r["observation"]
        if o is not None and policy.cue(o) and first_cue is None:
            first_cue = t
        expected = policy.step(t, o, first_cue is not None)
        actual = request(r)
        request_delta = max(
            request_delta,
            abs(expected["ax"] - actual["ax"]),
            abs(expected["target_d"] - actual["target_d"]),
        )
        states = r["actors"]
        e = states["ego"]
        post = r["post_time_s"]
        if "envelope" not in first:
            values = []
            for key in ["road_acceleration", "fd_road_acceleration"]:
                values += list(margins(*e[key][:2]).values())
            if min(values) < 0:
                first["envelope"] = post
        if "stability" not in first and abs(e["sideslip_rad"]) > 0.2:
            first["stability"] = post
        if "clearance" not in first or "road" not in first:
            hull = MultiPoint(previous["ego"]["body"] + e["body"]).convex_hull
            if (
                "road" not in first
                and supported_margin(list(hull.exterior.coords)[:-1], road) < 0.05
            ):
                first["road"] = post
            if "clearance" not in first:
                for name, actor in states.items():
                    if name == "ego":
                        continue
                    other = MultiPoint(previous[name]["body"] + actor["body"]).convex_hull
                    if hull.distance(other) < 0.3:
                        first["clearance"] = post
                        break
        previous = states
    assert first_cue == ref["query_time_s"]
    assert request_delta < 1e-5
    contacts = ref["source_evaluator"]["ego_contacts"]
    if contacts:
        first["contact"] = (min(c["frame"] for c in contacts) - rows[0]["pre_frame"]) * job["dt"]
    native = ref["native_road"].get("first_failure_time_by_actor", {}).get("ego")
    if native is not None:
        first["native_road"] = native
    bad_terminal = next(
        (
            r["t"]
            for r in ref["source_evaluator"]["terminal_checks"]
            if not r["stable"] or not r["supported_spacing"]
        ),
        None,
    )
    if bad_terminal is not None:
        first["terminal_predicate"] = bad_terminal
    cue_row = next(r for r in rows if r["pre_time_s"] >= first_cue - 1e-8)
    baseline = trace(BASE / "runs" / (job["course_group"]["context"] + "_B_50hz"))
    baseline_ref = read(
        BASE / "runs" / (job["course_group"]["context"] + "_B_50hz") / "reference.json"
    )
    limit = min(first_cue, baseline_ref["query_time_s"])
    differences = {k: [] for k in ["s_m", "d_m", "speed_mps"]}
    history_delta = 0.0
    for a, b in zip(rows, baseline):
        if a["pre_time_s"] >= limit - 1e-8:
            break
        assert a["pre_time_s"] == b["pre_time_s"]
        for key in differences:
            differences[key].append(
                abs(a["observation"]["ego"][key] - b["observation"]["ego"][key])
            )
        history_delta = max(
            history_delta,
            float(
                np.max(
                    np.abs(
                        features(a["observation"], 0.65)[0] - features(b["observation"], 0.65)[0]
                    )
                )
            ),
        )
    out = dict(
        tag=job["tag"],
        arm=job["diagnostic"]["arm"],
        context=job["course_group"]["context"],
        split=job["course_group"]["split"],
        status=ref["status"],
        margin=ref["margin"],
        quality_failures=ref["quality_failures"],
        ego_contact=ref["ego_contact"],
        terminal_pass=ref["terminal_pass"],
        negative_components=[k for k, v in ref["components"].items() if v < 0],
        query_s=first_cue,
        query_public_ego=ego_summary(cue_row["observation"]["ego"]),
        query_time_difference_from_B50_s=first_cue - baseline_ref["query_time_s"],
        pre_cue_common_prefix_end_s=limit,
        pre_cue_max_abs_difference_from_B50={
            k: max(v) if v else None for k, v in differences.items()
        },
        pre_cue_max_normalized_history_difference=history_delta,
        causal_request_replay_max_difference=request_delta,
        first_violation_times_s=first,
        first_violation_scope="Same swept-body geometry/envelope thresholds as original evaluator; native-road and terminal-predicate times retained separately. Timing associates events, not proof of causation.",
        trace_sha256=sha(folder / "trace.jsonl.gz"),
    )
    write(folder / "DIAGNOSTIC.json", out)
    return out


def offline_errors():
    outputs = []
    for arm in ["reference", "equal_label"]:
        folder = SOURCE / "teachers" / arm
        meta = read(folder / "TEACHER_DATA.json")
        data = np.load(str(folder / "teacher_v1.npz"))
        pred = np.load(str(folder / "offline_predictions.npz"))
        for record in meta["records"]:
            tag = record["tag"]
            x = data[tag + "_x"]
            y = data[tag + "_y"]
            t = data[tag + "_time"]
            q = float(t[np.flatnonzero(x[:, -1] > 0.5)[0]])
            errors = np.abs(pred[tag + "_prediction"] - y) * np.array([10.0, 7.0])
            mask = (t >= q) & (t < q + 3 - 1e-6)
            idx = np.where(mask)[0][np.argmax(errors[mask, 1])]
            outputs.append(
                dict(
                    arm=arm,
                    tag=tag,
                    split=record["split"],
                    samples=len(t),
                    critical_samples=int(mask.sum()),
                    whole_mae=errors.mean(0).tolist(),
                    critical_mae=errors[mask].mean(0).tolist(),
                    critical_max=errors[mask].max(0).tolist(),
                    worst_lateral=dict(
                        time_after_cue_s=float(t[idx] - q),
                        teacher_target_m=float(y[idx, 1] * 7),
                        student_target_m=float(pred[tag + "_prediction"][idx, 1] * 7),
                    ),
                )
            )
    write(
        BASE / "OFFLINE_CRITICAL_ERRORS.json",
        dict(
            units=["requested_acceleration_mps2", "requested_lateral_target_m"],
            scope="Frozen teacher-forced TRAIN/validation predictions only; no TEST data or new fitting",
            rows=outputs,
        ),
    )


def report(jobs):
    rows = [read(BASE / "runs" / j["tag"] / "DIAGNOSTIC.json") for j in jobs]
    counts = {
        arm: dict(Counter(r["status"] for r in rows if r["arm"] == arm))
        for arm in sorted({r["arm"] for r in rows})
    }
    out = dict(
        status="BOUNDED_INTERFACE_DIAGNOSTIC_COMPLETE",
        physical_runs=len(rows),
        test_runs=0,
        counts=counts,
        rows=rows,
        limits=[
            "Four contexts in two existing base groups; TRAIN/validation development, not a fresh test",
            "One run per context/arm; physical replay variation remains a confound",
            "Common approach changes protocol explicitly; original student outcomes retained",
            "No student refitting, selector training, or additional aggregation cycle in this diagnostic",
        ],
    )
    write(BASE / "RESULTS.json", out)
    lines = [
        "# Controller cadence and pre-cue diagnostics",
        "",
        "This is a frozen TRAIN/validation diagnostic, not a new generalization test. The earlier motorway comparison and failed test outcomes are unchanged.",
        "",
        "## Outcome counts",
        "",
        "| Arm | Supported | Refuted | Unresolved |",
        "|---|---:|---:|---:|",
    ]
    for arm, c in counts.items():
        lines.append(
            "| %s | %d | %d | %d |"
            % (arm, c.get("SUPPORTED", 0), c.get("REFUTED", 0), c.get("UNRESOLVED", 0))
        )
    lines += [
        "",
        "All four contexts retain B and R, including the known occupied validation R failure. Equal-label represents both identical learned-teacher students. Sensing, cue detection, queue insertion and low-level tracking remain 50Hz; only teacher request computation changes in the cadence test. Student updates remain 10Hz in both approach variants.",
        "",
        "## Paired physical outcomes and approach differences",
        "",
        "Pre-cue differences below compare against the newly executed B_50hz reference in the same context at matching timestamps, truncated at the earlier query. Cue state is the delivered public state before that tick; physical violations refer to post-tick measurements.",
        "",
        "| Context | Arm | Outcome | Query (s) | Query shift (s) | Max pre-cue lateral difference (m) | Max pre-cue speed difference (m/s) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| %s | %s | %s | %.2f | %+.2f | %.4f | %.4f |"
            % (
                r["context"],
                r["arm"],
                r["status"],
                r["query_s"],
                r["query_time_difference_from_B50_s"],
                r["pre_cue_max_abs_difference_from_B50"]["d_m"],
                r["pre_cue_max_abs_difference_from_B50"]["speed_mps"],
            )
        )
    lines += [
        "",
        "First violation times, query states, qualification failures and exact request-replay errors are retained in RESULTS.json. A post-contact envelope excursion is not automatically a collision cause. No unresolved run is counted as a success or a confirmed policy failure.",
        "",
        "Whole-episode and first-three-second TRAIN/validation action errors are in OFFLINE_CRITICAL_ERRORS.json. They are teacher-forced request errors, not physical position errors.",
        "",
        "Read INTERPRETATION.md for the conclusion. All 32 raw traces remain local.",
    ]
    (BASE / "RESULTS.md").write_text("\n".join(lines) + "\n")
    with (BASE / "OUTCOMES.csv").open("w", newline="") as f:
        keys = [
            "tag",
            "arm",
            "context",
            "split",
            "status",
            "margin",
            "ego_contact",
            "terminal_pass",
            "query_s",
            "query_time_difference_from_B50_s",
        ]
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: r[k] for k in keys} for r in rows)
    print(json.dumps(counts, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    jobs = read(BASE / "JOBS.json")
    offline_errors()
    while True:
        for job in jobs:
            p = BASE / "runs" / job["tag"]
            if (p / "interface_provenance.json").exists() and not (p / "DIAGNOSTIC.json").exists():
                analyze(job)
                print("ANALYZED", job["tag"], flush=True)
        completed = sum((BASE / "runs" / j["tag"] / "DIAGNOSTIC.json").exists() for j in jobs)
        if completed == len(jobs):
            break
        if not args.watch:
            return
        time.sleep(10)
    report(jobs)


if __name__ == "__main__":
    main()
