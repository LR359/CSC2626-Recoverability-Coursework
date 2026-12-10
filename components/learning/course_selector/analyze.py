"""Separate the class decision, checked support, and actual physical outcome."""

import argparse
import csv
import gzip
import json
from collections import Counter
import numpy as np
from course_selector.common import ROOT, BASE, SOURCE, CONFIG, OPTIONS, read, sha, write, immutable
from course_selector.run import planned
from course_selector.runtime import policy_factory
from course_imitation.data import request
from course_motorway.data import features


def trace(folder):
    with gzip.open(str(folder / "trace.jsonl.gz"), "rt") as stream:
        return [json.loads(line) for line in stream]


PREFIX_CACHE = {}


def prefix(folder, rows=None):
    key = str(folder)
    if rows is None and key in PREFIX_CACHE:
        return PREFIX_CACHE[key]
    ref = read(folder / "reference.json")
    q = ref["query_time_s"]
    if rows is None:
        rows = trace(folder)
    if q is None:
        return None
    qi = next(i for i, r in enumerate(rows) if r["pre_time_s"] >= q - 1e-8)
    ids = sorted(set(list(range(0, qi + 1, 5)) + [qi]))
    states = rows[qi - 1]["actors"] if qi else read(folder / "initial.json")["actors"]
    result = dict(
        query=q,
        public=np.array([features(rows[i]["observation"], 0.65)[0] for i in ids]),
        states={k: (v["position"], v["speed_mps"]) for k, v in states.items()},
    )
    PREFIX_CACHE[key] = result
    return result


def align(a, b):
    if a is None or b is None:
        return dict(pass_alignment=False, reason="missing cue")
    clock = abs(a["query"] - b["query"])
    pos = max(
        float(np.linalg.norm(np.array(v[0]) - b["states"][k][0])) for k, v in a["states"].items()
    )
    speed = max(abs(v[1] - b["states"][k][1]) for k, v in a["states"].items())
    equal_shape = a["public"].shape == b["public"].shape
    columns = [11 + 8 * i + j for i in range(11) for j in [6, 7]]
    masks = bool(equal_shape and np.array_equal(a["public"][:, columns], b["public"][:, columns]))
    diff = float(abs(a["public"] - b["public"]).max()) if equal_shape else None
    tol = read(ROOT / "configs/course_comparison/frozen_v1.json")["profile_match_tolerance"]
    passed = (
        clock <= tol["max_query_time_s"]
        and pos <= tol["max_position_m"]
        and speed <= tol["max_speed_mps"]
        and masks
        and diff <= tol["max_normalized_observation_difference"]
    )
    return dict(
        pass_alignment=bool(passed),
        max_query_time_s=clock,
        max_position_m=pos,
        max_speed_mps=speed,
        public_visibility_masks_equal=masks,
        max_normalized_observation_difference=diff,
        approximate_replayed_history=True,
    )


def reference_path(context, option, validation=False):
    return (
        SOURCE / "runs" / (context + "_cue_" + option)
        if validation
        else BASE / "runs" / (context + "_library_" + option)
    )


def analyze(job, validation=False):
    folder = BASE / "runs" / job["tag"]
    ref = read(folder / "reference.json")
    rows = trace(folder)
    policy = policy_factory(job["policy"], job["ego_speed_kmh"] / 3.6)
    cue = None
    delta = 0.0
    decisions = []
    for row in rows:
        t = row["pre_time_s"]
        packet = row["observation"]
        if packet is not None and policy.cue(packet) and cue is None:
            cue = t
        expected = policy.step(t, packet, cue is not None)
        actual = request(row)
        delta = max(
            delta,
            abs(actual["ax"] - expected["ax"]),
            abs(actual["target_d"] - expected["target_d"]),
        )
    assert cue == ref["query_time_s"] and delta < 1e-5
    commits = [e for e in read(folder / "events.json") if e["event"] == "controller_commitment"]
    if job["policy"]["family"] == "SELECTOR":
        assert len(commits) == 1
        assert commits == policy.events
    arm = job["selector_experiment"]["arm"]
    selected = (
        commits[0]["selected"]
        if commits
        else job["policy"]["family"] if arm.startswith("library_") else None
    )
    context = job["course_group"]["context"]
    own_prefix = prefix(folder, rows)
    baseline = reference_path(context, "B", validation)
    baseline_prefix = prefix(baseline)
    alignment = align(own_prefix, baseline_prefix)
    supports = {}
    for option in OPTIONS:
        path = reference_path(context, option, validation)
        record = read(path / "reference.json")
        matched = align(own_prefix, prefix(path))
        supports[option] = dict(
            status=record["status"] if matched["pass_alignment"] else "UNRESOLVED",
            raw_status=record["status"],
            alignment=matched,
            source_sha256=sha(path / "reference.json"),
        )
    pre_d = []
    pre_speed = []
    # Aligned public histories at every 10Hz sample, physical corner states at cue.
    for a, b in zip(own_prefix["public"], baseline_prefix["public"]):
        pre_d.append(abs(float(a[1] - b[1])) * 7)
        pre_speed.append(abs(float(a[0] - b[0])) * 35)
    ax = np.array([r["actors"]["ego"]["road_acceleration"][0] for r in rows])
    ay = np.array([r["actors"]["ego"]["road_acceleration"][1] for r in rows])
    out = dict(
        tag=job["tag"],
        context=context,
        group=job["course_group"]["id"],
        split=job["course_group"]["split"],
        arm=arm,
        status=ref["status"],
        margin=ref["margin"],
        negative_components=[k for k, v in ref["components"].items() if v < 0],
        quality_failures=ref["quality_failures"],
        ego_contact=ref["ego_contact"],
        terminal_pass=ref["terminal_pass"],
        progress_m=ref["progress_m"],
        query_time_s=cue,
        selected=selected,
        probabilities=commits[0]["probabilities"] if commits else None,
        commitments=len(commits),
        selected_reference_status=supports[selected]["status"] if selected else None,
        reference_options=supports,
        alignment_to_B=alignment,
        pre_cue_max_lateral_difference_m=max(pre_d),
        pre_cue_max_speed_difference_mps=max(pre_speed),
        causal_request_replay_max_difference=delta,
        comfort=dict(
            rms_long_accel_mps2=float(np.sqrt(np.mean(ax**2))),
            rms_lateral_accel_mps2=float(np.sqrt(np.mean(ay**2))),
            rms_long_jerk_mps3=float(np.sqrt(np.mean((np.diff(ax) / 0.02) ** 2))),
        ),
        trace_sha256=sha(folder / "trace.jsonl.gz"),
    )
    write(folder / "ANALYSIS.json", out)
    print(job["tag"], selected, out["selected_reference_status"], ref["status"], flush=True)
    return out


def summarize(rows):
    return {
        a: dict(
            outcomes=dict(Counter(r["status"] for r in rows if r["arm"] == a)),
            selections=dict(
                Counter(r["selected"] for r in rows if r["arm"] == a and r["selected"])
            ),
            selected_reference_support=dict(
                Counter(
                    r["selected_reference_status"] for r in rows if r["arm"] == a and r["selected"]
                )
            ),
            contacts=sum(r["ego_contact"] for r in rows if r["arm"] == a),
            mean_progress_m=float(np.mean([r["progress_m"] for r in rows if r["arm"] == a])),
            mean_supported_progress_m=(
                float(
                    np.mean(
                        [
                            r["progress_m"]
                            for r in rows
                            if r["arm"] == a and r["status"] == "SUPPORTED"
                        ]
                    )
                )
                if any(r["arm"] == a and r["status"] == "SUPPORTED" for r in rows)
                else None
            ),
        )
        for a in dict.fromkeys(r["arm"] for r in rows)
    }


def validation():
    rows = [analyze(j, True) for j in planned("validation")]
    result = dict(
        complete=True,
        causal_replay_pass=all(r["causal_request_replay_max_difference"] < 1e-5 for r in rows),
        summary=summarize(rows),
        rows=rows,
        scope="Two existing development contexts, one validation base group; no physical checkpoint selection",
    )
    immutable(BASE / "VALIDATION_RESULTS.json", result)


def checked_reference():
    jobs = planned("test_library")
    choices = {}
    for context in dict.fromkeys(j["course_group"]["context"] for j in jobs):
        bp = prefix(reference_path(context, "B"))
        entries = {}
        for option in OPTIONS:
            path = reference_path(context, option)
            r = read(path / "reference.json")
            a = align(bp, prefix(path))
            entries[option] = dict(
                status=r["status"], alignment=a, reference_sha256=sha(path / "reference.json")
            )
        support = [
            o
            for o in OPTIONS
            if entries[o]["status"] == "SUPPORTED" and entries[o]["alignment"]["pass_alignment"]
        ]
        choices[context] = dict(
            selected=support[0] if support else "B",
            supported_options=support,
            default_without_support=not support,
            options=entries,
            checks=3,
            rule="Uniform supported target, B/R/BR deterministic tie; if none supported execute unverified B and explicitly report it; offline retrospective reference, not an online deployable oracle",
        )
    immutable(BASE / "TEST_REFERENCE_CHOICES.json", choices)


def test():
    jobs = planned("test_library") + planned("test_execution")
    rows = [analyze(j) for j in jobs]
    out = dict(
        complete=True,
        causal_replay_pass=all(r["causal_request_replay_max_difference"] < 1e-5 for r in rows),
        summary=summarize(rows),
        group_summaries={
            g: summarize([r for r in rows if r["group"] == g])
            for g in sorted({r["group"] for r in rows})
        },
        rows=rows,
        base_groups=3,
        contexts=9,
        scope="Fresh held-out parameter configurations within the same constructed motorway family, single execution per arm/context; not nine independent scenarios",
    )
    write(BASE / "TEST_RESULTS.json", out)
    with (BASE / "OUTCOMES.csv").open("w", newline="") as f:
        keys = [
            "tag",
            "context",
            "group",
            "split",
            "arm",
            "selected",
            "selected_reference_status",
            "status",
            "ego_contact",
            "progress_m",
            "margin",
        ]
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["validation", "choices", "test"])
    a = p.parse_args()
    {"validation": validation, "choices": checked_reference, "test": test}[a.stage]()
