"""Public-observation-only tensors and independently executed query profiles."""

import gzip, json, hashlib, math
from pathlib import Path
import numpy as np
from course_comparison.common import ROOT, BASE, CONFIG
from course_comparison.run import jobs

# No actor role, simulator ID, scenario variation, future event, or outcome is an input.
EGO = [
    "speed_mps",
    "d_m",
    "road_lateral_velocity",
    "long_acceleration",
    "lateral_acceleration",
    "yaw_rate_radps",
    "remaining_horizon",
    "command_delay",
]
OBJECT = [
    "relative_s",
    "relative_d",
    "speed",
    "relative_lateral_speed",
    "observed_acceleration",
    "age",
    "visible",
    "known",
]
FEATURES = (
    EGO
    + ["previous_" + x for x in ["throttle", "brake", "steer"]]
    + ["track%d_%s" % (i, f) for i in range(11) for f in OBJECT]
)
DESC = [
    "brake_g",
    "stage_s",
    "duration_s",
    "lateral_target_m",
    "secondary_response",
    "brake_hold",
    "relative_lateral_start",
    "hold_nearest_lane_at_start",
]


def features(packet, delay):
    e = packet["ego"]
    v = [
        e["speed_mps"] / 35,
        e["d_m"] / 7,
        e["road_velocity"][1] / 10,
        e["road_acceleration"][0] / 10,
        e["road_acceleration"][1] / 10,
        e["yaw_rate_radps"],
        packet["remaining_horizon_s"] / 28,
        delay,
    ]
    v += [packet["previous_applied"].get(k, 0.0) for k in ["throttle", "brake", "steer"]]
    # Value dimensions of never-observed objects are masked for reconstruction.
    mask = [1.0] * len(v)
    visible = {a["track"] for a in packet["objects"]}
    memory = {a["track"]: a for a in packet.get("memory", packet["objects"])}
    for track in range(11):
        a = memory.get(track)
        if a is None:
            v += [0.0] * 8
            mask += [0.0] * 6 + [1.0, 1.0]
            continue
        h = e["road_heading_rad"]
        lat = -math.sin(h) * a["velocity"][0] + math.cos(h) * a["velocity"][1]
        acc = a.get("observed_long_accel_mps2")
        v += [
            (a["s_m"] - e["s_m"]) / 150,
            (a["d_m"] - e["d_m"]) / 7,
            a["speed_mps"] / 35,
            (lat - e["road_velocity"][1]) / 10,
            0.0 if acc is None else acc / 10,
            (packet["delivery_time_s"] - a["capture_time_s"]) / 4,
            float(track in visible),
            1.0,
        ]
        mask += [1.0, 1.0, 1.0, 1.0, float(acc is not None), 1.0, 1.0, 1.0]
    return np.asarray(v, dtype=np.float32), np.asarray(mask, dtype=np.float32)


def descriptor(d, continuation=False):
    p = d["parameters"]
    f = d["family"]
    return np.array(
        [
            p["brake_g"],
            p["stage"] if f == "BR" else 0.0,
            p["duration"] if f != "B" else 0.0,
            0.0 if f == "B" else 0.5,
            float(p["secondary_response"]),
            float(f == "B"),
            float(p.get("relative_lateral_start", False)),
            float(continuation),
        ],
        dtype=np.float32,
    )


def build():
    cfg = json.loads(CONFIG.read_text())
    tensors = {}
    records = []
    histories = {}
    refs = {}
    for job in jobs():
        path = BASE / "runs" / job["tag"]
        ref = json.loads((path / "reference.json").read_text())
        refs[job["tag"]] = ref
        with gzip.open(str(path / "trace.jsonl.gz"), "rt") as f:
            rows = [json.loads(x) for x in f]
        q = ref["query_time_s"]
        qi = (
            min(range(len(rows)), key=lambda i: abs(rows[i]["pre_time_s"] - q))
            if q is not None
            else 0
        )
        original_qi = (
            min(
                range(len(rows)), key=lambda i: abs(rows[i]["pre_time_s"] - ref["original_query_s"])
            )
            if ref["original_query_s"] is not None
            else 0
        )
        indices = sorted(set(list(range(0, len(rows), 5)) + [qi, original_qi]))
        x, m = zip(*(features(rows[i]["observation"], job["command_delay"]) for i in indices))
        a = []
        for i, j in zip(indices, indices[1:]):
            # Exact applied controls for every physical tick until the next observation.
            controls = []
            for k in range(i, j):
                info = rows[k]["control_info"]["ego"]
                queue = info.get("queue", [])
                requested = info.get("raw_request") or (
                    queue[-1]["request"] if queue else info["request"]
                )
                controls.append(
                    [rows[k]["applied"]["ego"][c] for c in ["throttle", "brake", "steer"]]
                    + [requested["ax"] / 10.0, requested["target_d"] / 7.0, 1.0]
                )
            assert 0 < len(controls) <= 5
            a.append(
                np.asarray(controls + [[0.0] * 6] * (5 - len(controls)), dtype=np.float32).reshape(
                    -1
                )
            )
        contacts = json.loads((path / "contacts.json").read_text())
        first = min((c["frame"] for c in contacts), default=10**20)
        valid = np.array([rows[j]["pre_frame"] < first for j in indices[1:]], dtype=np.float32)
        if not ref["resolved"]:
            valid[:] = 0.0  # malformed or unresolved scene dynamics are not training targets
        k = job["tag"]
        tensors[k + "_obs"] = np.asarray(x)
        tensors[k + "_mask"] = np.asarray(m)
        tensors[k + "_action"] = np.asarray(a)
        tensors[k + "_valid"] = valid
        tensors[k + "_time"] = np.array([rows[i]["pre_time_s"] for i in indices], dtype=np.float32)
        records.append(
            dict(
                tag=k,
                group=job["course_group"]["id"],
                context=job["course_group"]["context"],
                split=job["course_group"]["split"],
                query=job["course_query"],
                policy=(job.get("continuation_policy") or job["policy"])["id"],
                query_index=indices.index(qi),
                original_query_index=indices.index(original_qi),
                query_time=q,
                status=ref["status"],
                evidence_status="INVALID_SCENE" if ref["quality_failures"] else ref["status"],
                quality_failures=ref["quality_failures"],
                resolved=bool(ref["resolved"] and rows[qi]["pre_frame"] < first),
                history_before_any_contact=bool(rows[qi]["pre_frame"] < first),
                margin=float(np.clip(ref["margin"], -2, 2)),
                raw_margin=ref["margin"],
                components=ref["components"],
                progress_m=ref["progress_m"],
                descriptor=descriptor(
                    job.get("continuation_policy") or job["policy"],
                    continuation=bool(job.get("continuation_policy")),
                ).tolist(),
                trace_sha256=hashlib.sha256((path / "trace.jsonl.gz").read_bytes()).hexdigest(),
            )
        )
        # Store only pre-query physical state for numerical replay-alignment audit;
        # this privileged structure is never serialized into model inputs.
        pre = rows[max(0, qi - 1)]["actors"]
        histories[k] = dict(
            query=q,
            actors={n: (s["position"], s["speed_mps"]) for n, s in pre.items()},
            prefix_obs=[
                features(rows[i]["observation"], job["command_delay"])[0]
                for i in range(0, qi + 1, 5)
            ],
        )
        print("TENSORS", k, ref["status"], flush=True)
    profiles = []
    for group in cfg["groups"]:
        for query in group["queries"]:
            rs = [r for r in records if r["context"] == group["id"] and r["query"] == query]
            anchor = next(r for r in rs if r["policy"] == "BR")
            h = histories[anchor["tag"]]
            pos = speed = clock = obs = 0.0
            public_masks_equal = True
            visibility_columns = [11 + 8 * i + j for i in range(11) for j in (6, 7)]
            for r in rs:
                other = histories[r["tag"]]
                if h["query"] is None or other["query"] is None:
                    clock = 1e9
                    continue
                clock = max(clock, abs(h["query"] - other["query"]))
                for n, (p, v) in h["actors"].items():
                    pp, vv = other["actors"][n]
                    pos = max(pos, float(np.linalg.norm(np.array(p) - pp)))
                    speed = max(speed, abs(v - vv))
                if len(h["prefix_obs"]) == len(other["prefix_obs"]):
                    public_masks_equal &= bool(
                        np.array_equal(
                            np.array(h["prefix_obs"])[:, visibility_columns],
                            np.array(other["prefix_obs"])[:, visibility_columns],
                        )
                    )
                    obs = max(
                        obs, float(np.max(np.abs(np.array(h["prefix_obs"]) - other["prefix_obs"])))
                    )
                else:
                    obs = max(obs, 1e9)
                    public_masks_equal = False
            tol = cfg["profile_match_tolerance"]
            matched = (
                pos <= tol["max_position_m"]
                and speed <= tol["max_speed_mps"]
                and clock <= tol["max_query_time_s"]
                and public_masks_equal
                and obs <= tol["max_normalized_observation_difference"]
            )
            # No exact common-history/robustness claim. Numerical replay grouping is
            # explicitly approximate; full history difference now gates the profile.
            profiles.append(
                dict(
                    id=group["id"] + "_" + query,
                    group=group["base_group"],
                    context=group["id"],
                    split=group["split"],
                    query=query,
                    anchor=anchor["tag"],
                    query_index=anchor["query_index"],
                    members=[r["tag"] for r in rs],
                    margins=[r["margin"] for r in rs],
                    mask=[bool(r["resolved"] and matched) for r in rs],
                    alignment=dict(
                        max_position_m=pos,
                        max_speed_mps=speed,
                        max_query_time_s=clock,
                        max_normalized_observation_difference=obs,
                        within_declared_tolerance=matched,
                        public_visibility_masks_equal=public_masks_equal,
                    ),
                    approximate_replayed_history=True,
                )
            )
    BASE.mkdir(exist_ok=True)
    np.savez_compressed(str(BASE / "dataset_v1.npz"), **tensors)
    meta = dict(
        features=FEATURES,
        action_channels_per_tick=[
            "applied_throttle",
            "applied_brake",
            "applied_steer",
            "requested_ax_div10",
            "requested_d_div7",
            "valid",
        ],
        descriptor_features=DESC,
        records=records,
        profiles=profiles,
        config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        input_contract="Delivered observation whitelist and exact applied control sequence only; no simulator roles or scenario parameters",
        post_contact_transitions="masked from first ANY actor contact",
        label_contract="Full original 28s horizon, including prefix violations; independently executed suffix alternatives; approximate replay alignment audited",
        splits={
            s: sorted({r["group"] for r in records if r["split"] == s})
            for s in ["train", "validation", "test"]
        },
    )
    (BASE / "dataset_v1.json").write_text(json.dumps(meta, indent=2) + "\n")
    assert all(
        not (set(meta["splits"][a]) & set(meta["splits"][b]))
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]
    )
    print("DATASET_COMPLETE", len(records), len(profiles), flush=True)


if __name__ == "__main__":
    build()
