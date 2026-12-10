"""Audit retained B04 traces and extract public histories without issuing new labels.

Run with the NumPy environment; CARLA is neither imported nor contacted.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/course_pedestrian"
FEATURES = [
    "ego_speed/20",
    "ego_lateral/10",
    "ego_vlong/20",
    "ego_vlat/10",
    "ego_ax/10",
    "ego_ay/10",
    "ego_yaw_rate",
    "remaining_horizon/28",
    "previous_throttle",
    "previous_brake",
    "previous_steer",
]
TRACK_FEATURES = [
    "relative_forward/120",
    "relative_right/10",
    "velocity_forward/20",
    "velocity_right/10",
    "age/4",
    "visible",
    "known",
    "body_width/4",
]
FEATURES += ["track_%d_%s" % (i, f) for i in range(7) for f in TRACK_FEATURES]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


class PublicHistory:
    """First-observation slots and stale public memory; privileged actors are ignored."""

    def __init__(self):
        self.slots = {}
        self.memory = {}
        self.previous_control = [0.0, 0.0, 0.0]

    def step(self, ego, tracks, time_s, duration):
        f = np.array(ego["forward"][:2], dtype=float)
        f /= max(np.linalg.norm(f), 1e-9)
        right = np.array([-f[1], f[0]])
        origin = np.array(ego["position"][:2])
        fresh = {q["id"] for q in tracks}
        # Coordinates, not actor IDs or authoring roles, define first-seen order.
        for q in sorted(tracks, key=lambda q: tuple(q["position"][:2])):
            if q["id"] not in self.slots:
                if len(self.slots) == 7:
                    raise ValueError("Public track capacity exceeded; no silent truncation")
                self.slots[q["id"]] = len(self.slots)
            self.memory[q["id"]] = (q, time_s)
        x = np.zeros(len(FEATURES), dtype=np.float32)
        mask = np.zeros_like(x)
        x[:11] = [
            ego["speed_mps"] / 20,
            ego["d_m"] / 10,
            ego["road_velocity"][0] / 20,
            ego["road_velocity"][1] / 10,
            ego["road_acceleration"][0] / 10,
            ego["road_acceleration"][1] / 10,
            ego["yaw_rate_radps"],
            max(0, duration - time_s) / 28,
        ] + self.previous_control
        mask[:11] = 1
        for i in range(7):
            mask[11 + 8 * i + 5 : 11 + 8 * i + 7] = 1
        for actor_id, slot in self.slots.items():
            q, last_seen = self.memory[actor_id]
            delta = np.array(q["position"][:2]) - origin
            velocity = np.array(q["velocity"][:2])
            body = np.array(q["body"])
            width = np.ptp(body @ right)
            start = 11 + 8 * slot
            x[start : start + 8] = [
                delta @ f / 120,
                delta @ right / 10,
                velocity @ f / 20,
                velocity @ right / 10,
                (time_s - last_seen) / 4,
                actor_id in fresh,
                1,
                width / 4,
            ]
            mask[start : start + 8] = 1
        return x, mask


def support_contact(contact):
    return (
        contact.get("role", "").startswith("pedestrian_")
        and contact.get("other_type") in ("static.sidewalk", "static.road")
        and all(v == 0 for v in contact.get("impulse", [1]))
    )


def prepare(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    arrays, inventory = {}, []
    for path in sorted(source.iterdir()):
        trace = path / "trace.jsonl.gz"
        if not trace.exists():
            inventory.append(
                dict(
                    tag=path.name,
                    source=str(path.relative_to(ROOT)),
                    group="B04_exposed_prototype",
                    split="development_exposed",
                    frames=0,
                    complete=False,
                    clock_continuous=False,
                    trace_sha256=None,
                    historical_sampled_physical_checks_pass=None,
                    historical_all_corners_pass=None,
                    recovery_status="UNRESOLVED",
                    qualified_learning=False,
                    public_slots=0,
                    precontact_intervals=0,
                    reasons=["TRACE_NOT_AVAILABLE", "EXPOSED_PROTOTYPE_NOT_FRESH_SPLIT"],
                    source_artifact_hashes={
                        name: digest(path / name)
                        for name in ("result.json", "scenario.json", "source.json")
                        if (path / name).exists()
                    },
                )
            )
            continue
        result = json.loads((path / "result.json").read_text())
        scenario = json.loads((path / "scenario.json").read_text())
        rows = [json.loads(line) for line in gzip.open(str(trace), "rt")]
        physical = [c for c in result.get("contacts", []) if not support_contact(c)]
        contact_frame = min((c["frame"] for c in physical), default=float("inf"))
        clock_ok = bool(rows) and all(
            abs(b["time_s"] - a["time_s"] - 0.02) < 1e-7
            and b["pre_frame"] == a["post_frame"]
            and b["post_frame"] - b["pre_frame"] == 1
            for a, b in zip(rows, rows[1:])
        )
        history, xs, masks, controls, times, before_contact = PublicHistory(), [], [], [], [], []
        for row in rows:
            x, mask = history.step(
                row["actors"]["ego"], row["observations"], row["time_s"], scenario["duration"]
            )
            c = row["commands"]["ego"]["applied"]
            action = [c[k] for k in ("throttle", "brake", "steer")]
            xs.append(x)
            masks.append(mask)
            controls.append(action)
            times.append(row["time_s"])
            before_contact.append(clock_ok and row["post_frame"] < contact_frame)
            history.previous_control = action
        tag = path.name
        arrays[tag + "_obs"] = np.array(xs, dtype=np.float32)
        arrays[tag + "_mask"] = np.array(masks, dtype=np.float32)
        arrays[tag + "_action"] = np.array(controls, dtype=np.float32)
        arrays[tag + "_time"] = np.array(times, dtype=np.float64)
        arrays[tag + "_precontact"] = np.array(before_contact, dtype=np.bool_)
        # Explicitly prohibit accidental use as qualified supervised training data.
        arrays[tag + "_qualified_learning_mask"] = np.zeros(len(rows), dtype=np.bool_)
        review_path, road_path = path / "independent_review.json", path / "full_road_review.json"
        review = json.loads(review_path.read_text()) if review_path.exists() else {}
        road = json.loads(road_path.read_text()) if road_path.exists() else {}
        inventory.append(
            dict(
                tag=tag,
                source=str(path.relative_to(ROOT)),
                group="B04_exposed_prototype",
                split="development_exposed",
                frames=len(rows),
                complete=bool(result.get("completed")),
                clock_continuous=clock_ok,
                trace_sha256=digest(trace),
                scenario_sha256=digest(path / "scenario.json"),
                historical_sampled_physical_checks_pass=review.get("physical_checks_pass"),
                historical_all_corners_pass=road.get("pass_all_recorded_corners"),
                physical_contact_events=len(physical),
                public_slots=len(history.slots),
                precontact_intervals=sum(before_contact),
                recovery_status="UNRESOLVED",
                qualified_learning=False,
                reasons=[
                    "EXPOSED_PROTOTYPE_NOT_FRESH_SPLIT",
                    "PRIVILEGED_EGO_FOLLOWING_LAYER",
                    "NO_PROSPECTIVE_FINITE_MODE_PROFILE",
                    "NO_COURSE_REFERENCE_QUALIFICATION",
                ],
                source_artifact_hashes={
                    name: digest(path / name)
                    for name in (
                        "result.json",
                        "independent_review.json",
                        "full_road_review.json",
                        "source.json",
                    )
                    if (path / name).exists()
                },
            )
        )
    np.savez_compressed(str(output / "prototype_histories.npz"), **arrays)
    report = dict(
        schema="course_pedestrian_preparation_v1",
        scope="DEVELOPMENT_ONLY_NO_NEW_EXECUTION",
        features=FEATURES,
        dt_s=0.02,
        action_alignment="Action at observation t applies to t->t+0.02; final next observation absent",
        inventory=inventory,
        attempts=len(inventory),
        available_traces=sum(r["trace_sha256"] is not None for r in inventory),
        independent_exposed_groups=1,
        qualified_learning_runs=0,
        fresh_validation_groups=0,
        fresh_test_groups=0,
        historical_sampled_physical_pass=sum(
            r["historical_sampled_physical_checks_pass"] is True for r in inventory
        ),
        historical_all_corners_pass=sum(
            r["historical_all_corners_pass"] is True for r in inventory
        ),
        histories_sha256=digest(output / "prototype_histories.npz"),
        source_sha256=digest(__file__),
        caution="Public observations are causally extracted, but old behavior policy has a privileged following layer. No old outcome is a new coursework label.",
    )
    write(output / "PREPARATION_AUDIT.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "attempts",
                    "qualified_learning_runs",
                    "historical_sampled_physical_pass",
                    "historical_all_corners_pass",
                )
            }
        )
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=str(ROOT / "reports/mission16/B04/runs"))
    p.add_argument("--output", default=str(BASE))
    a = p.parse_args()
    prepare(a.source, a.output)
