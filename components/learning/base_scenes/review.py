"""Independent diagnostics of complete recorded base encounters; no release promotion."""

import argparse, gzip, json, math
from pathlib import Path
from shapely.geometry import Polygon

G = 9.80665


def review(path):
    path = Path(path)
    with gzip.open(str(path / "trace.jsonl.gz"), "rt") as f:
        rows = [json.loads(x) for x in f]
    initial = json.loads((path / "initial.json").read_text())
    contacts = json.loads((path / "contacts.json").read_text())
    events = json.loads((path / "events.json").read_text())
    summaries = {}
    for name in initial["actors"]:
        states = [r["actors"][name] for r in rows]
        acc = [s["road_acceleration"][:2] for s in states]
        bad = sum(
            ax < -G or ax > 0.5 * G or abs(ay) > G or math.hypot(ax, ay) > G for ax, ay in acc
        )
        applied = [(r["pre_time_s"], r["applied"][name]) for r in rows]
        summaries[name] = dict(
            initial_speed_mps=initial["actors"][name]["speed_mps"],
            min_speed_mps=min(s["speed_mps"] for s in states),
            final_speed_mps=states[-1]["speed_mps"],
            min_longitudinal_accel=min(a[0] for a in acc),
            max_longitudinal_accel=max(a[0] for a in acc),
            max_combined_accel=max(math.hypot(*a) for a in acc),
            envelope_violation_samples=bad,
            first_brake_command_s=next((t for t, c in applied if c["brake"] > 0.04), None),
            min_lateral_m=min(s["d_m"] for s in states),
            max_lateral_m=max(s["d_m"] for s in states),
        )
    distances = {}
    names = list(initial["actors"])
    for r in rows:
        polys = {n: Polygon(r["actors"][n]["body"]) for n in names}
        for i, n in enumerate(names):
            for m in names[i + 1 :]:
                key = n + " / " + m
                d = polys[n].distance(polys[m])
                if key not in distances or d < distances[key]["distance_m"]:
                    distances[key] = dict(distance_m=d, time_s=r["post_time_s"])
    event_names = [e["event"] for e in events]
    checks = dict(
        all_actors_persist=all(set(r["actors"]) == set(names) for r in rows),
        clock_contiguous=all(r["post_frame"] == r["pre_frame"] + 1 for r in rows)
        and all(b["pre_frame"] == a["post_frame"] for a, b in zip(rows, rows[1:])),
        queue_boundary_reached="queue_boundary_reached" in event_names,
        lead_cutout_requested="lead_cutout_requested" in event_names,
        lead_physically_enters_left=summaries["cutout_lead"]["min_lateral_m"] < -2.5,
        right_suv_decelerates=summaries["right_lead_suv"]["initial_speed_mps"]
        - summaries["right_lead_suv"]["min_speed_mps"]
        > 5,
        all_envelopes_observed=all(
            x["envelope_violation_samples"] == 0 for x in summaries.values()
        ),
        no_actor_contacts=not contacts,
    )
    cutout = next((e["time_s"] for e in events if e["event"] == "lead_cutout_requested"), None)
    checks["near_right_fully_cleared_before_cutout"] = cutout is not None and any(
        r["post_time_s"] < cutout
        and r["actors"]["ego"]["s_m"] - r["actors"]["ego"]["extent"][0]
        > r["actors"]["right_rear_sedan"]["s_m"] + r["actors"]["right_rear_sedan"]["extent"][0]
        for r in rows
    )
    out = dict(
        status="LOCAL_DIAGNOSTIC_ONLY",
        human_review="NOT_REVIEWED",
        checks=checks,
        actors=summaries,
        contacts=contacts,
        events=events,
        pairwise_planar_body_minima=distances,
        limitations=[
            "No release qualification or numerical convergence claim.",
            "Body minima are sampled planar footprints; continuous swept clearance remains unverified.",
            "Observer inherited from Mission13: ideal body-footprint occlusion, not native scenery visibility.",
            "Road-edge support and source actor correspondence require separate site/visual review.",
        ],
        complete_recorded_seconds=rows[-1]["post_time_s"],
    )
    (path / "base_review.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(dict(run=path.name, checks=checks), indent=2))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    a = p.parse_args()
    review(a.run)
