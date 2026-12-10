"""Independent complete-trace review for native-town construction pilots."""

import gzip, json, math, sys
from pathlib import Path
from shapely.geometry import Polygon
from motorway_recovery_search.common import write


def review(path):
    path = Path(path)
    spec = json.loads((path / "scenario.json").read_text())
    result = json.loads((path / "result.json").read_text())
    expected = set(result["actor_ids"])
    events = []
    previous = {}
    last = None
    count = 0
    envelope = {}
    gaps = {}
    speed = {}
    hidden = {}
    visible = {}
    moving = {}
    stopped = {}
    discontinuities = []
    for line in gzip.open(str(path / "trace.jsonl.gz"), "rt"):
        r = json.loads(line)
        t = r["time_s"]
        count += 1
        assert set(r["actors"]) == expected, "Actor disappeared"
        if last is not None:
            assert abs(t - last - 0.02) < 1e-7, "Missing clock sample"
        last = t
        for n, q in r["actors"].items():
            speed.setdefault(n, []).append(q["speed_mps"])
            if q["speed_mps"] > 0.5:
                moving.setdefault(n, t)
            if t > 5 and q["speed_mps"] < 0.15:
                stopped.setdefault(n, t)
            if "road_acceleration" in q:
                ax, ay = q["road_acceleration"][:2]
                if ax < -9.81 or ax > 4.905 or abs(ay) > 9.81 or math.hypot(ax, ay) > 9.81:
                    envelope[n] = envelope.get(n, 0) + 1
            if n != "ego":
                d = Polygon(q["body"]).distance(Polygon(r["actors"]["ego"]["body"]))
                gaps[n] = min(gaps.get(n, 1e9), d)
            if n in previous:
                step = (
                    math.dist(q["position"], previous[n])
                    if hasattr(math, "dist")
                    else math.sqrt(sum((a - b) ** 2 for a, b in zip(q["position"], previous[n])))
                )
                if step >= 2.0:
                    discontinuities.append(dict(time_s=t, actor=n, step_m=step))
            previous[n] = q["position"]
        for v in r["visibility"]:
            key = str(v["id"])
            if v["visible"]:
                visible.setdefault(key, t)
            elif v["range_m"] < 120:
                hidden.setdefault(key, dict(time_s=t, range_m=v["range_m"], blockers=v["blockers"]))
    support_contacts = [
        c
        for c in result["contacts"]
        if c["role"].startswith("pedestrian_")
        and c["other_type"] in ("static.sidewalk", "static.road")
        and max(abs(v) for v in c["impulse"]) == 0
    ]
    physical_contacts = [c for c in result["contacts"] if c not in support_contacts]
    out = dict(
        completed=result["completed"],
        frames=count,
        clock_continuous=True,
        actors_persistent=True,
        min_ego_body_gap_m=gaps,
        speed_range_mps={n: [min(x), max(x)] for n, x in speed.items()},
        envelope_violation_samples=envelope,
        contacts=result["contacts"],
        physical_contact_events=physical_contacts,
        ground_support_events=support_contacts,
        events=result["events"],
        within_range_hidden=hidden,
        first_visible=visible,
        first_moving=moving,
        first_stop_after_5s=stopped,
        unsupported_body_corner_samples=result["unsupported_body_corner_samples"],
        physical_checks_pass=not (
            envelope
            or physical_contacts
            or result["unsupported_body_corner_samples"]
            or discontinuities
        ),
        position_discontinuities=discontinuities,
        numerical_scope="Sampled 20ms physical prototype; no continuous collision closure",
        human_review="NOT_REVIEWED",
    )
    write(path / "independent_review.json", out)
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    review(sys.argv[1])
