"""Independent every-frame native lane and physical surface support review."""

import gzip, json, os, sys
from pathlib import Path
from base_scenes.runtime import connect, write


def review(path):
    import carla

    path = Path(path)
    spec = json.loads((path / "scenario.json").read_text())
    client = connect()
    world = client.get_world()
    assert not [
        a for a in world.get_actors() if a.type_id.startswith(("vehicle.", "walker.", "sensor."))
    ], "Run review only after the simulation queue finishes"
    if not world.get_map().name.endswith("/" + spec["town"]):
        world = client.load_world(spec["town"])
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.02
    settings.no_rendering_mode = True
    world.apply_settings(settings)
    road = world.get_map()
    failures = []
    seams = []
    counts = {}
    frames = 0
    for line in gzip.open(str(path / "trace.jsonl.gz"), "rt"):
        row = json.loads(line)
        frames += 1
        for name, q in row["actors"].items():
            pedestrian = name.startswith("pedestrian_")
            lane_type = (
                carla.LaneType.Driving | carla.LaneType.Sidewalk
                if pedestrian
                else carla.LaneType.Driving
            )
            for xy in q["body"]:
                counts[name] = counts.get(name, 0) + 1
                z = q["position"][2]
                wp = road.get_waypoint(
                    carla.Location(x=xy[0], y=xy[1], z=z),
                    project_to_road=False,
                    lane_type=lane_type,
                )
                if wp is not None and abs(wp.transform.location.z - z) < 1.5:
                    continue
                hits = world.cast_ray(
                    carla.Location(x=xy[0], y=xy[1], z=z + 1),
                    carla.Location(x=xy[0], y=xy[1], z=z - 1.5),
                )
                allowed = (
                    ("Roads", "RoadLines", "Sidewalks") if pedestrian else ("Roads", "RoadLines")
                )
                good = any(str(h.label) in allowed and abs(h.location.z - z) < 1.5 for h in hits)
                record = dict(
                    time_s=row["time_s"],
                    actor=name,
                    xy=xy,
                    physical_surface_labels=[str(h.label) for h in hits],
                )
                (seams if good else failures).append(record)
    result = dict(
        frames=frames,
        body_corner_checks=counts,
        failed=failures,
        native_surface_resolved_lane_seams=seams,
        pass_all_recorded_corners=not failures,
        scope="Every 20ms recorded footprint corner, native lane lookup plus vertical physical road/sidewalk rays where lookup misses. This is not continuous swept-volume or tire-contact qualification.",
    )
    write(path / "full_road_review.json", result)
    print(
        path,
        "frames",
        frames,
        "checks",
        sum(counts.values()),
        "failures",
        len(failures),
        "physical surface resolutions",
        len(seams),
        flush=True,
    )
    return result


if __name__ == "__main__":
    for path in sys.argv[1:]:
        review(path)
    os._exit(0)
