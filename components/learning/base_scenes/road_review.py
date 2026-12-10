"""Check recorded body corners against the actual native-map driving surface."""

import gzip, json, sys, os
from pathlib import Path
from base_scenes.runtime import connect


def run(path, physical_fallback=False):
    import carla

    path = Path(path)
    world = connect().get_world()
    road = world.get_map()
    assert road.name.endswith("/Town04")
    seams = []
    failures = []
    failed_by_actor = {}
    first_failure_time = {}
    count = 0
    max_height_error = 0.0
    with gzip.open(str(path / "trace.jsonl.gz"), "rt") as f:
        for line in f:
            r = json.loads(line)
            for n, a in r["actors"].items():
                for x, y in a["body"]:
                    count += 1
                    wp = road.get_waypoint(
                        carla.Location(x=x, y=y, z=a["position"][2]),
                        project_to_road=False,
                        lane_type=carla.LaneType.Driving,
                    )
                    height = None if wp is None else abs(wp.transform.location.z - a["position"][2])
                    max_height_error = max(max_height_error, height or 0.0)
                    if (wp is None or height > 1.5) and physical_fallback:
                        hits = world.cast_ray(
                            carla.Location(x=x, y=y, z=a["position"][2] + 1),
                            carla.Location(x=x, y=y, z=a["position"][2] - 1.5),
                        )
                        if any(
                            str(h.label) in ("Roads", "RoadLines")
                            and abs(h.location.z - a["position"][2]) < 1.5
                            for h in hits
                        ):
                            seams.append(
                                dict(
                                    actor=n,
                                    time_s=r["post_time_s"],
                                    xy=[x, y],
                                    labels=[str(h.label) for h in hits],
                                )
                            )
                            continue
                    if wp is None or height > 1.5:
                        failed_by_actor[n] = failed_by_actor.get(n, 0) + 1
                        first_failure_time.setdefault(n, r["post_time_s"])
                        failures.append(
                            dict(
                                time_s=r["post_time_s"],
                                actor=n,
                                position=[x, y, a["position"][2]],
                                height_error=height,
                            )
                        )
    out = dict(
        map=road.name,
        physical_surface_fallback=physical_fallback,
        native_surface_resolved_seams=seams,
        checked_body_corners=count,
        failed_body_corners=len(failures),
        failed_by_actor=failed_by_actor,
        first_failure_time_by_actor=first_failure_time,
        first_failures=failures[:25],
        max_reference_height_difference_m=max_height_error,
        status=(
            "PASS_SAMPLED_NATIVE_ROAD_SUPPORT"
            if not failures
            else "FAIL_SAMPLED_NATIVE_ROAD_SUPPORT"
        ),
        scope="Every recorded physics frame and footprint corner; not continuous swept-volume or tyre-contact qualification.",
    )
    (path / "native_road_review.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        {
            k: v
            for k, v in out.items()
            if k not in ("native_surface_resolved_seams", "first_failures")
        },
        "resolved_surface_samples",
        len(seams),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
    sys.stdout.flush()
    os._exit(0)
