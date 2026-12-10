"""Inventory installed decorated maps and capture native site candidates."""

import json, math, queue, sys, os
from pathlib import Path
from base_scenes.runtime import connect
from motorway_recovery_search.common import write


def record_wp(w):
    t = w.transform
    return dict(
        road_id=w.road_id,
        lane_id=w.lane_id,
        s=w.s,
        lane_width=w.lane_width,
        is_junction=w.is_junction,
        position=[t.location.x, t.location.y, t.location.z],
        yaw=t.rotation.yaw,
    )


def run():
    import carla

    c = connect()
    out = Path("reports/mission16/sites")
    out.mkdir(parents=True, exist_ok=True)
    maps = c.get_available_maps()
    write(
        out / "installed_maps.json",
        dict(server=c.get_server_version(), client=c.get_client_version(), maps=maps),
    )
    for short in ("Town04", "Town03", "Town07", "Town10HD", "Town06"):
        available = [m for m in maps if m.split("/")[-1] == short]
        if not available:
            write(
                out / (short + "_unavailable.json"), dict(requested=short, status="NOT_INSTALLED")
            )
            continue
        w = c.load_world(available[0])
        s = w.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 0.02
        s.no_rendering_mode = False
        w.apply_settings(s)
        w.set_weather(carla.WeatherParameters(cloudiness=35, sun_altitude_angle=45))
        m = w.get_map()
        wps = m.generate_waypoints(15.0)
        lights = list(w.get_actors().filter("traffic.traffic_light*"))
        candidates = []
        if short == "Town03":
            for x in wps:
                if not x.is_junction:
                    continue
                if any(x.transform.location.distance(l.get_location()) < 60 for l in lights):
                    candidates.append(x)
        elif short == "Town07":
            for x in wps:
                if x.is_junction:
                    continue
                others = [x.get_left_lane(), x.get_right_lane()]
                if any(
                    y and y.lane_type == carla.LaneType.Driving and x.lane_id * y.lane_id < 0
                    for y in others
                ):
                    candidates.append(x)
        else:
            for x in wps:
                if x.is_junction:
                    continue
                left = x.get_left_lane()
                right = x.get_right_lane()
                if any(
                    y and y.lane_type == carla.LaneType.Driving and x.lane_id * y.lane_id > 0
                    for y in (left, right)
                ):
                    candidates.append(x)
        selected = []
        for x in candidates:
            if all(x.transform.location.distance(y.transform.location) > 120 for y in selected):
                selected.append(x)
            if len(selected) == 3:
                break
        records = []
        for i, x in enumerate(selected):
            rec = record_wp(x)
            rec["nearby_lights"] = [
                dict(id=l.id, position=[l.get_location().x, l.get_location().y, l.get_location().z])
                for l in lights
                if x.transform.location.distance(l.get_location()) < 80
            ]
            rec["continuation_100m"] = [record_wp(y) for y in x.next(100.0)]
            records.append(rec)
            bp = w.get_blueprint_library().find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", "1600")
            bp.set_attribute("image_size_y", "900")
            bp.set_attribute("fov", "90")
            loc = x.transform.location
            cam = w.spawn_actor(
                bp,
                carla.Transform(
                    carla.Location(x=loc.x, y=loc.y, z=loc.z + 65),
                    carla.Rotation(pitch=-90, yaw=x.transform.rotation.yaw),
                ),
            )
            q = queue.Queue()
            cam.listen(q.put)
            try:
                for tick in range(12):
                    w.tick(120)
                im = None
                while not q.empty():
                    im = q.get()
                if im is None:
                    im = q.get(timeout=30)
                im.save_to_disk(str(out / (short + "_candidate" + str(i) + ".png")))
            finally:
                cam.stop()
                cam.destroy()
        write(
            out / (short + "_candidates.json"),
            dict(
                map=m.name,
                opendrive_sha256=__import__("hashlib")
                .sha256(m.to_opendrive().encode())
                .hexdigest(),
                decorated_native_map=True,
                candidates=records,
                selection_status="SURVEY_CANDIDATES_NOT_APPROVED",
            ),
        )
        print("SURVEY", short, len(records), flush=True)
    c.load_world("Town04")


if __name__ == "__main__":
    run()
    sys.stdout.flush()
    os._exit(0)
