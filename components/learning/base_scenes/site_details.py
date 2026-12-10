"""Record chosen pilot locations, native connected lanes and visual context."""

import json, queue, sys, os, math
from pathlib import Path
from base_scenes.runtime import connect
from base_scenes.survey import record_wp
from motorway_recovery_search.common import write


def run():
    import carla
    from research_selection.engine.geometry import Route

    route = Route(json.loads(Path("configs/mission13/route.json").read_text())["points"])
    p = route.at(430, 0)
    sites = [
        ("B02", "Town03", [84, -135, 8]),
        ("B03", "Town07", [21.4, 118.4, 0]),
        ("B04", "Town10HD", [57.4, 28.3, 0]),
        ("B05", "Town04", list(p[:3])),
    ]
    c = connect()
    out = Path("reports/mission16/sites")
    for name, town, xyz in sites:
        w = c.load_world(town)
        assert w.get_map().name.endswith("/" + town)
        settings = w.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.02
        settings.no_rendering_mode = False
        w.apply_settings(settings)
        w.set_weather(carla.WeatherParameters(cloudiness=35, sun_altitude_angle=45))
        m = w.get_map()
        loc = carla.Location(x=xyz[0], y=xyz[1], z=xyz[2])
        wp = m.get_waypoint(loc)
        nearby = [x for x in m.generate_waypoints(5.0) if x.transform.location.distance(loc) < 65]
        junctions = {x.get_junction().id: x.get_junction() for x in nearby if x.is_junction}
        record = dict(
            id=name,
            map=m.name,
            position=xyz,
            nearest_lane=record_wp(wp),
            native_nearby_lanes=[record_wp(x) for x in nearby],
            junctions=[
                dict(
                    id=j.id,
                    position=[
                        j.bounding_box.location.x,
                        j.bounding_box.location.y,
                        j.bounding_box.location.z,
                    ],
                    routes=[
                        [record_wp(a), record_wp(b)]
                        for a, b in j.get_waypoints(carla.LaneType.Driving)
                    ],
                )
                for j in junctions.values()
            ],
            traffic_lights=[
                dict(id=a.id, position=[a.get_location().x, a.get_location().y, a.get_location().z])
                for a in w.get_actors().filter("traffic.traffic_light*")
                if a.get_location().distance(loc) < 80
            ],
            status="SITE_SELECTED_STORYBOARD_PENDING_EXECUTION",
            human_review="NOT_REVIEWED",
        )
        bp = w.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", "1600")
        bp.set_attribute("image_size_y", "900")
        bp.set_attribute("fov", "100")
        cam = w.spawn_actor(
            bp,
            carla.Transform(
                carla.Location(x=xyz[0], y=xyz[1], z=xyz[2] + 65),
                carla.Rotation(pitch=-90, yaw=wp.transform.rotation.yaw),
            ),
        )
        q = queue.Queue()
        cam.listen(q.put)
        try:
            for _ in range(20):
                w.tick(120)
            im = q.get(timeout=30)
            while not q.empty():
                im = q.get()
            im.save_to_disk(str(out / (name + "_site.png")))
        finally:
            cam.stop()
            cam.destroy()
        write(out / (name + "_site.json"), record)
        print("SITE", name, town, "junctions", len(junctions), flush=True)
    c.load_world("Town04")


if __name__ == "__main__":
    run()
    sys.stdout.flush()
    os._exit(0)
