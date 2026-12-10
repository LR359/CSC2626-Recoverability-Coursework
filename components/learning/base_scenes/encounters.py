"""Native map construction definitions, with independent routes for every stream."""

import math
from base_scenes.native_routes import through


def junction(world):
    import carla

    road = world.get_map()
    routes = {}
    lanes = {}
    for name, rid, lid in [
        ("ego", 434, 1),
        ("cross", 383, 1),
        ("opposing", 435, -1),
        ("waiting", 384, -1),
    ]:
        wp = road.get_waypoint_xodr(rid, lid, 5.0)
        assert wp is not None
        routes[name], lanes[name] = through(wp, 100, 220)

    def station(name, x, y):
        return routes[name].project([x, y])[0]

    def row(name, route, x, y, speed, bp="vehicle.tesla.model3"):
        return dict(name=name, route=route, s=station(route, x, y), speed=speed, blueprint=bp)

    actors = [
        row("ego", "ego", 85, -72, 11.1),
        row("ahead", "ego", 85, -113, 8.3),
        row("follower", "ego", 84, -45, 11.1),
        row("screen", "opposing", 81, -112, 3.0, "vehicle.mercedes.sprinter"),
        row("van", "cross", 60, -134, 5.0, "vehicle.mercedes.sprinter"),
        row("second", "cross", 43, -134, 5.0, "vehicle.tesla.model3"),
        row("waiting", "waiting", 107, -136, 0.0, "vehicle.nissan.patrol_2021"),
        row("waiting_rear", "waiting", 124, -136, 0.0),
    ]
    return dict(
        id="B02",
        town="Town03",
        routes=routes,
        lanes=lanes,
        actors=actors,
        center=[84, -135, 8],
        duration=20.0,
        conflict_s=station("ego", 85, -133),
        cross_s=station("cross", 85, -133),
        weather=dict(cloudiness=65, sun_altitude_angle=40, wetness=20),
        walkers=[[64, -113, 8], [64, -116, 8], [104, -151, 8]],
    )


def rural(world):
    import carla

    road = world.get_map()
    wp = road.get_waypoint_xodr(62, -1, 120.0)
    ego, egolanes = through(wp, 100, 300)
    p = ego.at(205)
    forward = road.get_waypoint(carla.Location(x=p[0], y=p[1], z=p[2]))
    opposite = forward.get_left_lane()
    assert (
        opposite
        and opposite.lane_type == carla.LaneType.Driving
        and opposite.lane_id * forward.lane_id < 0
    )
    oncoming, olanes = through(opposite, 60, 300)
    actors = [
        dict(name="ego", route="ego", s=20.0, speed=14.0, blueprint="vehicle.tesla.model3"),
        dict(name="lead", route="ego", s=52.0, speed=9.0, blueprint="vehicle.mercedes.sprinter"),
        dict(name="follower", route="ego", s=0.0, speed=12.0, blueprint="vehicle.tesla.model3"),
        dict(
            name="oncoming",
            gear=2,
            route="opposing",
            s=60.0,
            speed=6.5,
            blueprint="vehicle.tesla.model3",
        ),
        dict(
            name="oncoming_follow",
            gear=2,
            route="opposing",
            s=25.0,
            speed=6.5,
            blueprint="vehicle.nissan.patrol_2021",
        ),
    ]
    return dict(
        id="B03",
        town="Town07",
        routes=dict(ego=ego, opposing=oncoming),
        lanes=dict(ego=egolanes, opposing=olanes),
        actors=actors,
        center=ego.at(80)[:3],
        duration=22.0,
        lane_width=wp.lane_width,
        pass_start_s=43.0,
        weather=dict(cloudiness=20, sun_altitude_angle=27),
        walkers=[],
    )


def pedestrian(world):
    import carla

    road = world.get_map()
    wp = road.get_waypoint_xodr(20, -1, 30.0)
    ego, lanes = through(wp, 140, 300)
    curb, clanes = through(road.get_waypoint_xodr(20, -2, 30.0), 140, 300)
    station = lambda r, x, y: r.project([x, y])[0]
    actors = [
        dict(
            name="ego",
            route="ego",
            s=station(ego, -85, 24.7),
            speed=10.0,
            blueprint="vehicle.tesla.model3",
        ),
        dict(
            name="follower",
            route="ego",
            s=station(ego, -110, 24.7),
            speed=10.0,
            blueprint="vehicle.tesla.model3",
        ),
        dict(
            name="screen_van",
            route="curb",
            s=station(curb, 16, 28.2),
            d=3.05,
            speed=0.0,
            blueprint="vehicle.mercedes.sprinter",
        ),
        dict(
            name="adjacent",
            gear=2,
            route="curb",
            s=station(curb, -83, 28.2),
            speed=9.0,
            blueprint="vehicle.nissan.patrol_2021",
        ),
        dict(
            name="downstream",
            route="ego",
            s=station(ego, 72, 24.9),
            speed=8.0,
            blueprint="vehicle.tesla.model3",
        ),
    ]
    return dict(
        id="B04",
        town="Town10HD",
        routes=dict(ego=ego, curb=curb),
        lanes=dict(ego=lanes, curb=clanes),
        actors=actors,
        center=[20, 27, 0],
        overhead_center=[-10, 27, 0],
        overhead_height=100,
        duration=28.0,
        emergence_s=station(ego, -65, 24.7),
        walker_crossing=dict(start=[23, 32.85, 0], end=[23, 24.7, 0], speed_mps=1.6),
        weather=dict(cloudiness=30, sun_altitude_angle=35),
        walker_exact_first=True,
        walkers=[[23, 32.85, 0], [10, 33, 0], [5, 33, 0]],
    )


def workzone(world):
    import json
    from pathlib import Path
    from research_selection.engine.geometry import Route

    route = Route(json.loads(Path("configs/mission13/route.json").read_text())["points"])

    def a(name, s, d, speed, bp="vehicle.tesla.model3"):
        return dict(name=name, route="ego", s=s, d=d, speed=speed, blueprint=bp)

    actors = [
        a("ego", 365, 0, 19.4),
        a("rear_truck", 325, 0, 18.0, "vehicle.carlamotors.carlacola"),
        a("gap_front", 430, -3.5, 16.7),
        a("gap_rear", 380, -3.5, 16.0),
        a("flow_front", 475, -3.5, 16.7),
        a("flow_rear", 300, -3.5, 16.0),
        a("queue_head", 640, -3.5, 4.2),
        a("queue_tail", 620, -3.5, 4.2),
        a("service", 545, 0, 0.0, "vehicle.mercedes.sprinter"),
        a("service_right", 550, 3.5, 0.0, "vehicle.mercedes.sprinter"),
    ]
    props = [
        dict(blueprint="static.prop.trafficcone01", s=float(s), d=1.5 - 3.0 * (s - 450) / 50)
        for s in range(450, 501, 5)
    ]
    props += [dict(blueprint="static.prop.warningconstruction", s=425.0, d=3.5)]
    props += [
        dict(blueprint="static.prop.streetbarrier", s=512.0, d=d) for d in [-1.0, 1.0, 3.0, 4.5]
    ]
    return dict(
        id="B05",
        town="Town04",
        routes=dict(ego=route),
        lanes={},
        actors=actors,
        center=route.at(465)[:3],
        overhead_center=route.at(510)[:3],
        overhead_height=170,
        duration=30.0,
        closure_s=510.0,
        merge_start_s=410.0,
        weather=dict(cloudiness=50, sun_altitude_angle=18),
        props=props,
        walkers=[route.at(555, 0)[:3], route.at(560, 0.8)[:3]],
        workers=True,
    )
