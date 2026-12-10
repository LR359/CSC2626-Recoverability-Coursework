"""Sequential native-town pilots with physical control and complete compact evidence.

Policies receive only current visible geometry/velocity, never future event settings.
"""

import argparse, gzip, json, math, os, shutil, time, hashlib, traceback
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, LineString
from base_scenes.runtime import connect, write
from base_scenes.native_control import NativeTracker as Tracker
from motorway_recovery_search.envelope import state, permitted
from research_selection.engine.geometry import wrap, Route

from .common import BASE


def observations(world, actors, states, observer_name="ego"):
    """Ideal geometric tracks, including native static-scene ray occlusion.

    Range is 120m, 360 degrees. Vehicle opacity uses physical body polygons;
    native rays add scenery at sensor height. No photometric detection claims.
    """
    import carla

    ego = states[observer_name]
    origin = np.array(ego["position"])
    origin[2] += 1.6
    delivered = []
    visibility = []
    for name, a in actors.items():
        if name == observer_name:
            continue
        q = states[name]
        pos = np.array(q["position"])
        pos[2] += min(1.0, q["extent"][2])
        distance = float(np.linalg.norm(pos - origin))
        seen = False
        blockers = []
        if distance < 120:
            targets = [pos] + [np.array([p[0], p[1], pos[2]]) for p in q["body"]]
            for target in targets:
                ray = LineString([origin[:2], target[:2]])
                blocked = [
                    n
                    for n, s in states.items()
                    if n not in (observer_name, name) and ray.crosses(Polygon(s["body"]))
                ]
                if blocked:
                    blockers.extend(blocked)
                    continue
                # Start beyond the ego body; otherwise the native ray hits its own car.
                delta = target - origin
                length = float(np.linalg.norm(delta))
                start = origin + delta / max(length, 0.01) * 3.0
                hits = world.cast_ray(
                    carla.Location(*[float(x) for x in start]),
                    carla.Location(*[float(x) for x in target]),
                )
                static = []
                for hit in hits:
                    label = str(hit.label)
                    dist = hit.location.distance(carla.Location(*[float(x) for x in target]))
                    if dist > 1.5 and any(
                        t in label
                        for t in (
                            "Buildings",
                            "Walls",
                            "Fences",
                            "Vegetation",
                            "Static",
                            "Poles",
                            "TrafficSigns",
                        )
                    ):
                        static.append(label)
                if static:
                    blockers.extend(static)
                    continue
                seen = True
                break
        visibility.append(
            dict(id=a.id, visible=seen, range_m=distance, blockers=sorted(set(blockers)))
        )
        if seen:
            delivered.append(
                dict(
                    id=a.id,
                    position=q["position"],
                    velocity=q["velocity"],
                    body=q["body"],
                    speed_mps=q["speed_mps"],
                )
            )
    return delivered, visibility


def braking_cue(ego, tracks):
    yaw = ego["yaw_rad"]
    f = np.array([math.cos(yaw), math.sin(yaw)])
    r = np.array([-f[1], f[0]])
    for q in tracks:
        delta = np.array(q["position"][:2]) - np.array(ego["position"][:2])
        x = float(delta @ f)
        y = float(delta @ r)
        v = np.array(q["velocity"][:2])
        vx = float(v @ f)
        vy = float(v @ r)
        # Predict from delivered current motion only, with finite constant-velocity horizon.
        crossing = abs(vy) > 0.5 and y * vy < 0 and abs(y / vy) < 5.0
        following = abs(y) < 2.1 and vx < ego["speed_mps"] - 1.0
        if 0 < x < max(20.0, ego["speed_mps"] ** 2 / 9.0 + ego["speed_mps"] * 2.0) and (
            crossing or following
        ):
            return dict(id=q["id"], forward_m=x, lateral_m=y, crossing=crossing)
    return None


def execute(pilot, response, tag, capture=False, config_path=None):
    import carla
    from base_scenes import encounters

    out = BASE / pilot / "runs" / tag
    assert shutil.disk_usage(BASE / "B04").free > 30 * 1024**3, "Storage generation floor"
    out.mkdir(parents=True, exist_ok=False)
    c = connect()
    w = c.get_world()
    assert not [
        a for a in w.get_actors() if a.type_id.startswith(("vehicle.", "walker.", "sensor."))
    ], "Occupied world"
    town = {"B02": "Town03", "B03": "Town07", "B04": "Town10HD", "B05": "Town04"}[pilot]
    # Fresh native world clears deferred collision components from the prior episode.
    w = c.load_world(town)
    settings = w.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.02
    settings.substepping = True
    settings.max_substeps = 4
    settings.max_substep_delta_time = 0.005
    settings.no_rendering_mode = not capture
    w.apply_settings(settings)
    if config_path:
        spec = json.loads(Path(config_path).read_text())
        assert spec["id"] == pilot and spec["town"] == town, "Config/pilot/map mismatch"
        spec["routes"] = {name: Route(points) for name, points in spec["routes"].items()}
        spec["config_source"] = dict(
            path=str(config_path), sha256=hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
        )
    else:
        spec = getattr(
            encounters,
            {"B02": "junction", "B03": "rural", "B04": "pedestrian", "B05": "workzone"}[pilot],
        )(w)
    course_public = spec.get("course_pedestrian_public_interface")
    if course_public:
        assert pilot == "B04" and course_public == "timing_v1", "Unknown public interface"
        assert response in ("immediate", "nominal", "conditioned"), "Unknown pedestrian continuation"
    weather = carla.WeatherParameters.ClearNoon
    for key, value in spec["weather"].items():
        setattr(weather, key, value)
    w.set_weather(weather)
    serial = {k: v for k, v in spec.items() if k != "routes"}
    serial["routes"] = {k: r.points.tolist() for k, r in spec["routes"].items()}
    serial.update(
        response=response,
        tag=tag,
        seed=1601,
        weather_scope="APPEARANCE_ONLY",
        human_review="NOT_REVIEWED",
        parameter_status="BASE_TUNED_ONLY",
    )
    write(out / "scenario.json", serial)
    hashes = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in (
            ("base_scenes", "motorway_recovery_search", "course_pedestrian", "course_pedestrian_timing", "course_pedestrian_belief")
            if course_public
            else ("base_scenes", "motorway_recovery_search")
        )
        for p in Path(folder).glob("*.py")
    }
    write(out / "source.json", hashes)
    key = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    archive = BASE / "source_snapshots" / key
    for name, digest in hashes.items():
        dest = archive / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(name, str(dest))
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == digest
    write(out / "source_archive.json", dict(path=str(archive), sha256=key))
    actors = {}
    spawned = []
    sensors = []
    trackers = {}
    contacts = []
    events = []
    media = None
    rows = {r["name"]: r for r in spec["actors"]}
    road = w.get_map()
    signals = []
    origin_frame = 0
    frames = 0
    summary = {}
    started = time.time()

    def event(kind, t, **kwargs):
        events.append(dict(kind=kind, time_s=t, **kwargs))

    try:
        for row in spec["actors"]:
            route = spec["routes"][row["route"]]
            p = route.at(row["s"], row.get("d", 0))
            bp = w.get_blueprint_library().find(row["blueprint"])
            bp.set_attribute("role_name", "m16_" + row["name"])
            a = w.try_spawn_actor(
                bp,
                carla.Transform(
                    carla.Location(x=p[0], y=p[1], z=p[2] + 0.4),
                    carla.Rotation(yaw=math.degrees(p[3])),
                ),
            )
            assert a is not None, "Spawn failed " + row["name"]
            actors[row["name"]] = a
            spawned.append(a)
            a.apply_control(carla.VehicleControl(brake=1))
        for prop_index, prop in enumerate(spec.get("props", [])):
            p = spec["routes"]["ego"].at(prop["s"], prop["d"])
            a = w.try_spawn_actor(
                w.get_blueprint_library().find(prop["blueprint"]),
                carla.Transform(
                    carla.Location(x=p[0], y=p[1], z=p[2] + 0.05),
                    carla.Rotation(yaw=math.degrees(p[3])),
                ),
            )
            assert a is not None, "Prop spawn failed"
            spawned.append(a)
            name = "prop_" + str(prop_index)
            actors[name] = a
            rows[name] = dict(name=name, route="ego", static=True)
        for i, xyz in enumerate(spec.get("walkers", [])):
            wp = road.get_waypoint(
                carla.Location(*xyz),
                lane_type=(
                    carla.LaneType.Driving if spec.get("workers") else carla.LaneType.Sidewalk
                ),
            )
            assert wp is not None, "No native sidewalk"
            bp = w.get_blueprint_library().filter("walker.pedestrian.*")[i]
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            tf = wp.transform
            if spec.get("workers"):
                tf.location = carla.Location(*xyz)
            if i == 0 and spec.get("walker_exact_first"):
                tf.location = carla.Location(x=xyz[0], y=xyz[1], z=wp.transform.location.z)
            tf.location.z += 0.8
            a = w.try_spawn_actor(bp, tf)
            assert a is not None, "Walker spawn failed"
            name = "pedestrian_" + str(i)
            actors[name] = a
            spawned.append(a)
            rows[name] = dict(name=name, route="ego", speed=0, walker=True)
        for _ in range(60):
            w.tick(120)
        for name, a in actors.items():
            if rows[name].get("walker") or rows[name].get("static"):
                continue
            row = rows[name]
            route = spec["routes"][row["route"]]
            p = route.at(row["s"], row.get("d", 0))
            v = row["speed"]
            a.set_target_velocity(carla.Vector3D(x=v * math.cos(p[3]), y=v * math.sin(p[3])))
            a.apply_control(carla.VehicleControl(throttle=0.4 if v else 0, brake=0 if v else 0.12))
            trackers[name] = Tracker(a)
            trackers[name].cmd = dict(throttle=0.4 if v else 0, brake=0 if v else 0.12, steer=0.0)
        # Gear/driveline warm-up is unscored, followed by one documented initial pose.
        for _ in range(150):
            for name, a in actors.items():
                if rows[name].get("walker") or rows[name].get("static"):
                    continue
                row = rows[name]
                q = state(a, spec["routes"][row["route"]], road)
                ctrl, _ = trackers[name].step(
                    q,
                    spec["routes"][row["route"]],
                    row.get("d", 0),
                    max(-3, min(2, (row["speed"] - q["speed_mps"]) * 1.5)),
                )
                if row.get("gear"):
                    ctrl.update(manual_gear_shift=True, gear=row["gear"])
                a.apply_control(carla.VehicleControl(**ctrl))
            w.tick(120)
        for name, a in actors.items():
            row = rows[name]
            if row.get("walker") or row.get("static"):
                continue
            route = spec["routes"][row["route"]]
            p = route.at(row["s"], row.get("d", 0))
            v = row["speed"]
            old = a.get_transform()
            oldwp = road.get_waypoint(old.location)
            wp = road.get_waypoint(carla.Location(x=p[0], y=p[1], z=p[2]))
            height = old.location.z - oldwp.transform.location.z
            pitch = wp.transform.rotation.pitch + math.degrees(
                wrap(math.radians(old.rotation.pitch - oldwp.transform.rotation.pitch))
            )
            a.set_transform(
                carla.Transform(
                    carla.Location(x=p[0], y=p[1], z=wp.transform.location.z + height + 0.01),
                    carla.Rotation(pitch=pitch, yaw=math.degrees(p[3])),
                )
            )
            a.set_target_velocity(
                carla.Vector3D(
                    x=v * math.cos(p[3]),
                    y=v * math.sin(p[3]),
                    z=v * math.tan(math.radians(wp.transform.rotation.pitch)),
                )
            )
            a.set_target_angular_velocity(carla.Vector3D())
            a.apply_control(
                carla.VehicleControl(throttle=0.4 if v else 0, brake=0 if v else 0.12, steer=0)
            )
            trackers[name] = Tracker(a)
            trackers[name].cmd = dict(throttle=0.4 if v else 0, brake=0 if v else 0.12, steer=0.0)
        for _ in range(15):
            w.tick(120)
            for name, a in actors.items():
                row = rows[name]
                if row.get("walker") or row.get("static"):
                    continue
                q = state(a, spec["routes"][row["route"]], road)
                ctrl, _ = trackers[name].step(
                    q,
                    spec["routes"][row["route"]],
                    row.get("d", 0),
                    max(-3, min(2, (row["speed"] - q["speed_mps"]) * 1.5)),
                )
                if row.get("gear"):
                    ctrl.update(manual_gear_shift=True, gear=row["gear"])
                a.apply_control(carla.VehicleControl(**ctrl))
        for name, a in actors.items():
            if rows[name].get("static"):
                continue
            sensor = w.spawn_actor(
                w.get_blueprint_library().find("sensor.other.collision"),
                carla.Transform(),
                attach_to=a,
            )
            spawned.append(sensor)
            sensors.append(sensor)
            sensor.listen(
                lambda e, name=name: contacts.append(
                    dict(
                        role=name,
                        frame=e.frame,
                        other_id=e.other_actor.id,
                        other_type=e.other_actor.type_id,
                        impulse=[e.normal_impulse.x, e.normal_impulse.y, e.normal_impulse.z],
                    )
                )
            )
        # Explicit signal program; only selected red-crossing vehicles violate it.
        if pilot in ("B02", "B04"):
            for light in w.get_actors().filter("traffic.traffic_light*"):
                if light.get_location().distance(carla.Location(*spec["center"])) < (
                    60 if pilot == "B02" else 180
                ):
                    affected = light.get_affected_lane_waypoints()
                    northsouth = any(
                        abs(math.sin(math.radians(p.transform.rotation.yaw))) > 0.8
                        for p in affected
                    )
                    value = (
                        carla.TrafficLightState.Green
                        if (northsouth if pilot == "B02" else not northsouth)
                        else carla.TrafficLightState.Red
                    )
                    light.set_state(value)
                    light.freeze(True)
                    signals.append(
                        dict(
                            id=light.id,
                            state=str(value),
                            lanes=[
                                dict(road=p.road_id, lane=p.lane_id, yaw=p.transform.rotation.yaw)
                                for p in affected
                            ],
                        )
                    )
            assert signals, "No actual junction signals"
        write(out / "signals.json", signals)
        if capture:
            from base_scenes.media import Media

            media = Media(
                w,
                actors["ego"],
                spawned,
                sensors,
                out,
                0.02,
                scene_center=spec["center"],
                overhead_center=spec.get("overhead_center"),
                overhead_height=spec.get("overhead_height", 80),
            )
        write(
            out / "physics.json",
            {
                n: dict(
                    type=a.type_id,
                    mass=a.get_physics_control().mass,
                    wheels=[
                        dict(
                            brake_torque=w.max_brake_torque,
                            friction=w.tire_friction,
                            radius=w.radius,
                        )
                        for w in a.get_physics_control().wheels
                    ],
                )
                for n, a in actors.items()
                if not rows[n].get("walker") and not rows[n].get("static")
            },
        )
        origin_frame = w.get_snapshot().frame
        write(
            out / "origin.json",
            dict(
                frame=origin_frame,
                time_s=w.get_snapshot().timestamp.elapsed_seconds,
                initialization="Settling, driveline warmup, one initial pose/velocity reset and fixed 0.3s stabilization; no scored resets",
            ),
        )
        from base_scenes.behaviors import RuralResponse, MergeResponse

        merge_policy = MergeResponse(response)
        rural_policy = RuralResponse(response, spec.get("lane_width", 3.2))
        public_response = None
        if course_public:
            from .control import GateResponse, Delivery

            public_response = GateResponse(response, rows["ego"]["speed"], spec["timing"]["gate_s_m"], spec["belief"])
            delivery = Delivery(spec["timing"]["observation_delay_s"])
        prefix_evidence = []
        belief_cue_saved = False
        walker_released = False
        adjacent_latch = False
        latch = False
        released = False
        first_visible = {}
        maxacc = {}
        offroad = {}
        min_gap = 1e9

        def get_state(name, a):
            if not rows[name].get("walker") and not rows[name].get("static"):
                return state(a, spec["routes"][rows[name]["route"]], road)
            tf = a.get_transform()
            v = a.get_velocity()
            bb = a.bounding_box
            verts = bb.get_world_vertices(tf)
            from shapely.geometry import MultiPoint

            return dict(
                id=a.id,
                position=[tf.location.x, tf.location.y, tf.location.z],
                velocity=[v.x, v.y, v.z],
                speed_mps=math.hypot(v.x, v.y),
                body=list(MultiPoint([(p.x, p.y) for p in verts]).convex_hull.exterior.coords)[:-1],
                extent=[bb.extent.x, bb.extent.y, bb.extent.z],
            )

        with gzip.open(str(out / "trace.jsonl.gz"), "wt", compresslevel=4) as trace:
            for index in range(round(spec["duration"] / 0.02)):
                t = index * 0.02
                states = {n: get_state(n, a) for n, a in actors.items()}
                e = states["ego"]
                captured, visibility = observations(w, actors, states)
                tracks, delivery_record = delivery.step(t, captured)
                for vis in visibility:
                    if vis["visible"] and vis["id"] not in first_visible:
                        first_visible[vis["id"]] = t
                cue = braking_cue(e, tracks)
                if response == "brake" and cue and not latch and not public_response:
                    latch = True
                    event("ego_observed_brake_cue", t, **cue)
                if pilot == "B02" and not released and e["s_m"] > spec["conflict_s"] - 37:
                    released = True
                    event("cross_release_ego_distance", t, distance_m=spec["conflict_s"] - e["s_m"])
                if pilot == "B04" and not walker_released and t >= spec["timing"]["release_s"]:
                    walker_released = True
                    event("pedestrian_approach_trigger", t, ego_s_m=e["s_m"])
                rural_action = rural_policy.step(t, e, tracks) if pilot == "B03" else None
                merge_action = (
                    merge_policy.step(t, e, tracks, spec["merge_start_s"], spec["closure_s"])
                    if pilot == "B05"
                    else None
                )
                if pilot == "B04" and "adjacent" in actors:
                    adjacent_tracks, _ = observations(w, actors, states, "adjacent")
                    adjacent_cue = braking_cue(states["adjacent"], adjacent_tracks)
                    if adjacent_cue and not adjacent_latch:
                        adjacent_latch = True
                        event("adjacent_observed_brake_cue", t, **adjacent_cue)
                public_action = None
                if public_response:
                    ego_actor = actors["ego"]
                    light = (
                        ego_actor.get_traffic_light() if ego_actor.is_at_traffic_light() else None
                    )
                    red = light is not None and light.get_state() == carla.TrafficLightState.Red
                    public_action = public_response.step(t, e, tracks, red_light=red)
                    if public_action["new_query"]:
                        event("course_pedestrian_query", t, **public_action["cue"])
                        if response == "brake":
                            event("ego_observed_brake_cue", t, **public_action["cue"])
                # Prospective original-cue forecast is written before advancing physics.
                current_evidence = dict(time_s=t, actors=states, observations=tracks,
                    observation_delivery=delivery_record, public_policy=public_action,
                    commands={"ego": {"applied": dict(throttle=0.,brake=0.,steer=0.)}},
                    pre_frame=w.get_snapshot().frame, post_frame=w.get_snapshot().frame+1)
                if spec.get("mission18_confirmation") and public_action:
                    from .online import submit
                    if public_action["original_cue_s"] is not None and not belief_cue_saved:
                        submit(prefix_evidence+[current_evidence],spec,out,"cue")
                        belief_cue_saved=True
                    if public_action["new_query"]:
                        submit(prefix_evidence+[current_evidence],spec,out,"query")
                commands = {}
                for name, a in actors.items():
                    row = rows[name]
                    q = states[name]
                    if row.get("static"):
                        continue
                    if row.get("walker"):
                        if pilot == "B04" and name == "pedestrian_0" and walker_released:
                            end = spec["walker_crossing"]["end"]
                            delta = np.array(end[:2]) - q["position"][:2]
                            length = float(np.linalg.norm(delta))
                            speed = spec["walker_crossing"]["speed_mps"] if length > 0.35 else 0.0
                            direction = carla.Vector3D(
                                x=float(delta[0] / max(0.01, length)),
                                y=float(delta[1] / max(0.01, length)),
                            )
                            a.apply_control(carla.WalkerControl(direction=direction, speed=speed))
                            commands[name] = dict(
                                speed_mps=speed, direction=[direction.x, direction.y]
                            )
                        else:
                            a.apply_control(carla.WalkerControl(speed=0))
                        continue
                    target = row["speed"]
                    d = row.get("d", 0.0)
                    if pilot == "B04" and a.is_at_traffic_light():
                        light = a.get_traffic_light()
                        if light is not None and light.get_state() == carla.TrafficLightState.Red:
                            target = 0.0
                    if pilot == "B02" and name in ("van", "second"):
                        target = (8.0 if name == "van" else 7.0) if released else row["speed"]
                    if name == "ego" and latch:
                        target = 0.0
                    if pilot == "B04" and name == "adjacent" and adjacent_latch:
                        target = 0.0
                    if name == "ego" and rural_action:
                        target, d, phase = rural_action
                    if name == "ego" and merge_action:
                        target, d = merge_action
                    if pilot == "B02" and row["route"] == "ego":
                        remaining = spec["conflict_s"] + 18 - q["s_m"]
                        target = min(target, math.sqrt(max(0.0, 2 * 0.8 * (remaining - 3))))
                    ax = max(
                        -7.0, min(1.2 if row.get("gear") else 2.0, (target - q["speed_mps"]) * 1.5)
                    )
                    if name == "ego" and public_action:
                        ax, d = public_action["ax"], public_action["target_d"]
                    # Historical following is unchanged by default. Opt-in B04
                    # ego receives only PublicResponse's delivered-track law.
                    if (
                        name != "ego"
                        or (
                            response != "nominal"
                            and not (rural_action and rural_action[2] == "PASS")
                        )
                    ) and not (name == "ego" and public_action):
                        f = np.array(q["forward"][:2])
                        r = np.array([-f[1], f[0]])
                        for other, oq in states.items():
                            if (
                                other == name
                                or rows[other]["route"] != row["route"]
                                or rows[other].get("walker")
                            ):
                                continue
                            delta = np.array(oq["position"][:2]) - q["position"][:2]
                            gap = float(delta @ f) - q["extent"][0] - oq["extent"][0]
                            if (
                                0 < float(delta @ f)
                                and abs(float(delta @ r)) < q["extent"][1] + oq["extent"][1] + 0.2
                            ):
                                desired = 3 + q["speed_mps"] * 1.4
                                rel = oq["speed_mps"] - q["speed_mps"]
                                ax = min(ax, max(-7.0, 0.6 * (gap - desired) + 1.3 * rel))
                    control, info = trackers[name].step(q, spec["routes"][row["route"]], d, ax)
                    if row.get("gear"):
                        control.update(manual_gear_shift=True, gear=row["gear"])
                    a.apply_control(carla.VehicleControl(**control))
                    commands[name] = dict(applied=control, request=info)
                    lights = carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam
                    if control["brake"] > 0.01 or q["road_acceleration"][0] < -1:
                        lights |= carla.VehicleLightState.Brake
                    a.set_light_state(carla.VehicleLightState(lights))
                    aa = q["road_acceleration"]
                    maxacc[name] = max(maxacc.get(name, 0), math.hypot(aa[0], aa[1]))
                    if not permitted(aa[0], aa[1]):
                        summary.setdefault("envelope_violation_samples", {}).setdefault(name, 0)
                        summary["envelope_violation_samples"][name] += 1
                    if index % 5 == 0:
                        for xy in q["body"]:
                            wp = road.get_waypoint(
                                carla.Location(x=xy[0], y=xy[1], z=q["position"][2]),
                                project_to_road=False,
                                lane_type=carla.LaneType.Driving,
                            )
                            if wp is None or abs(wp.transform.location.z - q["position"][2]) > 1.5:
                                hits = w.cast_ray(
                                    carla.Location(x=xy[0], y=xy[1], z=q["position"][2] + 1),
                                    carla.Location(x=xy[0], y=xy[1], z=q["position"][2] - 1.5),
                                )
                                supported = any(
                                    str(hit.label) == "Roads"
                                    and abs(hit.location.z - q["position"][2]) < 1.5
                                    for hit in hits
                                )
                                summary.setdefault("lane_seam_surface_checks", []).append(
                                    dict(
                                        time_s=t,
                                        actor=name,
                                        xy=xy,
                                        road_surface=supported,
                                        hits=[str(hit.label) for hit in hits],
                                    )
                                )
                                if not supported:
                                    offroad[name] = offroad.get(name, 0) + 1
                if index % 5 == 0:
                    for name, q in states.items():
                        if name != "ego":
                            min_gap = min(min_gap, Polygon(e["body"]).distance(Polygon(q["body"])))
                current_evidence["commands"] = commands
                prefix_evidence.append(current_evidence)
                frame = w.tick(120)
                frames += 1
                if media:
                    media.frame(frame, t, index)
                trace.write(
                    json.dumps(
                        dict(
                            time_s=t,
                            pre_frame=frame - 1,
                            post_frame=frame,
                            actors=states,
                            observations=tracks,
                            captured_observations=captured,
                            observation_delivery=delivery_record,
                            visibility=visibility,
                            commands=commands,
                            signal_program=signals if index == 0 else None,
                            **({"public_policy": public_action} if public_response else {}),
                        )
                    )
                    + "\n"
                )
        if pilot == "B03":
            events.extend(rural_policy.events)
        if pilot == "B05":
            events.extend(merge_policy.events)
        write(out / "terminal_state.json", {n: get_state(n, a) for n, a in actors.items()})
        summary.update(
            completed=True,
            frames=frames,
            duration_s=frames * 0.02,
            events=events,
            contacts=contacts,
            max_combined_acceleration_mps2=maxacc,
            unsupported_body_corner_samples=offroad,
            min_sampled_ego_body_gap_m=min_gap,
            first_visible=first_visible,
            final={
                n: dict(position=q["position"], speed_mps=q["speed_mps"]) for n, q in states.items()
            },
            actor_ids={n: a.id for n, a in actors.items()},
            human_review="NOT_REVIEWED",
            numerical_status="SINGLE_TIMESTEP_PROTOTYPE",
            wall_seconds=time.time() - started,
        )
    except Exception as exc:
        summary.update(
            completed=False,
            error=str(exc),
            traceback=traceback.format_exc(),
            frames=frames,
            contacts=contacts,
            events=events,
        )
        raise
    finally:
        for s in sensors:
            try:
                s.stop()
            except RuntimeError:
                pass
        if media:
            media.close()
        for a in reversed(spawned):
            try:
                a.destroy()
            except RuntimeError:
                pass
        write(out / "result.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pilot")
    p.add_argument("response")
    p.add_argument("tag")
    p.add_argument("--capture", action="store_true")
    p.add_argument("--config")
    a = p.parse_args()
    try:
        execute(a.pilot, a.response, a.tag, a.capture, a.config)
    except Exception:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
