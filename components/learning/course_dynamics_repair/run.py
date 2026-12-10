"""Sequential owned-CARLA bounded enumeration, replaying prefixes physically."""

import argparse, copy, json, hashlib, os, sys, time, shutil
from pathlib import Path
from course_dynamics_repair.freeze import ROOT, BASE, CONFIG


def jobs():
    cfg = json.loads(CONFIG.read_text())
    out = []
    for group in cfg["groups"]:
        for query in cfg["queries"]:
            for policy in cfg["policies"]:
                spec = copy.deepcopy(cfg["base_spec"])
                for actor in spec["actors"]:
                    if actor["role"] in ["revealed_slow_sedan", "cutout_lead"]:
                        actor["s_offset_m"] += group["slow_gap_delta_m"]
                tag = group["id"] + "_" + query + "_" + policy["id"]
                job = dict(
                    tag=tag,
                    kind="COURSE_DIAGNOSTIC",
                    spec=spec,
                    duration=cfg["duration"],
                    dt=cfg["dt"],
                    ego_speed_kmh=cfg["ego_speed_kmh"],
                    capture=False,
                    npc_actuator_v2=cfg["npc_actuator_v2"],
                    origin="cue",
                    observation_delay=0.0,
                    command_delay=group["command_delay"],
                    traffic_parameters=dict(right_brake_phase_s=group["right_brake_phase_s"]),
                    policy=policy,
                    course_group=group,
                    course_query=query,
                )
                if query != "cue":
                    continuation = copy.deepcopy(policy)
                    continuation["parameters"]["relative_lateral_start"] = True
                    job.update(
                        policy=cfg["prefix_policy"],
                        continuation_policy=continuation,
                        successor_event="query_elapsed",
                        successor_after_s=cfg["successor_after_s"],
                    )
                out.append(job)
    return out


def execute(job):
    from base_scenes import runner, runtime
    from course_dynamics_repair.reference import assess

    runner.BASE = BASE
    assert shutil.disk_usage(str(ROOT)).free > 21 * 1024**3, "Storage generation floor"
    path = BASE / "runs" / job["tag"]
    if (path / "reference.json").exists():
        return
    if (path / "execution.json").exists():
        assess(path)
        return
    assert not path.exists(), "Incomplete attempt retained; inspect before retry"
    c = runtime.connect()
    w = c.get_world()
    assert not [
        a for a in w.get_actors() if a.type_id.startswith(("vehicle.", "walker.", "sensor."))
    ]
    c.load_world("Town04")
    started = time.time()
    path = runner.execute(job)
    hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ["course_dynamics_repair", "base_scenes", "motorway_recovery_search"]
        for p in (ROOT / folder).glob("*.py")
    }
    (path / "course_source.json").write_text(
        json.dumps(
            dict(files=hashes, config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest()),
            indent=2,
        )
    )
    assess(path)
    print("JOB_DONE", job["tag"], round(time.time() - started, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--group")
    args = parser.parse_args()
    for job in jobs()[: args.limit]:
        if args.group and job["course_group"]["id"] != args.group:
            continue
        if (BASE / "STOP_AFTER_CURRENT").exists():
            break
        execute(job)
    sys.stdout.flush()
    os._exit(0)
