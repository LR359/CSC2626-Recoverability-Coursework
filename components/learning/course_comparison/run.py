"""Frozen grouped CARLA execution; fresh workers and no outcome-dependent retries."""

import argparse, copy, json, os, subprocess, sys
from course_comparison.common import ROOT, BASE, CONFIG, sha, write


def jobs():
    cfg = json.loads(CONFIG.read_text())
    out = []
    for g in cfg["groups"]:
        for query in g["queries"]:
            for policy in cfg["policies"]:
                spec = copy.deepcopy(cfg["base_spec"])
                for a in spec["actors"]:
                    if a["role"] == "right_rear_sedan":
                        a["s_offset_m"] += g["right_rear_delta_m"]
                    if a["role"] == "right_lead_suv":
                        a["s_offset_m"] += g["right_lead_delta_m"]
                job = dict(
                    tag=g["id"] + "_" + query + "_" + policy["id"],
                    kind="COURSE_FROZEN_CORRIDOR_COMPARISON",
                    spec=spec,
                    duration=28.0,
                    dt=0.02,
                    ego_speed_kmh=g["ego_speed_kmh"],
                    capture=False,
                    npc_actuator_v2=True,
                    origin="cue",
                    observation_delay=0.0,
                    command_delay=0.65,
                    traffic_parameters=dict(right_brake_phase_s=g["right_brake_phase_s"]),
                    policy=policy,
                    course_group=dict(id=g["base_group"], split=g["split"], context=g["id"]),
                    course_query=query,
                )
                if query != "cue":
                    cont = copy.deepcopy(policy)
                    cont["parameters"]["relative_lateral_start"] = True
                    job.update(
                        policy=cfg["prefix_policy"],
                        continuation_policy=cont,
                        successor_event="query_elapsed",
                        successor_after_s=1.0,
                    )
                out.append(job)
    return out


def freeze():
    receipt = dict(
        config_sha256=sha(CONFIG),
        planned_executions=len(jobs()),
        base_groups=12,
        contexts=36,
        scope="Held-out parameter groups within one motorway construction; not independent scenario families",
        simulation_sources={
            str(p.relative_to(ROOT)): sha(p)
            for folder in ["base_scenes", "motorway_recovery_search", "course_dynamics_repair"]
            for p in (ROOT / folder).glob("*.py")
        },
        runner_sha256=sha(Path(__file__)),
    )
    path = BASE / "FROZEN_CONFIGURATION.json"
    if path.exists():
        assert json.loads(path.read_text()) == receipt, "Frozen simulator/config source drift"
    else:
        write(path, receipt)


def execute(context):
    from course_dynamics_repair import run as executor

    executor.BASE = BASE
    executor.CONFIG = CONFIG
    for job in jobs():
        if job["course_group"]["context"] == context:
            executor.execute(job)


def main():
    freeze()
    py = str(ROOT / ".venv/bin/python")
    cfg = json.loads(CONFIG.read_text())
    for g in cfg["groups"]:
        planned = [j for j in jobs() if j["course_group"]["context"] == g["id"]]
        if all((BASE / "runs" / j["tag"] / "reference.json").exists() for j in planned):
            continue
        subprocess.run([py, "-m", "base_scenes.runtime", "start"], cwd=str(ROOT), check=True)
        try:
            subprocess.run(
                [py, "-m", "course_comparison.run", "--context", g["id"]], cwd=str(ROOT), check=True
            )
        finally:
            subprocess.run([py, "-m", "base_scenes.runtime", "stop"], cwd=str(ROOT), check=True)
        print("CONTEXT_COMPLETE", g["id"], flush=True)
    print("FROZEN_CAMPAIGN_COMPLETE", len(jobs()), flush=True)


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--context")
    args = p.parse_args()
    if args.context:
        freeze()
        execute(args.context)
        sys.stdout.flush()
        os._exit(0)
    main()
