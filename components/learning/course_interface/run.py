"""Frozen 32-run TRAIN/validation diagnostic on an exclusively owned CARLA server."""

import argparse
import copy
import json
import os
import shutil
import subprocess
from course_interface.common import ROOT, BASE, CONFIG, SOURCE, sha, write
from course_comparison.run import jobs as reference_jobs


def jobs():
    cfg = json.loads(CONFIG.read_text())
    source = {
        (j["course_group"]["context"], j["policy"]["id"]): j
        for j in reference_jobs()
        if j["course_query"] == "cue"
    }
    result = []
    for context in cfg["contexts"]:
        for controller in cfg["controllers"]:
            for period in cfg["periods_s"]:
                job = copy.deepcopy(source[context, controller])
                arm = controller + "_" + str(round(1 / period)) + "hz"
                job["policy"]["parameters"]["decision_period_s"] = period
                job["diagnostic"] = dict(
                    arm=arm,
                    kind="cadence",
                    period_s=period,
                    source_tag=source[context, controller]["tag"],
                )
                job["tag"] = context + "_" + arm
                result.append(job)
        for student in cfg["student_arms"]:
            weights = SOURCE / "teachers" / student / "student_numpy.npz"
            for approach in cfg["approaches"]:
                job = copy.deepcopy(source[context, "B"])
                arm = student + "_" + approach
                job["policy"] = dict(
                    id=arm,
                    family="STUDENT",
                    parameters=dict(
                        weights=str(weights),
                        command_delay=0.65,
                        decision_period_s=0.1,
                        approach=approach,
                    ),
                )
                job["diagnostic"] = dict(
                    arm=arm,
                    kind="student_approach",
                    student=student,
                    approach=approach,
                    weights_sha256=sha(weights),
                    source_tag=source[context, "B"]["tag"],
                )
                job["tag"] = context + "_" + arm
                result.append(job)
    for job in result:
        assert job["course_group"]["split"] in ["train", "validation"]
        job["kind"] = cfg["stage"]
    assert len(result) == cfg["physical_runs"]
    return result


def freeze():
    planned = jobs()
    paths = [
        p
        for module in [
            "course_interface",
            "course_imitation",
            "base_scenes",
            "motorway_recovery_search",
            "course_dynamics_repair",
        ]
        for p in (ROOT / module).glob("*.py")
        if module != "course_interface"
        or p.name in ["policy.py", "run.py", "common.py", "__init__.py"]
    ]
    receipt = dict(
        config_sha256=sha(CONFIG),
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths},
        student_weights={
            a: sha(SOURCE / "teachers" / a / "student_numpy.npz")
            for a in ["reference", "equal_label", "full"]
        },
        planned_runs=len(planned),
        test_runs=0,
    )
    for name, data in [("FROZEN_CONFIGURATION.json", receipt), ("JOBS.json", planned)]:
        path = BASE / name
        if path.exists():
            assert json.loads(path.read_text()) == data, "Frozen diagnostic drift: " + name
        else:
            write(path, data)
    return planned


def execute(tag):
    from base_scenes import runner, runtime
    from course_dynamics_repair.reference import assess
    from course_interface.policy import policy_factory

    job = next(j for j in freeze() if j["tag"] == tag)
    path = BASE / "runs" / tag
    if (path / "reference.json").exists():
        return
    assert not path.exists(), "Preserve partial evidence; investigate before any new attempt"
    assert shutil.disk_usage(str(ROOT)).free > 21 * 1024**3
    client = runtime.connect()
    assert not [
        a
        for a in client.get_world().get_actors()
        if a.type_id.startswith(("vehicle.", "walker.", "sensor."))
    ]
    client.load_world("Town04")
    runner.BASE = BASE
    runner.Policy = policy_factory
    path = runner.execute(job)
    assess(path)
    write(
        path / "interface_provenance.json",
        dict(
            frozen_configuration_sha256=sha(BASE / "FROZEN_CONFIGURATION.json"),
            job_sha256=sha(path / "job.json"),
            trace_sha256=sha(path / "trace.jsonl.gz"),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--execute")
    p.add_argument("--freeze-only", action="store_true")
    args = p.parse_args()
    planned = freeze()
    if args.freeze_only:
        return
    if args.execute:
        execute(args.execute)
        return
    py = str(ROOT / ".venv/bin/python")
    for context in json.loads(CONFIG.read_text())["contexts"]:
        batch = [j for j in planned if j["course_group"]["context"] == context]
        if all((BASE / "runs" / j["tag"] / "reference.json").exists() for j in batch):
            continue
        subprocess.run([py, "-m", "base_scenes.runtime", "start"], check=True)
        try:
            for job in batch:
                subprocess.run(
                    [py, "-m", "course_interface.run", "--execute", job["tag"]], check=True
                )
        finally:
            subprocess.run([py, "-m", "base_scenes.runtime", "stop"], check=True)
    print("INTERFACE_DIAGNOSTIC_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
