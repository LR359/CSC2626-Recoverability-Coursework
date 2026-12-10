"""Owned sequential CARLA execution with validation before fresh grouped TEST."""

import argparse
import copy
import os
import shutil
import subprocess
from course_selector.common import ROOT, BASE, SOURCE, CONFIG, OPTIONS, read, sha, immutable, write
from course_comparison.run import jobs as old_jobs


def protected():
    folders = [
        "course_selector",
        "course_interface",
        "course_imitation",
        "course_motorway",
        "course_comparison",
        "base_scenes",
        "motorway_recovery_search",
        "course_dynamics_repair",
    ]
    return {
        str(p.relative_to(ROOT)): sha(p)
        for f in folders
        for p in (ROOT / f).glob("*.py")
        if f != "course_selector"
        or p.name
        in ["__init__.py", "common.py", "runtime.py", "model.py", "data.py", "train.py", "run.py"]
    }


def prefreeze():
    paths = (
        [SOURCE / "dataset_v1.json"]
        + list((SOURCE / "models").glob("*/results.json"))
        + list((SOURCE / "models").glob("*/model.pt"))
        + list((SOURCE / "teachers").glob("*/student_numpy.npz"))
    )
    receipt = dict(
        protocol_sha256=sha(CONFIG),
        source_sha256=protected(),
        input_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths},
    )
    immutable(BASE / "PRETRAIN_FREEZE.json", receipt)
    return receipt


def models():
    result = {}
    for arm in read(BASE / "DATASET.json")["unique_arms"]:
        folder = BASE / "models" / arm
        summary = read(folder / "TRAINING_SUMMARY.json")
        assert sha(folder / "selector_numpy.npz") == summary["numpy_sha256"]
        result[arm] = summary["numpy_sha256"]
    return result


def base_jobs(stage):
    cfg = read(CONFIG)
    old = {
        j["course_group"]["context"]: j
        for j in old_jobs()
        if j["course_query"] == "cue" and j["policy"]["id"] == "B"
    }
    if stage == "validation":
        return [copy.deepcopy(old[c]) for c in cfg["validation_contexts"]]
    result = []
    old_parameters = {
        (j["ego_speed_kmh"], j["traffic_parameters"]["right_brake_phase_s"]) for j in old.values()
    }
    for i, (speed, phase) in enumerate(cfg["fresh_test_plan"]["base_parameters"]):
        assert (speed, phase) not in old_parameters
        for corridor in cfg["fresh_test_plan"]["corridors"]:
            job = copy.deepcopy(old["c00_" + corridor])
            context = "s%02d_%s" % (i, corridor)
            job.update(
                ego_speed_kmh=speed,
                traffic_parameters=dict(right_brake_phase_s=phase),
                course_group=dict(id="s%02d" % i, split="fresh_test", context=context),
            )
            result.append(job)
    return result


def make_job(base, arm, selected=None):
    job = copy.deepcopy(base)
    library = read(ROOT / "configs/course_comparison/frozen_v1.json")["policies"]
    if arm.startswith("library_"):
        job["policy"] = copy.deepcopy(library[OPTIONS.index(arm[8:])])
    elif arm.startswith("continuous_"):
        teacher = arm[len("continuous_") :]
        job["policy"] = dict(
            id=arm,
            family="STUDENT",
            parameters=dict(
                weights=str(SOURCE / "teachers" / teacher / "student_numpy.npz"),
                command_delay=0.65,
                decision_period_s=0.1,
                approach="common",
            ),
        )
    else:
        params = dict(library=library, tie_tolerance=read(CONFIG)["tie_tolerance"])
        if arm == "checked_reference":
            assert selected in OPTIONS
            params["selected"] = selected
        else:
            params["weights"] = str(BASE / "models" / arm / "selector_numpy.npz")
        job["policy"] = dict(id=arm, family="SELECTOR", parameters=params)
    job["tag"] = job["course_group"]["context"] + "_" + arm
    job["kind"] = "COURSE_COMMITTED_SELECTOR"
    job["selector_experiment"] = dict(arm=arm, protocol_sha256=sha(CONFIG))
    return job


def planned(stage):
    prefreeze()
    arms = read(BASE / "DATASET.json")["unique_arms"]
    if stage == "validation":
        jobs = [make_job(b, a) for b in base_jobs(stage) for a in arms]
    elif stage == "test_library":
        jobs = [make_job(b, "library_" + a) for b in base_jobs("test") for a in OPTIONS]
    else:
        choices = read(BASE / "TEST_REFERENCE_CHOICES.json")
        jobs = [
            make_job(b, a, choices[b["course_group"]["context"]]["selected"])
            for b in base_jobs("test")
            for a in ["checked_reference"]
            + arms
            + ["continuous_reference", "continuous_equal_label"]
        ]
    immutable(BASE / (stage.upper() + "_JOBS.json"), jobs)
    return jobs


def freeze(stage):
    prefreeze()
    receipt = dict(protocol_sha256=sha(CONFIG), source_sha256=protected(), models=models())
    if stage != "validation":
        val = read(BASE / "VALIDATION_RESULTS.json")
        assert val["complete"] and val["causal_replay_pass"]
        receipt["validation_results_sha256"] = sha(BASE / "VALIDATION_RESULTS.json")
        receipt["groups"] = [j["course_group"] for j in base_jobs("test")]
        receipt["base_jobs"] = base_jobs("test")
        receipt["freeze_policy"] = (
            "Weights and protocol unchanged after physical validation; no outcome-dependent retries"
        )
    immutable(
        BASE / ("VALIDATION_FREEZE.json" if stage == "validation" else "FRESH_TEST_FREEZE.json"),
        receipt,
    )
    return planned(stage)


def execute(stage, tag):
    from base_scenes import runner, runtime
    from course_dynamics_repair.reference import assess
    from course_selector.runtime import policy_factory

    job = next(j for j in freeze(stage) if j["tag"] == tag)
    folder = BASE / "runs" / tag
    if (folder / "reference.json").exists():
        return
    assert not folder.exists(), "Retain partial evidence; no automatic retry"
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
    folder = runner.execute(job)
    assess(folder)
    write(
        folder / "selector_provenance.json",
        dict(
            stage=stage,
            job_sha256=sha(folder / "job.json"),
            trace_sha256=sha(folder / "trace.jsonl.gz"),
            freeze_sha256=sha(
                BASE
                / ("VALIDATION_FREEZE.json" if stage == "validation" else "FRESH_TEST_FREEZE.json")
            ),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage", choices=["validation", "test_library", "test_execution"], default="validation"
    )
    p.add_argument("--execute")
    p.add_argument("--freeze-only", action="store_true")
    a = p.parse_args()
    jobs = freeze(a.stage)
    if a.freeze_only:
        return
    if a.execute:
        execute(a.stage, a.execute)
        return
    py = str(ROOT / ".venv/bin/python")
    for context in dict.fromkeys(j["course_group"]["context"] for j in jobs):
        batch = [j for j in jobs if j["course_group"]["context"] == context]
        if all((BASE / "runs" / j["tag"] / "reference.json").exists() for j in batch):
            continue
        subprocess.run([py, "-m", "base_scenes.runtime", "start"], check=True)
        try:
            for job in batch:
                subprocess.run(
                    [py, "-m", "course_selector.run", "--stage", a.stage, "--execute", job["tag"]],
                    check=True,
                )
        finally:
            subprocess.run([py, "-m", "base_scenes.runtime", "stop"], check=True)
    print("STAGE_COMPLETE", a.stage, flush=True)


if __name__ == "__main__":
    main()
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
