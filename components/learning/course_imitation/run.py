"""Explicit owned-CARLA integration; does not start/stop the parent's simulator."""

import argparse, copy, hashlib, json
from pathlib import Path
from course_imitation.data import BASE, ROOT


def validation_jobs(weights=None, tag="student_v1_r03_cue"):
    from course_dynamics_repair.run import jobs

    original = next(j for j in jobs() if j["tag"] == "r03_cue_B")
    job = copy.deepcopy(original)
    job["tag"] = tag
    job["kind"] = "INITIAL_REFERENCE_IMITATION_VALIDATION"
    job["policy"] = dict(
        id="reference_student_v1",
        family="STUDENT",
        parameters=dict(
            weights=str(weights or BASE / "student_numpy.npz"),
            command_delay=job["command_delay"],
            decision_period_s=0.1,
        ),
    )
    job["student_contract"] = dict(
        checkpoint_sha256=hashlib.sha256(
            Path(weights or BASE / "student_numpy.npz").read_bytes()
        ).hexdigest(),
        observations="Public 99 features plus delivered cue-active bit; learned requests, standard actuator queue and envelope protection",
        stage="Validation execution only; no DAgger round or generalization claim",
    )
    return [job]


def execute(job):
    from base_scenes import runner, runtime
    from course_dynamics_repair.reference import assess
    from course_imitation.runtime import policy_factory

    path = BASE / "runs" / job["tag"]
    assert not path.exists(), "Existing execution retained; use an explicit new attempt tag"
    assert (
        hashlib.sha256(Path(job["policy"]["parameters"]["weights"]).read_bytes()).hexdigest()
        == job["student_contract"]["checkpoint_sha256"]
    )
    client = runtime.connect()
    assert not [
        a
        for a in client.get_world().get_actors()
        if a.type_id.startswith(("vehicle.", "walker.", "sensor."))
    ]
    client.load_world("Town04")
    old_base, old_policy = runner.BASE, runner.Policy
    try:
        runner.BASE = BASE
        runner.Policy = policy_factory
        result = runner.execute(job)
        (result / "student_provenance.json").write_text(
            json.dumps(
                dict(
                    contract=job["student_contract"],
                    sources={
                        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (ROOT / "course_imitation").glob("*.py")
                    },
                ),
                indent=2,
            )
            + "\n"
        )
        assess(result)
        return result
    finally:
        runner.BASE, runner.Policy = old_base, old_policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-jobs", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    jobs = validation_jobs()
    if args.write_jobs:
        BASE.mkdir(parents=True, exist_ok=True)
        (BASE / "VALIDATION_JOBS.json").write_text(json.dumps(jobs, indent=2) + "\n")
    if args.execute:
        for job in jobs:
            execute(job)
    if not args.execute:
        print(json.dumps(jobs, indent=2))
