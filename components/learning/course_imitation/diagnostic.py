"""Fixed, already-exposed diagnostic groups for initial and aggregated reference students."""

import argparse, copy, json
from course_imitation.data import BASE, ROOT, sha
from course_imitation.run import execute

CONFIG = ROOT / "configs/course_imitation/diagnostic_v1.json"


def checkpoint_receipt(arm):
    folder = BASE if arm == "initial" else BASE / "round1"
    summary = json.loads((folder / "TRAINING_SUMMARY.json").read_text())
    assert sha(folder / "student.pt") == summary["checkpoint_sha256"]
    assert sha(folder / "student_numpy.npz") == summary["numpy_weights_sha256"]
    return dict(
        arm=arm,
        selected_step=summary["best_step"],
        checkpoint_sha256=summary["checkpoint_sha256"],
        numpy_weights_sha256=summary["numpy_weights_sha256"],
        weights=str(folder / "student_numpy.npz"),
        training_summary_sha256=sha(folder / "TRAINING_SUMMARY.json"),
    )


def jobs():
    from course_dynamics_repair.run import jobs as original_jobs

    cfg = json.loads(CONFIG.read_text())
    original = {j["tag"]: j for j in original_jobs()}
    result = []
    for arm in cfg["arms"]:
        receipt = checkpoint_receipt(arm)
        for group in cfg["groups"]:
            job = copy.deepcopy(original[group + "_cue_B"])
            job["tag"] = "student_" + arm + "_" + group + "_diagnostic"
            job["kind"] = "EXPOSED_REFERENCE_STUDENT_DIAGNOSTIC"
            job["policy"] = dict(
                id="reference_student_" + arm,
                family="STUDENT",
                parameters=dict(
                    weights=receipt["weights"],
                    command_delay=job["command_delay"],
                    decision_period_s=0.1,
                ),
            )
            job["student_contract"] = dict(
                checkpoint_sha256=receipt["numpy_weights_sha256"],
                selected_checkpoint=receipt,
                observations="Public 99 features plus delivered cue-active bit; same command queue and envelope tracker",
                stage=cfg["evidence_scope"],
                comparison=cfg["comparison"],
                diagnostic_config_sha256=sha(CONFIG),
            )
            result.append(job)
    return result


def freeze():
    prepared = jobs()
    path = BASE / "DIAGNOSTIC_JOBS.json"
    if path.exists():
        assert json.loads(path.read_text()) == prepared, "Frozen diagnostic job drift"
    else:
        path.write_text(json.dumps(prepared, indent=2) + "\n")
    return prepared


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write-jobs", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--arm", choices=["initial", "round1"])
    args = p.parse_args()
    prepared = freeze()
    if args.execute:
        for job in prepared:
            if args.arm and job["student_contract"]["selected_checkpoint"]["arm"] != args.arm:
                continue
            execute(job)
    else:
        print(json.dumps(prepared, indent=2))
