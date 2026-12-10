"""One bounded learner-state handoff round; only checked expert suffixes are targets."""

import argparse, copy, gzip, json
from pathlib import Path
import numpy as np
from course_imitation.data import BASE, ROOT, features, request, sha
from course_imitation.run import validation_jobs, execute

ROUND = BASE / "round1"
CONFIG = ROOT / "configs/course_imitation/round1.json"


def handoff_jobs():
    from course_dynamics_repair.run import jobs

    source = {j["tag"]: j for j in jobs()}
    template = validation_jobs()[0]
    out = []
    for group in ["r00", "r01", "r02"]:
        job = copy.deepcopy(source[group + "_cue_B"])
        expert = copy.deepcopy(job["policy"])
        expert["parameters"]["relative_lateral_start"] = True
        job["tag"] = "student_v1_" + group + "_handoff_B"
        job["kind"] = "TRAIN_LEARNER_STATE_HANDOFF"
        job["policy"] = copy.deepcopy(template["policy"])
        job["policy"]["parameters"]["command_delay"] = job["command_delay"]
        job["student_contract"] = copy.deepcopy(template["student_contract"])
        job["student_contract"][
            "stage"
        ] = "TRAIN learner prefix then B expert at delivered cue+1s; original horizon and queued controls retained"
        job["continuation_policy"] = expert
        job["successor_event"] = "query_elapsed"
        job["successor_after_s"] = 1.0
        out.append(job)
    return out


def build():
    assert not (ROUND / "teacher_v1.npz").exists(), "Round dataset frozen; retain existing evidence"
    meta = json.loads((BASE / "TEACHER_DATA.json").read_text())
    with np.load(str(BASE / "teacher_v1.npz"), allow_pickle=False) as source:
        arrays = {k: source[k] for k in source.files}
    excluded = []
    added = []
    for job in handoff_jobs():
        folder = BASE / "runs" / job["tag"]
        assert (
            folder / "reference.json"
        ).exists(), "All three declared handoffs must be evaluated before aggregation"
        ref = json.loads((folder / "reference.json").read_text())
        actual_job = json.loads((folder / "job.json").read_text())["job"]
        assert actual_job == job, "Frozen handoff job mismatch"
        assert actual_job["course_group"]["split"] == "train"
        if not ref["resolved"] or ref["status"] != "SUPPORTED" or ref["quality_failures"]:
            excluded.append(
                dict(tag=job["tag"], status=ref["status"], quality_failures=ref["quality_failures"])
            )
            continue
        events = json.loads((folder / "events.json").read_text())
        switch = next(e["time_s"] for e in events if e["event"] == "executed_prefix_successor")
        with gzip.open(str(folder / "trace.jsonl.gz"), "rt") as stream:
            rows = [json.loads(line) for line in stream]
        first = min(
            (c["frame"] for c in json.loads((folder / "contacts.json").read_text())), default=10**30
        )
        x, y, times, mask = [], [], [], []
        last_time, last_active = -1e9, False
        for row in rows:
            t = row["pre_time_s"]
            active = t >= ref["original_query_s"] - 1e-8
            if t - last_time < 0.1 - 1e-8 and active == last_active:
                continue
            if row["pre_frame"] >= first:
                break
            x.append(
                np.r_[features(row["observation"], job["command_delay"])[0], float(active)].astype(
                    np.float32
                )
            )
            r = request(row)
            y.append([r["ax"] / 10, r["target_d"] / 7])
            times.append(t)
            mask.append(float(t >= switch - 1e-8))
            last_time, last_active = t, active
        tag = job["tag"]
        arrays[tag + "_x"] = np.asarray(x, np.float32)
        arrays[tag + "_y"] = np.asarray(y, np.float32)
        arrays[tag + "_time"] = np.asarray(times, np.float32)
        arrays[tag + "_loss_mask"] = np.asarray(mask, np.float32)
        record = dict(
            tag=tag,
            split="train",
            group=job["course_group"]["id"],
            samples=len(x),
            policy="B",
            loss_samples=sum(mask),
            handoff_time_s=switch,
            source_sha256={
                name: sha(folder / name)
                for name in ["trace.jsonl.gz", "job.json", "reference.json", "events.json"]
            },
            qualification="One full original-horizon learner-prefix+B execution. Only actual post-handoff B requested commands supervised; earlier learner history has zero target loss.",
        )
        meta["records"].append(record)
        added.append(record)
    ROUND.mkdir(parents=True, exist_ok=True)
    audit = dict(
        added=added,
        excluded=excluded,
        initial_dataset_sha256=sha(BASE / "teacher_v1.npz"),
        initial_checkpoint_sha256=sha(BASE / "student.pt"),
        protocol=json.loads(CONFIG.read_text()),
    )
    (ROUND / "AGGREGATION_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    assert added, "No qualified handoff; no aggregation training can be claimed"
    np.savez_compressed(str(ROUND / "teacher_v1.npz"), **arrays)
    meta["dataset_sha256"] = sha(ROUND / "teacher_v1.npz")
    meta["config_sha256"] = sha(CONFIG)
    meta["limits"] = [
        "Only B teacher coverage",
        "Exactly one learner handoff per qualified TRAIN group; not independent per-state recovery qualification",
        "No TEST trajectories used",
        "Initial checkpoint and data preserved",
    ]
    meta["selection"] = (
        "Initial qualified training teachers plus qualified executed B suffixes after learner prefixes; pre-handoff observations retained as zero-loss recurrent context."
    )
    (ROUND / "TEACHER_DATA.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--write-jobs", action="store_true")
    p.add_argument("--execute-handoffs", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--execute-validation", action="store_true")
    args = p.parse_args()
    if args.write_jobs:
        (BASE / "HANDOFF_JOBS.json").write_text(json.dumps(handoff_jobs(), indent=2) + "\n")
    if args.execute_handoffs:
        for job in handoff_jobs():
            execute(job)
    if args.train:
        from course_imitation import train

        train.BASE = ROUND
        train.CONFIG = CONFIG
        train.build = build
        train.main()
    if args.execute_validation:
        execute(validation_jobs(ROUND / "student_numpy.npz", "student_round1_r03_cue")[0])


if __name__ == "__main__":
    main()
