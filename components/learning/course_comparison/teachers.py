"""Matched shortlist checks against recorded independent references, then causal imitation."""

import argparse, copy, gzip, json
import numpy as np
from course_comparison.common import BASE, ROOT, CONFIG, sha, write
from course_imitation.data import request
from course_motorway.data import features, FEATURES

CONTRACT = ROOT / "configs/course_comparison/analysis_contract_v1.json"


def choose(order, mask, targets, budget):
    checked = []
    selected = None
    for i in order[:budget]:
        checked.append(i)
        if mask[i] and targets[i] >= 0:
            selected = i
            break
    return selected, checked


def build_manifest():
    cfg = json.loads(CONFIG.read_text())
    meta = json.loads((BASE / "dataset_v1.json").read_text())
    models = {
        arm: [
            json.loads((BASE / "models" / ("%s_seed%d" % (arm, seed)) / "results.json").read_text())
            for seed in cfg["train_seeds"]
        ]
        for arm in ["equal_label", "full"]
    }
    lookup = {
        arm: [{p["id"]: p for p in m["profiles"]} for m in fits] for arm, fits in models.items()
    }
    rows = []
    for p in meta["profiles"]:
        if p["query"] != "cue":
            continue
        for arm in ["reference", "equal_label", "full"]:
            if arm == "reference":
                scores = p["margins"]
                budget = 3
            else:
                scores = np.mean(
                    [fit[p["id"]]["predictions"]["actual"] for fit in lookup[arm]], axis=0
                ).tolist()
                budget = 2
            order = sorted(range(3), key=lambda i: (-scores[i], i))
            selected, checked = choose(order, p["mask"], p["margins"], budget)
            if arm == "reference":
                checked = order  # Oracle ranking consumed all three reference outcomes.
            rows.append(
                dict(
                    arm=arm,
                    profile=p["id"],
                    group=p["group"],
                    context=p["context"],
                    split=p["split"],
                    scores=scores,
                    budget=budget,
                    ranked_members=[p["members"][i] for i in order],
                    checked_members=[p["members"][i] for i in checked],
                    selected=p["members"][selected] if selected is not None else None,
                    selected_margin=p["margins"][selected] if selected is not None else None,
                    mask=p["mask"],
                    alignment_pass=p["alignment"]["within_declared_tolerance"],
                )
            )
    summary = {
        arm: {
            split: dict(
                profiles=sum(r["arm"] == arm and r["split"] == split for r in rows),
                verified_targets=sum(
                    r["arm"] == arm and r["split"] == split and r["selected"] is not None
                    for r in rows
                ),
                checks=sum(
                    len(r["checked_members"])
                    for r in rows
                    if r["arm"] == arm and r["split"] == split
                ),
                selections=[r["selected"] for r in rows if r["arm"] == arm and r["split"] == split],
            )
            for split in ["train", "validation", "test"]
        }
        for arm in ["reference", "equal_label", "full"]
    }
    same = {
        split: summary["equal_label"][split]["selections"] == summary["full"][split]["selections"]
        for split in ["train", "validation", "test"]
    }
    out = dict(
        contract_sha256=sha(CONTRACT),
        summary=summary,
        equal_full_targets_identical=same,
        rows=rows,
        scope="Retrospective shortlist checking of recorded independent physical outcomes; no live search latency claim; no test targets used in fitting",
    )
    write(BASE / "teachers/TEACHER_COMPARISON.json", out)
    return out


def make_data(arm, manifest):
    out = BASE / "teachers" / arm
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    records = []
    for selection in manifest["rows"]:
        if selection["arm"] != arm or selection["split"] == "test" or selection["selected"] is None:
            continue
        tag = selection["selected"]
        folder = BASE / "runs" / tag
        job = json.loads((folder / "job.json").read_text())["job"]
        ref = json.loads((folder / "reference.json").read_text())
        assert ref["status"] == "SUPPORTED" and ref["resolved"] and not ref["quality_failures"]
        assert job["course_query"] == "cue" and job["course_group"]["split"] in [
            "train",
            "validation",
        ]
        rows = [json.loads(line) for line in gzip.open(str(folder / "trace.jsonl.gz"), "rt")]
        x, y, times = [], [], []
        last_time, last_active = -1e9, False
        for row in rows:
            t = row["pre_time_s"]
            active = t >= ref["query_time_s"] - 1e-8
            if t - last_time < 0.1 - 1e-8 and active == last_active:
                continue
            target = request(row)
            x.append(
                np.r_[features(row["observation"], job["command_delay"])[0], float(active)].astype(
                    np.float32
                )
            )
            y.append([target["ax"] / 10, target["target_d"] / 7])
            times.append(t)
            last_time, last_active = t, active
        arrays[tag + "_x"] = np.asarray(x, np.float32)
        arrays[tag + "_y"] = np.asarray(y, np.float32)
        arrays[tag + "_time"] = np.asarray(times, np.float32)
        records.append(
            dict(
                tag=tag,
                split=selection["split"],
                group=selection["group"],
                samples=len(x),
                policy=job["policy"]["id"],
                source_sha256={
                    n: sha(folder / n) for n in ["trace.jsonl.gz", "job.json", "reference.json"]
                },
            )
        )
    assert any(r["split"] == "train" for r in records) and any(
        r["split"] == "validation" for r in records
    ), "Teacher lacks qualified TRAIN/validation coverage"
    assert {r["group"] for r in records if r["split"] == "train"}.isdisjoint(
        r["group"] for r in records if r["split"] == "validation"
    )
    np.savez_compressed(str(out / "teacher_v1.npz"), **arrays)
    meta = dict(
        records=records,
        features=FEATURES + ["delivered_cue_active"],
        outputs=["requested_ax_div10", "requested_target_d_div7"],
        dataset_sha256=sha(out / "teacher_v1.npz"),
        teacher_manifest_sha256=sha(BASE / "teachers/TEACHER_COMPARISON.json"),
        selection="Qualified selected TRAIN trajectories train; validation selects; no TEST trajectories consumed",
        limits=[
            "One student seed and deterministic actor laws",
            "Three-seed world-model ensembles rank at initial cue only",
            "Offline checked shortlist, not online replanning",
            "Different target coverage is reported, not hidden",
            "Existing checked learner-state round is separate; no new aggregation round claimed",
        ],
    )
    write(out / "TEACHER_DATA.json", meta)
    cfg = copy.deepcopy(json.loads(CONTRACT.read_text())["students"])
    cfg.pop("arms")
    cfg["stage"] = "MATCHED_CHECKED_" + arm.upper()
    write(out / "training_config.json", cfg)
    return meta


def train_all():
    from course_comparison import student_train as train

    manifest = build_manifest()
    for arm in ["reference", "equal_label", "full"]:
        folder = BASE / "teachers" / arm
        if (folder / "TRAINING_SUMMARY.json").exists():
            continue
        data = make_data(arm, manifest)
        train.BASE = folder
        train.CONFIG = folder / "training_config.json"
        train.build = lambda: data
        train.main()
    freeze_jobs()


def freeze_jobs():
    from course_comparison.run import jobs

    original = [
        j
        for j in jobs()
        if j["course_group"]["split"] == "test"
        and j["course_query"] == "cue"
        and j["policy"]["id"] == "B"
    ]
    result = []
    for arm in ["reference", "equal_label", "full"]:
        weights = BASE / "teachers" / arm / "student_numpy.npz"
        summary = json.loads((weights.parent / "TRAINING_SUMMARY.json").read_text())
        assert sha(weights) == summary["numpy_weights_sha256"]
        for source in original:
            job = copy.deepcopy(source)
            job["tag"] = "student_" + arm + "_" + job["course_group"]["context"]
            job["kind"] = "FROZEN_MATCHED_TEACHER_STUDENT_TEST"
            job["policy"] = dict(
                id="student_" + arm,
                family="STUDENT",
                parameters=dict(weights=str(weights), command_delay=0.65, decision_period_s=0.1),
            )
            job["student_contract"] = dict(
                checkpoint_sha256=sha(weights),
                teacher_arm=arm,
                selected_step=summary["best_step"],
                analysis_contract_sha256=sha(CONTRACT),
                scope="Fresh frozen test-context physical student execution; same 9-context budget for each arm; no test-dependent tuning",
            )
            result.append(job)
    assert len(result) == 27
    path = BASE / "teachers/STUDENT_JOBS.json"
    if path.exists():
        assert json.loads(path.read_text()) == result
    else:
        write(path, result)
    return result


def execute_one(tag):
    from course_imitation import run

    run.BASE = BASE / "student_executions"
    job = next(j for j in freeze_jobs() if j["tag"] == tag)
    path = run.BASE / "runs" / tag
    if (path / "reference.json").exists():
        return
    run.execute(job)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--execute")
    args = p.parse_args()
    if args.execute:
        execute_one(args.execute)
    else:
        train_all()
