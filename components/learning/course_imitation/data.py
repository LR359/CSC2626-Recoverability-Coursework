"""Build causal teacher samples; only qualified cue trajectories with train-covered families."""

import gzip, hashlib, json
from pathlib import Path
import numpy as np
from course_motorway.data import features, FEATURES

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/course_imitation"
SOURCE = ROOT / "reports/course_dynamics_repair"
CONFIG = ROOT / "configs/course_imitation/initial_v1.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request(row):
    info = row["control_info"]["ego"]
    queue = info.get("queue", [])
    return info.get("raw_request") or (queue[-1]["request"] if queue else info["request"])


def eligible(record, split, families):
    return (
        record["split"] == split
        and record["query"] == "cue"
        and record["policy"] in families
        and record["status"] == "SUPPORTED"
        and record["resolved"]
        and not record["quality_failures"]
    )


def build():
    cfg = json.loads(CONFIG.read_text())
    meta = json.loads((SOURCE / "dataset_v1.json").read_text())
    records = [
        r
        for r in meta["records"]
        if eligible(r, "train", cfg["teacher_families"])
        or eligible(r, "validation", cfg["teacher_families"])
    ]
    arrays, manifest = {}, []
    for record in records:
        folder = SOURCE / "runs" / record["tag"]
        jobfile, tracefile, reffile = [
            folder / n for n in ("job.json", "trace.jsonl.gz", "reference.json")
        ]
        job = json.loads(jobfile.read_text())["job"]
        ref = json.loads(reffile.read_text())
        assert ref["resolved"] and ref["status"] == "SUPPORTED" and not ref["quality_failures"]
        assert sha(tracefile) == record["trace_sha256"]
        assert job["course_group"]["split"] == record["split"]
        with gzip.open(str(tracefile), "rt") as stream:
            rows = [json.loads(line) for line in stream]
        first_contact = min(
            (c["frame"] for c in json.loads((folder / "contacts.json").read_text())), default=10**30
        )
        # Match deployment: update every 0.1 s, immediately when the cue activates,
        # then 0.1 s from that activation. No observations or labels after contact.
        x, y, times = [], [], []
        last_time, last_active = -1e9, False
        for row in rows:
            time = row["pre_time_s"]
            active = time >= ref["query_time_s"] - 1e-8
            if time - last_time < cfg["decision_period_s"] - 1e-8 and active == last_active:
                continue
            if row["pre_frame"] >= first_contact:
                break
            obs = features(row["observation"], job["command_delay"])[0]
            target = request(row)
            x.append(np.r_[obs, float(active)].astype(np.float32))
            y.append([target["ax"] / 10, target["target_d"] / 7])
            times.append(time)
            last_time, last_active = time, active
        tag = record["tag"]
        arrays[tag + "_x"] = np.asarray(x, np.float32)
        arrays[tag + "_y"] = np.asarray(y, np.float32)
        arrays[tag + "_time"] = np.asarray(times, np.float32)
        manifest.append(
            dict(
                tag=tag,
                split=record["split"],
                group=record["group"],
                samples=len(x),
                policy=record["policy"],
                source_sha256={p.name: sha(p) for p in [tracefile, jobfile, reffile]},
            )
        )
    assert {r["group"] for r in manifest if r["split"] == "train"}.isdisjoint(
        {r["group"] for r in manifest if r["split"] == "validation"}
    )
    BASE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(BASE / "teacher_v1.npz"), **arrays)
    output = dict(
        records=manifest,
        features=FEATURES + ["delivered_cue_active"],
        outputs=["requested_ax_div10", "requested_target_d_div7"],
        source_dataset_sha256=sha(SOURCE / "dataset_v1.json"),
        config_sha256=sha(CONFIG),
        dataset_sha256=sha(BASE / "teacher_v1.npz"),
        selection="Qualified supported TRAIN cue-B reference executions only; validation cue-B selects checkpoint; no TEST traces/labels used.",
        limits=[
            "No novel-policy teacher search yet",
            "Only braking teacher coverage",
            "Successor BR-prefix/B trajectories excluded to avoid contradictory initial actions",
            "No learner-state labeling round yet",
        ],
    )
    (BASE / "TEACHER_DATA.json").write_text(json.dumps(output, indent=2) + "\n")
    return output


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
