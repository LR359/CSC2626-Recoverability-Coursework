"""Audit immutable inputs, exports, grouped splits, raw provenance and execution."""

import numpy as np
from course_selector.common import ROOT, BASE, SOURCE, CONFIG, read, sha, write
from course_selector.run import prefreeze, freeze


def main():
    prefreeze()
    jobs = freeze("validation") + freeze("test_library") + freeze("test_execution")
    assert (
        sha(ROOT / "course_selector/analyze.py")
        == read(BASE / "ANALYSIS_CONTRACT.json")["source_sha256"]
    )
    data = read(BASE / "DATASET.json")
    assert sha(BASE / "dataset_v1.npz") == data["dataset_sha256"]
    assert sha(CONFIG) == data["protocol_sha256"]
    assert {r["split"] for r in data["records"]} == {"train", "validation"}
    train = {r["group"] for r in data["records"] if r["split"] == "train"}
    val = {r["group"] for r in data["records"] if r["split"] == "validation"}
    fresh = {j["course_group"]["id"] for j in jobs if j["course_group"]["split"] == "fresh_test"}
    assert train.isdisjoint(val) and fresh.isdisjoint(train | val)
    old = read(SOURCE / "FROZEN_CONFIGURATION.json")
    for path, digest in old["simulation_sources"].items():
        assert sha(ROOT / path) == digest
    assert sha(ROOT / "course_comparison/run.py") == old["runner_sha256"]
    left = np.load(str(SOURCE / "teachers/equal_label/student_numpy.npz"))
    right = np.load(str(SOURCE / "teachers/full/student_numpy.npz"))
    assert left.files == right.files and all(np.array_equal(left[k], right[k]) for k in left.files)
    records = []
    for j in jobs:
        f = BASE / "runs" / j["tag"]
        assert read(f / "job.json")["job"] == j
        p = read(f / "selector_provenance.json")
        a = read(f / "ANALYSIS.json")
        r = read(f / "reference.json")
        assert sha(f / "job.json") == p["job_sha256"]
        assert sha(f / "trace.jsonl.gz") == p["trace_sha256"] == a["trace_sha256"]
        receipt = BASE / (
            "VALIDATION_FREEZE.json" if p["stage"] == "validation" else "FRESH_TEST_FREEZE.json"
        )
        assert sha(receipt) == p["freeze_sha256"]
        assert a["status"] == r["status"] and a["causal_request_replay_max_difference"] < 1e-5
        if j["policy"]["family"] == "SELECTOR":
            assert a["commitments"] == 1
        records.append(
            dict(
                tag=j["tag"],
                trace_sha256=a["trace_sha256"],
                replay_difference=a["causal_request_replay_max_difference"],
            )
        )
    for stage in ["VALIDATION", "TEST"]:
        r = read(BASE / (stage + "_RESULTS.json"))
        assert r["complete"] and r["causal_replay_pass"]
    result = dict(
        status="PASS",
        physical_runs=len(jobs),
        fresh_test_runs=sum(j["course_group"]["split"] == "fresh_test" for j in jobs),
        validation_runs=sum(j["course_group"]["split"] == "validation" for j in jobs),
        fresh_groups=sorted(fresh),
        source_freezes_verified=True,
        previous_controllers_and_world_models_unchanged=True,
        continuous_equal_full_weights_identical=True,
        records=records,
    )
    write(BASE / "VERIFICATION.json", result)
    print({k: v for k, v in result.items() if k != "records"})


if __name__ == "__main__":
    main()
