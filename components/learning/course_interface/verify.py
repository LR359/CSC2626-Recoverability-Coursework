"""Verify the frozen diagnostic and preserve the previous comparison unchanged."""

import json
import numpy as np
from course_interface.common import ROOT, BASE, SOURCE, CONFIG, sha, write
from course_interface.run import freeze


def main():
    jobs = freeze()
    receipt = json.loads((BASE / "FROZEN_CONFIGURATION.json").read_text())
    old = json.loads((SOURCE / "FROZEN_CONFIGURATION.json").read_text())
    assert sha(ROOT / "configs/course_comparison/frozen_v1.json") == old["config_sha256"]
    assert sha(ROOT / "course_comparison/run.py") == old["runner_sha256"]
    left = np.load(str(SOURCE / "teachers/equal_label/student_numpy.npz"))
    right = np.load(str(SOURCE / "teachers/full/student_numpy.npz"))
    assert left.files == right.files and all(np.array_equal(left[k], right[k]) for k in left.files)
    for folder in (SOURCE / "models").iterdir():
        result = json.loads((folder / "results.json").read_text())
        assert sha(folder / "model.pt") == result["checkpoint_sha256"]
    for name, digest in old["simulation_sources"].items():
        assert sha(ROOT / name) == digest
    pre = json.loads((SOURCE / "PREANALYSIS_RECEIPT.json").read_text())["files"]
    for p in sorted(SOURCE.glob("PREANALYSIS_AMENDMENT_*.json")):
        for name, change in json.loads(p.read_text())["files"].items():
            assert pre.get(name) == change["before"]
            pre[name] = change["after"]
    for name, digest in pre.items():
        assert sha(ROOT / name) == digest
    rows = []
    for job in jobs:
        folder = BASE / "runs" / job["tag"]
        assert json.loads((folder / "job.json").read_text())["job"] == job
        provenance = json.loads((folder / "interface_provenance.json").read_text())
        assert provenance["frozen_configuration_sha256"] == sha(BASE / "FROZEN_CONFIGURATION.json")
        assert provenance["job_sha256"] == sha(folder / "job.json")
        assert provenance["trace_sha256"] == sha(folder / "trace.jsonl.gz")
        analysis = json.loads((folder / "DIAGNOSTIC.json").read_text())
        ref = json.loads((folder / "reference.json").read_text())
        assert analysis["trace_sha256"] == provenance["trace_sha256"]
        assert (
            analysis["status"] == ref["status"]
            and analysis["causal_request_replay_max_difference"] < 1e-5
        )
        assert job["course_group"]["split"] in ["train", "validation"]
        if job["diagnostic"]["kind"] == "student_approach":
            assert (
                sha(job["policy"]["parameters"]["weights"]) == job["diagnostic"]["weights_sha256"]
            )
        rows.append(
            dict(
                tag=job["tag"],
                trace_sha256=provenance["trace_sha256"],
                request_replay_difference=analysis["causal_request_replay_max_difference"],
            )
        )
    result = dict(
        status="PASS",
        frozen_configuration_sha256=sha(BASE / "FROZEN_CONFIGURATION.json"),
        old_comparison_sources_unchanged=True,
        physical_runs_verified=len(rows),
        test_runs=0,
        student_weights_unchanged=True,
        equal_label_full_weights_identical=True,
        old_model_checkpoints_unchanged=9,
        rows=rows,
    )
    write(BASE / "VERIFICATION.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
