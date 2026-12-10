"""Reload every saved fit and verify frozen inputs, labels and student target provenance."""

import json
import numpy as np
import torch
from course_comparison.common import ROOT, BASE, CONFIG, sha, write
from course_comparison.train import Dataset
from course_comparison.run import jobs
from course_dynamics_repair.model import WorldModel


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pre = json.loads((BASE / "PREANALYSIS_RECEIPT.json").read_text())
    amended = dict(pre["files"])
    amendments = sorted(BASE.glob("PREANALYSIS_AMENDMENT_*.json"))
    for path in amendments:
        amendment = json.loads(path.read_text())
        for name, change in amendment["files"].items():
            assert amended.get(name) == change["before"], "Amendment history mismatch"
            amended[name] = change["after"]
    for name, digest in amended.items():
        assert sha(ROOT / name) == digest, "Pre-analysis source drift: " + name
    frozen = json.loads((BASE / "FROZEN_CONFIGURATION.json").read_text())
    assert frozen["config_sha256"] == sha(CONFIG)
    for name, digest in frozen["simulation_sources"].items():
        assert sha(ROOT / name) == digest, "Simulation source drift: " + name
    assert sha(ROOT / "course_comparison/run.py") == frozen["runner_sha256"]
    data = Dataset()
    planned = {j["tag"]: j for j in jobs()}
    assert len(data.records) == len(planned) == 162
    for r in data.records:
        path = BASE / "runs" / r["tag"]
        assert sha(path / "trace.jsonl.gz") == r["trace_sha256"]
        job = json.loads((path / "job.json").read_text())["job"]
        assert job == planned[r["tag"]]
        ref = json.loads((path / "reference.json").read_text())
        assert ref["status"] == r["status"]
        if r["resolved"]:
            assert (
                ref["resolved"] and not ref["quality_failures"] and r["history_before_any_contact"]
            )
    x, _, a, _ = data.batch(data.records)
    idx = torch.arange(len(data.records), device="cuda")
    q = torch.tensor([r["query_index"] for r in data.records], device="cuda")
    desc = torch.tensor([r["descriptor"] for r in data.records], device="cuda")
    reloads = []
    for folder in sorted((BASE / "models").iterdir()):
        saved = torch.load(folder / "model.pt", map_location="cuda", weights_only=False)
        result = json.loads((folder / "results.json").read_text())
        assert sha(folder / "model.pt") == result["checkpoint_sha256"] and saved[
            "dataset_sha256"
        ] == sha(BASE / "dataset_v1.npz")
        model = WorldModel(99, 8, 64).cuda().eval()
        model.load_state_dict(saved["state_dict"])
        with torch.no_grad():
            h = model.encode(x, a)
            pred = model.margin(h[idx, q], desc).cpu().numpy()
        expected = np.array([r["prediction"] for r in result["predictions"]])
        delta = float(np.max(np.abs(pred - expected)))
        assert delta < 1e-6
        reloads.append(dict(model=folder.name, max_abs_difference=delta))
        del model
    manifest = json.loads((BASE / "teachers/TEACHER_COMPARISON.json").read_text())
    for arm in ["reference", "equal_label", "full"]:
        folder = BASE / "teachers" / arm
        meta = json.loads((folder / "TEACHER_DATA.json").read_text())
        summary = json.loads((folder / "TRAINING_SUMMARY.json").read_text())
        assert {r["split"] for r in meta["records"]} == {"train", "validation"}
        selected = {
            r["selected"]
            for r in manifest["rows"]
            if r["arm"] == arm and r["split"] != "test" and r["selected"]
        }
        assert selected == {r["tag"] for r in meta["records"]}
        assert sha(folder / "teacher_v1.npz") == meta["dataset_sha256"]
        assert sha(folder / "student.pt") == summary["checkpoint_sha256"]
        assert sha(folder / "student_numpy.npz") == summary["numpy_weights_sha256"]
        for r in meta["records"]:
            for name, digest in r["source_sha256"].items():
                assert sha(BASE / "runs" / r["tag"] / name) == digest
        assert summary["numpy_export_max_abs_difference"] < 1e-5
    physical = []
    student_jobs = json.loads((BASE / "teachers/STUDENT_JOBS.json").read_text())
    assert len(student_jobs) == 27
    for job in student_jobs:
        folder = BASE / "student_executions/runs" / job["tag"]
        assert json.loads((folder / "job.json").read_text())["job"] == job
        provenance = json.loads((folder / "student_provenance.json").read_text())
        assert provenance["contract"] == job["student_contract"]
        for name, digest in provenance["sources"].items():
            assert sha(ROOT / name) == digest
        assert (
            sha(job["policy"]["parameters"]["weights"])
            == job["student_contract"]["checkpoint_sha256"]
        )
        result = json.loads((folder / "reference.json").read_text())
        assert result["status"] in ["SUPPORTED", "REFUTED", "UNRESOLVED"]
        physical.append(
            dict(
                tag=job["tag"], status=result["status"], trace_sha256=sha(folder / "trace.jsonl.gz")
            )
        )
    out = dict(
        status="PASS",
        student_executions_verified=physical,
        frozen_inputs_verified=True,
        explicit_implementation_amendments=[p.name for p in amendments],
        reference_traces_verified=162,
        checkpoint_reloads=reloads,
        student_datasets_checkpoints_verified=3,
        test_trajectories_in_student_fitting=0,
    )
    write(BASE / "VERIFICATION.json", out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
