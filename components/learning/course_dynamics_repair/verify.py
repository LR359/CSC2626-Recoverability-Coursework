"""Reload numerical predictions and audit every planned physical execution."""

import gzip, hashlib, json
import numpy as np
import torch
from course_dynamics_repair.freeze import ROOT, BASE, CONFIG
from course_dynamics_repair.run import jobs
from course_dynamics_repair.model import WorldModel


def main():
    config_digest = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    executions = []
    source_audit = []
    variants = {
        hashlib.sha256(p.read_bytes()).hexdigest(): str(p.relative_to(ROOT))
        for p in (BASE / "source_variants").glob("*.py")
    }
    for job in jobs():
        path = BASE / "runs" / job["tag"]
        saved_job = json.loads((path / "job.json").read_text())
        actual = saved_job["job"]
        differences = {}
        for name, digest in saved_job["loaded_source_sha256"].items():
            f = ROOT / name
            if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() != digest:
                assert digest in variants, "Missing loaded source variant: " + name
                differences[name] = {"loaded": digest, "saved_variant": variants[digest]}
        source_audit.append(dict(tag=job["tag"], loaded_source_differences=differences))
        assert all(actual[k] == v for k, v in job.items()), job["tag"]
        source = json.loads((path / "course_source.json").read_text())
        assert source["config_sha256"] == config_digest
        with gzip.open(str(path / "trace.jsonl.gz"), "rt") as f:
            rows = [json.loads(l) for l in f]
        assert len(rows) == 1400
        assert all(r["post_frame"] == r["pre_frame"] + 1 for r in rows)
        assert all(b["pre_frame"] == a["post_frame"] for a, b in zip(rows, rows[1:]))
        executions.append(
            dict(
                tag=job["tag"],
                frames=len(rows),
                trace_sha256=hashlib.sha256((path / "trace.jsonl.gz").read_bytes()).hexdigest(),
                matches_frozen_job=True,
            )
        )
    (BASE / "EXECUTION_INTEGRITY.json").write_text(
        json.dumps(
            dict(
                executions=executions,
                planned=len(jobs()),
                completed=len(executions),
                config_sha256=config_digest,
            ),
            indent=2,
        )
        + "\n"
    )
    (BASE / "SOURCE_AUDIT.json").write_text(json.dumps(source_audit, indent=2) + "\n")
    torch.set_num_threads(4)
    data = np.load(str(BASE / "dataset_v1.npz"))
    meta = json.loads((BASE / "dataset_v1.json").read_text())
    checks = []
    for arm in ["equal_label", "full_diagnostic"]:
        saved = torch.load(BASE / (arm + ".pt"), map_location="cuda", weights_only=False)
        model = WorldModel(99, 8, saved["config"]["model_hidden"]).cuda().eval()
        model.load_state_dict(saved["state_dict"])
        expected = {
            r["tag"]: r["predicted_margin"]
            for r in json.loads((BASE / (arm + "_results.json")).read_text())["predictions"]
        }
        errors = []
        with torch.no_grad():
            for r in meta["records"]:
                k = r["tag"]
                x = torch.tensor(data[k + "_obs"], device="cuda")[None]
                a = torch.tensor(data[k + "_action"], device="cuda")[None]
                h = model.encode(x, a)
                d = torch.tensor(r["descriptor"], device="cuda")[None]
                value = model.margin(h[:, r["query_index"]], d).item()
                errors.append(abs(value - expected[k]))
        assert max(errors) < 1e-4
        checks.append(
            dict(
                arm=arm,
                queries=len(errors),
                max_absolute_difference=max(errors),
                sha256=hashlib.sha256((BASE / (arm + ".pt")).read_bytes()).hexdigest(),
            )
        )
    (BASE / "CHECKPOINT_VERIFICATION.json").write_text(json.dumps(checks, indent=2) + "\n")
    traffic = {}
    for name, base in [
        ("original", ROOT / "reports/course_motorway"),
        ("repair", BASE),
        ("failed_fixed_gear_trial", BASE / "construction_v1"),
    ]:
        rs = []
        for p in sorted((base / "runs").glob("*/reference.json")):
            r = json.loads(p.read_text())
            bad = {
                n: v
                for n, v in r["source_evaluator"]["traffic_pre_ego_impact_margins"].items()
                if v < 0
            }
            rs.append(
                dict(
                    tag=p.parent.name,
                    invalid_traffic=bool(bad),
                    violating_actor_margins=bad,
                    status=r["status"],
                )
            )
        traffic[name] = dict(runs=rs, invalid_traffic=sum(r["invalid_traffic"] for r in rs))
    traffic["diagnosis"] = (
        "Original failures involve propulsion overshoot during acceleration recovery in Audi TT and BMW. Fixed gear trial introduced initial engine-braking violations; final opt-in repair retains automatic gears, clamps integral to [-0.5,1], and caps throttle at 0.45 below 18m/s for those NPC types only. Ego controller and measured limits unchanged. Physical qualification remains necessary."
    )
    (BASE / "TRAFFIC_DIAGNOSIS.json").write_text(json.dumps(traffic, indent=2) + "\n")
    print("VERIFIED", len(executions), "executions and both checkpoint reloads")


if __name__ == "__main__":
    main()
