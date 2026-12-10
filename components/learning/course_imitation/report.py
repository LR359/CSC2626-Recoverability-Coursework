"""Report measured student outcomes without conflating imitation and world-model objectives."""

import json
from course_imitation.data import BASE, ROOT, sha
from course_imitation.diagnostic import checkpoint_receipt


def row(tag, arm, group, kind):
    folder = BASE / "runs" / tag
    result = dict(tag=tag, arm=arm, group=group, kind=kind, status="PENDING")
    if not (folder / "reference.json").exists():
        return result
    ref = json.loads((folder / "reference.json").read_text())
    job = json.loads((folder / "job.json").read_text())["job"]
    receipt = checkpoint_receipt(arm)
    assert job["student_contract"]["checkpoint_sha256"] == receipt["numpy_weights_sha256"]
    result.update(
        {
            k: ref[k]
            for k in [
                "status",
                "resolved",
                "margin",
                "quality_failures",
                "ego_contact",
                "terminal_pass",
                "progress_m",
                "horizon_end_s",
                "prefix_violations_retained",
            ]
        }
    )
    result.update(
        reference_sha256=sha(folder / "reference.json"),
        job_sha256=sha(folder / "job.json"),
        runtime_weights_sha256=job["student_contract"]["checkpoint_sha256"],
    )
    return result


def main():
    checkpoints = {}
    for arm in ["initial", "round1"]:
        folder = BASE if arm == "initial" else BASE / "round1"
        if (folder / "TRAINING_SUMMARY.json").exists():
            checkpoints[arm] = checkpoint_receipt(arm)
    rows = [
        row("student_v1_r03_cue", "initial", "r03", "validation"),
        row("student_round1_r03_cue", "round1", "r03", "validation"),
    ]
    rows += [
        row("student_v1_" + g + "_handoff_B", "initial", g, "train_handoff")
        for g in ["r00", "r01", "r02"]
    ]
    rows += [
        row("student_" + arm + "_" + g + "_diagnostic", arm, g, "exposed_diagnostic")
        for arm in ["initial", "round1"]
        for g in ["r04", "r05"]
    ]
    comparison = {}
    for arm in ["initial", "round1"]:
        selected = [r for r in rows if r["kind"] == "exposed_diagnostic" and r["arm"] == arm]
        comparison[arm] = dict(
            declared_budget=2,
            completed=sum(r["status"] != "PENDING" for r in selected),
            supported=sum(r["status"] == "SUPPORTED" for r in selected),
            refuted=sum(r["status"] == "REFUTED" for r in selected),
            unresolved=sum(r["status"] == "UNRESOLVED" for r in selected),
            pending=sum(r["status"] == "PENDING" for r in selected),
        )
    audit_path = BASE / "round1/AGGREGATION_AUDIT.json"
    aggregation = json.loads(audit_path.read_text()) if audit_path.exists() else None
    summary = dict(
        scope="Reference-teacher student comparison; no attribution to world-model loss",
        diagnostic_scope="r04/r05 already inspected in prior dynamics experiment; not fresh confirmation",
        checkpoints=checkpoints,
        executions=rows,
        identical_budget_diagnostic=comparison,
        aggregation=aggregation,
        limits=[
            "One motorway family, B teacher only",
            "Validation selected both checkpoints; r03 execution is validation",
            "One checked learner handoff per training group; expert suffix targets share the same qualified rollout",
            "No independent per-state recovery certificates",
            "No novel-loss teacher or full-course completion claim",
        ],
    )
    (BASE / "EXECUTION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Reference-student physical execution results",
        "",
        "This supplements the initial offline report. Both students imitate qualified reference B controllers. Differences between their outcomes cannot be attributed to the world-model recovery-profile objective.",
        "",
        "| Stage | Arm | Group | Reference outcome | Margin | Ego contact | Terminal pass |",
        "|---|---|---|---|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s |"
            % (
                r["kind"],
                r["arm"],
                r["group"],
                r["status"],
                "%.6f" % r["margin"] if "margin" in r else "—",
                r.get("ego_contact", "—"),
                r.get("terminal_pass", "—"),
            )
        )
    lines += ["", "## Aggregation coverage", ""]
    if aggregation:
        added = aggregation["added"]
        labels = sum(a["loss_samples"] for a in added)
        lines.append(
            "%d of 3 declared TRAIN handoffs contributed %d post-handoff expert targets. Earlier learner histories remain recurrent context with zero supervised loss. %d handoffs were excluded."
            % (len(added), labels, len(aggregation["excluded"]))
        )
    else:
        lines.append(
            "Aggregation has not yet produced its complete audit; no completed round is inferred from partial execution."
        )
    lines += [
        "",
        "## Matched diagnostic budget",
        "",
        "Each arm has exactly two declared executions: r04 and r05, with identical physical conditions, 28 s horizon, observation interface, decision rate, command delay and envelope tracker. These groups were already exposed in prior analysis; they are diagnostic reuse, not fresh confirmation. Pending and invalid executions are not counted as successes.",
        "",
    ]
    for arm, s in comparison.items():
        lines.append(
            "- %s: %d/2 complete; %d supported, %d refuted, %d unresolved, %d pending."
            % (arm, s["completed"], s["supported"], s["refuted"], s["unresolved"], s["pending"])
        )
    lines += [
        "",
        "## Checkpoint preservation",
        "",
        "Initial and aggregated checkpoints occupy separate folders. This report verifies their PyTorch and runtime NumPy hashes against their training summaries and checks each executed job against its runtime-weight hash. Neither checkpoint is selected using r04/r05 outcomes.",
        "",
    ]
    for arm, r in checkpoints.items():
        lines.append(
            "- %s: validation-selected step %d; runtime SHA256 `%s`."
            % (arm, r["selected_step"], r["numpy_weights_sha256"])
        )
    lines += [
        "",
        "A supported outcome is evidence for the particular executed controller, actor law and numerical conditions. It is not a physical impossibility/safety certificate or evidence of general scene-dependent recovery choice.",
        "",
    ]
    (BASE / "EXECUTION_RESULTS.md").write_text("\n".join(lines))
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
