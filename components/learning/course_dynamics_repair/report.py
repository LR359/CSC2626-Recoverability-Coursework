"""Auditable result summary and compact portable review archive."""

import collections, hashlib, json, zipfile
from pathlib import Path
from course_dynamics_repair.freeze import ROOT, BASE, CONFIG


def main():
    from course_dynamics_repair.plot import main as plot

    plot()
    from course_dynamics_repair.policy_baseline import main as baseline

    policy_only = baseline()
    meta = json.loads((BASE / "dataset_v1.json").read_text())
    summary = json.loads((BASE / "TRAINING_SUMMARY.json").read_text())
    diag = json.loads((BASE / "DYNAMICS_DIAGNOSIS.json").read_text())
    rows = meta["records"]
    counts = {}
    for split in ["train", "validation", "test"]:
        counts[split] = dict(collections.Counter(r["status"] for r in rows if r["split"] == split))
    audit = {
        "status_counts": counts,
        "profiles": len(meta["profiles"]),
        "matched_profiles": sum(
            p["alignment"]["within_declared_tolerance"] for p in meta["profiles"]
        ),
        "resolved_test_groups": sorted(
            {r["group"] for r in rows if r["split"] == "test" and r["resolved"]}
        ),
        "excluded": [
            {k: r[k] for k in ["tag", "quality_failures", "resolved"]}
            for r in rows
            if not r["resolved"]
        ],
        "config_sha256": meta["config_sha256"],
    }
    (BASE / "DATASET_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    text = [
        "# Motorway residual dynamics repair",
        "",
        "This completes the bounded repair experiment. It does not establish a safe planner, teacher/student cycle, method superiority or course completion. The first pilot remains unchanged.",
        "",
        "## Physical data",
        "",
        "| Split | Supported | Refuted | Unresolved |",
        "|---|---:|---:|---:|",
    ]
    for split, c in counts.items():
        text.append(
            "| %s | %d | %d | %d |"
            % (split, c.get("SUPPORTED", 0), c.get("REFUTED", 0), c.get("UNRESOLVED", 0))
        )
    text += [
        "",
        "%d/12 replayed profiles meet the frozen alignment tolerance. %d held-out groups have resolved evidence."
        % (audit["matched_profiles"], len(audit["resolved_test_groups"])),
        "",
        "Invalid traffic remains masked. Measured limits are unchanged; controller repair does not guarantee every traffic run qualifies. The first construction trial failed on training r00 and was retained before revision. All final-version planned runs are included.",
        "",
        "## Held-out recovery queries",
        "",
        "| Arm | Resolved | Margin MAE | False admissions / accepted | False rejections / supported |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, res in dict(summary["results"], descriptor_only=policy_only["metrics"]).items():
        m = res["test"]
        text.append(
            "| %s | %d | %.4f | %d/%d | %d/%d |"
            % (
                arm,
                m["resolved"],
                m["margin_mae"],
                m["false_admissions"],
                m["accepted"],
                m["false_rejections"],
                m["supported"],
            )
        )
    text += [
        "",
        "Margins are clipped to [-2,2]. Positive means supported only by the tested finite candidate and singleton actor law, not globally safe or robust.",
        "",
        "## Held-out critical-window observation predictions",
        "",
        "Normalized MSE, sampling starting points every five observation intervals within the three seconds after each actual query. Multi-step rollouts use recorded future action sequences. All intervening transitions must be valid and before any contact; eligible windows therefore differ by horizon. Each step is usually 0.1 seconds; exact query timestamps can introduce shorter intervals. Full window counts and mean elapsed durations are in the diagnostic JSON.",
        "",
        "| Steps | Persistence | Constant velocity | Residual equal-label | Residual full |",
        "|---|---:|---:|---:|---:|",
    ]

    def metric(steps, name, component="all"):
        return next(
            (
                r["mse"]
                for r in diag["results"]
                if r["split"] == "test"
                and r["region"] == "critical_3s"
                and r["steps"] == steps
                and r["model"] == name
                and r["component"] == component
            ),
            None,
        )

    for steps in [1, 5, 10, 20, 30]:
        values = [
            metric(steps, n)
            for n in ["persistence", "constant_velocity", "equal_label", "full_diagnostic"]
        ]
        text.append(
            "| %d | %s |"
            % (steps, " | ".join("%.6f" % v if v is not None else "n/a" for v in values))
        )
    text += [
        "",
        "Full component and horizon results are in `DYNAMICS_DIAGNOSIS.json`; the first pilot’s train/validation diagnosis is in `OLD_DYNAMICS_DIAGNOSIS.json`. These separate motion, acceleration, visibility, memory age and action/time channels.",
        "",
        "## Interpretation and decision",
        "",
    ]
    for arm in ["equal_label", "full_diagnostic"]:
        ok = all(
            metric(h, arm) is not None
            and metric(h, arm) < min(metric(h, "constant_velocity"), metric(h, "persistence"))
            for h in [10, 20, 30]
        )
        text.append(
            "- %s: %s the descriptive multi-step baseline comparison at all 10/20/30-step critical horizons. This is not a statistical confidence test."
            % (arm, "passes" if ok else "does not pass")
        )
    text += ["", "![Held-out prediction errors](dynamics_horizons.png)"]
    if metric(30, "equal_label", "object_motion") > metric(
        30, "constant_velocity", "object_motion"
    ):
        text += [
            "",
            "Aggregate improvements are not uniform across components: at 30 intervals, equal-label object-motion MSE is %.6f versus %.6f for constant velocity and %.6f for the full model. The learned recovery classifiers also match the descriptor-only baseline's admissions/rejections rather than improving them."
            % (
                metric(30, "equal_label", "object_motion"),
                metric(30, "constant_velocity", "object_motion"),
                metric(30, "full_diagnostic", "object_motion"),
            ),
        ]
    training_classes = collections.defaultdict(set)
    for r in rows:
        if r["split"] == "train" and r["resolved"]:
            training_classes[(r["query"], r["policy"])].add(r["margin"] >= 0)
    if all(len(v) == 1 for v in training_classes.values()):
        text += [
            "",
            "Every training policy descriptor has only one outcome class: B is supported, R/BR are refuted. This does not supply within-controller success/failure examples for learning state-dependent recovery discrimination. The next data step should add a small training-only counterfactual panel where the same controller succeeds in one condition and fails in another, then freeze fresh validation/test conditions before evaluating again.",
        ]
    shortcut = policy_only["metrics"]["test"]
    if shortcut["false_admissions"] == 0 and shortcut["false_rejections"] == 0:
        text += [
            "",
            "The descriptor-only baseline makes no held-out classification mistakes. Consequently, classification accuracy here does not establish that scene history or the learned world model is necessary. A future recovery-selection experiment needs same-controller success/failure variation, defined using training conditions before freezing a new test split.",
        ]
    text += [
        "",
        "Teacher generation should only proceed with independently checked physical outcomes; these model scores cannot authorize a recovery by themselves. If long-horizon dynamics or false-admission results remain poor, use the executed finite-policy reference as the teacher while treating the learned model as an experimental ranking aid.",
        "",
        "## Reproduction and limits",
        "",
        "See `course_dynamics_repair/README.md`. CUDA training uses matched architecture, seed, steps and labels. Checkpoints are selected only on validation next-step error, ten-step rollout error and recovery-margin MAE. Old test groups are not reused. This remains one family with six groups and one seed; no stochastic model, held-out-policy generalization, second family, or imitation cycle is claimed. Videos were not regenerated for this numerical repair.",
        "",
        "Raw traces and failed construction runs stay on the workstation. The review ZIP includes processed inputs, weights, diagnostics, reference audits, source, tests and configuration, with a per-file SHA-256 manifest. It excludes raw traces and simulator binaries.",
        "",
    ]
    (BASE / "RESULTS.md").write_text("\n".join(text))
    files = [BASE / "dynamics_horizons.png", BASE / "POLICY_ONLY_BASELINE.json"]
    for folder in [
        "course_dynamics_repair",
        "course_motorway",
        "base_scenes",
        "motorway_recovery_search",
    ]:
        files.extend((ROOT / folder).glob("*.py"))
    files.extend((BASE / "source_variants").glob("*.py"))
    files.append(BASE / "SOURCE_AUDIT.json")
    files.extend(
        [
            ROOT / "course_dynamics_repair/README.md",
            CONFIG,
            ROOT / "configs/course_dynamics_repair/pilot_v1.json",
            ROOT / "tests/test_course_dynamics_repair.py",
        ]
    )
    for name in [
        "RESULTS.md",
        "DATASET_AUDIT.json",
        "TRAINING_SUMMARY.json",
        "DYNAMICS_DIAGNOSIS.json",
        "OLD_DYNAMICS_DIAGNOSIS.json",
        "FROZEN_CONFIGURATION.json",
        "dataset_v1.json",
        "dataset_v1.npz",
        "equal_label.pt",
        "full_diagnostic.pt",
        "equal_label_results.json",
        "full_diagnostic_results.json",
        "tests.log",
        "EXECUTION_INTEGRITY.json",
        "CHECKPOINT_VERIFICATION.json",
        "TRAFFIC_DIAGNOSIS.json",
    ]:
        files.append(BASE / name)
    for folder in sorted((BASE / "runs").iterdir()):
        for name in [
            "reference.json",
            "job.json",
            "events.json",
            "course_source.json",
            "cleanup.json",
        ]:
            if (folder / name).exists():
                files.append(folder / name)
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    dest = BASE / "course_dynamics_repair_review.zip"
    with zipfile.ZipFile(str(dest), "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(str(p), str(p.relative_to(ROOT)))
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(str(dest)) as z:
        assert z.testzip() is None
        for name, digest in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
    receipt = dict(
        file=dest.name,
        bytes=dest.stat().st_size,
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        members=len(manifest) + 1,
    )
    (BASE / "PACKAGE_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
