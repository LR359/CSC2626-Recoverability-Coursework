"""Complete evidence accounting without selecting favorable seeds or dropping invalid runs."""

import csv, json
from collections import Counter
import numpy as np
from course_comparison.common import BASE, CONFIG, write


def read(path):
    return json.loads(path.read_text())


def f(value):
    return "—" if value is None else "%.4f" % value


def main():
    cfg = read(CONFIG)
    audit = read(BASE / "DATASET_AUDIT.json")
    meta = read(BASE / "dataset_v1.json")
    outputs = {
        "descriptor_mean": read(BASE / "descriptor_mean.json"),
        "descriptor_median": read(BASE / "descriptor_median.json"),
    }
    for seed in cfg["train_seeds"]:
        for arm in ["direct_history", "equal_label", "full"]:
            outputs["%s_seed%d" % (arm, seed)] = read(
                BASE / "models" / ("%s_seed%d" % (arm, seed)) / "results.json"
            )
    teacher = read(BASE / "teachers/TEACHER_COMPARISON.json")
    student_jobs = read(BASE / "teachers/STUDENT_JOBS.json")
    student_rows = []
    for job in student_jobs:
        path = BASE / "student_executions/runs" / job["tag"] / "reference.json"
        r = read(path) if path.exists() else {}
        student_rows.append(
            dict(
                tag=job["tag"],
                arm=job["student_contract"]["teacher_arm"],
                group=job["course_group"]["id"],
                context=job["course_group"]["context"],
                status=r.get("status", "PENDING"),
                margin=r.get("margin"),
                ego_contact=r.get("ego_contact"),
                terminal_pass=r.get("terminal_pass"),
                quality_failures=r.get("quality_failures"),
            )
        )
    by_tag = {r["tag"]: r for r in meta["records"]}
    teacher_families = {
        arm: {
            split: dict(
                Counter(
                    by_tag[r["selected"]]["policy"]
                    for r in teacher["rows"]
                    if r["arm"] == arm and r["split"] == split and r["selected"]
                )
            )
            for split in ["train", "validation", "test"]
        }
        for arm in ["reference", "equal_label", "full"]
    }
    reference_gaps = []
    for p in meta["profiles"]:
        if p["query"] != "cue":
            continue
        supported = sorted(
            [y for y, m in zip(p["margins"], p["mask"]) if m and y >= 0], reverse=True
        )
        if len(supported) >= 2:
            reference_gaps.append(
                dict(
                    profile=p["id"],
                    split=p["split"],
                    top_two_supported_margin_gap=supported[0] - supported[1],
                )
            )
    counts = {
        arm: dict(Counter(r["status"] for r in student_rows if r["arm"] == arm))
        for arm in ["reference", "equal_label", "full"]
    }
    endpoint = {name: r["profile_metrics"]["test"]["cue"]["actual"] for name, r in outputs.items()}
    complete_test_profiles = [
        p
        for p in meta["profiles"]
        if p["split"] == "test" and p["query"] == "cue" and all(p["mask"])
    ]
    common_options = [
        name
        for i, name in enumerate(["B", "R", "BR"])
        if complete_test_profiles and all(p["margins"][i] >= 0 for p in complete_test_profiles)
    ]
    paired = []
    for seed in cfg["train_seeds"]:
        a = endpoint["full_seed%d" % seed]["macro_group_margin_mae"]
        b = endpoint["equal_label_seed%d" % seed]["macro_group_margin_mae"]
        paired.append(
            dict(
                seed=seed,
                full_minus_equal_macro_mae=a - b if a is not None and b is not None else None,
            )
        )
    out = dict(
        status=(
            "BOUNDED_MOTORWAY_COMPARISON_COMPLETE"
            if all(r["status"] != "PENDING" for r in student_rows)
            else "INCOMPLETE_STUDENT_EXECUTION"
        ),
        dataset=audit["splits"],
        training_contrasts=audit["train_within_controller_contrasts"],
        training_pair_common_entries=dict(Counter(p["resolved_entries"] for p in audit["pairs"])),
        max_training_profile_distance=max(p["distance"] for p in audit["pairs"]),
        test_cue_endpoint=endpoint,
        paired_seed_differences=paired,
        common_supported_controllers_on_complete_test_cue_profiles=common_options,
        complete_test_cue_profiles=len(complete_test_profiles),
        teacher_summary=teacher["summary"],
        teacher_selected_policy_counts=teacher_families,
        reference_teacher_top_two_margin_gaps=reference_gaps,
        equal_full_targets_identical=teacher["equal_full_targets_identical"],
        student_counts=counts,
        student_executions=student_rows,
        remaining=[
            "TRAIN/validation-only repair of closed-loop imitation, with a separately frozen future test",
            "Qualified pedestrian-family dataset and controlled study",
            "Final two-family course synthesis",
        ],
        limits=[
            "One fixed motorway template and narrow held-out parameter groups",
            "Three model seeds, one student seed; no statistical safety claim",
            "Invalid scenes and unmatched profiles stay masked",
            "Recorded-action imagination and retrospective shortlist checks, not live model planning",
        ],
    )
    write(BASE / "RESULTS.json", out)
    ledger = []
    for r in meta["records"]:
        result = read(BASE / "runs" / r["tag"] / "reference.json")
        ledger.append(
            dict(
                stage="reference",
                tag=r["tag"],
                split=r["split"],
                group=r["group"],
                policy=r["policy"],
                status=result["status"],
                raw_margin=result["margin"],
                ego_contact=result["ego_contact"],
                terminal_pass=result["terminal_pass"],
                negative_components=";".join(k for k, v in result["components"].items() if v < 0),
                quality_failures=";".join(result["quality_failures"]),
            )
        )
    for r in student_rows:
        result = read(BASE / "student_executions/runs" / r["tag"] / "reference.json")
        ledger.append(
            dict(
                stage="student",
                tag=r["tag"],
                split="test",
                group=r["group"],
                policy=r["arm"],
                status=result["status"],
                raw_margin=result["margin"],
                ego_contact=result["ego_contact"],
                terminal_pass=result["terminal_pass"],
                negative_components=";".join(k for k, v in result["components"].items() if v < 0),
                quality_failures=";".join(result["quality_failures"]),
            )
        )
    with (BASE / "PHYSICAL_OUTCOMES.csv").open("w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=list(ledger[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger)
    lines = [
        "# Motorway: frozen recovery-profile comparison and checked teaching",
        "",
        "**This completes the bounded motorway comparison and matched student executions. It does not complete the second-family coursework study.** All settings and split assignments were frozen before new model fitting. Old r04/r05 test groups were not reused.",
        "",
        "## Physical data and qualification",
        "",
        "Twelve base parameter groups share one motorway template: six TRAIN, three validation and three TEST. Each has occupied, intermediate and open receiving-corridor siblings in the same split. Initial ego speed and right-SUV braking phase vary within a narrow declared range; frontal actor gaps and all three candidate controllers remain fixed. The command delay is 0.65 s, horizon 28 s and physics interval 20 ms. There are 162 planned reference executions and 27 planned student executions.",
        "",
        "| Split | Base groups | Executions | Supported | Refuted | Unresolved | Aligned / total profiles | Complete profiles |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, v in audit["splits"].items():
        c = v["outcomes"]
        lines.append(
            "| %s | %d | %d | %d | %d | %d | %d/%d | %d |"
            % (
                split,
                len(v["groups"]),
                v["runs"],
                c.get("SUPPORTED", 0),
                c.get("REFUTED", 0),
                c.get("UNRESOLVED", 0),
                v["aligned_profiles"],
                v["profiles"],
                v["complete_profiles"],
            )
        )
    lines += [
        "",
        "TRAIN contains qualified within-controller success/failure contrasts for: **"
        + ", ".join(audit["train_within_controller_contrasts"])
        + "**. All invalid executions remain in the ledger. A resolved record can still be excluded from a pooled profile if public histories fail alignment. Profile matching now includes the full normalized 10Hz history difference, as well as exact visibility/known flags, query time and measured actor position/speed tolerances. These remain approximate replayed histories, not exact common-history certificates.",
        "",
        "Training pair common-entry counts: "
        + str(dict(Counter(p["resolved_entries"] for p in audit["pairs"])))
        + "; largest clipped profile-distance target: "
        + f(max(p["distance"] for p in audit["pairs"]))
        + ". Distances with fewer than three common entries describe only the resolved overlap; they are not complete-policy-set distances.",
        "",
        "## Four-arm recovery comparison",
        "",
        "Primary endpoint: macro base-group mean clipped-margin MAE on resolved aligned initial-cue TEST profile entries. Lower is better. The descriptor mean is the historical baseline; a descriptor median is additionally reported because it is a strong MAE comparator. Neural arms use the same recurrent encoder/readout size and resolved labels. Equal-label and full models share the same dynamics/rollout/successor losses; only the full model adds profile-distance loss. All three use the same validation-margin checkpoint rule, 600 optimizer steps and seeds 17/29/43.",
        "",
        "| Arm / seed | Macro-group MAE | Pooled MAE | False admissions / accepted | Missed / supported | Exact complete option sets |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, v in endpoint.items():
        lines.append(
            "| %s | %s | %s | %d/%d | %d/%d | %d/%d |"
            % (
                name,
                f(v["macro_group_margin_mae"]),
                f(v["margin_mae"]),
                v["false_admissions"],
                v["accepted"],
                v["missed_supported"],
                v["supported"],
                v["exact_option_sets"],
                v["complete_profiles"],
            )
        )
    primary = endpoint["descriptor_mean"]
    lines += [
        "",
        "The primary comparison contains %d resolved candidate labels across %d base groups with usable labels; %d profiles have all three resolved options."
        % (
            primary["labels"],
            sum(g["labels"] > 0 for g in primary["group_metrics"]),
            primary["complete_profiles"],
        ),
    ]
    lines += [
        "",
        "Full minus equal-label paired macro-MAE differences (negative favors full): "
        + ", ".join("%d: %s" % (r["seed"], f(r["full_minus_equal_macro_mae"])) for r in paired)
        + ". These are optimization-seed differences on the same physical test groups, not independent environment replications or significance tests.",
        "",
        "The complete per-group, per-profile and per-record predictions are retained in each model result file. Missing/unresolved entries are not treated as failures or as correct predictions. Classification uses the predeclared zero-margin threshold. All seeds are reported.",
        "",
        "## Successor propagation",
        "",
        "The same continuation descriptors and independently executed prefix-plus-continuation labels are evaluated from the actual reached history, the original history without propagation, and the imagined successor. The imagination receives recorded future controls. Labels retain prefix violations and the original horizon; no future-only reset or policy-generated imagination is claimed.",
        "",
        "| Model / seed | Actual successor MAE | No propagation MAE | Imagined successor MAE | Imagined exact sets |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in outputs.items():
        if not name.startswith(("equal_label", "full_")):
            continue
        v = r["profile_metrics"]["test"]["after_prefix_1s"]
        im = v.get("imagined", {})
        lines.append(
            "| %s | %s | %s | %s | %d/%d |"
            % (
                name,
                f(v["actual"]["margin_mae"]),
                f(v["no_propagation"]["margin_mae"]),
                f(im.get("margin_mae")),
                im.get("exact_option_sets", 0),
                im.get("complete_profiles", 0),
            )
        )
    lines += [
        "",
        "Recorded-control forecast errors at approximately one and three seconds, for both all-start and critical-post-query windows, are in `FORECAST_DIAGNOSTICS.json`. These include normalized error, ego speed/lateral error and visible-object longitudinal error in physical units. They are separate endpoints from recovery discrimination.",
        "",
        "## Matched checked teachers and students",
        "",
        "Two explicit pre-fitting corrections are recorded: exhaustive-reference cost is charged three checks, and unresolved histories are excluded from the shared latent-variance regularizer. Ranking/target rules, splits, architecture, hyperparameters and test protocol were unchanged. A third amendment, after world-model fitting but before student physical tests, verifies NumPy export against CPU PyTorch at the unchanged 1e-5 tolerance and records GPU roundoff separately. The original receipt and all amendments are retained.",
        "",
        "Equal-label and full teachers average the predicted margins from their three fixed model seeds; no seed is selected using TEST results. Both rank the same three controllers and check at most two in rank order, retaining the first independently supported candidate. The reference teacher evaluates the exhaustive three-candidate library and chooses the supported candidate with highest clipped reference margin. Checks replay recorded independent physical outcomes: this evaluates shortlist coverage, not live planner latency.",
        "",
        "| Teacher | TRAIN targets / profiles | Validation targets / profiles | TEST verified coverage / profiles | TEST checks |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, ss in teacher["summary"].items():
        lines.append(
            "| %s | %d/%d | %d/%d | %d/%d | %d |"
            % (
                arm,
                ss["train"]["verified_targets"],
                ss["train"]["profiles"],
                ss["validation"]["verified_targets"],
                ss["validation"]["profiles"],
                ss["test"]["verified_targets"],
                ss["test"]["profiles"],
                ss["test"]["checks"],
            )
        )
    lines += [
        "",
        "Equal-label/full selected target sets identical: "
        + ", ".join("%s=%s" % (s, v) for s, v in teacher["equal_full_targets_identical"].items())
        + ". If their targets are identical, student differences cannot establish teacher-quality improvement.",
        "",
        "Selected controller counts by teacher/split and the reference teacher's top-two supported-margin gaps are retained in RESULTS.json. Very small reference-margin gaps can make an argmax choice sensitive to replay variation; target diversity alone is not evidence of better recovery reasoning. Ranking rules were not changed after inspecting these gaps.",
        "",
        "Each student uses the same 100-input/32-hidden GRU, student seed 17, optimizer/1000-step budget, 10Hz decision cadence, immediate public-cue update, queue and envelope tracker. Only selected TRAIN demonstrations fit weights; validation targets select checkpoints. TEST teaching outcomes are coverage diagnostics and never enter fitting. Different target coverage is reported explicitly.",
        "",
        "| Student teacher | Supported | Refuted | Unresolved | Pending | Planned test executions |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, c in counts.items():
        lines.append(
            "| %s | %d | %d | %d | %d | 9 |"
            % (
                arm,
                c.get("SUPPORTED", 0),
                c.get("REFUTED", 0),
                c.get("UNRESOLVED", 0),
                c.get("PENDING", 0),
            )
        )
    lines += [
        "",
        "All arms execute exactly the same nine physical TEST contexts. Invalid physical contexts are retained as unresolved, not counted as successes. The earlier three checked learner-state handoffs remain a separate completed cycle; no additional aggregation round is claimed here.",
        "",
        "## Limits and next step",
        "",
        "Controllers supported in every complete TEST initial-cue profile: **"
        + (", ".join(common_options) or "none")
        + "** ("
        + str(len(complete_test_profiles))
        + " complete profiles; unresolved profiles excluded).",
        "",
        "Strong braking remains in the library. Changed option profiles do not by themselves demonstrate that choosing a different action is necessary for safety. A finite controller library cannot prove unrecoverability. Qualification uses sampled physical/native-road checks, not continuous safety certificates.",
        "",
        "The student panel has no supported recoveries. Low offline imitation error has not translated into reliable closed-loop behavior. The next step is TRAIN/validation-only imitation diagnosis and checked learner-state labeling, followed by a separately frozen future test. The minimal pedestrian-family qualification/comparison and final two-family synthesis also remain. Keep this motorway experiment frozen, including negative results; do not tune it using the published TEST outcomes.",
        "",
        "## Reproduction",
        "",
        "See `course_comparison/README.md`. Simulation sources/configuration, analysis contract, processed dataset, checkpoint hashes, per-candidate predictions, teacher choices and every physical reference result are retained. Raw traces and CARLA installations are excluded from compact review downloads.",
    ]
    (BASE / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(status=out["status"], student_counts=counts), indent=2))


if __name__ == "__main__":
    main()
