"""Compact reproducible review and all six full validation traces, each below 512 MB."""

import subprocess
from course_interface.package import make_archive
from course_selector.common import ROOT, BASE, SOURCE, read, write


def main():
    assert read(BASE / "VERIFICATION.json")["status"] == "PASS"
    assert read(BASE / "PORTABLE_AUDIT.json")["status"] == "PASS"
    paths = [
        ROOT / n
        for n in subprocess.check_output(["git", "ls-files", "*.py"], cwd=str(ROOT))
        .decode()
        .splitlines()
    ]
    paths += list((ROOT / "course_selector").glob("*"))
    for folder in [
        "configs/course_selector",
        "configs/course_comparison",
        "configs/course_interface",
        "configs/course_motorway",
        "configs/course_dynamics_repair",
        "configs/course_imitation",
        "configs/course_pedestrian",
        "research/specifications/coursework_review",
    ]:
        paths += [p for p in (ROOT / folder).rglob("*") if p.suffix in [".json", ".md"]]
    paths += [
        ROOT / p
        for p in ["configs/mission13/route.json", "docs/COURSEWORK_STATUS.md", "docs/SETUP.md"]
    ]
    excluded = {"PACKAGE_RECEIPT.json", "GITHUB_PUBLISHED.json", "RELEASE_NOTES.md"}
    for p in BASE.rglob("*"):
        if p.name in excluded:
            continue
        if (
            p.suffix in [".json", ".md", ".csv", ".npz", ".pt", ".png", ".pdf", ".html"]
            or p.name == "INTEGRATION_TESTS.log"
        ):
            paths.append(p)
    paths += [
        SOURCE / p
        for p in [
            "dataset_v1.json",
            "dataset_v1.npz",
            "INTERPRETATION.md",
            "STUDENT_WEIGHT_COMPARISON.json",
            "PREANALYSIS_RECEIPT.json",
            "FROZEN_CONFIGURATION.json",
        ]
    ]
    for arm in ["reference", "equal_label"]:
        paths += [
            SOURCE / "teachers" / arm / n for n in ["student_numpy.npz", "TRAINING_SUMMARY.json"]
        ]
    paths += list((SOURCE / "models").glob("*/results.json"))
    paths += list((SOURCE / "models").glob("*/model.pt"))
    for context in ["c06_occupied", "c06_open"]:
        for option in ["B", "R", "BR"]:
            paths += [
                SOURCE / "runs" / (context + "_cue_" + option) / name
                for name in ["reference.json", "job.json"]
            ]
    intro = """# Committed recovery selector review

Open reports/course_selector/index.html for the fully offline interactive report. It shows every execution as schematic recorded telemetry, not camera footage. Read INTERPRETATION.md, RESULTS.md and TEST_RESULTS.json in that directory for qualifications.

The archive contains all 87 physical outcome records, all three selector checkpoints, both distinct continuous-student exports, target masks, prior world-model checkpoints and processed data, causal training/validation histories, all executed decision prefixes, all 121,800 ego-trajectory rows, frozen protocols, source and tests. Raw full-actor traces are excluded. The companion archive contains all six validation traces; all 81 fresh-test raw traces remain preserved locally. Nothing is cherry-picked by outcome.

With numpy and torch installed, from the extracted root run:

    python -m pytest -q tests/test_course_selector.py tests/test_course_interface.py tests/test_course_comparison.py
    python -m course_selector.portable_audit

The first command is the portable contract test subset (17 tests); the second replays all 33 learned selector decisions. The recorded 55-test integration run used the full workstation archive. Several historical imitation tests and full physical verification deliberately require historical/raw traces not included here. Their absence is not a current selector test failure. Full simulation needs CARLA 0.9.15 and the documented local dependencies; absolute provenance paths describe the workstation and are not laptop requirements.

Nine fresh contexts belong to three parameter groups in one motorway scenario family, with one selector seed. No general safety, end-to-end driving, new learner-state aggregation or pedestrian completion is claimed.
"""
    compact = make_archive(
        BASE / "course_selector_review_v1.zip",
        paths,
        intro,
        "All current selector evidence except raw full-actor traces; portable target/decision and contract tests",
    )
    detailed = []
    for j in read(BASE / "VALIDATION_JOBS.json"):
        detailed += [
            p for p in (BASE / "runs" / j["tag"]).iterdir() if p.suffix in [".json", ".gz"]
        ]
    detailed += [
        BASE / n
        for n in ["VALIDATION_JOBS.json", "VALIDATION_FREEZE.json", "VALIDATION_RESULTS.json"]
    ]
    raw = make_archive(
        BASE / "course_selector_validation_traces_v1.zip",
        detailed,
        "# Full validation evidence\n\nAll six validation executions, selected by split before outcome. Use with the compact review source. Full-actor states, public packets, requests and queues are preserved at every physics frame.\n",
        "All six physical validation traces, no outcome-based selection",
    )
    write(BASE / "PACKAGE_RECEIPT.json", dict(compact=compact, validation_traces=raw))
    (BASE / "SHA256SUMS.txt").write_text(
        "\n".join(r["sha256"] + "  " + r["file"].split("/")[-1] for r in [compact, raw]) + "\n"
    )
    print(compact, raw)


if __name__ == "__main__":
    main()
