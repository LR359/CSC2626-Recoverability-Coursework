"""Compact review bundle plus a bounded full-trace validation evidence archive."""

import hashlib
import json
import subprocess
import zipfile
from course_interface.common import ROOT, BASE, SOURCE, sha, write


def make_archive(target, paths, intro, scope):
    paths = sorted(set(p for p in paths if p.is_file()))
    manifest = dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT))
        .decode()
        .strip(),
        scope=scope,
        files={
            str(p.relative_to(ROOT)): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in paths
        },
    )
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("START_HERE.md", intro)
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
        for p in paths:
            z.write(p, str(p.relative_to(ROOT)))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for name, entry in manifest["files"].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == entry["sha256"]
    assert target.stat().st_size < 512_000_000
    return dict(
        file=str(target.relative_to(ROOT)),
        bytes=target.stat().st_size,
        sha256=sha(target),
        payload_files=len(paths),
        source_commit=manifest["source_commit"],
        verified=True,
    )


def main():
    assert json.loads((BASE / "VERIFICATION.json").read_text())["status"] == "PASS"
    paths = [
        ROOT / n
        for n in subprocess.check_output(["git", "ls-files", "*.py"], cwd=str(ROOT))
        .decode()
        .splitlines()
    ]
    paths += list((ROOT / "course_interface").glob("*.py")) + list(
        (ROOT / "course_interface").glob("*.md")
    )
    for folder in [
        "configs/course_interface",
        "configs/course_comparison",
        "research/specifications/coursework_review",
    ]:
        paths += [p for p in (ROOT / folder).rglob("*") if p.suffix in [".json", ".md"]]
    paths += [
        ROOT / p
        for p in ["docs/COURSEWORK_STATUS.md", "docs/SETUP.md", "configs/mission13/route.json"]
    ]
    for p in BASE.rglob("*"):
        if p.name in ["PACKAGE_RECEIPT.json", "GITHUB_PUBLISHED.json", "RELEASE_NOTES.md"]:
            continue
        if (
            p.suffix in [".json", ".md", ".csv", ".png", ".pdf"]
            or p.name == "INTEGRATION_TESTS.log"
        ):
            paths.append(p)
    for arm in ["reference", "equal_label"]:
        folder = SOURCE / "teachers" / arm
        paths += [
            folder / n
            for n in [
                "student.pt",
                "student_numpy.npz",
                "teacher_v1.npz",
                "offline_predictions.npz",
                "TEACHER_DATA.json",
                "TRAINING_SUMMARY.json",
            ]
        ]
    paths += [
        SOURCE / "INTERPRETATION.md",
        SOURCE / "RESULTS.json",
        SOURCE / "STUDENT_WEIGHT_COMPARISON.json",
    ]
    intro = "# Interface diagnostic review\n\nRead reports/course_interface/INTERPRETATION.md, then RESULTS.md and RESULTS.json. This is a 32-run TRAIN/validation development experiment, not a fresh test. No model weights were retrained. All conditions and failures are retained.\n\nThe review includes source, frozen settings, all physical outcome records, critical-window errors, student weights and teacher-forced arrays. Raw traces are not in this compact ZIP. The companion validation-traces ZIP contains all sixteen full validation traces, selected by split before outcomes, to inspect contacts, clearance and timing. All TRAIN traces remain local. Neither ZIP includes CARLA binaries or environments. Absolute paths are provenance references.\n"
    compact = make_archive(
        BASE / "course_interface_review_v1.zip",
        paths,
        intro,
        "All 32 outcomes and diagnostics; no raw traces",
    )
    jobs = json.loads((BASE / "JOBS.json").read_text())
    trace_paths = []
    for job in jobs:
        if job["course_group"]["split"] != "validation":
            continue
        trace_paths += [
            p for p in (BASE / "runs" / job["tag"]).iterdir() if p.suffix in [".json", ".gz"]
        ]
    trace_paths += [
        ROOT / "configs/mission13/route.json",
        BASE / "FROZEN_CONFIGURATION.json",
        BASE / "JOBS.json",
        BASE / "RESULTS.md",
        BASE / "INTERPRETATION.md",
    ]
    detailed = make_archive(
        BASE / "course_interface_validation_traces_v1.zip",
        trace_paths,
        "# Full validation trace evidence\n\nAll sixteen validation executions from the frozen interface diagnostic. No favorable-outcome selection. Use alongside course_interface_review_v1.zip for evaluator/source code. Raw trace.jsonl.gz files preserve every actor state, public packet, control queue and physical frame. TRAIN traces remain local.\n",
        "All 16 validation traces; TRAIN traces excluded by split, not outcome",
    )
    receipt = dict(compact=compact, validation_traces=detailed)
    write(BASE / "PACKAGE_RECEIPT.json", receipt)
    (BASE / "SHA256SUMS.txt").write_text(
        "\n".join(r["sha256"] + "  " + r["file"].split("/")[-1] for r in receipt.values()) + "\n"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
