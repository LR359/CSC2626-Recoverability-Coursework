"""Source, numerical evidence, weights and predictions under the upload size limit."""

import hashlib, json, subprocess, zipfile
from pathlib import Path
from course_comparison.common import ROOT, BASE, sha, write


def main():
    paths = set()
    for name in subprocess.check_output(
        ["git", "ls-files", "*.py"], cwd=str(ROOT), text=True
    ).splitlines():
        paths.add(ROOT / name)
    for module in [
        "course_comparison",
        "course_imitation",
        "course_dynamics_repair",
        "course_motorway",
        "base_scenes",
        "motorway_recovery_search",
    ]:
        paths.update(p for p in (ROOT / module).glob("*") if p.suffix in [".py", ".md"])
    for folder in ["configs/course_comparison", "research/specifications/coursework_review"]:
        paths.update(p for p in (ROOT / folder).rglob("*") if p.suffix in [".json", ".md"])
    for name in [
        "README.md",
        "docs/COURSEWORK_STATUS.md",
        "docs/EXPERIMENTS.md",
        "docs/SETUP.md",
        "tests/test_course_comparison.py",
    ]:
        paths.add(ROOT / name)
    for p in BASE.rglob("*"):
        if any(part in ["source_snapshots", "__pycache__"] for part in p.relative_to(BASE).parts):
            continue
        if p.name in ["PACKAGE_RECEIPT.json", "GITHUB_PUBLISHED.json", "RELEASE_NOTES.md"]:
            continue
        if p.suffix in [".json", ".npz", ".pt", ".md", ".png", ".pdf", ".csv"] or p.name in [
            "INTEGRATION_TESTS.log",
            "finish.log",
            "construction_variance_patch_tests.log",
            "student_resume.log",
            "final_checks.log",
            "student_postchecks.log",
        ]:
            paths.add(p)
    paths = sorted(p for p in paths if p.is_file())
    manifest = dict(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip(),
        files={
            str(p.relative_to(ROOT)): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in paths
        },
        excluded=[
            "Raw trace.jsonl.gz files",
            "videos",
            "CARLA binaries",
            "virtual environments",
            "workstation credentials",
        ],
    )
    intro = """# Motorway controlled comparison review\n\nRead `reports/course_comparison/INTERPRETATION.md` first, then `RESULTS.md`, `PHYSICAL_OUTCOMES.csv` and `DATASET_AUDIT.json`. Student failures are detailed in `STUDENT_DIAGNOSTICS.json`.\n\nThis package includes the frozen grouped design, processed observations/actions/masks, all nine world/direct model checkpoints and their individual predictions, mean/median descriptor controls, teacher rankings/check outcomes, three student datasets/checkpoints, and all 162 reference plus 27 student physical outcome records. All seeds and unresolved cases remain included.\n\n`VERIFICATION.json` reports checkpoint reload and provenance checks; `MANIFEST.json` hashes every payload file. Raw physical traces, videos and simulator/environment binaries are excluded. Full physical/feature audit reproduction requires the retained local trace archive and CARLA installation. Original absolute paths are provenance references, not portable installation paths.\n\nThe study has one motorway template and held-out parameter groups, not independent scenario families. Recorded-action imagination and offline shortlist checks do not establish online planning. The pedestrian family and final two-family synthesis remain outstanding.\n"""
    target = BASE / "course_motorway_comparison_v1.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("START_HERE.md", intro)
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
        for p in paths:
            z.write(p, str(p.relative_to(ROOT)))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for name, record in manifest["files"].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == record["sha256"]
    assert target.stat().st_size < 512 * 1024**2
    receipt = dict(
        file=str(target.relative_to(ROOT)),
        bytes=target.stat().st_size,
        sha256=sha(target),
        payload_files=len(paths),
        source_commit=manifest["commit"],
        all_payload_hashes_verified=True,
        raw_traces_included=False,
    )
    write(BASE / "PACKAGE_RECEIPT.json", receipt)
    (BASE / "SHA256SUMS.txt").write_text(receipt["sha256"] + "  " + target.name + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
