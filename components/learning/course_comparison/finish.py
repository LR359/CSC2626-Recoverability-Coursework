"""Complete processing, frozen comparisons, matched teaching and student execution."""

import argparse, json, os, subprocess, time
from course_comparison.common import ROOT, BASE
from course_comparison.run import jobs


def call(module, args=(), gpu=True):
    py = str(ROOT / (".venv-m07/bin/python" if gpu else ".venv/bin/python"))
    code = (
        "import runpy,sys,os;runpy.run_module(%r,run_name='__main__');sys.stdout.flush();sys.stderr.flush();os._exit(0)"
        % module
    )
    subprocess.run([py, "-c", code, *args], cwd=str(ROOT), check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--students-only", action="store_true")
    args = parser.parse_args()
    planned = jobs()
    while not all((BASE / "runs" / j["tag"] / "reference.json").exists() for j in planned):
        if (BASE / "STOP_FINISH").exists():
            raise RuntimeError("Explicit stop file present")
        time.sleep(10)
    # The last physical worker may still be shutting down after reference output.
    time.sleep(10)
    if not args.students_only:
        call("course_comparison.data")
        call("course_comparison.audit")
        call("course_comparison.train")
        call("course_comparison.forecast")
    call("course_comparison.teachers")
    student_jobs = json.loads((BASE / "teachers/STUDENT_JOBS.json").read_text())
    py = str(ROOT / ".venv/bin/python")
    for start in range(0, len(student_jobs), 3):
        subprocess.run([py, "-m", "base_scenes.runtime", "start"], cwd=str(ROOT), check=True)
        try:
            for job in student_jobs[start : start + 3]:
                call("course_comparison.teachers", ["--execute", job["tag"]], False)
        finally:
            subprocess.run([py, "-m", "base_scenes.runtime", "stop"], cwd=str(ROOT), check=True)
    call("course_comparison.report")
    print("COMPARISON_AND_MATCHED_STUDENTS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
