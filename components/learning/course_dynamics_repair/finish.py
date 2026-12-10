"""Wait for the owned campaign, then build, fit, audit and package its results."""

import subprocess, time
import psutil
from course_dynamics_repair.freeze import ROOT, BASE
from course_dynamics_repair.run import jobs


def main():
    while any(
        "course_dynamics_repair.campaign" in (p.info["cmdline"] or [])
        or "course_dynamics_repair.run" in (p.info["cmdline"] or [])
        for p in psutil.process_iter(["cmdline"])
    ):
        time.sleep(5)
    missing = [
        j["tag"] for j in jobs() if not (BASE / "runs" / j["tag"] / "reference.json").exists()
    ]
    assert not missing, "Campaign incomplete: " + str(missing)
    from base_scenes.runtime import owned

    assert not owned(), "Campaign must cleanly stop owned CARLA first"
    py = str(ROOT / ".venv-m07/bin/python")
    for module in ["data", "train", "diagnose", "verify", "report"]:
        print("START", module, flush=True)
        with (BASE / (module + ".log")).open("w") as f:
            subprocess.run(
                [py, "-m", "course_dynamics_repair." + module],
                cwd=str(ROOT),
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
        print("DONE", module, flush=True)


if __name__ == "__main__":
    main()
