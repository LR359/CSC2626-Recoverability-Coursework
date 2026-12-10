"""Restart the owned simulator between groups to bound repeated-map-load failures."""

import json, subprocess, time
from course_dynamics_repair.freeze import ROOT, BASE, CONFIG

if __name__ == "__main__":
    py = str(ROOT / ".venv/bin/python")
    for group in json.loads(CONFIG.read_text())["groups"]:
        subprocess.run([py, "-m", "base_scenes.runtime", "start"], check=True, cwd=str(ROOT))
        subprocess.run(
            [py, "-m", "course_dynamics_repair.run", "--group", group["id"]],
            check=True,
            cwd=str(ROOT),
        )
        subprocess.run([py, "-m", "base_scenes.runtime", "stop"], check=True, cwd=str(ROOT))
        print("GROUP_COMPLETE", group["id"], flush=True)
