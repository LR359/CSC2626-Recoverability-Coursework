"""Run one reference-student validation and one checked learner-state round."""

import subprocess
from course_imitation.data import ROOT, BASE


def main():
    py = str(ROOT / ".venv/bin/python")
    gpu = str(ROOT / ".venv-m07/bin/python")

    def simulator(action):
        subprocess.run([py, "-m", "base_scenes.runtime", action], cwd=str(ROOT), check=True)

    def invoke(module, args):
        # Flush complete evidence, then avoid CARLA C++ interpreter-teardown waits.
        code = (
            "import runpy,sys,os; runpy.run_module('"
            + module
            + "',run_name='__main__'); sys.stdout.flush(); sys.stderr.flush(); os._exit(0)"
        )
        subprocess.run([py, "-c", code] + args, cwd=str(ROOT), check=True)

    simulator("start")
    invoke("course_imitation.run", ["--execute"])
    invoke("course_imitation.aggregate", ["--execute-handoffs"])
    simulator("stop")
    subprocess.run([gpu, "-m", "course_imitation.aggregate", "--train"], cwd=str(ROOT), check=True)
    simulator("start")
    invoke("course_imitation.aggregate", ["--execute-validation"])
    simulator("stop")
    print("IMITATION_ROUND_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
