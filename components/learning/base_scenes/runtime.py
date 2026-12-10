"""Only manage the dedicated replica server, never an existing user's world."""

import json, os, time, subprocess
from pathlib import Path

ROOT = Path(__file__).absolute().parent.parent
BASE = ROOT / "reports/mission16"
CARLA = Path(
    "/home/alfa-265k/Autonomous_Driving/2D-Emergency-Recoverability/.sim_runtime/carla/CARLA_0.9.15"
)
PORT = 29600
USERDIR = str(ROOT / ".runtime/carla_mission16")
LOGBASE = BASE / "runtime" / str(PORT)


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, allow_nan=False))


def owned():
    import psutil

    return [
        p
        for p in psutil.process_iter(["pid", "cmdline"])
        if "-userdir=" + USERDIR in (p.info["cmdline"] or [])
        and any("CarlaUE4-Linux-Shipping" in s for s in p.info["cmdline"] or [])
    ]


def connect():
    import carla

    assert len(owned()) == 1, "Dedicated server ownership required"
    c = carla.Client("127.0.0.1", PORT)
    c.set_timeout(120)
    return c


def start():
    LOGBASE.mkdir(parents=True, exist_ok=True)
    if not owned():
        args = [
            str(CARLA / "CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"),
            "CarlaUE4",
            "/Game/Carla/Maps/Town04",
            "-RenderOffScreen",
            "-nosound",
            "-quality-level=Epic",
            "-carla-rpc-port=" + str(PORT),
            "-carla-streaming-port=" + str(PORT + 1),
            "-carla-secondary-port=" + str(PORT + 2),
            "-userdir=" + USERDIR,
            "-abslog=" + str(LOGBASE / "engine.log"),
        ]
        with (LOGBASE / "stdout.log").open("a") as f:
            p = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        write(LOGBASE / "server.json", dict(pid=p.pid, args=args, started=time.time()))
    deadline = time.time() + 150
    while time.time() < deadline:
        try:
            c = connect()
            c.set_timeout(3)
            w = c.get_world()
            c.set_timeout(120)
            if not w.get_map().name.endswith("Town04"):
                w = c.load_world("Town04")
            st = w.get_settings()
            st.synchronous_mode = True
            st.fixed_delta_seconds = 0.02
            st.no_rendering_mode = True
            w.apply_settings(st)
            c.set_timeout(120)
            print("READY", w.get_map().name, flush=True)
            return c
        except RuntimeError:
            time.sleep(2)
    raise RuntimeError("CARLA startup timeout")


def stop():
    ps = owned()
    if ps:
        w = connect().get_world()
        a = [x for x in w.get_actors() if x.type_id.startswith(("vehicle.", "walker.", "sensor."))]
        assert not a, "Refuse to stop a world with remaining actors"
    for p in ps:
        p.terminate()
        try:
            p.wait(20)
        except Exception:
            p.kill()
            p.wait(10)
    write(
        LOGBASE / "stopped.json",
        dict(time=time.time(), pids=[p.pid for p in ps], actors_clean=True),
    )


if __name__ == "__main__":
    import sys

    start() if len(sys.argv) < 2 or sys.argv[1] == "start" else stop()
    sys.stdout.flush()
    os._exit(0)
