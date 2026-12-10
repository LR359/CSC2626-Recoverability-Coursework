"""Run one named base response, waiting for the owned native-map server first."""

import argparse, json, os, re, sys
from pathlib import Path
from base_scenes import runtime
from base_scenes.runner import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("response", choices=["B", "BR", "N"])
    parser.add_argument(
        "--tag", required=True, help="A new output name; existing evidence is never overwritten."
    )
    parser.add_argument(
        "--capture", action="store_true", help="Encode synchronized 1080p views directly to MP4."
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("Use letters, digits, underscores and hyphens in the new tag.")
    root = Path(__file__).resolve().parents[1]
    v = os.statvfs(root)
    if v.f_bavail * v.f_frsize < 21 * 1024**3:
        raise RuntimeError("Insufficient space for the 20 GiB floor plus 1 GiB run allowance.")
    if runtime.owned():
        world = runtime.connect().get_world()
        if any(
            a.type_id.startswith(("vehicle.", "walker.", "sensor.")) for a in world.get_actors()
        ):
            raise RuntimeError("Owned world is in use; refusing to reset it.")
    runtime.start()
    job = json.loads(
        (root / "configs/mission16" / ("B01_" + args.response + "_review.json")).read_text()
    )
    job.update(tag=args.tag, capture=args.capture)
    execute(job)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
