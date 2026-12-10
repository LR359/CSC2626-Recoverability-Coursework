"""Decode selected clips and verify complete synchronized native camera frames."""

import json, subprocess, sys, hashlib
from pathlib import Path
from motorway_recovery_search.common import write


def verify(path):
    path = Path(path)
    frames = json.loads((path / "camera_frames.json").read_text())
    rows = []
    assert frames["dashcam"] == frames["overhead"] == frames["conflict"], "Camera mismatch"
    for view in ("dashcam", "overhead", "conflict"):
        p = path / (view + ".mp4")
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_read_frames",
                "-of",
                "json",
                str(p),
            ]
        )
        st = json.loads(raw)["streams"][0]
        assert st["width"] == 1920 and st["height"] == 1080 and st["r_frame_rate"] == "25/1"
        assert int(st["nb_read_frames"]) == len(frames[view])
        subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-i", str(p), "-f", "null", "-"], check=True
        )
        rows.append(
            dict(
                view=view,
                properties=st,
                bytes=p.stat().st_size,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                decode="PASS",
            )
        )
    result = dict(
        synchronized=True, views=rows, visual_review="Separate manual frame inspection required"
    )
    write(path / "media_verification.json", result)
    print(path, "PASS", len(frames["dashcam"]), "frames", flush=True)
    return result


if __name__ == "__main__":
    for p in sys.argv[1:]:
        verify(p)
