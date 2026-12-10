"""Label a recorded overhead using poses from the exact camera physics frame."""

import gzip, json, subprocess, sys, hashlib
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont


def annotate(folder):
    folder = Path(folder)
    geometry = json.loads((folder / "camera_geometry.json").read_text())["overhead"]
    settings = json.loads((folder / "render_settings.json").read_text())["views"]["overhead"]
    width = int(settings["image_size_x"])
    height = int(settings["image_size_y"])
    focal = width / (2 * np.tan(np.deg2rad(float(settings["fov"])) / 2))
    poses = {}
    for line in gzip.open(folder / "trace.jsonl.gz", "rt"):
        row = json.loads(line)
        poses[row["post_frame"] if "post_time_s" in row else row["pre_frame"]] = row["actors"]
    cap = cv2.VideoCapture(str(folder / "overhead.mp4"))
    target = folder / "overhead_diagnostic.mp4"
    assert not target.exists(), "Do not overwrite diagnostic evidence"
    writer = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "fast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ],
        stdin=subprocess.PIPE,
    )
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    frames = 0
    try:
        for g in geometry:
            ok, bgr = cap.read()
            assert ok, "Missing video frame"
            assert g["frame"] in poses, "Missing exact camera-frame pose"
            im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(im)
            matrix = np.asarray(g["world_to_camera"])
            for name, q in poses[g["frame"]].items():
                if name.startswith("prop_"):
                    continue
                p = np.array(q["position"] + [1.0])
                p[2] += 0.8
                x, y, z = (matrix @ p)[:3]
                if x <= 0:
                    continue
                u = int(width / 2 + focal * y / x)
                v = int(height / 2 - focal * z / x)
                if not (0 < u < width and 0 < v < height):
                    continue
                label = name.replace("_", " ")
                box = draw.textbbox((u + 8, v - 25), label, font=font)
                draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill="#102039")
                draw.text(
                    (u + 8, v - 25), label, font=font, fill="#7de3ca" if name == "ego" else "white"
                )
                draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill="#7de3ca")
            draw.rectangle((14, 14, 640, 52), fill="#102039")
            draw.text(
                (24, 20),
                f"Native physical frame {g['frame']} · {g['time_s']:.2f} s",
                font=font,
                fill="white",
            )
            writer.stdin.write(np.asarray(im).tobytes())
            frames += 1
    finally:
        cap.release()
        writer.stdin.close()
        assert writer.wait(60) == 0
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(target), "-f", "null", "-"], check=True
    )
    receipt = dict(
        source="overhead.mp4",
        output=target.name,
        frames=frames,
        pose_frame="Exact camera frame matched to recorded state frame (post_frame for B01, next pre_frame for B02-B05)",
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    )
    (folder / "diagnostic_verification.json").write_text(json.dumps(receipt, indent=2))
    print(folder, "diagnostic verified", frames, flush=True)


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        annotate(folder)
