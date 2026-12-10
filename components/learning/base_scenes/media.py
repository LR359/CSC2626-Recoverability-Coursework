"""Native CARLA cameras with exact physics-frame correspondence."""

import queue, subprocess, json
import numpy as np
from motorway_recovery_search.common import write


class Media:
    def __init__(
        self,
        world,
        ego,
        spawned,
        sensors,
        out,
        dt,
        scene_center=None,
        overhead_center=None,
        overhead_height=80,
    ):
        import carla

        self.out = out
        self.queues = {}
        self.encoders = {}
        self.frames = {}
        self.geometry = {}
        self.settings = {}
        views = dict(
            dashcam=(
                1920,
                1080,
                94,
                carla.Transform(carla.Location(x=1.35, y=-0.4, z=1.65), carla.Rotation(pitch=13)),
            ),
            overhead=(
                1920,
                1080,
                85,
                carla.Transform(carla.Location(x=80, z=145), carla.Rotation(pitch=-90)),
            ),
            conflict=(
                1920,
                1080,
                90,
                carla.Transform(
                    carla.Location(x=16, y=-35, z=12), carla.Rotation(pitch=-15, yaw=90)
                ),
            ),
        )
        if scene_center is not None:
            x, y, z = scene_center
            views["dashcam"] = (
                1920,
                1080,
                94,
                carla.Transform(carla.Location(x=1.35, y=-0.4, z=1.65), carla.Rotation(pitch=-3)),
            )
            ox, oy, oz = overhead_center or scene_center
            views["overhead"] = (
                1920,
                1080,
                95,
                carla.Transform(
                    carla.Location(x=ox, y=oy, z=oz + overhead_height),
                    carla.Rotation(pitch=-90, yaw=-90),
                ),
            )
            views["conflict"] = (
                1920,
                1080,
                90,
                carla.Transform(
                    carla.Location(x=x + 32, y=y + 28, z=z + 35),
                    carla.Rotation(pitch=-36, yaw=-139),
                ),
            )
        for name, (width, height, fov, tf) in views.items():
            bp = world.get_blueprint_library().find("sensor.camera.rgb")
            for k, v in dict(
                image_size_x=width,
                image_size_y=height,
                fov=fov,
                sensor_tick=0.0,
                enable_postprocess_effects="true",
                exposure_compensation="-1.0",
                motion_blur_intensity="0.0",
            ).items():
                bp.set_attribute(k, str(v))
            cam = (
                world.spawn_actor(bp, tf, attach_to=ego)
                if scene_center is None or name == "dashcam"
                else world.spawn_actor(bp, tf)
            )
            spawned.append(cam)
            sensors.append(cam)
            q = queue.Queue(maxsize=8)
            self.queues[name] = q
            self.frames[name] = []
            self.geometry[name] = []
            self.settings[name] = dict(cam.attributes)

            def receive(im, q=q):
                if q.full():
                    q.get_nowait()
                q.put_nowait(im)

            cam.listen(receive)
            self.encoders[name] = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    "%dx%d" % (width, height),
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
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(out / (name + ".mp4")),
                ],
                stdin=subprocess.PIPE,
            )
        write(
            out / "render_settings.json",
            dict(quality="Epic", native_resolution=True, views=self.settings),
        )

    def frame(self, frame, t, index):
        for name, q in self.queues.items():
            while True:
                im = q.get(timeout=60)
                if im.frame >= frame:
                    break
            assert im.frame == frame, "Camera/physics frame mismatch"
            if index % 2 == 0:
                pixels = (
                    np.frombuffer(im.raw_data, dtype=np.uint8)
                    .reshape((im.height, im.width, 4))[:, :, :3]
                    .copy()
                )
                self.encoders[name].stdin.write(pixels.tobytes())
                self.frames[name].append(dict(frame=frame, time_s=t))
                self.geometry[name].append(
                    dict(frame=frame, time_s=t, world_to_camera=im.transform.get_inverse_matrix())
                )

    def close(self):
        for p in self.encoders.values():
            if p.stdin and not p.stdin.closed:
                p.stdin.close()
            assert p.wait(60) == 0, "Video encoder failed"
        self.encoders = {}
        write(self.out / "camera_frames.json", self.frames)
        write(self.out / "camera_geometry.json", self.geometry)
