"""Opt-in public-only B04 response with one common observable intervention origin."""

import math
import numpy as np


def observable_cue(ego, tracks):
    """Same finite current-motion guard as the historical public braking cue."""
    f = np.array([math.cos(ego["yaw_rad"]), math.sin(ego["yaw_rad"])])
    right = np.array([-f[1], f[0]])
    for q in tracks:
        delta = np.array(q["position"][:2]) - ego["position"][:2]
        x, y = float(delta @ f), float(delta @ right)
        velocity = np.array(q["velocity"][:2])
        vx, vy = float(velocity @ f), float(velocity @ right)
        crossing = abs(vy) > 0.5 and y * vy < 0 and abs(y / vy) < 5
        following = abs(y) < 2.1 and vx < ego["speed_mps"] - 1
        if 0 < x < max(20.0, ego["speed_mps"] ** 2 / 9 + ego["speed_mps"] * 2) and (
            crossing or following
        ):
            return dict(forward_m=x, lateral_m=y, crossing=crossing)
    return None


class PublicResponse:
    """Inputs are ego proprioception, visible tracks and a public red-light flag.

    Both candidates run the same following entry law until the same first cue.
    Nominal retains ordinary public following after the query; it is not forced
    to collide by disabling safety behavior. Brake adds a sustained stop target.
    There is no hidden mode, authoring role, release time or actor state input.
    """

    def __init__(self, candidate, cruise_speed_mps):
        if candidate not in ("brake", "nominal"):
            raise ValueError("Unsupported public pedestrian candidate")
        self.candidate = candidate
        self.cruise = float(cruise_speed_mps)
        self.query_time = None

    def step(self, t, ego, tracks, red_light=False):
        cue = observable_cue(ego, tracks)
        new_query = cue is not None and self.query_time is None
        if new_query:
            self.query_time = float(t)
        stop = red_light or (self.query_time is not None and self.candidate == "brake")
        target = 0.0 if stop else self.cruise
        ax = max(-7.0, min(2.0, 1.5 * (target - ego["speed_mps"])))
        f = np.array([math.cos(ego["yaw_rad"]), math.sin(ego["yaw_rad"])])
        right = np.array([-f[1], f[0]])
        origin = np.array(ego["position"][:2])
        ego_body = np.array(ego["body"])
        ego_front = float(np.max((ego_body - origin) @ f))
        ego_right = (ego_body - origin) @ right
        for q in tracks:
            delta = np.array(q["position"][:2]) - origin
            if float(delta @ f) <= 0:
                continue
            body = np.array(q["body"]) - origin
            lateral = body @ right
            # All observed bodies use measured footprint geometry. No hidden
            # route IDs, walker tags or actor-category exclusions are consulted.
            overlap = (
                min(float(np.max(ego_right)), float(np.max(lateral)))
                >= max(float(np.min(ego_right)), float(np.min(lateral))) - 0.2
            )
            if overlap:
                gap = float(np.min(body @ f)) - ego_front
                speed = float(np.array(q["velocity"][:2]) @ f)
                following = 0.6 * (gap - 3 - 1.4 * ego["speed_mps"]) + 1.3 * (
                    speed - ego["speed_mps"]
                )
                ax = min(ax, max(-7.0, following))
        return dict(
            ax=ax,
            target_d=0.0,
            query_time_s=self.query_time,
            new_query=new_query,
            cue=cue if new_query else None,
            phase="ENTRY" if self.query_time is None else "CONTINUATION",
            red_light_observed=bool(red_light),
            command_delay_s=0.0,
        )
