"""Measured event guards and bounded following for the Town04 base encounter."""

import math
from motorway_recovery_search.control import clip


class Traffic:
    def __init__(self, initial_s, slow_offset=76, parameters=None):
        self.parameters = dict(parameters or {})
        self.boundary = initial_s + slow_offset + 120
        self.started = None
        self.cutout = None
        self.events = []

    def step(self, t, states):
        slow = states["revealed_slow_sedan"]
        lead = states["cutout_lead"]
        if self.started is None and slow["s_m"] >= self.boundary:
            self.started = t
            self.events.append(
                dict(
                    event="queue_boundary_reached",
                    time_s=t,
                    actual_s_m=slow["s_m"],
                    boundary_s_m=self.boundary,
                )
            )
        active = self.started is not None
        gap = slow["s_m"] - lead["s_m"] - slow["extent"][0] - lead["extent"][0]
        left_clearance = min(
            abs(a["s_m"] - lead["s_m"]) - a["extent"][0] - lead["extent"][0]
            for n, a in states.items()
            if n != "ego" and a["d_m"] < -2.5
        )
        if (
            active
            and self.cutout is None
            and gap < 30
            and lead["speed_mps"] - slow["speed_mps"] > 0.5
            and left_clearance > 4
        ):
            self.cutout = t
            self.events.append(
                dict(
                    event="lead_cutout_requested",
                    time_s=t,
                    slow_body_gap_m=gap,
                    left_longitudinal_clearance_m=left_clearance,
                )
            )
        requests = {}
        for n, a in states.items():
            if n == "ego":
                continue
            d = 3.5 if n.startswith("right_") else (-3.5 if n.startswith("left_") else 0.0)
            desired = 100.0 / 3.6
            if n == "right_rear_sedan":
                desired = 85.0 / 3.6
            actor_active = active
            if n == "right_lead_suv":
                phase = self.parameters.get("right_brake_phase_s", 0.0)
                # Earlier onset uses upstream distance at the declared 100 km/h
                # approach speed; later onset uses time after the observed queue event.
                actor_active = (
                    (slow["s_m"] >= self.boundary + phase * (100.0 / 3.6))
                    if phase < 0
                    else (self.started is not None and t >= self.started + phase)
                )
            if actor_active:
                desired = (
                    25.0
                    if n == "revealed_slow_sedan"
                    else 45.0 if n == "right_lead_suv" else 55.0 if n.startswith("left_") else 65.0
                ) / 3.6
            if n == "cutout_lead" and self.cutout is not None:
                u = clip((t - self.cutout) / 1.7, 0.0, 1.0)
                d = -3.5 * u**3 * (10 - 15 * u + 6 * u * u)
                desired = 60.0 / 3.6
            # Follow every vehicle occupying the current or requested corridor,
            # including ego. Each NPC receives exactly one control command.
            ax = clip(1.4 * (desired - a["speed_mps"]), -7.5, 2.0)
            for other, b in states.items():
                if other == n:
                    continue
                gap = b["s_m"] - a["s_m"] - a["extent"][0] - b["extent"][0]
                if gap <= 0:
                    continue
                if (
                    min(abs(b["d_m"] - d), abs(b["d_m"] - a["d_m"]))
                    < a["extent"][1] + b["extent"][1] + 0.15
                ):
                    following = 0.7 * (gap - 5.0 - 0.7 * a["speed_mps"]) - 1.4 * (
                        a["speed_mps"] - b["speed_mps"]
                    )
                    ax = min(ax, clip(following, -8.0, 2.0))
            requests[n] = dict(target_d=d, ax=ax)
        return requests
