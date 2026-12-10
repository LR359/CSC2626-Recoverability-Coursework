"""Coupled physical controller with near-bend preview and low-speed launch assist.

The inherited motorway controller is retained. Urban/rural bends need closer
curvature previews and a shorter low-speed steering lookahead. These requests
are checked against actual measured acceleration; they are not guarantees for
untested vehicles, grades or parameter variations.
"""

import math
from research_selection.engine.geometry import wrap
from motorway_recovery_search.control import Tracker


class NativeTracker(Tracker):
    def desired_lateral(self, e, route, target_d):
        speed = e["speed_mps"]
        p = route.at(e["s_m"] + max(3.0, speed * 0.55), target_d)
        dx = p[0] - e["position"][0]
        dy = p[1] - e["position"][1]
        alpha = wrap(math.atan2(dy, dx) - e["yaw_rad"])
        return 2 * math.sin(alpha) / max(2.0, math.hypot(dx, dy)) * max(speed**2, 4.0)

    def step(self, e, route, target_d, ax, ay=None):
        for distance in (3.0, 6.0, 10.0, 15.0):
            curvature = (
                abs(
                    wrap(
                        route.at(e["s_m"] + distance + 1)[3] - route.at(e["s_m"] + distance - 1)[3]
                    )
                )
                / 2.0
            )
            if curvature > 0.003:
                limit = math.sqrt(2.0 / curvature)
                ax = min(ax, (limit * limit - e["speed_mps"] ** 2) / (2 * max(2.0, distance - 2.0)))
        control, info = super().step(e, route, target_d, ax, ay)
        v = e["speed_mps"]
        if v < 3 and ax > 0.1:
            control["throttle"] = max(control["throttle"], min(0.4, 0.20 + 0.06 * ax))
            control["brake"] = 0.0
        self.cmd = dict(control)
        info["low_speed_launch_assist"] = True
        return control, info
