"""Observed-motion policy state machines for the construction prototypes."""

import math
import numpy as np


def smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3 - 2 * u)


class RuralResponse:
    def __init__(self, response, lane_width):
        self.response = response
        self.width = lane_width
        self.phase = "FOLLOW"
        self.start = None
        self.abort = None
        self.return_d = 0.0
        self.events = []
        self.lead_id = None

    def step(self, t, e, tracks):
        # Authoring roles/hidden states never enter this interface.
        forward = np.array(e["forward"][:2])
        right = np.array([-forward[1], forward[0]])
        nearby = []
        opposing = []
        for q in tracks:
            delta = np.array(q["position"][:2]) - e["position"][:2]
            x = float(delta @ forward)
            y = float(delta @ right)
            v = float(np.array(q["velocity"][:2]) @ forward)
            if 0 < x < 45 and abs(y) < 2.2 and 0 < v < e["speed_mps"] - 1:
                nearby.append((x, v, q["id"]))
            if x > 0 and v < -0.3:
                opposing.append((x / max(1, e["speed_mps"] - v), x))
        if (
            self.phase == "FOLLOW"
            and nearby
            and min(x[0] for x in nearby) < 24
            and (not opposing or min(x[0] for x in opposing) > 8)
        ):
            self.phase = "PASS"
            self.start = t
            self.lead_id = min(nearby)[2]
            self.events.append(
                dict(
                    kind="observed_pass_start",
                    time_s=t,
                    lead_gap_center_m=min(x[0] for x in nearby),
                )
            )
        d = 0.0
        target = 14.0
        if self.phase == "PASS":
            d = -self.width * smooth((t - self.start) / 3.0)
            if opposing and min(x[0] for x in opposing) < 5.5 and self.response == "abort":
                self.phase = "ABORT"
                self.abort = t
                self.return_d = d
                self.events.append(
                    dict(
                        kind="observed_oncoming_abort",
                        time_s=t,
                        ttc_s=min(x[0] for x in opposing),
                        lateral_m=e["d_m"],
                    )
                )
            elif any(
                q["id"] == self.lead_id
                and float((np.array(q["position"][:2]) - e["position"][:2]) @ forward) < -10
                for q in tracks
            ):
                self.phase = "RETURN"
                self.abort = t
                self.return_d = d
                self.events.append(dict(kind="pass_return", time_s=t))
        if self.phase in ("ABORT", "RETURN"):
            d = self.return_d * (1 - smooth((t - self.abort) / 2.5))
            target = 6.0 if self.phase == "ABORT" and t - self.abort < 4 else 9.0
        return target, d, self.phase


class MergeResponse:
    def __init__(self, response):
        self.response = response
        self.start = None
        self.events = []

    def step(self, t, e, tracks, merge_station, closure_station):
        f = np.array(e["forward"][:2])
        right = np.array([-f[1], f[0]])
        front = 1e6
        rear = 1e6
        seen_closure = False
        for q in tracks:
            delta = np.array(q["position"][:2]) - e["position"][:2]
            x = float(delta @ f)
            y = float(delta @ right)
            if -5.2 < y < -1.8:
                if x >= 0:
                    front = min(front, x - 5.0)
                else:
                    rear = min(rear, -x - 5.0)
            if x > 0 and abs(y) < 2 and q["speed_mps"] < 0.2:
                seen_closure = True
        target = 14.0 if self.response == "merge" else 19.4
        if self.start is None and e["s_m"] >= merge_station and seen_closure:
            if self.response == "immediate" or (front > 17 and rear > 20):
                self.start = t
                self.events.append(
                    dict(
                        kind="observed_gap_merge_start",
                        time_s=t,
                        front_body_gap_estimate_m=front,
                        rear_body_gap_estimate_m=rear,
                    )
                )
        d = -3.5 * smooth((t - self.start) / 3.5) if self.start is not None else 0.0
        if self.start is None:
            target = min(target, math.sqrt(max(0.0, 2 * 2 * (closure_station - e["s_m"] - 18))))
        return target, d
