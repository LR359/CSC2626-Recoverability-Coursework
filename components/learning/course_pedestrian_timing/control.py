"""Causal approach gate, captured-observation delivery and three fixed policies."""
import copy
from collections import deque
from course_pedestrian.control import PublicResponse, observable_cue

OPTIONS = ('immediate', 'nominal', 'conditioned')


class Delivery:
    """Delay every actual geometric capture, never read hidden actor state.

    A delivered sample retains its capture timestamp and stale geometry. No
    extrapolation or fresh hidden geometry is substituted while it is queued.
    """
    def __init__(self, delay_s):
        assert delay_s >= 0
        self.delay = float(delay_s)
        self.queue = deque()

    def step(self, t, captured):
        self.queue.append((float(t), copy.deepcopy(captured)))
        tracks = []
        capture = None
        while self.queue and self.queue[0][0] + self.delay <= t + 1e-8:
            capture, tracks = self.queue.popleft()
        return tracks, dict(capture_time_s=capture, availability_time_s=float(t),
                            declared_delay_s=self.delay)


class GateResponse:
    """Ordinary visible-body following and red-light compliance always remain.

    Immediate adds a gate-latched stop. Conditioned adds a stop only on a
    delivered crossing/following cue after the gate. Both hold through horizon.
    Nominal has no predictive crossing latch, but retains ordinary following.
    """
    def __init__(self, candidate, cruise, gate_s):
        assert candidate in OPTIONS
        self.candidate = candidate
        self.gate_s = float(gate_s)
        self.base = PublicResponse('nominal', cruise)
        self.query_time = None
        self.response_time = None

    def step(self, t, ego, tracks, red_light=False):
        new = self.query_time is None and ego['s_m'] >= self.gate_s
        if new:
            self.query_time = float(t)
        conflict = observable_cue(ego, tracks)
        if self.query_time is not None and self.response_time is None:
            if self.candidate == 'immediate' or (self.candidate == 'conditioned' and conflict):
                self.response_time = float(t)
        out = self.base.step(t, ego, tracks, red_light)
        if self.response_time is not None:
            out['ax'] = min(out['ax'], max(-7., -1.5 * ego['speed_mps']))
        out.update(query_time_s=self.query_time, new_query=new,
                   cue={'gate_s_m': self.gate_s} if new else None,
                   conflict_observed=conflict is not None,
                   response_request_time_s=self.response_time,
                   phase='ENTRY' if self.query_time is None else 'CONTINUATION')
        return out
