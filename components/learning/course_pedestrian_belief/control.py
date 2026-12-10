"""Continuous public-only prefix and continuation, with no state reset."""
from course_pedestrian_timing.control import Delivery
from course_pedestrian.control import PublicResponse, observable_cue


class GateResponse:
    def __init__(self, candidate, cruise, gate_s, settings):
        assert candidate in ('immediate', 'nominal', 'conditioned')
        self.candidate = candidate
        self.base = PublicResponse('nominal', cruise)
        self.gate_s = float(gate_s)
        self.settings = dict(settings)
        self.cue_time = self.query_time = self.response_time = None

    def step(self, t, ego, tracks, red_light=False):
        if self.cue_time is None and ego['s_m'] >= self.gate_s:
            self.cue_time = float(t)
        elapsed = None if self.cue_time is None else t-self.cue_time
        new = (elapsed is not None and self.query_time is None and
               elapsed >= self.settings['query_offset_s']-1e-8)
        if new:
            self.query_time = float(t)
        conflict = observable_cue(ego, tracks)
        out = self.base.step(t, ego, tracks, red_light)
        pulse = (elapsed is not None and self.settings['prefix'] == 'pulse' and
                 self.settings['pulse_start_s'] <= elapsed + 1e-8 and
                 elapsed < self.settings['pulse_end_s']-1e-8 and self.query_time is None)
        if pulse:
            out['ax'] = min(out['ax'], self.settings['pulse_ax_mps2'])
        if self.query_time is not None and self.response_time is None:
            if self.candidate == 'immediate' or (self.candidate == 'conditioned' and conflict):
                self.response_time = float(t)
        if self.response_time is not None:
            out['ax'] = min(out['ax'], max(-7., -1.5*ego['speed_mps']))
        out.update(query_time_s=self.query_time, new_query=new,
                   cue={'gate_s_m': self.gate_s, 'original_cue_s': self.cue_time} if new else None,
                   original_cue_s=self.cue_time, pulse_active=pulse,
                   response_request_time_s=self.response_time,
                   conflict_observed=conflict is not None,
                   phase='ENTRY' if self.query_time is None else 'CONTINUATION')
        return out
