"""Change decision authority timing only; retain the original controller and queue.

The release clock is causal controller metadata, not future physical feedback.
The physical audit must independently confirm its predicted application tick.
The 10 Hz cue-relative cadence is unchanged, with >=0.4 s of feedback after the
start of the current uninterrupted non-held control interval. Scheduled switches
reset both the hold and the observation interval. The first-ever application is
retained separately for provenance.
"""
import copy
from course_successor_students.two_decision import TwoDecisionSelector, policy_factory
from motorway_recovery_search.successor import Successor as PhysicalSuccessor


class DecisionClock:
    def __init__(self, mode, delay, observation_seconds=.4):
        assert mode in ['early', 'post_action']
        assert delay >= 0 and observation_seconds > 0
        self.mode = mode
        self.delay = delay
        self.observation_seconds = observation_seconds
        self.query = None
        self.release = None
        self.first_application = None
        self.active_interval_start = None

    def begin(self, query):
        if self.query is None:
            self.query = query
            self.release = query + self.delay

    def switch(self, t):
        self.release = t + self.delay
        self.active_interval_start = None

    def application_tick(self, t):
        # Identical strict release comparison to the physical outer runner.
        if t >= self.release:
            if self.first_application is None:
                self.first_application = t
            if self.active_interval_start is None:
                self.active_interval_start = t

    def ready(self, t):
        if self.mode == 'early':
            return t - self.query >= 1. - 1e-8
        elapsed = (t - self.query) / .1
        on_cadence = abs(elapsed - round(elapsed)) < 1e-7
        return (self.active_interval_start is not None and t >= self.release
                and on_cadence
                and t - self.active_interval_start >= self.observation_seconds - 1e-8)


class PostActionSuccessor:
    def __init__(self, job):
        self.job = copy.deepcopy(job)
        self.delegate = None
        self.events = []
        self.second_done = False
        self.clock = DecisionClock(job['timing_condition'], job['command_delay'], job['post_action_observation_s'])

    def step(self, t, packet, query, policy):
        assert isinstance(policy, TwoDecisionSelector)
        if packet is None:
            return policy, False
        policy.prepare(t, packet, query is not None)
        if query is None:
            return policy, False
        self.clock.begin(query)
        if self.second_done:
            return policy, False
        # A scheduled initial-plan switch takes precedence over post-action
        # readiness on the same tick, because it starts a new actuator hold.
        # Preserve historical early-decision precedence in the paired control.
        switched = False
        if self.clock.mode == 'post_action':
            switched = self._scheduled_switch(t, packet, query, policy)
        if self.clock.ready(t):
            event = policy.choose_successor(t, packet)
            event.update(trigger='timing_pilot_successor', timing_condition=self.clock.mode,
                         scheduled_first_application_s=self.clock.first_application,
                         scheduled_active_interval_start_s=self.clock.active_interval_start,
                         observation_minimum_s=self.clock.observation_seconds)
            self.events.append(event)
            self.second_done = True
            return policy, True
        if self.clock.mode == 'early':
            switched = self._scheduled_switch(t, packet, query, policy)
        self.clock.application_tick(t)
        return policy, switched

    def _scheduled_switch(self, t, packet, query, policy):
        if self.delegate is None:
            self.delegate = PhysicalSuccessor(dict(self.job, **policy.definition))
        child, switched = self.delegate.step(t, packet, query, policy)
        if switched:
            policy.controller = child
            self.clock.switch(t)
            self.events.append(copy.deepcopy(self.delegate.events[-1]))
        return switched
