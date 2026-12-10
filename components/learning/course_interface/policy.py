"""Local wrappers preserve the frozen simulator and deployment implementations."""

from motorway_recovery_search.policies import Policy
from course_imitation.runtime import StudentPolicy


class CadencedPolicy(Policy):
    def __init__(self, descriptor, cruise):
        super().__init__(descriptor, cruise)
        self.period = descriptor["parameters"]["decision_period_s"]
        self.last_time, self.last_active = -1e9, False
        self.last_request = dict(ax=0.0, target_d=0.0, phase="await_sensor")

    def step(self, t, packet, active):
        if packet is None:
            return dict(self.last_request)
        if t - self.last_time >= self.period - 1e-8 or active != self.last_active:
            self.last_request = super().step(t, packet, active)
            self.last_time, self.last_active = t, active
        return dict(self.last_request)


class ApproachStudent(StudentPolicy):
    def __init__(self, descriptor, cruise):
        super().__init__(descriptor, cruise)
        self.common = descriptor["parameters"]["approach"] == "common"
        self.approach = Policy(dict(family="B", parameters={}), cruise)

    def step(self, t, packet, active):
        request = super().step(t, packet, active)
        if self.common and not active:
            return self.approach.step(t, packet, False)
        return request


def policy_factory(descriptor, cruise):
    return (
        ApproachStudent(descriptor, cruise)
        if descriptor["family"] == "STUDENT"
        else CadencedPolicy(descriptor, cruise)
    )
