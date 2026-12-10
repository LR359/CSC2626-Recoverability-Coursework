"""Public-history classifier with a single feedback-controller commitment."""

import numpy as np
from course_imitation.runtime import sigmoid
from course_motorway.data import features
from course_interface.policy import ApproachStudent
from motorway_recovery_search.policies import Policy
from course_selector.common import OPTIONS


def choose(probabilities, tolerance=0.02):
    # B, R, BR is the declared conservative tie order, independent of outcomes.
    return next(i for i, p in enumerate(probabilities) if p >= max(probabilities) - tolerance)


class NumpySelector:
    def __init__(self, path):
        with np.load(str(path), allow_pickle=False) as z:
            self.w = {k: z[k] for k in z.files}
        self.hidden = np.zeros(self.w["gru.weight_hh_l0"].shape[1], np.float32)

    def step(self, x):
        w = self.w
        e = np.tanh(w["encoder.weight"] @ x + w["encoder.bias"])
        i = w["gru.weight_ih_l0"] @ e + w["gru.bias_ih_l0"]
        h = w["gru.weight_hh_l0"] @ self.hidden + w["gru.bias_hh_l0"]
        ir, iz, inn = np.split(i, 3)
        hr, hz, hn = np.split(h, 3)
        reset, update = sigmoid(ir + hr), sigmoid(iz + hz)
        self.hidden = (1 - update) * np.tanh(inn + reset * hn) + update * self.hidden
        logits = w["head.weight"] @ self.hidden + w["head.bias"]
        p = np.exp(logits - logits.max())
        return p / p.sum()


class CommittedSelector:
    def __init__(self, descriptor, cruise):
        self.parameters = descriptor["parameters"]
        self.cruise = cruise
        self.approach = Policy(dict(family="B", parameters={}), cruise)
        self.network = (
            NumpySelector(self.parameters["weights"]) if "weights" in self.parameters else None
        )
        self.last_time, self.last_active = -1e9, False
        self.probabilities = None
        self.selected = None
        self.controller = None
        self.start, self.aborted, self.events = None, False, []

    def cue(self, packet):
        return self.approach.cue(packet)

    def step(self, t, packet, active):
        if packet is None:
            return dict(ax=0.0, target_d=0.0, phase="await_sensor")
        if self.network is not None and (
            t - self.last_time >= 0.1 - 1e-8 or active != self.last_active
        ):
            x = np.r_[features(packet, 0.65)[0], float(active)].astype(np.float32)
            self.probabilities = self.network.step(x)
            self.last_time, self.last_active = t, active
        if not active:
            assert self.selected is None, "Public activation must remain latched"
            return self.approach.step(t, packet, False)
        if self.selected is None:
            index = (
                choose(self.probabilities, self.parameters["tie_tolerance"])
                if self.network is not None
                else OPTIONS.index(self.parameters["selected"])
            )
            self.selected = OPTIONS[index]
            self.controller = Policy(self.parameters["library"][index], self.cruise)
            self.start = t
            self.events.append(
                dict(
                    event="controller_commitment",
                    t=t,
                    selected=self.selected,
                    probabilities=(
                        self.probabilities.tolist() if self.probabilities is not None else None
                    ),
                )
            )
        # Every physics tick uses fresh public feedback. No trajectory replay,
        # switching, queue reset, horizon reset, or added fallback.
        result = self.controller.step(t, packet, True)
        self.aborted = self.controller.aborted
        return result


def policy_factory(descriptor, cruise):
    if descriptor["family"] == "SELECTOR":
        return CommittedSelector(descriptor, cruise)
    if descriptor["family"] == "STUDENT":
        return ApproachStudent(descriptor, cruise)
    return Policy(descriptor, cruise)
