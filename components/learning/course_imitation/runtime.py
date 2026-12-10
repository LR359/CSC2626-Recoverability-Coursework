"""NumPy-only GRU export inference, compatible with CARLA's Python3.7 runner."""

import json
from pathlib import Path
import numpy as np
from course_motorway.data import features
from motorway_recovery_search.policies import Policy as ReferencePolicy


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


class NumpyStudent:
    def __init__(self, path):
        with np.load(str(path), allow_pickle=False) as arrays:
            self.w = {k: arrays[k] for k in arrays.files}
        self.hidden = np.zeros(self.w["gru.weight_hh_l0"].shape[1], np.float32)

    def step(self, x):
        w = self.w
        e = np.tanh(w["encoder.weight"] @ x + w["encoder.bias"])
        i = w["gru.weight_ih_l0"] @ e + w["gru.bias_ih_l0"]
        h = w["gru.weight_hh_l0"] @ self.hidden + w["gru.bias_hh_l0"]
        ir, iz, inn = np.split(i, 3)
        hr, hz, hn = np.split(h, 3)
        reset, update = sigmoid(ir + hr), sigmoid(iz + hz)
        new = np.tanh(inn + reset * hn)
        self.hidden = (1 - update) * new + update * self.hidden
        z = np.tanh(w["head.weight"] @ self.hidden + w["head.bias"])
        return np.array([0.65 * z[0] - 0.35, 0.5 * z[1]], np.float32)


class StudentPolicy:
    def __init__(self, descriptor, cruise):
        self.descriptor = descriptor
        self.cruise = cruise
        p = descriptor["parameters"]
        self.student = NumpyStudent(Path(p["weights"]))
        self.delay = p["command_delay"]
        self.period = p.get("decision_period_s", 0.1)
        self.cue_policy = ReferencePolicy(dict(family="B", parameters={}), cruise)
        self.start, self.aborted, self.events = None, False, []
        self.last_time, self.last_active = -1e9, False
        self.last_request = dict(ax=0.0, target_d=0.0, phase="student_await_sensor")

    def cue(self, packet):
        return self.cue_policy.cue(packet)

    def step(self, t, packet, active):
        if packet is None:
            return dict(self.last_request)
        if active and self.start is None:
            self.start = t
            self.events.append(dict(event="student_activation", t=t))
        if t - self.last_time >= self.period - 1e-8 or active != self.last_active:
            x = np.r_[features(packet, self.delay)[0], float(active)].astype(np.float32)
            pred = self.student.step(x)
            self.last_request = dict(
                ax=float(pred[0] * 10),
                target_d=float(pred[1] * 7),
                phase="learned_reference_imitation",
            )
            self.last_time, self.last_active = t, active
        return dict(self.last_request)


def policy_factory(descriptor, cruise):
    return (
        StudentPolicy(descriptor, cruise)
        if descriptor["family"] == "STUDENT"
        else ReferencePolicy(descriptor, cruise)
    )
