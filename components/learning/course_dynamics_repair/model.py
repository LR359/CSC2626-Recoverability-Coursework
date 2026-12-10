"""Residual public-state dynamics; recurrent belief plus explicit observation skip."""

import torch
from torch import nn


def constant_velocity(x, a):
    """Public-state baseline. Stale tracks stay at their last observed world position.

    Visibility is persisted, never taken from future labels. Applied controls and
    elapsed duration are supplied action conditioning, not oracle perception.
    """
    ticks = a.reshape(*a.shape[:-1], 5, 6)
    dt = ticks[..., 5].sum(-1) * 0.02
    y = x.clone()
    y[..., 1] = x[..., 1] + x[..., 2] * 10 / 7 * dt
    y[..., 6] = x[..., 6] - dt / 28
    last = (ticks[..., 5].sum(-1).long() - 1).clamp_min(0)
    applied = ticks.gather(-2, last[..., None, None].expand(*last.shape, 1, 6)).squeeze(-2)[..., :3]
    y[..., 8:11] = applied
    objects = x[..., 11:].reshape(*x.shape[:-1], 11, 8)
    out = y[..., 11:].reshape(*y.shape[:-1], 11, 8)
    visible, known = objects[..., 6], objects[..., 7]
    elapsed = dt[..., None]
    out[..., 0] = (
        objects[..., 0] + (visible * objects[..., 2] - x[..., 0, None]) * 35 / 150 * elapsed * known
    )
    out[..., 1] = (
        objects[..., 1]
        + (visible * objects[..., 3] - (1 - visible) * x[..., 2, None]) * 10 / 7 * elapsed * known
    )
    out[..., 5] = objects[..., 5] + (1 - visible) * elapsed / 4 * known
    return y


class BeliefProjection(nn.Linear):
    def forward(self, state):
        return super().forward(state[..., : self.in_features])


class WorldModel(nn.Module):
    def __init__(self, obs, desc, hidden=64):
        super().__init__()
        self.hidden = hidden
        self.encoder = nn.Sequential(nn.Linear(obs + 30, hidden), nn.Tanh())
        self.history = nn.GRU(hidden, hidden, batch_first=True)
        self.dynamics = nn.Sequential(
            nn.Linear(hidden + 30, 128), nn.SiLU(), nn.Linear(128, hidden)
        )
        self.decoder = nn.Linear(hidden, obs)
        nn.init.zeros_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)
        self.recovery = nn.Sequential(nn.Linear(hidden + desc, 96), nn.SiLU(), nn.Linear(96, 1))
        self.projection = BeliefProjection(hidden, 16)

    def encode(self, x, a):
        previous = torch.cat([torch.zeros_like(a[:, :1]), a], 1)
        h = self.history(self.encoder(torch.cat([x, previous], -1)))[0]
        return torch.cat([h, x], -1)

    def imagine(self, h, a):
        belief, x = h[..., : self.hidden], h[..., self.hidden :]
        prior = belief + self.dynamics(torch.cat([belief, a], -1))
        dt = a.reshape(*a.shape[:-1], 5, 6)[..., 5].sum(-1) * 0.02
        base = constant_velocity(x, a)
        obs = base + self.decoder(prior) * dt[..., None]
        # Exact known action/time contract, learned continuous and visibility channels.
        keep = torch.ones_like(obs)
        keep[..., 6:11] = 0
        obs = obs * keep + base * (1 - keep)
        # Visibility/known are soft probabilities and ages cannot be negative.
        # Clone avoids modifying the tensor needed by the decoder gradient.
        bounded = obs.clone()
        objects = obs[..., 11:].reshape(*obs.shape[:-1], 11, 8)
        out = bounded[..., 11:].reshape(*obs.shape[:-1], 11, 8)
        out[..., 5] = objects[..., 5].clamp_min(0)
        out[..., 6:8] = objects[..., 6:8].clamp(0, 1)
        obs = bounded
        shape = prior.shape
        updated = self.history(
            self.encoder(torch.cat([obs, a], -1)).reshape(-1, 1, self.hidden),
            prior.reshape(-1, self.hidden)[None],
        )[0].reshape(shape)
        return obs, torch.cat([updated, obs], -1)

    def margin(self, h, d):
        return self.recovery(torch.cat([h[..., : self.hidden], d], -1)).squeeze(-1)
