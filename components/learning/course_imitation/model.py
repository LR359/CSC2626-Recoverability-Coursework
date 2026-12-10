"""Small recurrent behavior-cloning student, without privileged labels as inputs."""

import torch
from torch import nn


class Student(nn.Module):
    def __init__(self, inputs=100, hidden=32):
        super().__init__()
        self.encoder = nn.Linear(inputs, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x, hidden=None):
        h, hidden = self.gru(torch.tanh(self.encoder(x)), hidden)
        # Deployment bounds: [-10,3] m/s2 and [-3.5,3.5] m.
        z = torch.tanh(self.head(h))
        return torch.stack((0.65 * z[..., 0] - 0.35, 0.5 * z[..., 1]), -1), hidden


def masked_loss(pred, target, mask):
    return (((pred - target) ** 2).mean(-1) * mask).sum() / mask.sum().clamp_min(1)
