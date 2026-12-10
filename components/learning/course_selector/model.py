"""A compact recurrent classifier; no world-model fitting."""

import torch
from torch import nn


class Selector(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.encoder = nn.Linear(100, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 3)

    def forward(self, x, lengths):
        h, _ = self.gru(torch.tanh(self.encoder(x)))
        return self.head(h[torch.arange(len(x), device=x.device), lengths - 1])


def masked_cross_entropy(logits, targets, known):
    # Unknown/unchecked outcomes have no positive or negative supervision.
    logp = torch.log_softmax(logits.masked_fill(~known, -1e9), dim=-1)
    return -(targets * logp).sum(-1).mean()
