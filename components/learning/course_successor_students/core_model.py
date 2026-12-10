"""Registered categorical student: public history to one of 24 plan classes."""
import torch
from torch import nn


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(100, 64)
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.head = nn.Linear(64, 24)

    def forward(self, x, lengths):
        h, _ = self.gru(torch.tanh(self.encoder(x)))
        return self.head(h[torch.arange(len(x), device=x.device), lengths - 1])
