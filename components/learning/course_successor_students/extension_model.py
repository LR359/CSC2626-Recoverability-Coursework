"""Shared public-history encoder with initial-plan and continuation heads."""
import torch
from torch import nn
from .core_model import Student


class TwoHeadStudent(Student):
    def __init__(self):
        super().__init__()
        self.successor_head=nn.Linear(64,6)

    def forward(self,x,lengths,heads):
        states,_=self.gru(torch.tanh(self.encoder(x)))
        h=states[torch.arange(len(x),device=x.device),lengths-1]
        initial=self.head(h)
        successor=torch.nn.functional.pad(self.successor_head(h),(0,18),value=-1e9)
        return torch.where(heads[:,None]==0,initial,successor)
