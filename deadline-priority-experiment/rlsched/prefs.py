"""History-dependent objective preferences and short-/long-horizon mixing."""
import torch
from torch import nn
from torch.nn import functional as F


class Preferences(nn.Module):
    def __init__(self, summary_dim, width=64, direct_state=False, logit_limit=None):
        super().__init__()
        self.logit_limit = logit_limit
        self.memory = nn.GRUCell(summary_dim + 5, width)
        self.output = nn.Linear(width, 4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.state_readout = nn.Linear(3, 4, bias=False) if direct_state else None
        if self.state_readout is not None:
            nn.init.zeros_(self.state_readout.weight)
        self.temperature_raw = nn.Parameter(torch.tensor(-0.43))

    def forward(self, summary, memory, previous):
        memory = self.memory(torch.cat((summary, previous), dim=-1), memory)
        logits = self.output(memory)
        if self.state_readout is not None:
            progress = 2 * summary[:, 0] - 1
            urgency = torch.tanh(5 * summary[:, 10])
            pressure = torch.tanh(20 * summary[:, 2])
            logits = logits + self.state_readout(torch.stack((progress, urgency, pressure), dim=-1))
        logits = logits / (0.5 + F.softplus(self.temperature_raw))
        if self.logit_limit is not None:
            centered = logits - logits.mean(dim=-1, keepdim=True)
            logits = self.logit_limit * torch.tanh(centered / self.logit_limit)
        return memory, logits
