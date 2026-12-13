"""Full-set pair scorer, vector critic, and adaptive preference network."""
import torch
from torch import nn


class ActorCritic(nn.Module):
    def __init__(self, width, variant):
        super().__init__()
        self.variant = variant
        self.pair = nn.Sequential(nn.Linear(11, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.preference = nn.Sequential(nn.Linear(13, width), nn.Tanh(), nn.Linear(width, 4))
        self.critic = nn.Sequential(nn.Linear(13 + width, width), nn.Tanh(), nn.Linear(width, 4))
        self.forecast = nn.Linear(width * 2, 3)
        self.heads = nn.Linear(width + 3, 4)

    def forward(self, pairs, context, valid):
        tokens = self.pair(pairs)
        means = (tokens * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        forecast_inputs = torch.cat((tokens, means[:, None, :].expand_as(tokens)), dim=-1)
        forecast = self.forecast(forecast_inputs)
        effect = forecast
        if self.variant == "full" or self.variant == "fixed_weights" or self.variant == "untrained":
            effect = (forecast - (forecast * valid.unsqueeze(-1)).sum(1, keepdim=True)
                      / valid.sum(1, keepdim=True).unsqueeze(-1))
            effect = effect / (1.0 + effect.square().sum(-1, keepdim=True)).sqrt()
        elif self.variant == "no_future":
            effect = torch.zeros_like(forecast)
        outputs = self.heads(torch.cat((tokens, effect), dim=-1))
        weights = (torch.full((len(pairs), 4), 0.25, dtype=pairs.dtype)
                   if self.variant == "fixed_weights" else self.preference(context).softmax(-1))
        scores = (outputs * weights[:, None, :]).sum(-1).masked_fill(~valid, -torch.inf)
        values = self.critic(torch.cat((context, means), dim=-1))
        return scores, values, forecast, weights
