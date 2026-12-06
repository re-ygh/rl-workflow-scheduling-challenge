"""Set-aware policy with explicit probabilistic forecasts for every pair."""
import torch
from torch import nn
from torch.nn import functional as F

from .graph import DAGEncoder
from .prefs import Preferences

FUTURE_TARGETS = ("child_release", "critical_path", "tail_makespan", "contention",
                  "descendant_tardiness", "makespan_to_go", "energy_to_go",
                  "cost_to_go", "tardiness_to_go")


class AttentionBlock(nn.Module):
    def __init__(self, width, heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_attention = nn.LayerNorm(width)
        self.norm_final = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, queries, tokens, padding=None):
        attended, _ = self.attention(queries, tokens, tokens, key_padding_mask=padding, need_weights=False)
        combined = self.norm_attention(queries + attended)
        return self.norm_final(combined + self.feed_forward(combined))


class InducedAttention(nn.Module):
    def __init__(self, width, inducing):
        super().__init__()
        self.inducing = nn.Parameter(torch.randn(1, inducing, width) * width ** -0.5)
        self.summarize = AttentionBlock(width)
        self.expand = AttentionBlock(width)

    def forward(self, tokens, padding):
        compressed = self.summarize(self.inducing.expand(len(tokens), -1, -1), tokens, padding)
        return self.expand(tokens, compressed)


class Policy(nn.Module):
    def __init__(self, pair_dim, task_dim, vm_dim, summary_dim, width=96, inducing=16, variant="full", contrast=False, imitation_scale=1.0, direct_state=False, logit_limit=None):
        super().__init__()
        self.variant = variant
        self.imitation_scale = imitation_scale
        self.contrast = contrast and variant != "no_central"
        self.graph = DAGEncoder(task_dim)
        self.machines = nn.Sequential(nn.Linear(vm_dim, 32), nn.GELU())
        self.pair = nn.Sequential(nn.Linear(pair_dim + 96, width), nn.GELU(), nn.Linear(width, width))
        if variant != "no_set_attention":
            self.attention = nn.ModuleList(InducedAttention(width, inducing) for _ in range(2))
        else:
            self.attention = nn.ModuleList()
        self.imitation = nn.Linear(4, 1)
        self.imitation.requires_grad_(False)
        nn.init.zeros_(self.imitation.weight)
        nn.init.zeros_(self.imitation.bias)
        self.short = nn.Linear(width, 4)
        self.long = nn.Linear(width, 4)
        self.preferences = Preferences(summary_dim, direct_state=direct_state, logit_limit=logit_limit)
        self.mix = nn.Linear(width + 64, 1)
        if variant != "no_future":
            self.future = nn.Sequential(nn.Linear(width, width), nn.GELU(),
                                        nn.Linear(width, 2 * len(FUTURE_TARGETS)))
            self.correction = nn.Linear(2 * len(FUTURE_TARGETS), 4, bias=False)

    def forward(self, pairs, tasks, machines, padding, task_tokens, vm_static,
                summary, memory, previous, preference_noise=None):
        pair_tokens = self.pair(torch.cat((pairs, task_tokens[tasks], self.machines(vm_static)[machines]), dim=-1))
        context = pair_tokens
        for layer in self.attention:
            context = layer(context, padding)
        pooled = context.masked_fill(padding[:, :, None], 0).sum(dim=1) / (~padding).sum(dim=1, keepdim=True)
        memory, logits = self.preferences(summary, memory, previous)
        weights = F.softmax(logits if preference_noise is None else logits + preference_noise, dim=-1)
        mixing = torch.sigmoid(self.mix(torch.cat((pooled, memory), dim=-1)))
        if self.variant == "fixed_preferences":
            weights = torch.full_like(weights, 0.25)
            mixing = torch.full_like(mixing, 0.5)
        imitation = self.imitation_scale * self.imitation(pairs[:, :, -4:])
        short, long = self.short(context), self.long(context)
        mean = logvar = None
        adjusted = long
        without_future = (((1 - mixing[:, :, None]) * short + mixing[:, :, None] * long)
                          * weights[:, None, :]).sum(-1) + imitation.squeeze(-1)
        comparison = without_future.masked_fill(padding, -torch.inf)
        if self.variant != "no_future":
            mean, logvar = self.future(pair_tokens if self.variant == "no_central" else context).chunk(2, dim=-1)
            logvar = logvar.clamp(-12 if self.contrast else -8, 3)
            if self.contrast:
                # The regret reference uses the greedy policy with the learned
                # forecast correction omitted, avoiding circular score dependence.
                candidates = torch.argsort(comparison, descending=True, stable=True)
                first = candidates[:, :1]
                second = first if candidates.shape[1] == 1 else candidates[:, 1:2]
                second = torch.where((~padding).sum(dim=1, keepdim=True) > 1, second, first)
                inds = torch.arange(mean.shape[1], device=mean.device)[None, :]
                anchor = torch.where(inds == first, second, first)
                offset = F.pad(pairs[:, :, -7:-4], (0, len(FUTURE_TARGETS) - 3))
                residual = mean * mean.new_tensor([0.01, 0.01, 0.01, 0.5, 0.5, 0.1, 0.1, 0.1, 0.5])
                potential = offset + residual
                indexes = anchor[:, :, None].expand_as(mean)
                mean = potential - potential.gather(1, indexes)
                logvar = torch.logaddexp(logvar, logvar.gather(1, indexes))
            adjusted = long + self.correction(torch.cat((mean, (0.5 * logvar).exp()), dim=-1))
        combined = (1 - mixing[:, :, None]) * short + mixing[:, :, None] * adjusted
        return {"scores": ((combined * weights[:, None, :]).sum(-1) + imitation.squeeze(-1)).masked_fill(padding, -torch.inf),
                "without_future": comparison,
                "short": short, "long": long, "values": combined, "mean": mean, "logvar": logvar,
                "weights": weights, "mix": mixing, "memory": memory, "preferences": logits}
