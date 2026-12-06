"""Finite-dimensional exponentially weighted token memory for latent rollouts."""

import torch
from torch import nn

from src.rom import SwiGLU


class HistoryClosure(nn.Module):
    def __init__(self, rank, embedding_rank, decays, hidden):
        super().__init__()
        self.register_buffer("decays", torch.tensor(decays), persistent=False)
        self.correction = SwiGLU(rank + embedding_rank * (1 + len(decays)), hidden, rank)

    def advance(self, memory, embedding):
        decay = self.decays.to(memory)[None, :, None]
        grouped = memory.unflatten(-1, (len(self.decays), embedding.shape[-1]))
        return torch.lerp(embedding[:, None], grouped, decay).flatten(1)

    def consume(self, embedding, selected, memory=None):
        """Apply the chronological recurrence to all valid input slots in one contraction."""
        mask = selected.bool()
        steps = mask.long().flip(1).cumsum(1).flip(1) - mask.long()
        decay = self.decays.float()[None, None, :]
        weights = decay.pow(steps.unsqueeze(-1)) * (1 - decay) * mask.unsqueeze(-1)
        summary = torch.bmm(weights.transpose(1, 2).to(embedding), embedding)
        if memory is not None:
            old = memory.unflatten(-1, (len(self.decays), embedding.shape[-1]))
            summary = summary + old * decay.transpose(1, 2).pow(mask.sum(1)[:, None, None]).to(old)
        return summary.flatten(1)

    def forward(self, z, embedding, memory):
        return self.correction(torch.cat((z, embedding, memory), dim=-1))
