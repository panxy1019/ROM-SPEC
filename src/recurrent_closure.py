"""Experimental recurrent closure with a rank-sized memory beside the ROM state."""

import torch
from torch import nn
from torch.nn import functional as F

from src.rom import ROMSpec, ROMState, SwiGLU


class RecurrentROM(ROMSpec):
    """Advance a shared frozen POD model with a learned causal memory correction."""

    def __init__(self, config, buffers):
        super().__init__(config, buffers)
        embedding = self.embedding_lookup.shape[-1]
        self.latent_memory = nn.GRUCell(self.rank + embedding, self.rank)
        self.memory_correction = nn.Linear(self.rank, self.rank)
        nn.init.zeros_(self.memory_correction.weight)
        nn.init.zeros_(self.memory_correction.bias)

    def initial_state(self, final, middle=None, ema=None):
        state = super().initial_state(final, middle, ema)
        if ema is not None:
            return state
        return ROMState(state.z, torch.tanh(state.z))

    def _advance(self, z, ema, token_ids):
        embedding = self.embedding_lookup.index_select(0, token_ids)
        memory = self.latent_memory(torch.cat((z, embedding), dim=-1), ema)
        return self.predict(z, embedding, z) + self.memory_correction(memory), memory

    @classmethod
    def initialize(cls, base):
        config = {**base.config, "latent_recurrence": {"kind": "gru", "width": base.rank}}
        model = cls(config, {name: getattr(base, name) for name in base._buffers_for_archive})
        model.to(base.basis)
        result = model.load_state_dict(base.state_dict(), strict=False)
        prefixes = ("latent_memory.", "memory_correction.")
        if result.unexpected_keys or any(not key.startswith(prefixes) for key in result.missing_keys):
            raise ValueError(f"Base archive is incompatible with recurrent ROM: {result}")
        return model


class LatentHistoryROM(RecurrentROM):
    """Condition closed-loop forecasts on compressed exact-prefix history."""

    def __init__(self, config, buffers):
        ROMSpec.__init__(self, config, buffers)
        self.register_buffer("decays", torch.tensor([0.45, 0.8, 0.95]), persistent=False)
        self.lookback = 32
        features = (len(self.decays) + 1) * self.rank + self.embedding_lookup.shape[-1]
        self.memory_correction = SwiGLU(features, 256, self.rank)

    def initial_state(self, final, middle=None, ema=None):
        state = ROMSpec.initial_state(self, final, middle)
        shape = (len(state.z), len(self.decays) * self.rank)
        if ema is None:
            ema = state.z.repeat(1, len(self.decays))
        if ema.shape != shape:
            raise ValueError("Latent history must have one row per draft and one block per decay.")
        return ROMState(state.z, ema.to(state.z))

    def seed_memory(self, bank, sequence, anchors):
        ages = torch.arange(self.lookback, device=anchors.device)
        offsets = anchors[:, None] - ages
        indices = offsets.clamp_min(0)
        valid = (offsets >= 0) & sequence[indices].eq(sequence[anchors, None])
        decay = self.decays.float().reshape(1, -1, 1)
        weights = (1 - decay) * decay.pow(ages) * valid[:, None]
        history = torch.bmm(weights, bank[indices].float())
        fallback = (1 - weights.sum(-1, keepdim=True)) * bank[anchors, None].float()
        return (history + fallback).flatten(1)

    def _advance(self, z, ema, token_ids):
        embedding = self.embedding_lookup.index_select(0, token_ids)
        correction = self.memory_correction(torch.cat((z, embedding, ema), dim=-1))
        forecast = self.predict(z, embedding, z) + correction
        grouped = ema.unflatten(-1, (len(self.decays), self.rank))
        updated = torch.lerp(forecast[:, None], grouped, self.decays.reshape(1, -1, 1))
        return forecast, updated.flatten(1)

    @classmethod
    def initialize(cls, base):
        model = super().initialize(base)
        model.config["latent_recurrence"].update(kind="exact-latent-history", lookback=model.lookback,
                                                decays=model.decays.cpu().tolist())
        return model


class LatentAttention(nn.Module):
    def __init__(self, rank, embedding, heads=4):
        super().__init__()
        self.heads = heads
        self.head_dim = rank // heads
        self.query = nn.Linear(rank + embedding, rank, bias=False)
        self.key = nn.Linear(rank, rank, bias=False)
        self.value = nn.Linear(rank, rank, bias=False)

    def projections(self, z):
        stable = F.layer_norm(z, (z.shape[-1],))
        return torch.stack((self.key(stable), self.value(stable)), dim=1)

    def forward(self, z, embedding, projected):
        stable = F.layer_norm(z, (z.shape[-1],))
        query = self.query(torch.cat((stable, embedding), dim=-1)).view(-1, self.heads, 1, self.head_dim)
        key, value = projected.unflatten(-1, (self.heads, self.head_dim)).transpose(2, 3).unbind(dim=1)
        return F.scaled_dot_product_attention(query, key, value, dropout_p=0.0).flatten(1)


class AttentiveHistoryROM(RecurrentROM):
    """Attend to exact projected history and to subsequent autoregressive latent states."""

    def __init__(self, config, buffers):
        ROMSpec.__init__(self, config, buffers)
        self.lookback = 16
        embedding = self.embedding_lookup.shape[-1]
        self.latent_memory = LatentAttention(self.rank, embedding)
        self.memory_correction = SwiGLU(2 * self.rank + embedding, 384, self.rank)

    def seed_memory(self, bank, sequence, anchors):
        offsets = anchors[:, None] + torch.arange(1 - self.lookback, 1, device=anchors.device)
        indices = offsets.clamp_min(0)
        valid = (offsets >= 0) & sequence[indices].eq(sequence[anchors, None])
        latent = bank[torch.where(valid, indices, anchors[:, None])].float()
        return self.latent_memory.projections(latent).flatten(1)

    def initial_state(self, final, middle=None, ema=None):
        state = ROMSpec.initial_state(self, final, middle)
        if ema is None:
            repeated = state.z[:, None, :].expand(-1, self.lookback, -1)
            ema = self.latent_memory.projections(repeated).flatten(1)
        if ema.shape != (len(state.z), 2 * self.lookback * self.rank):
            raise ValueError("Projected history does not fit the attention window.")
        return ROMState(state.z, ema.to(state.z))

    def _advance(self, z, ema, token_ids):
        embedding = self.embedding_lookup.index_select(0, token_ids)
        projected = ema.unflatten(1, (2, self.lookback, self.rank))
        attended = self.latent_memory(z, embedding, projected)
        correction = self.memory_correction(torch.cat((z, embedding, attended), dim=-1))
        bound = self.config["latent_recurrence"].get("latent_clip", 32.0)
        forecast = (self.predict(z, embedding, z) + correction).clamp(-bound, bound)
        latest = self.latent_memory.projections(forecast[:, None, :])
        updated = torch.cat((projected[:, :, 1:], latest), dim=2)
        return forecast, updated.flatten(1)

    @classmethod
    def initialize(cls, base):
        model = super().initialize(base)
        model.config["latent_recurrence"].update(
            kind="exact-latent-attention", lookback=model.lookback, attention_heads=model.latent_memory.heads,
        )
        return model


class AnchoredROM(RecurrentROM):
    """Keep the last verified POD state accessible throughout a speculative rollout."""

    def __init__(self, config, buffers):
        ROMSpec.__init__(self, config, buffers)
        embedding = self.embedding_lookup.shape[-1]
        self.memory_correction = SwiGLU(2 * self.rank + embedding, 384, self.rank)

    def initial_state(self, final, middle=None, ema=None):
        return ROMSpec.initial_state(self, final, middle, ema)

    def seed_memory(self, bank, sequence, anchors):
        return bank[anchors].float()

    def _advance(self, z, ema, token_ids):
        embedding = self.embedding_lookup.index_select(0, token_ids)
        normalized = F.layer_norm(torch.cat((z, ema), dim=-1), (2 * self.rank,))
        correction = self.memory_correction(torch.cat((normalized, embedding), dim=-1))
        forecast = self.predict(z, embedding, z) + 2 * correction.tanh()
        return forecast, ema

    @classmethod
    def initialize(cls, base):
        model = super().initialize(base)
        model.config["latent_recurrence"]["kind"] = "fixed-anchor"
        return model
