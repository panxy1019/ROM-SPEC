"""Reduced recurrence and target-head projection for ROM speculative drafts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from src.certificate import StateCertificate


@dataclass
class ROMState:
    z: Tensor
    ema: Tensor


@dataclass
class ROMRollout:
    tokens: Tensor
    lengths: Tensor
    margins: Tensor
    second_tokens: Tensor
    scores: Tensor
    state: ROMState
    states: ROMState
    draft_forward_calls: int
    head_calls: int
    _draft_rows: Tensor | None = None
    _head_rows: Tensor | None = None
    estimated_errors: Tensor | None = None

    @property
    def draft_row_calls(self) -> Tensor:
        return self._draft_rows if self._draft_rows is not None else self.lengths.new_full(
            self.lengths.shape, self.draft_forward_calls
        )

    @property
    def head_row_calls(self) -> Tensor:
        return self._head_rows if self._head_rows is not None else self.lengths.new_full(
            self.lengths.shape, self.head_calls
        )

    def state_at(self, step: int | Tensor) -> ROMState:
        """Return the state before the specified prediction for each batch item."""
        if isinstance(step, int):
            return ROMState(self.states.z[:, step], self.states.ema[:, step])
        indices = step.to(device=self.tokens.device, dtype=torch.long)
        if indices.shape != self.tokens.shape[:1]:
            raise ValueError("state_at expects one index per batch item")
        rows = torch.arange(len(indices), device=indices.device)
        return ROMState(self.states.z[rows, indices], self.states.ema[rows, indices])


class SwiGLU(nn.Module):
    def __init__(self, features: int, hidden: int, rank: int):
        super().__init__()
        self.up = nn.Linear(features, 2 * hidden)
        self.down = nn.Linear(hidden, rank)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, x: Tensor) -> Tensor:
        gate, values = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * values)


class RegimeMoE(nn.Module):
    def __init__(self, features: int, hidden: int, rank: int, count: int):
        super().__init__()
        self.router = nn.Linear(features, count)
        self.experts = nn.ModuleList(SwiGLU(features, hidden, rank) for _ in range(count))

    def forward(self, x: Tensor) -> Tensor:
        mixture = self.router(x).softmax(dim=-1)
        corrections = torch.stack([expert(x) for expert in self.experts], dim=-2)
        return (mixture.unsqueeze(-1) * corrections).sum(dim=-2)


class ROMSpec(nn.Module):
    """Centered POD coordinates, an input-token recurrence, and the frozen target head."""

    _buffers_for_archive = (
        "basis", "center", "feature_scale", "latent_scale", "embedding_lookup",
        "head_weight", "head_bias", "ridge_weight", "ridge_bias", "error_thresholds",
    )

    def __init__(self, config: dict, buffers: dict[str, Tensor]):
        super().__init__()
        self.config = dict(config)
        for name in self._buffers_for_archive:
            self.register_buffer(name, buffers[name])
        features, rank = self.ridge_weight.shape
        hidden = self.config.get("network_hidden", 128)
        dynamics = self.config["dynamics"]
        self.residual = None
        if dynamics == "swiglu":
            self.residual = SwiGLU(features, hidden, rank)
        elif dynamics == "moe":
            self.residual = RegimeMoE(features, hidden, rank, self.config.get("expert_count", 3))
        self.history_closure = None
        if "history_closure" in self.config:
            from src.history_closure import HistoryClosure
            settings = self.config["history_closure"]
            self.history_closure = HistoryClosure(rank, self.embedding_lookup.shape[-1],
                                                  settings["decays"], settings["hidden"])
        self._compiled_rollout = None
        self._compiled_vocabulary_capacity = None
        self._compile_settings = None
        self._compiled_tree = None

    @property
    def rank(self) -> int:
        return self.basis.shape[1]

    @property
    def hidden_size(self) -> int:
        return int(self.config["hidden_size"])

    @property
    def requires_middle(self) -> bool:
        return self.config["basis_mode"] == "fused"

    def encode(self, final: Tensor, middle: Tensor | None = None) -> Tensor:
        """Encode exact final hidden rows and their middle-layer rows when fused."""
        if final.shape[-1:] != (self.hidden_size,):
            raise ValueError("final features must be target hidden rows")
        if self.requires_middle:
            if middle is None or middle.shape != final.shape:
                raise ValueError("fused ROM requires matching middle hidden rows")
            signal = torch.cat((final, middle), dim=-1)
        else:
            signal = final
        features = (signal.to(self.basis) - self.center) / self.feature_scale
        return (features @ self.basis) / self.latent_scale

    def reconstruct_final(self, z: Tensor) -> Tensor:
        d = self.hidden_size
        return ((z * self.latent_scale) @ self.basis[:d].mT) * self.feature_scale[:d] + self.center[:d]

    @property
    def requires_history(self) -> bool:
        return self.history_closure is not None

    def history_update(self, ids: Tensor, mask: Tensor, previous: Tensor | None = None) -> Tensor:
        return self.history_closure.consume(self.embedding_lookup[ids], mask, previous)

    def initial_state(self, final: Tensor, middle: Tensor | None = None, ema: Tensor | None = None) -> ROMState:
        z = self.encode(final, middle)
        if z.ndim == 1:
            z = z[None]
        if z.ndim != 2:
            raise ValueError("initial_state expects one hidden row per batch item")
        if self.history_closure is not None:
            channels = self.embedding_lookup.shape[-1] * len(self.history_closure.decays)
            shape = (len(z), channels)
            if ema is not None and ema.shape != shape:
                raise ValueError("history state must match the configured number of channels")
            return ROMState(z, z.new_zeros(shape) if ema is None else ema.to(z))
        if ema is not None and ema.shape != z.shape:
            raise ValueError("EMA state must match the batch of latent rows")
        return ROMState(z, z if ema is None else ema.to(z))

    def predict(self, z: Tensor, embedding: Tensor, ema: Tensor) -> Tensor:
        items = (z, embedding, ema) if self.config["dynamics"] == "ema" else (z, embedding)
        features = torch.cat(items, dim=-1)
        result = features @ self.ridge_weight + self.ridge_bias
        if self.residual is not None:
            result = result + self.residual(features)
        return result

    def _advance(self, z: Tensor, ema: Tensor, token_ids: Tensor) -> tuple[Tensor, Tensor]:
        embedding = self.embedding_lookup.index_select(0, token_ids)
        next_z = self.predict(z, embedding, ema)
        if self.history_closure is not None:
            memory = self.history_closure.advance(ema, embedding)
            return next_z + self.history_closure(z, embedding, memory), memory
        if self.config["dynamics"] != "ema":
            return next_z, next_z
        return next_z, torch.lerp(next_z, ema, self.config["memory_decay"])

    def advance(self, state: ROMState, token_ids: Tensor) -> ROMState:
        """Consume the selected next token, producing the next latent state."""
        ids = torch.as_tensor(token_ids, device=state.z.device, dtype=torch.long).reshape(-1)
        if ids.shape != state.z.shape[:1]:
            raise ValueError("advance expects one token per state")
        return ROMState(*self._advance(state.z, state.ema, ids))

    def shortlist_ids(self, context: Tensor | None = None, *, size: int = 4096) -> Tensor:
        """Select fit-frequency IDs plus any token IDs in the supplied prompt."""
        if size < 2:
            raise ValueError("shortlist size must be at least two")
        counts = self.config.get("shortlist_ids")
        if counts is None:
            raise ValueError("ROM artifact has no fit-frequency shortlist")
        base = torch.tensor(counts[:size], dtype=torch.long, device=self.head_weight.device)
        if context is None:
            return base
        known = torch.as_tensor(context, device=base.device, dtype=torch.long).reshape(-1)
        known = known[(known >= 0) & (known < self.head_weight.shape[0])]
        return torch.cat((base, known)).unique(sorted=True)

    def _head(self, shortlist: Tensor | None) -> tuple[Tensor, Tensor]:
        if shortlist is None:
            return self.head_weight, self.head_bias
        return self.head_weight.index_select(0, shortlist), self.head_bias.index_select(0, shortlist)

    def prepare_head(self, shortlist: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Gather a prompt's projected weights once, optionally into a fixed graph shape."""
        ids = torch.as_tensor(shortlist, device=self.head_weight.device, dtype=torch.long)
        if ids.ndim != 1 or ids.numel() < 2:
            raise ValueError("shortlist must be a one-dimensional array with at least two tokens")
        weight, bias = self._head(ids)
        capacity = self._compiled_vocabulary_capacity
        if capacity is not None:
            if ids.numel() > capacity:
                raise ValueError(f"shortlist has {ids.numel()} candidates but compiled capacity is {capacity}")
            pad = capacity - ids.numel()
            if pad:
                ids = F.pad(ids, (0, pad))
                weight = F.pad(weight, (0, 0, 0, pad))
                bias = F.pad(bias, (0, pad), value=float("-inf"))
        return weight, bias, ids

    def logits(self, state: ROMState | Tensor, shortlist: Tensor | None = None) -> Tensor:
        """Project into the full target vocabulary or the chosen token columns."""
        z = state.z if isinstance(state, ROMState) else state
        ids = None if shortlist is None else torch.as_tensor(shortlist, device=z.device, dtype=torch.long)
        weight, bias = self._head(ids)
        return F.linear(z, weight, bias)

    def _rollout(
        self, z: Tensor, ema: Tensor, limits: Tensor, weight: Tensor, bias: Tensor,
        short_ids: Tensor | None, first_ids: Tensor | None, halt: bool,
    ):
        batch = z.shape[0]
        lengths = torch.zeros(batch, device=z.device, dtype=torch.long)
        alive = torch.ones(batch, device=z.device, dtype=torch.bool)
        tokens, alternatives, scores, margins, states, memories = [], [], [], [], [], []
        for step in range(limits.shape[0]):
            states.append(z)
            memories.append(ema)
            if step == 0 and first_ids is not None:
                best = first_ids
                second = torch.full_like(best, -1)
                pair = z.new_full((batch, 2), float("nan"))
                margin = z.new_full((batch,), float("inf"))
                allowed = alive
            else:
                pair, indices = F.linear(z, weight, bias).topk(2, dim=-1)
                if short_ids is not None:
                    indices = short_ids[indices]
                best, second = indices.unbind(dim=-1)
                margin = pair[:, 0] - pair[:, 1]
                allowed = alive & (margin > 2 * limits[step]) if halt else alive
            tokens.append(best)
            alternatives.append(second)
            scores.append(pair)
            margins.append(margin)
            lengths = lengths + allowed.long()
            next_z, next_ema = self._advance(z, ema, best)
            z = torch.where(allowed[:, None], next_z, z)
            ema = torch.where(allowed[:, None], next_ema, ema)
            alive = allowed

        return (
            torch.stack(tokens, dim=1), lengths, torch.stack(margins, dim=1),
            torch.stack(alternatives, dim=1), torch.stack(scores, dim=1),
            z, ema, torch.stack(states, dim=1), torch.stack(memories, dim=1),
        )

    def _rollout_adaptive(
        self, state, max_tokens, weight, bias, short_ids, first_ids, active, max_lengths, thresholds,
        default_rows, certificate,
    ) -> ROMRollout:
        z, ema = state.z, state.ema
        batch = z.shape[0]
        tokens = torch.full((batch, max_tokens), -1, device=z.device, dtype=torch.long)
        second_tokens = torch.full_like(tokens, -1)
        margins = z.new_full((batch, max_tokens), float("nan"))
        scores = z.new_full((batch, max_tokens, 2), float("nan"))
        errors = (
            torch.full((batch, max_tokens), torch.nan, device=z.device, dtype=torch.float32)
            if certificate is not None else None
        )
        singleton = batch == 1
        limit = max_tokens
        if singleton and not default_rows:
            limit = min(limit, int(torch.where(active[0], max_lengths[0], 0).item()))
        lengths = tokens.new_zeros(batch)
        draft_rows = None if singleton else torch.zeros_like(lengths)
        head_rows = None if singleton else torch.zeros_like(lengths)
        forward_calls = head_calls = 0
        states, memories = [], []
        for step in range(limit):
            states.append(z)
            memories.append(ema)
            if singleton:
                rows = slice(None)
            else:
                rows = (active & (max_lengths > step)).nonzero(as_tuple=True)[0]
                if rows.numel() == 0:
                    break

            if step == 0 and first_ids is not None:
                chosen = first_ids[rows]
                tokens[rows, step] = chosen
                margins[rows, step] = float("inf")
            else:
                proposed_z = z[rows]
                pair, indices = F.linear(proposed_z, weight, bias).topk(2, dim=-1)
                if short_ids is not None:
                    indices = short_ids[indices]
                chosen, second = indices.unbind(dim=-1)
                margin = pair[:, 0] - pair[:, 1]
                tokens[rows, step], second_tokens[rows, step] = chosen, second
                margins[rows, step], scores[rows, step] = margin, pair
                if head_rows is not None:
                    head_rows[rows] += 1
                head_calls += 1
                if certificate is not None or thresholds is not None:
                    if certificate is not None:
                        estimate = certificate.predict(proposed_z, pair, step)
                        errors[rows, step] = estimate
                        limit_at_step = 2 * estimate
                    else:
                        limit_at_step = thresholds[step]
                    passing = margin.float() > limit_at_step
                    if singleton:
                        if not passing.item():
                            break
                    else:
                        passed = passing.nonzero(as_tuple=True)[0]
                        rows, chosen = rows.index_select(0, passed), chosen.index_select(0, passed)
                        if rows.numel() == 0:
                            break

            forward_calls += 1
            next_z, next_ema = self._advance(z[rows], ema[rows], chosen)
            if singleton:
                z, ema = next_z, next_ema
            else:
                z, ema = z.index_copy(0, rows, next_z), ema.index_copy(0, rows, next_ema)
                lengths[rows] += 1
                draft_rows[rows] += 1
                active = torch.zeros_like(active).index_fill_(0, rows, True)

        if singleton:
            lengths = tokens.new_full((1,), forward_calls)
        states.extend([z] * (max_tokens - len(states)))
        memories.extend([ema] * (max_tokens - len(memories)))
        return ROMRollout(
            tokens, lengths, margins, second_tokens, scores, ROMState(z, ema),
            ROMState(torch.stack(states, dim=1), torch.stack(memories, dim=1)),
            forward_calls, head_calls, draft_rows, head_rows, errors,
        )

    @torch.no_grad()
    def rollout(
        self, state: ROMState, max_tokens: int, *, first_token: Tensor | None = None,
        shortlist: Tensor | None = None, halt: bool = True, adaptive: bool = False,
        active_mask: Tensor | None = None, max_lengths: Tensor | None = None,
        margin_thresholds: Tensor | None = None,
        state_certificate: StateCertificate | None = None,
        prepared_head: tuple[Tensor, Tensor, Tensor] | None = None,
    ) -> ROMRollout:
        """Draft fixed-shape candidates and return the prefix that passes the margin rule.

        A known first token is included in lengths and bypasses the ROM head.
        Adaptive execution keeps the first failed candidate and ends rows as
        soon as they halt or reach their cap. Custom thresholds are absolute
        margins and apply even when the fitted gate is disabled. A state
        certificate estimates the error at each encountered full-head query.
        """
        custom_adaptive = (active_mask, max_lengths, margin_thresholds, state_certificate)
        if not adaptive and any(item is not None for item in custom_adaptive):
            raise ValueError("row masks, caps, and custom thresholds require adaptive rollout")
        if state_certificate is not None:
            if first_token is None or shortlist is not None or margin_thresholds is not None:
                raise ValueError("the state certificate needs a known anchor and the full head")
            state_certificate.validate(self)
        if max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        z = state.z
        batch = z.shape[0]
        if max_tokens == 0:
            empty = torch.empty((batch, 0), device=z.device, dtype=torch.long)
            return ROMRollout(
                empty, empty.new_zeros(batch), z.new_empty((batch, 0)), empty,
                z.new_empty((batch, 0, 2)), state, ROMState(z[:, None][:, :0], state.ema[:, None][:, :0]),
                0, 0,
            )
        if (halt or margin_thresholds is not None) and shortlist is not None:
            raise ValueError("calibrated halting requires the full-vocabulary margin")
        first = None if first_token is None else torch.as_tensor(first_token, device=z.device, dtype=torch.long).reshape(-1)
        if first is not None and first.shape != (batch,):
            raise ValueError("first_token must have one exact token per batch item")
        short_ids = None if shortlist is None else torch.as_tensor(shortlist, device=z.device, dtype=torch.long)
        if short_ids is not None and (short_ids.ndim != 1 or short_ids.numel() < 2):
            raise ValueError("shortlist must be a one-dimensional array with at least two tokens")
        if prepared_head is not None:
            if short_ids is None:
                raise ValueError("prepared_head requires a shortlist")
            weight, bias, short_ids = prepared_head
        else:
            weight, bias = self._head(short_ids)
        limits = z.new_full((max_tokens,), float("inf"))
        if halt and self.head_weight.dtype == torch.float32:
            measured = self.error_thresholds[int(first is not None), :max_tokens]
            limits[:measured.numel()] = measured
        with torch.autocast(device_type=z.device.type, enabled=False):
            if adaptive:
                active = (
                    torch.ones(batch, device=z.device, dtype=torch.bool) if active_mask is None
                    else torch.as_tensor(active_mask, device=z.device, dtype=torch.bool)
                )
                caps = (
                    torch.full((batch,), max_tokens, device=z.device, dtype=torch.long) if max_lengths is None
                    else torch.as_tensor(max_lengths, device=z.device, dtype=torch.long)
                )
                if active.shape != (batch,) or caps.shape != (batch,):
                    raise ValueError("active_mask and max_lengths must have one value per batch item")
                thresholds = None if not halt or state_certificate is not None else 2 * limits.float()
                if margin_thresholds is not None:
                    thresholds = torch.as_tensor(margin_thresholds, device=z.device, dtype=torch.float32)
                    if thresholds.shape != (max_tokens,):
                        raise ValueError("margin_thresholds must have one value per draft slot")
                return self._rollout_adaptive(
                    state, max_tokens, weight, bias, short_ids, first, active, caps, thresholds,
                    active_mask is None and max_lengths is None, state_certificate,
                )
            execute = self._rollout if self._compiled_rollout is None else self._compiled_rollout
            tokens, lengths, margins, alternatives, scores, last_z, last_ema, states, memories = execute(
                z, state.ema, limits, weight, bias, short_ids, first, halt,
            )
        return ROMRollout(
            tokens, lengths, margins, alternatives, scores, ROMState(last_z, last_ema),
            ROMState(states, memories), max_tokens, max_tokens - int(first is not None),
        )

    def compile_drafter(self, mode: str = "reduce-overhead", *, backend: str = "inductor",
                       vocabulary_capacity: int | None = None) -> ROMSpec:
        """Compile the fixed-width tensor recurrence and head."""
        if vocabulary_capacity is not None and vocabulary_capacity < 2:
            raise ValueError("compiled vocabulary capacity must be at least two")
        self._compiled_vocabulary_capacity = vocabulary_capacity
        self._compile_settings = mode, backend
        self._compiled_tree = None
        self._compiled_rollout = torch.compile(self._rollout, mode=mode, backend=backend, fullgraph=True)
        return self

    def save(self, path: str | Path) -> None:
        path = Path(path)
        payload = {
            "version": 1,
            "config": self.config,
            "state": {name: value.detach().cpu() for name, value in self.state_dict().items()},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                torch.save(payload, stream)
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype | None = None) -> ROMSpec:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["version"] != 1:
            raise ValueError("unsupported ROM artifact version")
        state = payload["state"]
        rom = cls(payload["config"], {name: state[name] for name in cls._buffers_for_archive})
        rom.load_state_dict(state)
        rom=rom.to(device=device, dtype=dtype).eval()
        kernel_weights=rom.config.get("context_kernel")
        if kernel_weights is not None:
            from src.attentive import AttentiveMap
            kernel=AttentiveMap(rom.rank,rom.embedding_lookup.shape[1])
            kernel.load_state_dict(kernel_weights)
            # The archive stores this optional local-map module in its configuration.
            rom.__dict__["_context_kernel"]=kernel.to(rom.basis).eval()
        return rom
