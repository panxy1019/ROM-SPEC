"""Small matched drafters for the Phase II block experiment."""

from contextlib import nullcontext
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from src.rom import SwiGLU


ARMS = ("B0", "B1", "B2", "B3", "B4", "B5", "B1-token")
WARM_ARMS = ("B0-warm", "B1-warm", "B5-warm", "B1-token-warm")
CONTROLS = ("B0", "B0-warm", "B0-phase1")
MINIMUM_FIT_SEEDS = 3


class Pass(NamedTuple):
    coordinates: torch.Tensor
    logits: torch.Tensor
    tokens: torch.Tensor


class Draft(NamedTuple):
    tokens: torch.Tensor
    passes: tuple[Pass, ...]
    coarse: Pass | None = None


def closure_params(inputs, hidden, outputs):
    return hidden * (2 * (inputs + 1) + outputs) + outputs


def matched_width(inputs, outputs, available):
    width = (available - outputs) // (2 * (inputs + 1) + outputs)
    if width < 1:
        raise ValueError("The trainable parameter budget leaves no closure width")
    return width


class BlockDrafter(nn.Module):
    """The input is the state before a verified anchor and the anchor token ID."""

    def __init__(self, arm, rank, horizon, embedding, shortlist, head_weight, head_bias,
                 affine=None, warm_state=None):
        super().__init__()
        if arm not in (*ARMS, *WARM_ARMS, "B0-phase1"):
            raise ValueError(f"Unknown drafter {arm}")
        if horizon not in (2, 4, 6):
            raise ValueError("Expected an even proposal depth of 2, 4, or 6")
        self.arm = arm
        self.variant = arm.removesuffix("-warm")
        self.warm = arm in WARM_ARMS
        self.rank = rank
        self.horizon = horizon
        self.tail_depth = horizon - int(self.warm)
        self.first_depth = horizon // 2 if arm == "B4" else self.tail_depth
        self.recurrent = arm.startswith("B0")
        self.learned_readout = self.variant == "B5"
        self.head_rank = rank
        self.vocabulary = len(shortlist)
        self.register_buffer("embedding", embedding, persistent=False)
        self.register_buffer("shortlist", shortlist, persistent=False)
        self.register_buffer("head_weight", head_weight if not self.learned_readout else None, persistent=False)
        self.register_buffer("head_bias", head_bias if not self.learned_readout else None, persistent=False)
        self.register_buffer("warm_head_weight", head_weight if self.warm and self.learned_readout else None,
                             persistent=False)
        self.register_buffer("warm_head_bias", head_bias if self.warm and self.learned_readout else None,
                             persistent=False)
        self.register_buffer("affine_weight", affine[0] if self.recurrent or self.warm else None, persistent=False)
        self.register_buffer("affine_bias", affine[1] if self.recurrent or self.warm else None, persistent=False)
        self.full_vocabulary = False
        self.widths = {}

        embed_width = embedding.shape[-1]
        inputs = rank + embed_width
        budget = closure_params(inputs, 512, rank)
        self.budget = budget
        if self.warm:
            self.warm_closure = SwiGLU(inputs, 512, rank)
            if warm_state is not None:
                self.warm_closure.load_state_dict(warm_state)
            self.warm_closure.requires_grad_(False)

        if self.recurrent:
            self.first = self._closure("recurrent", inputs, rank, budget)
        elif arm == "B2":
            self.slot_queries = nn.Parameter(torch.randn(horizon, rank) * 0.05)
            self.slot_mixer = nn.Linear(horizon, horizon, bias=False)
            nn.init.eye_(self.slot_mixer.weight)
            self.channel_mixer = self._closure("mixer", rank, rank, budget // 5)
            reserve = sum(parameter.numel() for parameter in self.parameters())
            self.first = self._closure("parallel", inputs, horizon * rank, budget - reserve)
        elif arm == "B3":
            self.first = self._closure("coarse", inputs, horizon * rank, budget * 2 // 3)
            self.refine = self._closure("refine", inputs, rank, budget - sum(p.numel() for p in self.first.parameters()))
        elif arm == "B4":
            outputs = self.first_depth * rank
            self.first = self._closure("first", inputs, outputs, budget // 2)
            tail_inputs = rank + self.first_depth * embed_width
            self.second = self._closure("second", tail_inputs, outputs, budget - sum(p.numel() for p in self.first.parameters()))
        elif self.learned_readout:
            # Reserve about half the budget for a learned factored vocabulary head.
            self.head_rank = max(1, (budget // 2 - self.vocabulary) // (self.vocabulary + rank))
            self.free_down = nn.Linear(rank, self.head_rank, bias=False)
            self.free_readout = nn.Linear(self.head_rank, self.vocabulary)
            reserve = self.free_down.weight.numel() + sum(p.numel() for p in self.free_readout.parameters())
            self.first = self._closure("parallel", inputs, self.tail_depth * rank, budget - reserve)
        else:
            self.first = self._closure("parallel", inputs, self.tail_depth * rank, budget)

    def _closure(self, name, inputs, outputs, available):
        width = matched_width(inputs, outputs, available)
        self.widths[name] = width
        return SwiGLU(inputs, width, outputs)

    def score(self, z, phase, warm=False):
        with phase("head_and_token"):
            if warm and self.learned_readout:
                scores = F.linear(z, self.warm_head_weight, self.warm_head_bias)
            elif self.head_weight is None:
                scores = self.free_readout(self.free_down(z))
            else:
                scores = F.linear(z, self.head_weight, self.head_bias)
            ids = scores.argmax(dim=-1)
            tokens = ids if self.full_vocabulary else self.shortlist[ids]
        return Pass(z, scores, tokens)

    def pack_head(self, full_head=None):
        """Precompute the deploy readout before converting the drafter dtype."""
        if self.learned_readout:
            if full_head is not None:
                raise ValueError("The learned readout is defined only for the trained shortlist")
            self.head_weight = (self.free_readout.weight @ self.free_down.weight).detach()
            self.head_bias = self.free_readout.bias.detach().clone()
            self.free_down = None
            self.free_readout = None
        elif full_head is not None:
            self.head_weight, self.head_bias = full_head
            self.shortlist = None
            self.full_vocabulary = True

    def _recurrent_step(self, z, token, closure, phase, warm=False):
        with phase("transition"):
            features = torch.cat((z, self.embedding[token]), dim=-1)
            z = F.linear(features, self.affine_weight.T, self.affine_bias) + closure(features)
        return self.score(z.unsqueeze(1), phase, warm=warm)

    def _recur(self, z, token, collect, phase):
        stages, ids = [], []
        for _ in range(self.tail_depth):
            step = self._recurrent_step(z, token, self.first, phase)
            z = step.coordinates.squeeze(1)
            ids.append(step.tokens)
            token = step.tokens.squeeze(1)
            if collect:
                stages.append(step)
        with phase("transition"):
            tokens = torch.cat(ids, dim=1)
        return Draft(tokens, tuple(stages))

    def forward(self, z, anchor, collect=False, phase=nullcontext):
        if not self.warm:
            return self._draft_tail(z, anchor, collect, phase)
        first = self._recurrent_step(z, anchor, self.warm_closure, phase, warm=True)
        tail = self._draft_tail(first.coordinates.squeeze(1), first.tokens.squeeze(1), collect, phase)
        with phase("transition"):
            tokens = torch.cat((first.tokens, tail.tokens), dim=1)
        return Draft(tokens, (first, *tail.passes) if collect else ())

    def _draft_tail(self, z, anchor, collect, phase):
        if self.recurrent:
            return self._recur(z, anchor, collect, phase)
        with phase("transition"):
            features = torch.cat((z, self.embedding[anchor]), dim=-1)
            coordinates = self.first(features).unflatten(-1, (self.first_depth, self.rank)) + z[:, None]
            if self.arm == "B2":
                queries = coordinates + self.slot_queries
                mixed = self.slot_mixer(queries.transpose(1, 2)).transpose(1, 2)
                coordinates = queries + self.channel_mixer(mixed)
        first = self.score(coordinates, phase)
        if self.arm == "B3":
            with phase("transition"):
                earlier = self.embedding[first.tokens[:, :-1]].cumsum(dim=1)
                features = torch.cat((coordinates, F.pad(earlier, (0, 0, 1, 0))), dim=-1)
                refined = coordinates + self.refine(features)
            final = self.score(refined, phase)
            return Draft(final.tokens, (final,) if collect else (), first if collect else None)
        if self.arm == "B4":
            with phase("transition"):
                middle = coordinates[:, -1]
                predicted_features = self.embedding[first.tokens].flatten(start_dim=1)
                features = torch.cat((middle, predicted_features), dim=-1)
                tail = self.second(features).unflatten(-1, (self.first_depth, self.rank)) + middle[:, None]
            last = self.score(tail, phase)
            with phase("transition"):
                tokens = torch.cat((first.tokens, last.tokens), dim=1)
            return Draft(tokens, (first, last) if collect else ())
        return Draft(first.tokens, (first,) if collect else ())


def exclusive_prefix(correct):
    """Whether every token strictly before each position matched."""
    return F.pad(correct[:, :-1].int().cumprod(dim=1).bool(), (1, 0), value=True)


def training_masks(arm, proposal, target_tokens, path_valid):
    """A loss is valid only on the target prefix used for that prediction."""
    if arm.endswith("-warm"):
        good = proposal.tokens.eq(target_tokens)
        if arm.startswith("B0"):
            tail_valid = exclusive_prefix(good)[:, 1:]
        else:
            tail_valid = good[:, :1].expand_as(good[:, 1:])
        return path_valid & F.pad(tail_valid, (1, 0), value=False), None
    if arm.startswith("B0"):
        return path_valid & exclusive_prefix(proposal.tokens.eq(target_tokens)), None
    if arm == "B3":
        refined = path_valid & exclusive_prefix(proposal.coarse.tokens.eq(target_tokens))
        return refined, path_valid
    if arm == "B4":
        first = proposal.passes[0].tokens
        splits = first.shape[1]
        aligned = first.eq(target_tokens[:, :splits]).all(dim=1, keepdim=True)
        return torch.cat((path_valid[:, :splits], path_valid[:, splits:] & aligned), dim=1), None
    return path_valid, None


def draft_objective(arm, draft, target_tokens, targets, true_coordinates, path_valid, weights):
    valid, coarse_valid = training_masks(arm, draft, target_tokens, path_valid)
    logits = torch.cat([stage.logits for stage in draft.passes], dim=1)
    coords = torch.cat([stage.coordinates for stage in draft.passes], dim=1)
    latent = arm.removesuffix("-warm") not in ("B1-token", "B5")

    def term(scores, coordinates, eligible):
        expected = targets.masked_fill(~eligible, -100)
        weighted_ce = F.cross_entropy(scores.flatten(0, 1), expected.flatten(), reduction="none")
        weighted_ce = (weighted_ce.view_as(expected) * weights).sum()
        result = weighted_ce / (expected.ne(-100) * weights).sum().clamp_min(1)
        if latent:
            error = (coordinates - true_coordinates).square().mean(dim=-1)
            result = result + 0.15 * (error * eligible * weights).sum() / (eligible * weights).sum().clamp_min(1)
        return result

    result = term(logits, coords, valid)
    if coarse_valid is not None:
        result = 0.5 * (result + term(draft.coarse.logits, draft.coarse.coordinates, coarse_valid))
    return result, valid
