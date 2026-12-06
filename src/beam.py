"""Reduced-space top-two beam drafts for the exact target verifier."""
from dataclasses import dataclass
from math import inf, isfinite, isnan
from numbers import Integral, Real

import torch
from torch.nn.functional import linear


@dataclass(frozen=True)
class BeamSettings:
    width: int
    depth: int
    branch_margin: float

    @classmethod
    def from_config(cls, config):
        width = config.get("tree_beam")
        if width is None or width is False or width == 0:
            return None
        depth = config.get("tree_depth", 6)
        margin = config.get("tree_branch_margin", 0.5)
        if isinstance(width, bool) or not isinstance(width, Integral) or not 1 <= width <= 8:
            raise ValueError("tree_beam must be an integer from 1 to 8")
        if isinstance(depth, bool) or not isinstance(depth, Integral) or not 1 <= depth <= 6:
            raise ValueError("tree_depth must be an integer from 1 to 6")
        if not isinstance(margin, Real) or isnan(margin) or margin < 0:
            raise ValueError("tree_branch_margin must be a nonnegative logit margin")
        return cls(int(width), int(depth), float(margin))


@dataclass(frozen=True)
class _Lane:
    row: int
    node: int
    score: float


@dataclass(frozen=True)
class _Candidate:
    parent: int
    token: int
    score: float
    may_continue: bool


@dataclass
class BeamWork:
    draft_rows: list[int]
    head_rows: list[int]
    draft_calls: int = 0
    head_calls: int = 0
    scheduled_draft: int | None = None
    scheduled_head: int | None = None
    certificate_checks: int = 0
    certified_top_one: int = 0
    ratio_pruned_tails: int = 0


@torch.inference_mode()
def expand_tree(rom, state, anchors, widths, plans, *, settings, gate, eos, shortlist, prepared_head=None):
    """Add prefix-closed beam nodes in place and count actually executed lane work.

    Each depth retains up to the beam width per example. Scores accumulate
    log-probabilities normalized over the projected vocabulary. A margin
    failure can contribute two leaves, but their states are never advanced.
    EOS proposals and depth-capped leaves likewise need no latent transition.
    """
    batch = len(plans)
    work = BeamWork([0] * batch, [0] * batch)
    active = [row for row, width in enumerate(widths) if width]
    if not active:
        return work

    z, ema = state.z, state.ema
    short_ids = None if shortlist is None else torch.as_tensor(shortlist, device=z.device, dtype=torch.long)
    if short_ids is not None and (short_ids.ndim != 1 or short_ids.numel() < 2):
        raise ValueError("shortlist must be a one-dimensional array with at least two tokens")
    if prepared_head is None:
        weight, bias = rom._head(short_ids)
    else:
        weight, bias, short_ids = prepared_head
    rows = torch.tensor(active, device=z.device, dtype=torch.long)
    frontier = [_Lane(row, 0, 0.0) for row in active]
    score_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32

    with torch.autocast(device_type=z.device.type, enabled=False):
        z, ema = rom._advance(z.index_select(0, rows), ema.index_select(0, rows), anchors.index_select(0, rows))
        work.draft_calls = 1
        for row in active:
            work.draft_rows[row] += 1

        for depth in range(1, max(widths) + 1):
            logits = linear(z, weight, bias)
            top, token_ids = logits.topk(2, dim=-1)
            if short_ids is not None:
                token_ids = short_ids[token_ids]
            log_probs = top.to(score_dtype) - torch.logsumexp(logits.to(score_dtype), dim=-1, keepdim=True)
            margins = (top[:, 0] - top[:, 1]).tolist()
            work.head_calls += 1
            candidates = [[] for _ in plans]

            threshold = gate
            if isinstance(gate, list):
                threshold = gate[depth] if depth < len(gate) else inf
            for parent, (lane, tokens, scores, margin) in enumerate(
                zip(frontier, token_ids.tolist(), log_probs.tolist(), margins)
            ):
                work.head_rows[lane.row] += 1
                second_is_eligible = (
                    tokens[0] != tokens[1] and isfinite(scores[1]) and margin <= settings.branch_margin
                )
                confident = threshold is None or margin > threshold
                if not confident and not second_is_eligible:
                    continue
                children = 2 if second_is_eligible else 1
                for token, score in zip(tokens[:children], scores[:children]):
                    if isfinite(score):
                        may_continue = confident and depth < widths[lane.row] and token not in eos
                        candidates[lane.row].append(
                            _Candidate(parent, token, lane.score + score, may_continue)
                        )

            next_frontier, parents, chosen = [], [], []
            for row, choices in enumerate(candidates):
                choices.sort(key=lambda item: item.score, reverse=True)
                plan = plans[row]
                for item in choices[:settings.width]:
                    node = len(plan.tokens)
                    plan.tokens.append(item.token)
                    plan.parents.append(frontier[item.parent].node)
                    if item.may_continue:
                        next_frontier.append(_Lane(row, node, item.score))
                        parents.append(item.parent)
                        chosen.append(item.token)
                        work.draft_rows[row] += 1

            if not next_frontier:
                break
            parent_ids, next_tokens = torch.tensor((parents, chosen), device=z.device, dtype=torch.long)
            z, ema = rom._advance(z.index_select(0, parent_ids), ema.index_select(0, parent_ids), next_tokens)
            work.draft_calls += 1
            frontier = next_frontier
    return work
