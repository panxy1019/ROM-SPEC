"""Compiled latent tree expansion with a fixed target-query budget."""

import torch
from torch.nn import functional as F

from src.beam import BeamWork
from src.certificate import routing_features


def candidate_pool(rom, z, memory, anchors, widths, weight, bias, shortlist, eos_ids,
                   depth, lanes, fanout, branch_margin, certificate, routing,
                   prune_ratio=None, protect_depth=0):
    batch = z.shape[0]
    row = torch.arange(batch, device=z.device)[:, None]
    z, memory = rom._advance(z, memory, anchors)
    scores = z.new_zeros((batch, 1)).masked_fill(widths[:, None].eq(0), -torch.inf)
    parents = anchors.new_zeros((batch, 1))
    offset = 1
    node_tokens, node_parents, node_scores = [], [], []
    active_heads, active_drafts, checks, certified, tails = [], [(widths > 0).long()], [], [], []
    center, scale, gate_weight, gate_bias = routing
    for step in range(1, depth + 1):
        live = scores.isfinite()
        active_heads.append(live.long().sum(1))
        logits = F.linear(z, weight, bias).float().unflatten(0, (batch, -1))
        top, ids = logits.topk(fanout, dim=-1)
        pair = top[..., :2]
        margin = pair[..., 0] - pair[..., 1]
        latent = z.unflatten(0, (batch, -1))
        epsilon = torch.full_like(margin, torch.inf)
        secure = margin > 2 * epsilon
        checks.append((live & epsilon.isfinite()).long().sum(1))
        certified.append((live & secure).long().sum(1))
        normalization = logits.logsumexp(-1)
        phi = routing_features(latent, pair, normalization, step)
        rank_logp = (((phi - center) / scale) @ gate_weight + gate_bias).log_softmax(-1)
        if fanout > 2:
            remaining_vocab = logits.scatter(-1, ids[..., :2], -torch.inf)
            other_norm = remaining_vocab.logsumexp(-1, keepdim=True)
            trailing = rank_logp[..., 2:] + (top[..., 2:] - other_norm).clamp_max(0.0)
            proposed_logp = torch.cat((rank_logp[..., :2], trailing), dim=-1)
        else:
            proposed_logp = rank_logp[..., :2]
        alternate = ((top[..., :1] - top[..., 1:]) <= branch_margin) & ~secure[..., None]
        allowed = torch.cat((torch.ones_like(secure[..., None]), alternate), dim=-1)
        position_scores = (scores.unsqueeze(-1) + proposed_logp).masked_fill(~allowed, -torch.inf)
        count = min(lanes, parents.size(1) * fanout)
        flattened = position_scores.flatten(1)
        token = shortlist[ids].flatten(1)
        node_tokens.append(token)
        node_parents.append(parents.repeat_interleave(fanout, dim=1))
        node_scores.append(flattened)
        tail = (epsilon.isfinite() & (margin * prune_ratio < epsilon)) if prune_ratio is not None else torch.zeros_like(live)
        if prune_ratio is not None and step <= protect_depth:
            tail = tail.scatter(1, scores.argmax(1, keepdim=True), False)
        tails.append((live & tail & (widths[:, None] > step)).long().sum(1))
        if step < depth:
            continue_from = (~tail & (widths[:, None] > step)).repeat_interleave(fanout, dim=1)
            if eos_ids.numel():
                continue_from = continue_from & ~token.unsqueeze(-1).eq(eos_ids).any(-1)
            continuation = flattened.masked_fill(~continue_from, -torch.inf)
            scores, selection = continuation.topk(count, dim=-1)
            origins = selection // fanout
            source = (row * parents.size(1) + origins).flatten()
            parents = offset + selection
            z, memory = rom._advance(z[source], memory[source], token.gather(1, selection).flatten())
            active_drafts.append(scores.isfinite().long().sum(1))
        offset += token.shape[1]
    activity = torch.stack((sum(active_drafts), sum(active_heads), sum(checks), sum(certified), sum(tails)), dim=1)
    return torch.cat(node_tokens, dim=1), torch.cat(node_parents, dim=1), torch.cat(node_scores, dim=1), activity


def _roll_budgeted(rom, z, memory, anchors, widths, weight, bias, shortlist, eos_ids, depth, lanes,
                   fanout, branch_margin, certificate, routing, prune_ratio, protect_depth, query_budget, override_cap=None):
    tokens, ancestry, scores, activity = candidate_pool(
        rom, z, memory, anchors, widths, weight, bias, shortlist, eos_ids, depth, lanes, fanout,
        branch_margin, certificate, routing, prune_ratio, protect_depth,
    )
    # Monotone path scores with chronological tie order keep ancestors first.
    slots = scores.argsort(dim=1, descending=True, stable=True)[:, :query_budget - 1]
    valid = scores.gather(1, slots).isfinite()
    # An input-token hash chooses one physical cap for the whole batch.
    key = ((anchors[0].long() * 1103515245 + 12345) % 2147483647) % 1000
    cap = torch.where(key < 385, 28, 16)
    if override_cap is not None:
        cap = override_cap
    valid = valid & (torch.arange(slots.shape[1], device=slots.device)[None, :] < cap - 1)
    layout = torch.stack((slots + 1, tokens.gather(1, slots), ancestry.gather(1, slots), valid.long()), dim=1)
    return torch.cat((layout.flatten(1), activity), dim=1)


