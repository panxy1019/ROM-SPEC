"""Fixed-shape top-two beam planning with one host transfer per target round."""

import math

import torch
from torch.nn import functional as F

from src.beam import BeamWork
from src.certificate import routing_features


def _roll(rom, z, memory, anchors, widths, weight, bias, shortlist, thresholds, eos_ids,
          depth, lanes, branch_margin, certificate=None, prune_ratio=None, protect_depth=0, routing=None):
    batch = z.shape[0]
    current, context = rom._advance(z, memory, anchors)
    live = widths[:, None].gt(0)
    scores = z.new_zeros((batch, 1), dtype=torch.float32)
    nodes, links, validity, work = [], [], [], []
    checks, passed, pruned = [], [], []
    for step in range(1, depth + 1):
        logit = F.linear(current, weight, bias).float().reshape(batch, -1, len(weight))
        top, choices = logit.topk(2, dim=-1)
        margin = top[..., 0] - top[..., 1]
        confident = margin > thresholds[step - 1]
        branch = margin <= branch_margin
        if certificate is not None:
            shaped = current.reshape(batch, live.shape[1], -1)
            epsilon = certificate.predict(shaped, top, step)
            valid_error = epsilon.isfinite()
            secure = valid_error & (margin > 2 * epsilon)
            branch = branch & ~secure
            # Preserve uncertain candidates as leaves. Only their future drafts are pruned.
            tail = valid_error & (margin * prune_ratio < epsilon) if prune_ratio is not None else torch.zeros_like(live)
            if step <= protect_depth:
                leader = scores.masked_fill(~live, float("-inf")).argmax(1, keepdim=True)
                tail = tail.scatter(1, leader, False)
            checks.append((live & valid_error).long().sum(1))
            passed.append((live & secure).long().sum(1))
            pruned.append((live & tail & (widths[:,None] > step)).long().sum(1))
        else:
            tail = torch.zeros_like(live)
        first = live & (confident | branch)
        second = live & branch
        normalization = logit.logsumexp(-1)
        if routing is None:
            rank_logp = top - normalization.unsqueeze(-1)
        else:
            center, spread, weight_routing, bias_routing = routing
            predictors = routing_features(current.reshape(batch, live.shape[1], -1), top, normalization, step)
            rank_logp = (((predictors - center) / spread) @ weight_routing + bias_routing).log_softmax(-1)[..., :2]
        candidate = scores.unsqueeze(-1) + rank_logp
        candidate = candidate.masked_fill(~torch.stack((first, second), dim=-1), float("-inf"))
        flat = candidate.flatten(1)
        selected_scores, selected = flat.topk(min(lanes, flat.shape[1]), dim=-1)
        pad = lanes - selected.shape[1]
        if pad:
            selected = F.pad(selected, (0, pad))
            selected_scores = F.pad(selected_scores, (0, pad), value=float("-inf"))
        token = choices.flatten(1).gather(1, selected)
        if shortlist is not None:
            token = shortlist[token]
        parent = selected // 2
        valid = selected_scores.isfinite()
        links.append(torch.zeros_like(parent) if step == 1 else (step - 2) * lanes + 1 + parent)
        nodes.append(token)
        validity.append(valid)
        continuing = valid & (confident & ~tail).gather(1, parent) & (widths[:, None] > step)
        if eos_ids.numel():
            continuing = continuing & ~token.unsqueeze(-1).eq(eos_ids).any(-1)
        work.append((live.long().sum(1), continuing.long().sum(1)))
        if step < depth:
            origin = (torch.arange(batch, device=z.device)[:, None] * live.shape[1] + parent).flatten()
            current, context = rom._advance(
                current.index_select(0, origin), context.index_select(0, origin), token.flatten()
            )
        live = continuing
        scores = selected_scores
    processed_head = sum(entry[0] for entry in work)
    processed_draft = (widths > 0).long() + sum(entry[1] for entry in work[:-1])
    layout = torch.stack((torch.cat(nodes, 1), torch.cat(links, 1), torch.cat(validity, 1).long()), dim=1)
    activity = [processed_draft, processed_head]
    if certificate is not None:
        activity.extend((sum(checks), sum(passed), sum(pruned)))
    activity = torch.stack(activity, dim=1)
    return torch.cat((layout.flatten(1), activity), dim=1)


def _place_primary_chain_first(plan):
    """Keep the first-ranked branch in its final contiguous KV order."""
    successors = {}
    for node, parent in enumerate(plan.parents[1:], start=1):
        successors.setdefault(parent, node)
    if not successors:
        return
    primary = [0]
    while primary[-1] in successors:
        primary.append(successors[primary[-1]])
    members = set(primary)
    order = primary + [node for node in range(len(plan.tokens)) if node not in members]
    physical = {original: position for position, original in enumerate(order)}
    plan.tokens[:] = [plan.tokens[node] for node in order]
    plan.parents[:] = [physical[plan.parents[node]] if node else -1 for node in order]


@torch.inference_mode()
def expand_tensor_tree(rom, state, anchors, widths, plans, *, settings, gate, eos, shortlist,
                       prepared_head=None, depth=None, certificate=None, prune_ratio=None, primary_first=False, protect_depth=0, routing=None):
    """Add a prefix-closed tree and return both eligible and scheduled row counts."""
    if not max(widths):
        return BeamWork([0] * len(widths), [0] * len(widths))
    if depth is None:
        depth = max(widths)
    if prepared_head is None:
        weight, bias = rom._head(shortlist)
    else:
        weight, bias, shortlist = prepared_head
    if "tree_query_budget" in rom.config:
        from src.budgeted_beam import expand_budgeted_tree

        if gate is not None:
            raise ValueError("Budgeted tree uses its directional certificate for gating")
        work = expand_budgeted_tree(
            rom, state.z, state.ema, anchors, widths, plans,
            weight=weight, bias=bias, shortlist=shortlist, settings=settings, depth=depth,
            eos_ids=anchors.new_tensor(sorted(eos)), certificate=certificate, routing=routing,
            prune_ratio=prune_ratio, protect_depth=protect_depth,
        )
        if primary_first:
            for plan in plans:
                if len(plan.tokens) > 1:
                    _place_primary_chain_first(plan)
        return work
    thresholds = (
        [gate[index] if index < len(gate) else math.inf for index in range(1, depth + 1)]
        if isinstance(gate, list) else [(-math.inf if gate is None else gate)] * depth
    )
    z = state.z
    compiler = getattr(rom, "_compile_settings", None)
    execute = _roll
    if compiler is not None:
        if getattr(rom, "_compiled_tree", None) is None:
            mode, backend = compiler
            rom._compiled_tree = torch.compile(_roll, mode=mode, backend=backend, fullgraph=True)
        execute = rom._compiled_tree
    array = execute(
        rom, z, state.ema, anchors, anchors.new_tensor(widths), weight, bias, shortlist,
        torch.tensor(thresholds, device=z.device, dtype=torch.float32), anchors.new_tensor(sorted(eos)),
        depth, settings.width, settings.branch_margin, certificate, prune_ratio, protect_depth, routing,
    ).tolist()
    size = depth * settings.width
    counts_draft, counts_head = [], []
    checked = certified = tails_pruned = 0
    for packed, plan in zip(array, plans):
        tokens, parents, valid = packed[:size], packed[size:2*size], packed[2*size:3*size]
        logical = {0: 0}
        for index, (token, parent, keep) in enumerate(zip(tokens, parents, valid), start=1):
            if keep:
                logical[index] = len(plan.tokens)
                plan.tokens.append(token)
                plan.parents.append(logical[parent])
        if primary_first and len(plan.tokens) > 1:
            _place_primary_chain_first(plan)
        counts_draft.append(packed[3*size])
        counts_head.append(packed[3*size+1])
        if certificate is not None:
            total, secure, tails = packed[3*size+2:]
            checked += total
            certified += secure
            tails_pruned += tails
    scheduled = len(widths) * (1 + (depth - 1) * settings.width)
    return BeamWork(counts_draft, counts_head, depth, depth, scheduled_draft=scheduled,
                    scheduled_head=scheduled, certificate_checks=checked,
                    certified_top_one=certified, ratio_pruned_tails=tails_pruned)
