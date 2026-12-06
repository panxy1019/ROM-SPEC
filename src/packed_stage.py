"""Assemble tokens, positions and branching masks from one device transfer."""

import torch

from src.verify import _additive_mask, _stage


def stage_packed(ids, prompt_mask, prefix_lengths, offsets, frontiers, start, plans, pad, dtype, static_width=None):
    width = max(len(plan.tokens) for plan in plans) if static_width is None else static_width
    branching = static_width is not None or any(plan.has_branch for plan in plans)
    if not branching or width > 63:
        return _stage(ids, prompt_mask, prefix_lengths, offsets, frontiers, start, plans, pad, dtype, static_width)

    rows = []
    for frontier, plan in zip(frontiers, plans):
        depth = [0] * width
        ancestry = [0] * width
        for node, parent in enumerate(plan.parents):
            ancestry[node] = 1 << node
            if parent >= 0:
                depth[node] = depth[parent] + 1
                ancestry[node] |= ancestry[parent]
        padded = plan.tokens + [pad] * (width - len(plan.tokens))
        rows.append([frontier, len(plan.tokens), *padded, *depth, *ancestry])
    packed = ids.new_tensor(rows)
    limits, lengths = packed[:, :1], packed[:, 1:2]
    tokens, depths, paths = packed[:, 2:].split(width, dim=1)
    lane = offsets[:width]
    live = lane < lengths
    prompt_width = ids.shape[1]
    positions = (prefix_lengths[:, None] + limits - prompt_width + depths).masked_fill(~live, 0)
    committed = offsets < limits
    committed[:, :prompt_width] = prompt_mask
    allowed = committed.unsqueeze(1).expand(-1, width, -1).clone()
    allowed[:, :, start:start + width] = torch.bitwise_right_shift(paths.unsqueeze(-1), lane).bitwise_and(1).bool()
    return tokens.contiguous(), positions, _additive_mask(allowed, dtype)
