"""Select physical query count from certificate tail activity and expected path mass."""

from functools import partial

import torch

from src.budgeted_beam import candidate_pool


def roll(rom, z, memory, anchors, widths, weight, bias, shortlist, eos_ids, depth, lanes,
         fanout, branch_margin, certificate, routing, prune_ratio, protect_depth, query_budget,
         *, compact_cap, tail_fraction, incremental_cost, expected_gain_check):
    tokens, ancestry, scores, activity = candidate_pool(
        rom, z, memory, anchors, widths, weight, bias, shortlist, eos_ids, depth, lanes,
        fanout, branch_margin, certificate, routing, prune_ratio, protect_depth,
    )
    slots = scores.argsort(dim=1, descending=True, stable=True)[:, :query_budget - 1]
    ranked = scores.gather(1, slots)
    valid = ranked.isfinite()
    compact = (activity[:, 2] > 0) & (activity[:, 4] >= tail_fraction * activity[:, 2])
    if expected_gain_check:
        mass = ranked.exp()
        small_gain, large_gain = 1 + mass[:, :compact_cap - 1].sum(1), 1 + mass.sum(1)
        small_cost = 1 + incremental_cost * valid[:, :compact_cap - 1].sum(1)
        large_cost = 1 + incremental_cost * valid.sum(1)
        compact = compact & (small_gain * large_cost >= large_gain * small_cost)
    cutoff = torch.arange(slots.shape[1], device=slots.device)[None, :] >= compact_cap - 1
    valid = valid & ~(compact[:, None] & cutoff)
    layout = torch.stack((slots + 1, tokens.gather(1, slots), ancestry.gather(1, slots), valid.long()), dim=1)
    return torch.cat((layout.flatten(1), activity), dim=1)


def configure(rom, policy):
    mode, backend = rom._compile_settings
    execute = partial(
        roll, compact_cap=policy["compact_cap"], tail_fraction=policy["tail_fraction"],
        incremental_cost=policy["incremental_cost"], expected_gain_check=policy["expected_gain_check"],
    )
    rom._compiled_budgeted_tree = torch.compile(execute, mode=mode, backend=backend, fullgraph=True, dynamic=False)
