"""Evaluate tree and head settings on held-out, teacher-aligned latent windows."""

import argparse
import json
from pathlib import Path

import torch

from src.beam import BeamSettings
from src.rom import ROMSpec
from src.tensor_beam import expand_tensor_tree
from src.verify import _Proposal


def choose_windows(bank, split, depth, limit):
    rows = []
    generator = torch.Generator().manual_seed(701 + split)
    for j in torch.where(bank["split"] == split)[0].unique_consecutive().tolist():
        if j + depth + 1 >= len(bank["seq"]) or bank["seq"][j] != bank["seq"][j+depth+1]:
            continue
        gold = bank["token"][j+1:j+depth+2]
        if not torch.equal(gold, bank["greedy"][j:j+depth+1]):
            continue
        rows.append(j)
    shuffled = torch.tensor(rows)[torch.randperm(len(rows), generator=generator)]
    return shuffled[:limit]


def follow(plan, desired):
    lookup = {(parent, token): node for node, (parent, token) in enumerate(zip(plan.parents, plan.tokens))}
    node = 0
    count = 0
    for token in desired:
        successor = lookup.get((node, token))
        if successor is None:
            break
        node = successor
        count += 1
    return count


@torch.inference_mode()
def run(rom, bank, indices, depth, width, threshold, short_size, certificate=None, prune_ratio=None,
        protect_depth=0, routing=None, initializer=None):
    tokens = bank["token"]
    ids = rom.shortlist_ids(size=short_size) if short_size else None
    prepared = rom.prepare_head(ids) if ids is not None else None
    settings = BeamSettings(width, depth, threshold)
    matches = [0] * depth
    nodes = checked = approved = pruned = 0
    result = []
    for index in indices.split(16):
        chosen = tokens[index + 1]
        hidden = bank["final"][index]
        memory = None
        if rom.requires_history:
            past = index[:, None] + torch.arange(-63, 1)[None, :]
            use = past.ge(0) & bank["seq"][past.clamp_min(0)].eq(bank["seq"][index, None])
            memory = rom.history_update(tokens[past.clamp_min(0)], use)
        middle = bank["middle"][index] if rom.requires_middle else None
        states = rom.initial_state(hidden, middle, ema=memory) if initializer is None else initializer(index)
        plans = [_Proposal([int(token)], [-1]) for token in chosen]
        work = expand_tensor_tree(rom, states, chosen, [depth] * len(plans), plans, settings=settings,
                                  gate=None, eos=set(), shortlist=ids, prepared_head=prepared,
                                  certificate=certificate, prune_ratio=prune_ratio, protect_depth=protect_depth, routing=routing)
        checked += work.certificate_checks
        approved += work.certified_top_one
        pruned += work.ratio_pruned_tails
        for row, plan in zip(index.tolist(), plans):
            gold = tokens[row + 2:row + 2 + depth].tolist()
            count = follow(plan, gold)
            for k in range(count):
                matches[k] += 1
            nodes += len(plan.tokens)
            result.append(count)
    count = sum(matches)
    return dict(n=len(indices), problems=int(bank["seq"][indices].unique().numel()),
                matched_prefix_by_depth=matches, matched_mean=count/len(indices),
                mean_query_nodes=nodes/len(indices), p_zero=result.count(0)/len(indices),
                checked=checked, certified_top_one=approved, ratio_pruned_tails=pruned)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom", default="artifacts/qwen-scaled.pt")
    p.add_argument("--states", default="artifacts/qwen-states.pt")
    p.add_argument("--output", default="results/qwen-plan-acceptance.json")
    p.add_argument("--depth", default=6, type=int)
    p.add_argument("--anchors", default=160, type=int)
    args = p.parse_args()
    torch.set_num_threads(4)
    rom = ROMSpec.load(args.rom)
    bank = torch.load(args.states, map_location="cpu", weights_only=True, mmap=True)
    records = []
    for split in (1, 2):
        indices = choose_windows(bank, split, args.depth, args.anchors)
        if len(indices) == 0:
            raise ValueError("No mutually aligned native teacher windows")
        for size in (2048, 8192):
            for width in (1, 2, 4, 8):
                for margin in (1.5, 3.0, 6.0):
                    item = dict(split=split, width=width, depth=args.depth, margin=margin, shortlist=size)
                    item.update(run(rom, bank, indices, args.depth, width, margin, size))
                    records.append(item)
                    print(item, flush=True)
    report = {
        "rom": args.rom,
        "states": args.states,
        "measure": "Matched continuations on aligned teacher-generated paths, conditional on a known exact anchor",
        "calibration_split": 1,
        "heldout_split": 2,
        "results": records,
    }
    Path(args.output).write_text(json.dumps(report, indent=2))


if __name__=="__main__":
    main()
