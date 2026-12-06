"""Screen batch-level query budgets on disjoint aligned trajectory windows."""

import argparse
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows
from benchmarks.plan_budgeted_tree import measured, pool
from src.certificate import StateCertificate
from src.rom import ROMSpec


def candidates(rom, cert, bank, anchors, caps, width, cutoff, batch_size):
    routing = cert.routing_parameters("cpu")
    head = rom.prepare_head(rom.shortlist_ids(size=cert.metadata["shortlist_size"]))
    matches, physical_queries, estimated = [], [], []
    for roots in anchors.split(16):
        nodes, parents, scores = pool(
            rom, bank, roots, width, 8, 6, cert, routing, head, cutoff, 4, 6.0,
        )
        gold = bank["token"][roots[:, None] + torch.arange(2, 8)]
        outcomes = torch.tensor(measured(nodes, parents, scores, gold, caps))
        physical_queries.append(outcomes[..., 1])
        matches.append(outcomes[..., 0])
        cumulative = scores.sort(dim=1, descending=True, stable=True).values.exp().cumsum(1)
        estimated.append(cumulative[:, torch.tensor(caps) - 2].T)
    count = len(anchors) // batch_size * batch_size
    return [
        torch.cat(chunks, dim=1)[:, :count].reshape(len(caps), -1, batch_size)
        for chunks in (matches, physical_queries, estimated)
    ]


def summarize(caps, outcomes, costs, fixed=False):
    matched, queries, estimate = outcomes
    group_width = queries.amax(-1)
    group_score = 1 + estimate.mean(-1)
    result = []
    for cost in costs:
        latency = 1 + cost * (group_width - 1)
        if fixed:
            choices = torch.arange(len(caps))[:, None].expand_as(group_width)
        else:
            choices = (group_score / latency).argmax(0, keepdim=True)
        for index, selection in enumerate(choices):
            groups = torch.arange(selection.numel())
            observed = matched[selection, groups]
            physical = group_width[selection, groups].float()
            counts = selection.bincount(minlength=len(caps))
            result.append({
                "incremental_column_cost": cost,
                "fixed_cap": caps[index] if fixed else None,
                "batch_groups": len(groups),
                "query_width": float(physical.mean()),
                "matched_drafts_per_row": float(observed.float().mean()),
                "commits_per_unit_proxy_cost": float((1 + observed.float().mean()) / latency[selection, groups].mean()),
                "cap_selection_counts": {cap: int(count) for cap, count in zip(caps, counts)},
            })
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom", type=Path, required=True)
    p.add_argument("--cert", type=Path, required=True)
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    rom = ROMSpec.load(args.rom, dtype=torch.float32)
    cert = StateCertificate.load(args.cert)
    cert.validate(rom)
    if cert.metadata["rom_sha256"] != file_digest(args.rom):
        raise ValueError("Certificate source differs from the evaluated archive")
    bank = torch.load(args.states, map_location="cpu", weights_only=True, mmap=True)
    rows = []
    for batch_size, width, cutoff, caps, costs in (
        (1, 8, 160.0, (8, 12, 16, 20, 28, 40), (.002, .004, .007, .010)),
        (4, 4, 48.0, (4, 8, 12, 16, 20, 28), (.010, .015, .020, .025, .035)),
        (4, 8, 48.0, (4, 8, 12, 16, 20, 28), (.010, .015, .020, .025, .035)),
    ):
        for split in (1, 2):
            roots = choose_windows(bank, split, 6, 320)
            outcomes = candidates(rom, cert, bank, roots, caps, width, cutoff, batch_size)
            adaptive = summarize(caps, outcomes, costs)
            fixed = summarize(caps, outcomes, costs, fixed=True)
            for item in adaptive:
                reference = max(
                    (r for r in fixed if r["incremental_column_cost"] == item["incremental_column_cost"]),
                    key=lambda r: r["commits_per_unit_proxy_cost"],
                )
                print(batch_size, width, split, item["incremental_column_cost"],
                      round(item["commits_per_unit_proxy_cost"], 3),
                      round(reference["commits_per_unit_proxy_cost"], 3), reference["fixed_cap"], flush=True)
            rows.append(dict(batch_size=batch_size, width=width, split=split, adaptive=adaptive, fixed=fixed))
    save_json(args.output, {
        "rom_sha256": file_digest(args.rom),
        "certificate_sha256": file_digest(args.cert),
        "states": str(args.states),
        "measure": "Aligned correct-prefix coverage. Cost is a linear proxy in the maximum row query count, not GPU latency.",
        "results": rows,
    })


if __name__ == "__main__":
    main()
