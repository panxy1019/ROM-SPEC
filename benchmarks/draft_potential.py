"""Diagnose top-k prefix coverage before imposing a finite tree-query budget."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows
from src.rom import ROMSpec


@torch.inference_mode()
def aligned_ranks(rom, bank, indices, horizon, shortlist_size, ranks, initializer=None):
    shortlist = rom.shortlist_ids(size=shortlist_size)
    weight, bias = rom._head(shortlist)
    rollout, projection = [], []
    for start in indices.split(20):
        middle = bank["middle"][start] if rom.requires_middle else None
        state = rom.initial_state(bank["final"][start], middle) if initializer is None else initializer(start)
        predicted, exact = [], []
        for depth in range(1, horizon + 1):
            position = start + depth
            state = rom.advance(state, bank["token"][position])
            gold = bank["token"][position + 1, None]
            middle = bank["middle"][position] if rom.requires_middle else None
            encoded = rom.encode(bank["final"][position], middle)
            for latent, results in ((state.z, predicted), (encoded, exact)):
                choices = F.linear(latent, weight, bias).topk(max(ranks), dim=-1).indices
                matches = shortlist[choices].eq(gold)
                results.append(torch.stack([matches[..., :k].any(dim=-1) for k in ranks], dim=-1))
        rollout.append(torch.stack(predicted, dim=1))
        projection.append(torch.stack(exact, dim=1))
    return torch.cat(rollout), torch.cat(projection)


def describe(coverage, ranks):
    prefix_alive = coverage.long().cumprod(dim=1)
    return [
        {
            "top_k": k,
            "anchors": coverage.shape[0],
            "positions_by_depth": coverage[..., i].sum(0).tolist(),
            "matched_prefix_by_depth": prefix_alive[..., i].sum(0).tolist(),
            "mean_matched_prefix": float(prefix_alive[..., i].sum(1).float().mean()),
        }
        for i, k in enumerate(ranks)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=Path("artifacts/qwen-scaled.pt"))
    parser.add_argument("--states", type=Path, default=Path("artifacts/qwen-states.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/qwen-topk-potential.json"))
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--anchors", type=int, default=320)
    parser.add_argument("--shortlist", type=int, default=8192)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rom = ROMSpec.load(args.rom)
    if rom.requires_history:
        raise ValueError("This diagnostic expects a Markov propagator")
    bank = torch.load(args.states, map_location="cpu", weights_only=True, mmap=True)
    results = []
    ranks = (1, 2, 4, 8, 16, 32)
    for split in (1, 2):
        indices = choose_windows(bank, split, args.horizon, args.anchors)
        if len(indices) == 0:
            raise ValueError(f"No aligned teacher prefix windows for split {split}")
        output, oracle = aligned_ranks(rom, bank, indices, args.horizon, args.shortlist, ranks)
        for case, coverage in (("rollout", output), ("exact-state projection", oracle)):
            results.append({
                "split": split, "mode": case, "problems": len(bank["seq"][indices].unique()),
                "coverage": describe(coverage, ranks),
            })
            print(f"split {split} {case}", [(r["top_k"], round(r["mean_matched_prefix"], 3))
                                          for r in results[-1]["coverage"]], flush=True)
    save_json(args.output, {
        "rom": str(args.rom), "rom_sha256": file_digest(args.rom), "states": str(args.states),
        "horizon": args.horizon, "shortlist": args.shortlist,
        "measure": "Aligned target path, known exact anchor, unbounded top-k tree. Finite beam width can reduce coverage.",
        "results": results,
    })


if __name__ == "__main__":
    main()
