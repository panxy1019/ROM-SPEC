"""Measure a train-only predictive correction from discarded anchor coordinates."""

import argparse
from copy import copy
from pathlib import Path

import torch

from benchmarks.draft_potential import aligned_ranks, describe
from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows, run
from src.rom import ROMSpec, ROMState


def discarded(base, hidden):
    scaled = (hidden.to(base.basis) - base.center) / base.feature_scale
    return scaled - (scaled @ base.basis) @ base.basis.T


@torch.inference_mode()
def fit(base, bank):
    split, seq, tok, reference = (bank[name] for name in ("split", "seq", "token", "greedy"))
    indices = (split[:-1].eq(0) & seq[:-1].eq(seq[1:]) & tok[1:].eq(reference[:-1])).nonzero(as_tuple=True)[0]
    dimension, rank = base.basis.shape
    gram = base.basis.new_zeros((dimension, dimension))
    rhs = base.basis.new_zeros((dimension, rank))
    xsum, ysum = base.basis.new_zeros(dimension), base.basis.new_zeros(rank)
    for batch in indices.split(512):
        source = bank["final"][batch]
        x = discarded(base, source)
        state = base.initial_state(source)
        predicted = base.advance(state, tok[batch + 1]).z
        y = base.encode(bank["final"][batch + 1]) - predicted
        gram.addmm_(x.T, x)
        rhs.addmm_(x.T, y)
        xsum.add_(x.sum(0))
        ysum.add_(y.sum(0))
    samples = len(indices)
    mean_x, mean_y = xsum / samples, ysum / samples
    gram.addmm_(xsum[:, None], mean_x[None, :], alpha=-1)
    rhs.addmm_(xsum[:, None], mean_y[None, :], alpha=-1)
    ridge = .015 * gram.diagonal().mean()
    gram.diagonal().add_(ridge)
    weight = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
    return weight, mean_y - mean_x @ weight, samples, float(ridge)


@torch.inference_mode()
def evaluate(base, bank, starts, weight, bias, gain):
    candidate = copy(base)

    def initialize(indices):
        hidden = bank["final"][indices]
        current = base.initial_state(hidden).z
        correction = gain * (discarded(base, hidden) @ weight + bias)
        return ROMState(current, correction)

    def advance(z, correction, tokens):
        updated = base._advance(z, z, tokens)[0] + correction
        return updated, torch.zeros_like(correction)

    candidate._advance = advance
    ranks = (1, 2, 4, 8, 16)
    matched, _ = aligned_ranks(candidate, bank, starts, 6, 8192, ranks, initializer=initialize)
    return {
        "gain": gain, "matched_prefix": describe(matched, ranks),
        "width_four": run(candidate, bank, starts, 6, 4, 6.0, 8192, initializer=initialize),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", choices=("qwen", "llama"), default="qwen")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(8)
    model_path = Path(f"artifacts/{args.tag}-scaled.pt")
    base = ROMSpec.load(model_path, dtype=torch.float32)
    bank = torch.load(f"artifacts/{args.tag}-states.pt", map_location="cpu", weights_only=True, mmap=True)
    weight, bias, train, ridge = fit(base, bank)
    calibration = [
        evaluate(base, bank, choose_windows(bank, 1, 6, 160), weight, bias, gain)
        for gain in (0.0, .35, .7, 1.0)
    ]
    winner = max(calibration, key=lambda row: row["width_four"]["matched_mean"])
    gains = sorted({0.0, winner["gain"]})
    held = [evaluate(base, bank, choose_windows(bank, 2, 6, 160), weight, bias, gain) for gain in gains]
    for name, values in (("calibration", calibration), ("held-out", held)):
        print(name, [(row["gain"], round(row["width_four"]["matched_mean"], 4)) for row in values], flush=True)
    save_json(args.output, {
        "rom_sha256": file_digest(model_path), "training_rows": train, "regularization": ridge,
        "measure": "Correct-anchor rollout with one fit-only affine correction before continuing in the same reduced dynamics.",
        "calibration": calibration, "selected": winner["gain"], "heldout": held,
    })


if __name__ == "__main__":
    main()
