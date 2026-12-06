"""Measure conditional complementarity of fitted latent recurrences."""

import argparse
from itertools import combinations
from pathlib import Path

import torch

from benchmarks.draft_potential import aligned_ranks, describe
from benchmarks.error_feedback_pilot import FeedbackROM, encoding_and_errors
from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows
from src.recurrent_closure import LatentHistoryROM, RecurrentROM
from src.rom import ROMSpec


OPTIONS = (
    ("markov", "qwen-scaled", ROMSpec),
    ("recurrent", "qwen-recurrent", RecurrentROM),
    ("feedback", "qwen-error-feedback", FeedbackROM),
    ("enriched", "qwen-enriched-mixed", ROMSpec),
    ("on-policy", "qwen-on-policy", ROMSpec),
    ("exact-history", "qwen-latent-history", LatentHistoryROM),
)


@torch.inference_mode()
def initializer(model, bank, base):
    if isinstance(model, FeedbackROM):
        _, errors = encoding_and_errors(base, bank)
        return lambda indices: model.initial_state(bank["final"][indices], ema=errors[indices])
    if isinstance(model, LatentHistoryROM):
        projected = torch.cat([model.encode(rows) for rows in bank["final"].split(256)])

        def at(indices):
            history = model.seed_memory(projected, bank["seq"], indices)
            return model.initial_state(bank["final"][indices], ema=history)

        return at
    return None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/qwen-closure-complementarity.json"))
    parser.add_argument("--states", type=Path, default=Path("artifacts/qwen-states.pt"))
    parser.add_argument("--horizon", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(4)
    bank = torch.load(args.states, map_location="cpu", weights_only=True, mmap=True)
    models = {}
    provenance = {}
    for name, archive, model_type in OPTIONS:
        path = Path("artifacts") / f"{archive}.pt"
        if not path.is_file():
            continue
        models[name] = model_type.load(path, dtype=torch.float32)
        provenance[name] = {"path": str(path), "sha256": file_digest(path)}
    measure = {}
    ranks = (1, 2, 4, 8)
    for split, label in ((1, "calibration"), (2, "heldout")):
        windows = choose_windows(bank, split, args.horizon, 320)
        cover = {}
        for name, model in models.items():
            start = initializer(model, bank, models["markov"])
            cover[name], _ = aligned_ranks(model, bank, windows, args.horizon, 8192, ranks, initializer=start)
        groups = [(name,) for name in cover] + list(combinations(cover, 2))
        if len(cover) > 2:
            groups.append(tuple(cover))
        rows = []
        for members in groups:
            joined = torch.stack([cover[name] for name in members]).any(0)
            rows.append({"models": members, "coverage": describe(joined, ranks)})
        measure[label] = rows
        print(label, [(row["models"], round(row["coverage"][1]["mean_matched_prefix"], 3)) for row in rows], flush=True)
    save_json(args.output, {
        "artifacts": provenance, "horizon": args.horizon,
        "measure": "Coverage in the union of unbounded top-k proposals from each predictor along aligned prefixes",
        "timing_claim": False, "results": measure,
    })


if __name__ == "__main__":
    main()
