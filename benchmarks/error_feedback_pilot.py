"""Test a linear latent error correction seeded by the verified prefix."""

import argparse
from pathlib import Path

import torch

from benchmarks.draft_potential import aligned_ranks, describe
from benchmarks.paired_rom import file_digest, save_json
from benchmarks.plan_acceptance import choose_windows, run
from src.rom import ROMSpec, ROMState


class FeedbackROM(ROMSpec):
    def __init__(self, config, buffers):
        super().__init__(config, buffers)
        self.register_buffer("feedback_weight", self.basis.new_zeros((self.rank, self.rank)))

    def initial_state(self, final, middle=None, ema=None):
        state = super().initial_state(final, middle, ema)
        return state if ema is not None else ROMState(state.z, torch.zeros_like(state.z))

    def _advance(self, z, ema, tokens):
        embedding = self.embedding_lookup.index_select(0, tokens)
        residual = ema @ self.feedback_weight
        return self.predict(z, embedding, z) + residual, residual

    @classmethod
    def initialize(cls, base):
        result = cls(base.config, {name: getattr(base, name) for name in base._buffers_for_archive})
        result.to(base.basis)
        missing, extra = result.load_state_dict(base.state_dict(), strict=False)
        if missing != ["feedback_weight"] or extra:
            raise ValueError("Unexpected feedback ROM buffers")
        return result


@torch.inference_mode()
def encoding_and_errors(rom, bank):
    z = torch.cat([rom.encode(rows) for rows in bank["final"].split(256)])
    residual = torch.zeros_like(z)
    same_problem = bank["seq"][1:] == bank["seq"][:-1]
    inputs = torch.where(same_problem)[0]
    for starts in inputs.split(256):
        predicted, _ = rom._advance(z[starts], z[starts], bank["token"][starts + 1])
        residual[starts + 1] = z[starts + 1] - predicted
    return z, residual


@torch.inference_mode()
def fit_map(bank, residual):
    seq, split = bank["seq"], bank["split"]
    consecutive = (seq[:-2] == seq[2:]) & split[1:-1].eq(0)
    observed = residual[1:-1][consecutive].double()
    next_error = residual[2:][consecutive].double()
    cov = observed.mT @ observed / len(observed)
    rhs = observed.mT @ next_error / len(observed)
    ridge = torch.eye(residual.shape[-1], dtype=cov.dtype) * 0.02
    weight = torch.linalg.solve(cov + ridge, rhs).float()
    norm = torch.linalg.matrix_norm(weight, ord=2)
    weight = weight / norm.clamp_min(1.0)
    return weight, len(observed), float(norm)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom", type=Path, default=Path("artifacts/qwen-scaled.pt"))
    p.add_argument("--states", type=Path, default=Path("artifacts/qwen-states.pt"))
    p.add_argument("--output", type=Path, default=Path("results/qwen-error-feedback-pilot.json"))
    p.add_argument("--archive", type=Path, default=Path("artifacts/qwen-error-feedback.pt"))
    args = p.parse_args()
    torch.set_num_threads(4)
    base = ROMSpec.load(args.rom, dtype=torch.float32)
    bank = torch.load(args.states, map_location="cpu", weights_only=True, mmap=True)
    _, errors = encoding_and_errors(base, bank)
    fitted, count, norm = fit_map(bank, errors)
    rom = FeedbackROM.initialize(base)

    def initializer(indices):
        return rom.initial_state(bank["final"][indices], ema=errors[indices])

    observations = []
    holdout_pick = None
    for split in (1, 2):
        windows = choose_windows(bank, split, 6, 160)
        variants = (0.0, 0.25, 0.5, 0.75, 1.0) if split == 1 else (0.0, holdout_pick)
        for strength in sorted(set(variants)):
            rom.feedback_weight.copy_(strength * fitted)
            row = run(rom, bank, windows, 6, 4, 6.0, 8192, initializer=initializer)
            forecast, _ = aligned_ranks(rom, bank, windows, 6, 8192, (1, 2, 4, 8), initializer=initializer)
            observations.append({"split": split, "gain": strength, "width_four": row,
                                 "unbounded": describe(forecast, (1, 2, 4, 8))})
            print(f"split {split}, gain {strength:.2f}, matched {row['matched_mean']:.4f}", flush=True)
        if split == 1:
            selected = max(observations, key=lambda row: row["width_four"]["matched_mean"])
            holdout_pick = selected["gain"]

    rom.feedback_weight.copy_(holdout_pick * fitted)
    rom.config["error_feedback"] = {"gain": holdout_pick, "training_residual_pairs": count,
                                    "parent_sha256": file_digest(args.rom)}
    rom.save(args.archive)
    save_json(args.output, {"calibration_selected_gain": holdout_pick, "raw_fit_operator_norm": norm,
                           "rows": observations, "fit_pairs": count, "states": str(args.states)})
    print("Selected gain", holdout_pick, flush=True)


if __name__ == "__main__":
    main()
