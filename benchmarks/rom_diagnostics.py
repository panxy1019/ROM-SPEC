"""Measure autonomous ROM error and test empirical margin gating on unseen sequences."""

from __future__ import annotations

import argparse
import csv
import json
from math import ceil
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.fit_rom import load_frozen_head, load_states
from src.rom import ROMSpec


def _anchors(states, split, horizon, limit, seed):
    seq, greedy = states["seq"], states["greedy"]
    n = len(seq)
    if n < horizon:
        raise ValueError("requested horizon exceeds the available rows")
    starts = torch.arange(n - horizon + 1)
    valid = states["split"][starts].eq(split) & seq[starts].eq(seq[starts + horizon - 1])
    if horizon > 1:
        reproduces = states["token"][1:].eq(greedy[:-1])
        valid &= reproduces.unfold(0, horizon - 1, 1).all(dim=-1)
    eligible = starts[valid]
    if len(eligible) == 0:
        raise ValueError(f"split {split} has no contiguous on-policy windows of length {horizon}")

    generator = torch.Generator().manual_seed(seed)
    ordered = eligible[torch.randperm(len(eligible), generator=generator)]
    # Prefer distinct sequences before using additional windows from a sequence.
    seen, first, additional = set(), [], []
    for row in ordered.tolist():
        sequence = int(seq[row])
        (additional if sequence in seen else first).append(row)
        seen.add(sequence)
    return torch.tensor((first + additional)[:limit], dtype=torch.long)


def _logit_errors(rom, latent, target, weight, bias, vocabulary_chunk):
    if latent.shape[0] == 0:
        return target.new_empty(0), torch.empty(0, dtype=torch.long)

    maximum = torch.zeros(len(latent))
    max_score = torch.full((len(latent),), -torch.inf)
    max_id = torch.zeros(len(latent), dtype=torch.long)
    for start in range(0, len(weight), vocabulary_chunk):
        stop = min(start + vocabulary_chunk, len(weight))
        offset = None if bias is None else bias[start:stop].float()
        teacher = F.linear(target, weight[start:stop].float(), offset)
        predicted = F.linear(latent, rom.head_weight[start:stop], rom.head_bias[start:stop])
        maximum = torch.maximum(maximum, (teacher - predicted).abs().amax(dim=-1))
        scores, indices = teacher.max(dim=-1)
        better = scores > max_score
        max_id = torch.where(better, indices + start, max_id)
        max_score = torch.maximum(scores, max_score)
    return maximum, max_id


@torch.no_grad()
def observe_rollout(rom, states, anchors, horizon, *, seeded, native_weight, native_bias,
                    vocabulary_chunk, shortlist=None):
    indices = anchors[:, None] + torch.arange(horizon)
    state = rom.initial_state(
        states["final"][anchors], states["middle"][anchors] if rom.requires_middle else None
    )
    teacher = states["greedy"][indices].long()
    draft = rom.rollout(state, horizon, first_token=teacher[:, 0] if seeded else None,
                        shortlist=shortlist, halt=False)
    matches = draft.tokens.eq(teacher)
    matched_prefix = torch.cat((torch.ones_like(matches[:, :1]), matches[:, :-1].cumprod(dim=-1).bool()), -1)
    eligible = matched_prefix.clone()
    if seeded:
        eligible[:, 0] = False

    final_row = states["final"][indices].float()
    middle_row = states["middle"][indices] if rom.requires_middle else None
    latent = draft.states.z
    underlying = rom.encode(final_row, middle_row)
    predicted_hidden = rom.reconstruct_final(latent)
    relative_hidden = (predicted_hidden - final_row).norm(dim=-1) / final_row.norm(dim=-1).clamp_min(1e-8)
    relative_latent = (latent - underlying).norm(dim=-1) / underlying.norm(dim=-1).clamp_min(1e-8)

    error = torch.full_like(relative_hidden, torch.nan)
    native_reference_ids = torch.full_like(teacher, -1)
    if shortlist is None:
        error[eligible], native_reference_ids[eligible] = _logit_errors(
            rom, latent[eligible], final_row[eligible], native_weight, native_bias, vocabulary_chunk
        )
    return {
        "matches": matches,
        "matched_prefix": matched_prefix,
        "eligible": eligible,
        "teacher": teacher,
        "predicted_ids": draft.tokens,
        "margin": draft.margins,
        "relative_hidden": relative_hidden,
        "relative_latent": relative_latent,
        "logit_error": error,
        "fp32_head_ids": native_reference_ids,
    }


def fit_thresholds(observations, quantile, minimum):
    sample = observations["logit_error"].mT
    result = torch.full((len(sample),), torch.inf)
    for index, errors in enumerate(sample):
        finite = errors[torch.isfinite(errors)]
        if len(finite) >= minimum:
            result[index] = finite.kthvalue(max(1, ceil(quantile * len(finite)))).values
    return result


def _quantile(vector, fraction):
    finite = vector[torch.isfinite(vector)]
    return float(finite.quantile(fraction)) if len(finite) else None


def _median(vector):
    return _quantile(vector, 0.5)


def _table(observation, limits, seeded, shortlist=None, full=None):
    eligible = observation["eligible"]
    margins, errors = observation["margin"], observation["logit_error"]
    passed = margins > 2 * limits[None]
    if seeded:
        passed[:, 0] = True
    allowed = passed.cumprod(dim=-1).bool()
    accepted = allowed & eligible
    covered_target = eligible if shortlist is None else eligible & torch.isin(observation["teacher"], shortlist)
    comparable = None
    if full is not None:
        comparable = eligible & full["eligible"] & observation["predicted_ids"].eq(full["predicted_ids"])
    rows = []
    for step in range(margins.shape[1]):
        matched = observation["matched_prefix"][:, step]
        same = observation["matches"][:, step]
        valid = eligible[:, step] & torch.isfinite(errors[:, step])
        threshold = limits[step]
        rows.append({
            "horizon": step + 1,
            "seeds": len(same),
            "predicted": not (seeded and step == 0),
            "matched_prefix": int(matched.sum()),
            "exact_reference_prefix": int((matched & same).sum()),
            "relative_hidden_median_all": _median(observation["relative_hidden"][:, step]),
            "relative_hidden_median_matched": _median(observation["relative_hidden"][matched, step]),
            "relative_latent_median_all": _median(observation["relative_latent"][:, step]),
            "relative_latent_median_matched": _median(observation["relative_latent"][matched, step]),
            "eligible_error_samples": int(valid.sum()),
            "target_id_present": int(covered_target[:, step].sum()),
            "same_as_full_head_with_shared_prefix": int(comparable[:, step].sum()) if comparable is not None else None,
            "median_full_logit_error": _median(errors[:, step]),
            "median_predicted_margin": _median(margins[eligible[:, step], step]),
            "p90_predicted_margin": _quantile(margins[eligible[:, step], step], 0.9),
            "error_threshold": float(threshold) if torch.isfinite(threshold) else None,
            "covered_with_finite_threshold": (
                int((valid & (errors[:, step] <= threshold)).sum()) if torch.isfinite(threshold) else None
            ),
            "matches_fp32_target_greedy": int(
                (valid & observation["fp32_head_ids"][:, step].eq(observation["teacher"][:, step])).sum()
            ),
            "approved_at_matched_prefix": int(accepted[:, step].sum()),
            "approved_correct": int((accepted[:, step] & same).sum()),
            "approved_incorrect": int((accepted[:, step] & ~same).sum()),
        })
    return rows


def diagnose(rom, states, weight, bias, *, horizon=8, max_anchors=64, min_samples=16,
             quantile=0.9, seed=128, vocabulary_chunk=4096, shortlist_sizes=()):
    selected = {
        "certificate": _anchors(states, 1, horizon, max_anchors, seed),
        "heldout": _anchors(states, 2, horizon, max_anchors, seed + 1),
    }
    args = dict(native_weight=weight, native_bias=bias, vocabulary_chunk=vocabulary_chunk)
    thresholds = []
    report = {
        "calibration_quantile": quantile,
        "minimum_samples": min_samples,
        "horizon": horizon,
        "max_anchors": max_anchors,
        "seed": seed,
        "logit_reference": "FP32 projection of frozen target weights and recorded teacher hidden state",
        "token_reference": "recorded target greedy IDs",
        "coverage_scope": "empirical, conditional on a matched input prefix at the measured horizon",
        "off_policy_error_scope": "trajectory distance to the stored teacher path after differing tokens",
        "sample_counts": {
            name: {"anchors": len(value), "sequences": int(states["seq"][value].unique().numel())}
            for name, value in selected.items()
        },
        "variants": {},
        "shortlists": {},
    }
    for seeded, label in ((False, "autonomous"), (True, "exact_first")):
        certificate = observe_rollout(rom, states, selected["certificate"], horizon, seeded=seeded, **args)
        limits = fit_thresholds(certificate, quantile, min_samples)
        heldout = observe_rollout(rom, states, selected["heldout"], horizon, seeded=seeded, **args)
        thresholds.append(limits)
        report["variants"][label] = {
            "certificate": _table(certificate, limits, seeded),
            "heldout": _table(heldout, limits, seeded),
        }
        for size in shortlist_sizes:
            shortlist = rom.shortlist_ids(size=size)
            rollout = observe_rollout(
                rom, states, selected["heldout"], horizon, seeded=seeded, shortlist=shortlist, **args
            )
            comparison = report["shortlists"].setdefault(
                str(size), {"actual_size": len(shortlist), "source": rom.config["shortlist_source"], "variants": {}}
            )
            comparison["variants"][label] = _table(
                rollout, torch.full_like(limits, torch.inf), seeded, shortlist=shortlist, full=heldout
            )
    rom.error_thresholds = torch.stack(thresholds)
    rom.config["calibration"] = {
        "quantile": quantile, "min_samples": min_samples, "horizon": horizon,
        "seed": seed, "max_anchors": max_anchors, "dtype": "float32",
    }
    return report


def _write_table(report, destination):
    rows = [
        {"head": "full", "seed_mode": mode, "split": split, **row}
        for mode, splits in report["variants"].items()
        for split, observations in splits.items()
        for row in observations
    ]
    rows.extend(
        {"head": f"shortlist_{size}", "seed_mode": mode, "split": "heldout", **row}
        for size, shortlist in report["shortlists"].items()
        for mode, observations in shortlist["variants"].items()
        for row in observations
    )
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot(report, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for mode, label in (("autonomous", "Autonomous"), ("exact_first", "Exact first token")):
        rows = report["variants"][mode]["heldout"]
        steps = [row["horizon"] for row in rows]
        axes[0].plot(steps, [row["relative_hidden_median_all"] for row in rows], marker="o", label=label)
        thresholds = [None if row["error_threshold"] is None else 2 * row["error_threshold"] for row in rows]
        margin_curve, = axes[1].plot(steps, [row["p90_predicted_margin"] for row in rows], marker="o", label=label)
        axes[1].plot(steps, thresholds, linestyle="--", color=margin_curve.get_color())
        correct_curve, = axes[2].plot(steps, [row["approved_correct"] for row in rows], marker="o", label=label)
        axes[2].plot(steps, [row["approved_incorrect"] for row in rows], linestyle=":", color=correct_curve.get_color())
    axes[0].set(ylabel="Median relative hidden error", title="Free rollout")
    axes[1].set(ylabel="Logit margin", title="Observed p90 and gate (dashed)")
    axes[2].set(ylabel="Held-out approvals", title="Correct and incorrect (dotted)")
    for axis in axes:
        axis.set_xlabel("Prediction horizon")
        axis.legend(frameon=False)
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON path with a CSV table beside it")
    parser.add_argument("--calibrated", type=Path, help="Save ROM with the fitted thresholds")
    parser.add_argument("--plot", action="store_true", help="Write a PNG beside the JSON result")
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--max-anchors", type=int, default=64)
    parser.add_argument("--min-samples", type=int, default=16)
    parser.add_argument("--min-rows", type=int, default=12000)
    parser.add_argument("--quantile", type=float, default=0.9)
    parser.add_argument("--vocab-chunk", type=int, default=4096)
    parser.add_argument("--shortlist-size", type=int, action="append", help="Compare this fit-only shortlist on held-out")
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--seed", type=int, default=128)
    args = parser.parse_args()
    if min(args.horizon, args.max_anchors, args.min_samples, args.min_rows, args.vocab_chunk) < 1:
        parser.error("horizon, anchor count, sample count, and sizes must be positive")
    if not 0 < args.quantile <= 1:
        parser.error("quantile must be in (0, 1]")
    sizes = args.shortlist_size if args.shortlist_size is not None else (1024, 4096)
    if any(size < 2 for size in sizes):
        parser.error("shortlists need at least two token IDs")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    states = load_states(args.states, min_rows=args.min_rows)
    _, weight, bias = load_frozen_head(args.model)
    rom = ROMSpec.load(args.rom)
    report = diagnose(
        rom, states, weight, bias, horizon=args.horizon, max_anchors=args.max_anchors,
        min_samples=args.min_samples, quantile=args.quantile, seed=args.seed, vocabulary_chunk=args.vocab_chunk,
        shortlist_sizes=sizes,
    )
    report["rom"] = {key: value for key, value in rom.config.items() if key != "shortlist_ids"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    _write_table(report, args.output.with_suffix(".csv"))
    if args.calibrated:
        rom.save(args.calibrated)
    if args.plot:
        _plot(report, args.output.with_suffix(".png"))
    print(json.dumps({
        name: {
            "approved_correct": sum(row["approved_correct"] for row in variant["heldout"]),
            "approved_incorrect": sum(row["approved_incorrect"] for row in variant["heldout"]),
        }
        for name, variant in report["variants"].items()
    }), flush=True)


if __name__ == "__main__":
    main()
