"""Calibrate simultaneous certificates that keep a small candidate set."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.fit_rom import load_frozen_head, load_states
from benchmarks.paired_rom import file_digest, save_json
from benchmarks.state_certificate import problem_anchors, problem_metadata, write_csv
from src.certificate import StateCertificate, calibration_order_statistic, features, fit_log_scale, rom_signature
from src.rom import ROMSpec


CAPS = (1, 2, 4)


def gaps(target, head, bias, shortlist_top, chunk):
    """Compare the ROM winner with the best full-vocabulary competitor outside each cap."""
    k = max(CAPS) + 1
    best = target.new_full((len(target), k), -torch.inf)
    best_ids = shortlist_top.new_zeros(best.shape)
    winner = shortlist_top[:, 0]
    winner_logit = target.new_full((len(target),), -torch.inf)
    rows = torch.arange(len(target))
    for start in range(0, len(head), chunk):
        stop = min(start + chunk, len(head))
        values = F.linear(target, head[start:stop].float(), None if bias is None else bias[start:stop].float())
        present = (winner >= start) & (winner < stop)
        winner_logit[present] = values[rows[present], winner[present] - start]
        new, ids = values.topk(min(k, stop - start), dim=1)
        pool = torch.cat((best, new), dim=1)
        pool_ids = torch.cat((best_ids, ids + start), dim=1)
        best, selection = pool.topk(k, dim=1)
        best_ids = pool_ids.gather(1, selection)
    boundary = []
    for count in CAPS:
        outside = ~best_ids.unsqueeze(-1).eq(shortlist_top[:, None, :count]).any(-1)
        boundary.append(winner_logit - best.masked_fill(~outside, -torch.inf).amax(1))
    return torch.stack(boundary, dim=-1)


@torch.inference_mode()
def observe(rom, bank, anchors, head, bias, shortlist, depth, chunk):
    position = anchors[:, None] + torch.arange(depth + 1)
    final = bank["final"][position]
    teacher = bank["greedy"][position]
    tokens = bank["token"][position]
    state = rom.initial_state(final[:, 0])
    live = torch.ones(len(position), dtype=torch.bool)
    weight, offset = rom._head(shortlist)
    result = []
    for step in range(1, depth + 1):
        live = live & tokens[:, step].eq(teacher[:, step - 1])
        state = rom.advance(state, tokens[:, step])
        top, chosen = F.linear(state.z, weight, offset).topk(max(CAPS) + 1, dim=1)
        proposal = shortlist[chosen]
        reference = top.new_full((len(position), len(CAPS)), torch.nan)
        reference[live] = gaps(final[live, step].float(), head, bias, proposal[live], chunk)
        pairs = torch.stack([top[:, [0, c]] for c in CAPS], dim=1)
        margin = pairs[..., 0] - pairs[..., 1]
        error = (margin - reference).clamp_min(0) * 0.5
        correct = torch.stack([proposal[:, :c].eq(teacher[:, step, None]).any(-1) for c in CAPS], dim=-1)
        latent = state.z[:, None].expand(-1, len(CAPS), -1)
        result.append((latent, pairs, margin, error, live, correct))
    names = ("z", "pairs", "margin", "error", "matched", "correct")
    return {name: torch.stack(values, dim=1) for name, values in zip(names, zip(*result))}


def calibrate(rom, fit, calibration, depth, alpha):
    steps = torch.arange(1, depth + 1)
    certificates, scores = [], []
    for i, count in enumerate(CAPS):
        observables = features(fit["z"][:, :, i], fit["pairs"][:, :, i], steps)
        error = fit["error"][:, :, i]
        available = fit["matched"] & error.isfinite()
        supported = available.sum(0) >= 8
        valid = available & supported
        coefficients = fit_log_scale(observables[valid], error[valid].clamp_min(0.25))
        certificate = StateCertificate(
            *coefficients, torch.cat((supported.new_zeros(1), supported)), 1.0,
            {"rom": rom_signature(rom), "possible_winner_count": count},
        )
        obs = features(calibration["z"][:, :, i], calibration["pairs"][:, :, i], steps)
        ratio = calibration["error"][:, :, i].double() / certificate.scale(obs).double()
        active = calibration["matched"] & supported
        ratio = torch.where(ratio.isfinite(), ratio, torch.inf)
        scores.append(torch.where(active, ratio, 0.0).amax(1))
        certificates.append(certificate)
    joint = torch.stack(scores).amax(0)
    multiplier, order = calibration_order_statistic(joint, alpha)
    for certificate in certificates:
        certificate.multiplier = multiplier
    return certificates, order


def evaluate(part, certs, depth, name):
    steps = torch.arange(1, depth + 1)
    bounds = torch.stack([cert.predict(part["z"][:, :, i], part["pairs"][:, :, i], steps)
                         for i, cert in enumerate(certs)], dim=-1)
    valid = part["matched"][..., None] & bounds.isfinite()
    errors = part["error"]
    covered = (~valid | (errors <= bounds)).flatten(1).all(-1)
    limits = valid & (part["margin"] > 2 * bounds)
    dropped = limits & ~part["correct"]
    rows = [
        dict(split=name, cap=c, positions=int(valid[..., i].sum()), certified=int(limits[..., i].sum()),
             disagree_with_recorded_bf16=int(dropped[..., i].sum()))
        for i, c in enumerate(CAPS)
    ]
    return {
        "problems": len(covered), "jointly_covered_problems": int(covered.sum()),
        "any_cap": int(limits.any(-1).sum()), "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom", type=Path, default=Path("artifacts/qwen-scaled.pt"))
    p.add_argument("--states", type=Path, default=Path("artifacts/qwen-states.pt"))
    p.add_argument("--model", type=Path, default=Path("models/Qwen3-8B"))
    p.add_argument("--output", type=Path, default=Path("results/paper_artifacts/candidate_set_certificate"))
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--alpha", type=float, default=.1)
    args = p.parse_args()
    torch.set_num_threads(4)
    bank = load_states(args.states)
    rom = ROMSpec.load(args.rom, dtype=torch.float32)
    if Path(rom.config["target_model"]).resolve() != args.model.resolve():
        raise ValueError("ROM and target head refer to different checkpoints")
    shortlist = rom.shortlist_ids(size=8192)
    _, head, bias = load_frozen_head(args.model)
    metadata = problem_metadata(bank, args.states.with_suffix(".json"))
    splits = ("fit", "calibration", "heldout")
    anchors = [problem_anchors(bank, metadata, split, args.depth + 1, 1771 + split)[1] for split in range(len(splits))]
    observed = [observe(rom, bank, root, head, bias, shortlist, args.depth, 4096) for root in anchors]
    certs, order = calibrate(rom, observed[0], observed[1], args.depth, args.alpha)
    report = {name: evaluate(part, certs, args.depth, name) for name, part in zip(splits, observed)}
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"depth": args.depth, "alpha": args.alpha, "caps": CAPS, "rom": str(args.rom),
               "rom_sha256": file_digest(args.rom), "calibration_order": order, "multiplier": certs[0].multiplier,
               "results": report, "scale_kind": "Half erosion of draft margin to the best full-vocabulary token outside the cap"}
    save_json(args.output / "rank_set_summary.json", summary)
    write_csv(args.output / "rank_set_coverage.csv", [row for part in report.values() for row in part["rows"]])
    print(summary, flush=True)


if __name__ == "__main__":
    main()
