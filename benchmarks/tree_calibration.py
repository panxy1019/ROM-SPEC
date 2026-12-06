"""Calibrate a fixed-head tree certificate on aligned target paths from disjoint problems."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.fit_rom import load_frozen_head, load_states
from benchmarks.paired_rom import file_digest, sha256
from benchmarks.state_certificate import (
    TARGETS, _reference_error, figures, problem_anchors, problem_metadata, problem_scores, tables, write_csv,
)
from src.certificate import (
    StateCertificate, calibration_order_statistic, features, fit_log_scale, rom_signature, routing_features,
)
from src.rom import ROMSpec


@torch.inference_mode()
def observe_path(rom, bank, anchors, short_ids, head, bias, horizon, chunk, oracle):
    """Score any correct-prefix beam lane, even if a prior top-one proposal would have differed."""
    path = anchors[:, None] + torch.arange(horizon)
    labels = bank["greedy"][path].long()
    consumed = bank["token"][path].long()
    final = bank["final"][path]
    weight, offset = rom._head(short_ids)
    latent = []
    score = torch.full((*path.shape, 2), torch.nan)
    error = torch.full(path.shape, torch.nan)
    match = torch.ones_like(path, dtype=torch.bool)
    mask = torch.zeros_like(match)
    fp32_match = torch.zeros_like(match)
    normalizer = torch.full(path.shape, torch.nan)
    outcome = torch.full(path.shape, 2, dtype=torch.long)
    middle = bank["middle"][path] if rom.requires_middle else None
    state = rom.initial_state(final[:, 0], None if middle is None else middle[:, 0])
    latent.append(state.z)
    live = torch.ones(len(path), dtype=torch.bool)
    for j in range(1, horizon):
        live = live & consumed[:, j].eq(labels[:, j - 1])
        state = rom.advance(state, consumed[:, j])
        latent.append(state.z)
        logits = F.linear(state.z, weight, offset)
        normalizer[:, j] = logits.logsumexp(dim=-1)
        score[:, j], index = logits.topk(2, dim=-1)
        pair = short_ids[index]
        candidate = pair[:, 0]
        outcome[:, j] = torch.where(candidate.eq(labels[:, j]), 0,
                                   torch.where(pair[:, 1].eq(labels[:, j]), 1, 2))
        match[:, j] = candidate.eq(labels[:, j])
        mask[:, j] = live
        if live.any():
            realized, actual = _reference_error(
                None, final[live, j].float(), head, bias, chunk,
                candidate=candidate[live], draft_margin=score[live, j, 0] - score[live, j, 1],
            )
            error[live, j] = realized
            fp32_match[live, j] = actual.eq(labels[live, j])
    projected = None
    if oracle:
        exact = rom.encode(final, middle)
        projected = short_ids[F.linear(exact, weight, offset).argmax(-1)].eq(labels)
    z = torch.stack(latent, dim=1)
    return {
        "latent": z, "features": features(z, score, torch.arange(horizon)), "scores": score,
        "margin": score[..., 0] - score[..., 1], "error": error,
        "matched": mask, "agrees": match, "fp32_teacher_agrees": fp32_match, "oracle": projected,
        "routing_features": routing_features(z, score, normalizer, torch.arange(horizon)),
        "routing_outcome": outcome,
    }


def fit_upper_tail(features, error):
    """Fit a regularized conditional upper quantile on the fit split."""
    center, spread, initial, intercept = fit_log_scale(features, error)
    valid = features.isfinite().all(-1) & error.isfinite()
    x = ((features[valid] - center) / spread).double()
    y = error[valid].double().log()
    w = initial.double().requires_grad_()
    c = intercept.double().requires_grad_()
    optimizer = torch.optim.LBFGS([w, c], max_iter=90, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad(set_to_none=True)
        residual = y - (x @ w + c)
        loss = (0.75 * residual + 0.06 * F.softplus(-residual / 0.06)).mean()
        loss = loss + 0.025 * w.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    return center, spread, w.detach().float(), c.detach().float()


def fit_routing(observed):
    valid = observed["matched"]
    predictors = observed["routing_features"][valid]
    classes = observed["routing_outcome"][valid]
    center = predictors.mean(0)
    scale = predictors.std(0, correction=0).clamp_min(0.05)
    inputs = (predictors - center) / scale
    model = torch.nn.Linear(inputs.shape[-1], 3)
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=80, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs), classes) + 0.02 * model.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    return {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "coefficients": model.weight.detach().T.tolist(),
        "bias": model.bias.detach().tolist(),
        "fit_class_counts": torch.bincount(classes, minlength=3).tolist(),
    }


def routing_evaluation(observed, certificate):
    valid = observed["matched"]
    inputs = observed["routing_features"][valid]
    true = observed["routing_outcome"][valid]
    center, scale, weight, bias = certificate.routing_parameters("cpu")
    probabilities = (((inputs - center) / scale) @ weight + bias).softmax(-1)
    actual = F.one_hot(true, 3)
    return {
        "count": len(true),
        "counts_by_rank": actual.sum(0).tolist(),
        "multiclass_brier": float((probabilities - actual).square().sum(1).mean()),
        "log_loss": float(F.nll_loss(probabilities.clamp_min(1e-9).log(), true)),
        "estimated_rank_frequencies": probabilities.mean(0).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom", type=Path, default=Path("artifacts/qwen-scaled.pt"))
    p.add_argument("--model", type=Path, default=Path("models/Qwen3-8B"))
    p.add_argument("--states", type=Path, default=Path("artifacts/qwen-states.pt"))
    p.add_argument("--output", type=Path, default=Path("results/paper_artifacts/tree_certificate"))
    p.add_argument("--archive", type=Path, default=Path("artifacts/qwen-scaled-tree-certificate.pt"))
    p.add_argument("--shortlist-size", type=int, default=8192)
    p.add_argument("--tag", choices=tuple(TARGETS), default="qwen")
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--alpha", type=float, default=.1)
    p.add_argument("--mode", choices=("multiplicative", "additive"), default="multiplicative")
    p.add_argument("--scale-fit", choices=("log-ridge", "upper-tail"), default="log-ridge")
    p.add_argument("--chunk", type=int, default=4096)
    args = p.parse_args()
    torch.manual_seed(1771)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    bank = load_states(args.states)
    metadata = problem_metadata(bank, args.states.with_suffix(".json"))
    rom = ROMSpec.load(args.rom, dtype=torch.float32)
    if rom.requires_history or Path(rom.config["target_model"]).resolve() != args.model.resolve():
        raise ValueError("certificate expects the specified frozen target and a Markov ROM")
    _, head, bias = load_frozen_head(args.model)
    short_ids = rom.shortlist_ids(size=args.shortlist_size)
    horizon = args.depth + 1
    group, anchors = zip(*(problem_anchors(bank, metadata, split, horizon, 1771 + split) for split in range(3)))
    assert not (set(group[0]) & set(group[1]) or set(group[0]) & set(group[2]) or set(group[1]) & set(group[2]))
    fit, calibration, held = [
        observe_path(rom, bank, anchor, short_ids, head, bias, horizon, args.chunk, oracle=split == 2)
        for split, anchor in enumerate(anchors)
    ]
    available = fit["matched"] & fit["error"].isfinite()
    supported = available.sum(0) >= 8
    useful = available & supported
    fit_scale = fit_upper_tail if args.scale_fit == "upper-tail" else fit_log_scale
    location, scale, coefficient, intercept = fit_scale(fit["features"][useful], fit["error"][useful].clamp_min(.25))
    config = {
        "rom": rom_signature(rom),
        "rom_sha256": file_digest(args.rom),
        "basis_archive": str(args.rom),
        "tree_certificate": True,
        "shortlist_size": len(short_ids),
        "shortlist_ids_sha256": sha256(json.dumps(short_ids.tolist(), separators=(",", ":")).encode()),
        "error_kind": "half_gap_erosion_from_shortlist_winner_to_full_fp32_target",
        "conformal_mode": args.mode,
        "rank_routing": fit_routing(fit),
        "alpha": args.alpha,
        "depth": args.depth,
        "anchor_seed": 1771,
        "fit_problem_ids": group[0],
        "calibration_problem_ids": group[1],
        "heldout_problem_ids": group[2],
    }
    if args.scale_fit != "log-ridge":
        config["scale_fit"] = args.scale_fit
    cert = StateCertificate(location, scale, coefficient, intercept, supported, 1.0, config)
    predicted_scale = cert.scale(calibration["features"])
    if args.mode == "additive":
        alignment = calibration["matched"] & supported
        residual = (calibration["error"] - predicted_scale).clamp_min(0)
        residual = torch.where(residual.isfinite(), residual, torch.inf)
        nonconformity = torch.where(alignment, residual, 0).double().amax(1)
    else:
        nonconformity = problem_scores(calibration, predicted_scale, supported)
    cert.multiplier, order = calibration_order_statistic(nonconformity, args.alpha)
    cert.save(args.archive)
    bins, horizons, summary = tables(args.tag, fit, calibration, held, cert, bootstrap_seed=1808)
    inputs = []
    for name, observed in (("fit", fit), ("calibration", calibration), ("heldout", held)):
        estimate = cert.predict(observed["latent"], observed["scores"], torch.arange(horizon))
        passed = (2 * estimate < observed["margin"]) & observed["matched"]
        inputs.append({
            "split": name,
            "positions": int(observed["matched"].sum()),
            "certified_on_aligned_path": int(passed.sum()),
            "certified_but_bf16_disagrees": int((passed & ~observed["agrees"]).sum()),
            "finite_positions": int((observed["matched"] & estimate.isfinite()).sum()),
        })
    write_csv(args.output / "tree_ratio_bins.csv", bins)
    write_csv(args.output / "tree_error_horizons.csv", horizons)
    report = {
        "configuration": cert.metadata,
        "archive": str(args.archive),
        "calibration_order": order,
        "conformal_adjustment": cert.multiplier,
        "problem_counts": dict(zip(("fit", "calibration", "heldout"), map(len, anchors))),
        "heldout": summary,
        "aligned_coverage": inputs,
        "rank_routing_calibration": routing_evaluation(calibration, cert),
        "rank_routing_heldout": routing_evaluation(held, cert),
    }
    (args.output / "tree_certificate_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    figures(args.output, bins, horizons, [args.tag], error_kind="gap-erosion")
    print(json.dumps({key: val for key, val in report.items() if key != "configuration"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
