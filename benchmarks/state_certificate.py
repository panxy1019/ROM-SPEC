"""Whole-problem calibration and held-out diagnostics for prospective ROM gating."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.fit_rom import load_frozen_head, load_states
from src.certificate import StateCertificate, calibration_order_statistic, features, fit_log_scale, rom_signature
from src.rom import ROMSpec


TARGETS = {
    "qwen": ("Qwen3-8B", "Qwen3-8B"),
    "llama": ("Meta-Llama-3.1-8B-Instruct", "Llama-3.1-8B"),
    "q14": ("Qwen3-14B", "Qwen3-14B"),
}
RATIO_BINS = (
    (0, 0.5, "[0, 0.5)"), (0.5, 1, "[0.5, 1)"), (1, 2, "[1, 2)"),
    (2, 4, "[2, 4)"), (4, 8, "[4, 8)"), (8, float("inf"), "8+"),
)


def problem_metadata(states, path):
    rows = json.loads(path.read_text())
    sequence = states["seq"].long()
    ids, lens = sequence.unique_consecutive(return_counts=True)
    starts = torch.cat((lens.new_zeros(1), lens.cumsum(0)[:-1]))
    recorded = {int(row["seq"]): row for row in rows}
    if len(recorded) != len(rows) or set(recorded) != set(ids.tolist()):
        raise ValueError("problem manifest must describe every sequence once")
    problem_splits = {}
    for seq_id, length, split in zip(ids.tolist(), lens.tolist(), states["split"][starts].tolist()):
        record = recorded[seq_id]
        key = record["key"]
        if record["n"] != length or record["split"] != split:
            raise ValueError(f"problem manifest disagrees with rows for {key}")
        if problem_splits.setdefault(key, split) != split:
            raise ValueError(f"problem {key} appears in multiple splits")
    return recorded


def problem_anchors(states, metadata, split, horizon, seed):
    seq = states["seq"]
    if len(seq) < horizon or horizon < 2:
        raise ValueError("a problem anchor needs at least two trajectory positions")
    starts = torch.arange(len(seq) - horizon + 1)
    mask = states["split"][starts].eq(split) & seq[starts].eq(seq[starts + horizon - 1])
    # The exact first token is known at deployment. Keep the reference row
    # that actually consumed it, and check subsequent alignment during replay.
    mask &= states["token"][starts + 1].eq(states["greedy"][starts])
    starts = starts[mask]
    order = torch.randperm(len(starts), generator=torch.Generator().manual_seed(seed))
    seq_at = seq.tolist()
    by_problem = {}
    for index in starts[order].tolist():
        row = metadata[seq_at[index]]
        if row["generated"]:
            by_problem.setdefault(row["key"], index)
    keys = sorted(by_problem)
    if not keys:
        raise ValueError(f"split {split} has no eligible generated problems")
    return keys, torch.tensor([by_problem[key] for key in keys], dtype=torch.long)


def _reference_error(predicted, target, target_head, target_bias, chunk,
                     candidate=None, draft_margin=None):
    # Compare the actual full-vocabulary logits used for proposal selection
    # against a frozen FP32 target projection with bounded temporary storage.
    maximum = torch.zeros(len(target))
    best_score = torch.full((len(target),), -torch.inf)
    best_id = torch.zeros(len(target), dtype=torch.long)
    if candidate is not None:
        runner = best_score.clone()
        actual = best_score.clone()
        rows = torch.arange(len(target))
    for start in range(0, len(target_head), chunk):
        stop = min(start + chunk, len(target_head))
        bias = None if target_bias is None else target_bias[start:stop].float()
        native = F.linear(target, target_head[start:stop].float(), bias)
        if predicted is not None:
            maximum = torch.maximum(maximum, (native - predicted[:, start:stop]).abs().amax(dim=-1))
        values, indices = native.max(dim=-1)
        best_id = torch.where(values > best_score, indices + start, best_id)
        best_score = torch.maximum(values, best_score)
        if candidate is not None:
            present = candidate.ge(start) & candidate.lt(stop)
            local = candidate[present] - start
            actual[present] = native[rows[present], local]
            native[rows[present], local] = -torch.inf
            runner = torch.maximum(runner, native.amax(dim=-1))
    if candidate is not None:
        return (draft_margin + runner - actual).clamp_min(0) * 0.5, best_id
    return maximum, best_id


@torch.no_grad()
def observe(rom, states, anchors, horizon, target_head, target_bias, chunk, oracle=False, error_kind="linf"):
    indices = anchors[:, None] + torch.arange(horizon)
    teacher = states["greedy"][indices].long()
    final = states["final"]
    middle = states.get("middle") if rom.requires_middle else None
    state = rom.initial_state(final[anchors], None if middle is None else middle[anchors])
    rows = len(anchors)
    score_rows = torch.full((rows, horizon, 2), torch.nan)
    matches = torch.ones((rows, horizon), dtype=torch.bool)
    eligible = torch.zeros_like(matches)
    live = states["token"][indices[:, 1]].eq(teacher[:, 0])
    latent = [state.z]
    predicted, truth, candidates, gaps = [], [], [], []
    state = rom.advance(state, teacher[:, 0])

    for step in range(1, horizon):
        latent.append(state.z)
        logits = rom.logits(state)
        score_rows[:, step], ids = logits.topk(2, dim=-1)
        token = ids[:, 0]
        matches[:, step] = token.eq(teacher[:, step])
        eligible[:, step] = live
        if live.any():
            predicted.append(logits[live])
            truth.append(final[indices[live, step]].float())
            candidates.append(token[live])
            gaps.append(score_rows[live, step, 0] - score_rows[live, step, 1])
        if step + 1 < horizon:
            live = live & matches[:, step] & states["token"][indices[:, step + 1]].eq(token)
        state = rom.advance(state, token)

    z = torch.stack(latent, dim=1)
    margins = score_rows[..., 0] - score_rows[..., 1]
    errors = torch.full_like(margins, torch.nan)
    fp32_ids = torch.full_like(teacher, -1)
    if predicted:
        errors.mT[eligible.mT], fp32_ids.mT[eligible.mT] = _reference_error(
            torch.cat(predicted), torch.cat(truth), target_head, target_bias, chunk,
            candidate=torch.cat(candidates) if error_kind == "gap-erosion" else None,
            draft_margin=torch.cat(gaps) if error_kind == "gap-erosion" else None,
        )
    oracle_match = None
    if oracle:
        exact_z = rom.encode(final[indices], None if middle is None else middle[indices])
        oracle_ids = torch.cat([
            rom.logits(item).argmax(dim=-1) for item in exact_z.flatten(0, 1).split(48)
        ]).reshape(teacher.shape)
        oracle_match = oracle_ids.eq(teacher)

    return {
        "latent": z, "scores": score_rows, "margin": margins,
        "features": features(z, score_rows, torch.arange(horizon)),
        "error": errors, "matched": eligible, "agrees": matches,
        "fp32_teacher_agrees": fp32_ids.eq(teacher), "oracle": oracle_match,
    }

def problem_scores(observation, scales, supported):
    eligible = observation["matched"] & supported
    errors = observation["error"].double()
    normalized = errors / scales.double()
    normalized = torch.where(torch.isfinite(normalized) & normalized.ge(0), normalized, torch.inf)
    return torch.where(eligible, normalized, 0).amax(dim=1)


def number(value):
    return float(value) if torch.isfinite(torch.as_tensor(value, dtype=torch.float64)) else None


def percentile(vector, probability):
    vector = vector[torch.isfinite(vector)]
    return float(vector.quantile(probability)) if len(vector) else None


def bin_interval(mask, matches, resample):
    denominator = mask.sum(dim=1)
    if denominator.count_nonzero() < 2:
        return None, None
    numerator = (matches & mask).sum(dim=1)
    totals = denominator[resample].sum(dim=1)
    usable = totals.gt(0)
    fractions = numerator[resample].sum(dim=1)[usable] / totals[usable]
    return percentile(fractions, 0.025), percentile(fractions, 0.975)


def tables(tag, fit, cal, held, cert, bootstrap_seed):
    h = held["matched"].shape[1]
    eps = cert.predict(held["latent"], held["scores"], torch.arange(h))
    margin, error = held["margin"], held["error"]
    mask, matches = held["matched"], held["agrees"]
    finite_eps = torch.isfinite(eps)
    valid = mask & finite_eps
    covered = valid & torch.isfinite(error) & error.le(eps)
    passes = margin > 2 * eps
    passes[:, 0] = True
    position_gate = mask & passes
    policy_gate = position_gate & passes.cumprod(dim=1).bool()
    groups = len(mask)
    resample = torch.randint(groups, (4000, groups), generator=torch.Generator().manual_seed(bootstrap_seed))

    ratio = eps / margin
    bins = [
        (name, lower, upper, mask & finite_eps & margin.gt(0) & ratio.ge(lower) & (ratio.lt(upper) if upper < float("inf") else True))
        for lower, upper, name in RATIO_BINS
    ]
    bins.extend((
        ("Tie", None, None, valid & ~margin.gt(0)),
        ("Unestimable", None, None, mask & ~finite_eps),
    ))
    assert sum(int(selected.sum()) for _, _, _, selected in bins) == int(mask.sum())
    bin_rows = []
    for name, lo, hi, selected in bins:
        count = int(selected.sum())
        low, high = bin_interval(selected, matches, resample)
        bin_rows.append(dict(
            model=tag, ratio_bin=name, ratio_min=lo, ratio_max="inf" if hi == float("inf") else hi,
            positions=count, problems=int(selected.any(dim=1).sum()),
            accepted_by_recorded_teacher=int((selected & matches).sum()),
            agreement_rate=int((selected & matches).sum()) / count if count else None,
            cluster_bootstrap_ci95_low=low, cluster_bootstrap_ci95_high=high,
            position_gate_pass=int((selected & position_gate).sum()),
            reachable_gate_pass=int((selected & policy_gate).sum()),
            reachable_gate_correct=int((selected & policy_gate & matches).sum()),
            reachable_gate_incorrect=int((selected & policy_gate & ~matches).sum()),
        ))

    horizon_rows = []
    for k in range(h):
        eligible = mask[:, k]
        n = int(eligible.sum())
        valid_errors = eligible & torch.isfinite(error[:, k])
        predicted = valid[:, k]
        horizon_rows.append(dict(
            model=tag, horizon=k + 1, exact_anchor=(k == 0),
            fit_matched_problems=int(fit["matched"][:, k].sum()),
            calibration_matched_problems=int(cal["matched"][:, k].sum()),
            heldout_matched_problems=n, heldout_error_observations=int(valid_errors.sum()),
            finite_estimates=int(predicted.sum()), unestimable=int(n - predicted.sum()),
            realized_linf_median=percentile(error[valid_errors, k], 0.5),
            realized_linf_p90=percentile(error[valid_errors, k], 0.9),
            predicted_epsilon_median=percentile(eps[predicted, k], 0.5),
            predicted_epsilon_p90=percentile(eps[predicted, k], 0.9),
            covered_finite=int(covered[:, k].sum()),
            teacher_fp32_agreement=int((held["fp32_teacher_agrees"][:, k] & valid_errors).sum()),
            dynamic_top1_matched=int((matches[:, k] & eligible).sum()),
            projection_oracle_top1_matched=int((held["oracle"][:, k] & eligible).sum()),
            projection_oracle_top1_all=int(held["oracle"][:, k].sum()), projection_oracle_all_n=groups,
            position_gate_pass=int(position_gate[:, k].sum()),
            reachable_gate_pass=int(policy_gate[:, k].sum()),
            reachable_gate_correct=int((policy_gate[:, k] & matches[:, k]).sum()),
            reachable_gate_incorrect=int((policy_gate[:, k] & ~matches[:, k]).sum()),
            status=(
                "exact anchor" if k == 0 else "no matched held-out rows" if not n else
                "finite estimates available" if predicted.any() else "unestimable"
            ),
        ))

    problems_with_estimate = valid.any(dim=1)
    covered_problems = ((~valid) | covered).all(dim=1) & problems_with_estimate
    oracle_count = int(held["oracle"].sum())
    oracle_matched = int((held["oracle"] & mask).sum())
    overall = dict(
        heldout_problems=groups, finite_heldout_problems=int(problems_with_estimate.sum()),
        finite_covered_problems=int(covered_problems.sum()),
        matched_positions=int(mask.sum()), finite_positions=int(valid.sum()),
        covered_finite_positions=int(covered.sum()),
        recorded_teacher_greedy_matches=int((matches & mask).sum()),
        gate_approved=int(policy_gate.sum()), gate_incorrect=int((policy_gate & ~matches).sum()),
        projection_oracle_all_top1=oracle_count, projection_oracle_all_n=held["oracle"].numel(),
        projection_oracle_matched_top1=oracle_matched,
    )
    return bin_rows, horizon_rows, overall


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_target(tag, args):
    target, _ = TARGETS[tag]
    state_path = args.artifacts / f"{tag}-states.pt"
    rom_path = args.rom or args.artifacts / f"{tag}-ridge.pt"
    states = load_states(state_path)
    problems = problem_metadata(states, state_path.with_suffix(".json"))
    rom = ROMSpec.load(rom_path)
    if args.rom is None and (rom.rank, rom.config["basis_mode"], rom.config["dynamics"]) != (128, "final", "ridge"):
        raise ValueError("use the prespecified rank-128 final ridge checkpoint")
    _, target_head, target_bias = load_frozen_head(args.models / target)
    groups, starts = zip(*[
        problem_anchors(states, problems, split, args.horizon, args.seed + split) for split in range(3)
    ])
    if any(set(groups[a]) & set(groups[b]) for a, b in ((0, 1), (0, 2), (1, 2))):
        raise RuntimeError("overlapping problem IDs between splits")
    params = (args.horizon, target_head, target_bias, args.vocab_chunk)
    observe_options = dict(error_kind=args.error_kind)
    fit = observe(rom, states, starts[0], *params, **observe_options)
    usable = fit["matched"] & torch.isfinite(fit["error"]) & torch.isfinite(fit["features"]).all(dim=-1)
    supported = usable.sum(dim=0) >= args.min_fit_problems
    x_fit = usable & supported
    mean, deviation, coefficient, intercept = fit_log_scale(
        fit["features"][x_fit if x_fit.any() else usable], fit["error"][x_fit if x_fit.any() else usable]
    )
    meta = {
        "rom": rom_signature(rom), "rom_archive": str(rom_path), "rom_sha256": _sha256(rom_path),
        "dtype": "float32", "exact_first": True, "horizon": args.horizon, "alpha": args.alpha,
        "error_kind": args.error_kind,
        "anchor_seed": args.seed, "fit_min_problems_per_horizon": args.min_fit_problems,
        "anchor_protocol": "one generated window per problem with sufficient rows and its known first token aligned",
        "feature_order": ["log depth", "log margin", "log latent RMS", "asinh top logit", "depth-margin interaction"],
        "fit_problems": groups[0], "calibration_problems": groups[1],
    }
    cert = StateCertificate(mean, deviation, coefficient, intercept, supported, 1.0, meta)
    cal = observe(rom, states, starts[1], *params, **observe_options)
    scores = problem_scores(cal, cert.scale(cal["features"]), supported)
    cert.multiplier, order = calibration_order_statistic(scores, args.alpha)
    cert.metadata.update(calibration_order=order, calibration_problem_count=len(scores))
    suffix = "" if args.error_kind == "linf" else f"-{args.error_kind}"
    artifact = args.artifacts / f"{rom_path.stem}-state-cert{suffix}.pt"
    cert.save(artifact)

    held = observe(rom, states, starts[2], *params, oracle=True, **observe_options)
    bins, horizons, metrics = tables(tag, fit, cal, held, cert, bootstrap_seed=args.seed + 4)
    report = dict(
        artifact=str(artifact), calibration_order=order, error_multiplier=number(cert.multiplier),
        fit_problems=len(groups[0]), calibration_problems=len(groups[1]), supported_slots=supported.tolist(),
        **metrics,
    )
    return bins, horizons, report


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _share_style():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "axes.axisbelow": True,
    })
    return plt


def _save_figure(plt, figure, output, name):
    for extension in ("svg", "png"):
        figure.savefig(output / f"{name}.{extension}", dpi=200, bbox_inches="tight")
    plt.close(figure)


def figures(output, bins, horizons, tags, error_kind="linf"):
    plt = _share_style()
    names = [TARGETS[tag][1] for tag in tags]
    color, second, third = "#197797", "#a44a1a", "#667288"
    fig, axes = plt.subplots(1, len(tags), figsize=(4.25 * len(tags), 3.25), layout="constrained", squeeze=False)
    for ax, tag, title in zip(axes[0], tags, names):
        entries = [row for row in bins if row["model"] == tag]
        ax.axvspan(-0.5, 0.5, color="#e8f0f5")
        for i, row in enumerate(entries):
            probability = row["agreement_rate"]
            left, right = row["cluster_bootstrap_ci95_low"], row["cluster_bootstrap_ci95_high"]
            if probability is None:
                continue
            if left is not None:
                ax.vlines(i, left, right, color=color, linewidth=1.35)
            ax.scatter(i, probability, color=color, s=22, zorder=3)
        ax.set(ylim=(-0.04, 1.04), xlim=(-0.5, len(entries) - 0.5), title=title,
               xlabel="Predicted ε/γ bin and positions/problems")
        ax.set_xticks(range(len(entries)), [
            f"{row['ratio_bin']}\n{row['positions']}/{row['problems']}" for row in entries
        ], fontsize=7)
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Recorded teacher agreement")
    _save_figure(plt, fig, output, "certificate_acceptance")

    fig, axes = plt.subplots(1, len(tags), figsize=(4.25 * len(tags), 3.25), layout="constrained", squeeze=False)
    for ax, tag, title in zip(axes[0], tags, names):
        entries = [row for row in horizons if row["model"] == tag]
        steps = [row["horizon"] for row in entries]
        ax.plot(steps, [row["realized_linf_median"] for row in entries],
                marker="o", color=color, label="Realized median")
        ax.plot(steps, [row["predicted_epsilon_median"] for row in entries],
                marker="D", color=second, label="Predicted ε median")
        ax.set(xlabel="Horizon and matched/finite positions", ylabel="Half gap erosion" if error_kind == "gap-erosion" else "Full-logit L∞ error", title=title)
        ax.set_xticks(steps, [
            "1\nanchor" if row["exact_anchor"] else f"{row['horizon']}\n{row['heldout_matched_problems']}/{row['finite_estimates']}"
            for row in entries
        ], fontsize=7)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    _save_figure(plt, fig, output, "certificate_rollout_error")

    fig, axes = plt.subplots(1, len(tags), figsize=(4.25 * len(tags), 3.25), layout="constrained", squeeze=False)
    for ax, tag, title in zip(axes[0], tags, names):
        entries = [row for row in horizons if row["model"] == tag]
        steps = [row["horizon"] for row in entries]
        denom = "heldout_matched_problems"
        def rate(numerator, denominator):
            return [row[numerator] / row[denominator] if row[denominator] else None for row in entries]
        ax.plot(steps, rate("projection_oracle_top1_all", "projection_oracle_all_n"),
                linestyle=":", color=third, label="Projection oracle, all")
        ax.plot(steps, rate("projection_oracle_top1_matched", denom), marker="D",
                color=second, label="Projection oracle, matched")
        ax.plot(steps, rate("dynamic_top1_matched", denom), marker="o",
                color=color, label="ROM rollout, matched")
        ax.set(xlabel="Horizon and matched positions", ylim=(-0.04, 1.04), title=title)
        ax.set_xticks(steps, [
            "1\nanchor" if row["exact_anchor"] else f"{row['horizon']}\n{row[denom]}" for row in entries
        ], fontsize=7)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    axes[0, 0].set_ylabel("Recorded teacher top-1 agreement")
    _save_figure(plt, fig, output, "certificate_projection_oracle")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("results/paper_artifacts"))
    parser.add_argument("--targets", choices=TARGETS, nargs="+", default=list(TARGETS))
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--error-kind", choices=("linf", "gap-erosion"), default="linf")
    parser.add_argument("--rom", type=Path, help="Override the reference ROM for a single target")
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--min-fit-problems", type=int, default=8)
    parser.add_argument("--vocab-chunk", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1771)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.horizon < 2 or not 0 < args.alpha < 1 or min(args.min_fit_problems, args.vocab_chunk) < 1:
        parser.error("require horizon >= 2, positive sizes, and alpha in (0, 1)")
    if args.rom is not None and len(args.targets) != 1:
        parser.error("--rom requires a single --targets entry")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    bins, horizons, reports = [], [], {}
    for tag in dict.fromkeys(args.targets):
        print(f"Calibrating {tag} on CPU", flush=True)
        observations, trajectory, summary = run_target(tag, args)
        bins.extend(observations)
        horizons.extend(trajectory)
        reports[tag] = summary
        print(json.dumps(summary), flush=True)
    write_csv(args.output / "certificate_bins.csv", bins)
    write_csv(args.output / "certificate_horizons.csv", horizons)
    (args.output / "certificate_summary.json").write_text(json.dumps({
        "alpha": args.alpha, "max_horizon": args.horizon, "models": reports,
        "target_error": (
            "Half the positive loss of ROM top-one logit gap against the strongest target competitor"
            if args.error_kind == "gap-erosion" else "Linf against FP32 frozen target head on the recorded hidden row"
        ),
        "error_kind": args.error_kind,
        "target_acceptance": "recorded BF16 teacher greedy agreement at a matched prefix",
        "bootstrap": "95% percentile intervals by resampling held-out problem IDs. Requires two represented problems.",
    }, indent=2, allow_nan=False) + "\n")
    figures(args.output, bins, horizons, reports, error_kind=args.error_kind)


if __name__ == "__main__":
    main()
