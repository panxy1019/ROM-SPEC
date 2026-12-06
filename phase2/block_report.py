"""Recompute matched Block-ROM development effects from raw prompt rows."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from benchmarks.next_output_metric import resampling
from benchmarks.paired_rom import file_digest, project_output, save_json
from phase2.block_metrics import paired_results
from phase2.block_model import MINIMUM_FIT_SEEDS


def by_arm(group):
    arms = {}
    for record in group:
        arms.setdefault(record["arm"], {})[record["seed"]] = record
    return arms


def paired_prefix(arms, contender, reference, seed, prefix_limit=None):
    common = sorted(arms[contender].keys() & arms[reference].keys())
    first = arms[reference][common[0]]["shortlist"]["0"]["rows"]
    problems = [r["problem"] for r in first]
    domains = np.array([r["domain"] for r in first])
    bootstrap = resampling(domains, seed)
    deltas, bases = [], []
    for anchor in ("0", "12"):
        a, b = [], []
        for fit in common:
            one = arms[contender][fit]["shortlist"][anchor]["rows"]
            two = arms[reference][fit]["shortlist"][anchor]["rows"]
            if any([row["problem"] for row in panel] != problems for panel in (one, two)):
                raise ValueError("Prompt rows differ across models or anchors")
            a.append([r["prefix"] for r in one])
            b.append([r["prefix"] for r in two])
        trial, control = np.asarray(a), np.asarray(b)
        if prefix_limit is not None:
            trial, control = trial.clip(max=prefix_limit), control.clip(max=prefix_limit)
        deltas.append(trial - control)
        bases.append(control)
    positions = {}
    for label, diff, base in zip(
        ("0", "12", "paired_anchors"), (*deltas, np.mean(deltas, axis=0)),
        (*bases, np.mean(bases, axis=0)), strict=True,
    ):
        marginal = diff.mean(axis=0)
        estimates = marginal[bootstrap].mean(axis=1)
        positions[label] = dict(
            delta=float(marginal.mean()),
            percent_delta=None if base.mean() == 0 else float(100 * marginal.mean() / base.mean()),
            paired_ci95=np.quantile(estimates, (.025, .975)).tolist(),
            math_delta=float(marginal[domains == "math"].mean()),
            code_delta=float(marginal[domains == "code"].mean()),
            seeds=common,
        )
    return positions



def audit_score(metrics, horizon):
    guesses = np.asarray([r["proposal"] for r in metrics["rows"]])
    targets = np.asarray([r["target"] for r in metrics["rows"]])
    if guesses.shape != targets.shape or guesses.shape != (metrics["prompts"], horizon):
        raise ValueError("Recorded prompt rows have different proposal widths")
    hits = guesses == targets
    followed = np.cumprod(hits, axis=1)
    recorded_prefix = np.asarray([r["prefix"] for r in metrics["rows"]])
    np.testing.assert_array_equal(followed.sum(axis=1), recorded_prefix)
    np.testing.assert_allclose(hits.mean(axis=0), metrics["accuracy_by_horizon"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(followed.mean(axis=0), metrics["prefix_survival"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(recorded_prefix.mean(), metrics["mean_free_prefix"], rtol=0, atol=1e-7)
    return float(recorded_prefix.mean())


def prefix_sensitivity(arms, horizon, limit, seed):
    if limit >= horizon:
        return None
    clipped = {
        arm: {
            offset: float(np.mean([
                min(row["prefix"], limit) for fit in fits.values()
                for row in fit["shortlist"][offset]["rows"]
            ])) for offset in ("0", "12")
        } for arm, fits in arms.items()
    }
    contrasts = {}
    for arm in arms:
        if arm.startswith("B0"):
            continue
        warm = arm.endswith("-warm")
        controls = ("B0-warm" if warm else "B0", "B0-phase1", "B5-warm" if warm else "B5")
        for control in controls:
            if control != arm and control in arms and arms[arm].keys() & arms[control].keys():
                contrasts[f"{arm}_minus_{control}"] = paired_prefix(
                    arms, arm, control, seed, prefix_limit=limit
                )["paired_anchors"]
    return dict(
        scored_unknown_proposals=limit, trained_unknown_proposals=horizon,
        scope="Shortened archived proposals, with training and timing inherited from the parent horizon.",
        arm_mean=clipped, paired_contrasts=contrasts,
    )


def tied_fit_effect(path, reference):
    recorded = json.loads((path / "summary.json").read_text())["records"]
    reference_path = reference / "summary.json"
    prior = json.loads(reference_path.read_text())["records"]
    reference_digest = file_digest(reference_path)
    lookup = {(r["rank"], r["horizon"], r["arm"], r["seed"]): r for r in prior}
    replay = {}
    for fit in recorded:
        horizon = fit["horizon"]
        longer_horizon = fit.get("window_horizon", horizon)
        if longer_horizon <= horizon:
            continue
        paired = lookup[
            fit["rank"], longer_horizon, fit["arm"], fit["seed"]
        ]
        if fit["windows_order_sha256"] != paired["windows_order_sha256"]:
            raise ValueError("A horizon comparison must match the exact sample order")
        if fit["windows_order_sha256"] is not None and (fit["steps"], fit["batch"]) != (
            paired["steps"], paired["batch"]
        ):
            raise ValueError("A horizon comparison must match the number of exposures")
        for a in ("0", "12"):
            short, long = (r["shortlist"][a]["rows"] for r in (fit, paired))
            for one, two in zip(short, long, strict=True):
                if one["problem"] != two["problem"] or one["target"] != two["target"][:horizon]:
                    raise ValueError("A horizon comparison needs the same prompt and initial target tokens")
                if fit["arm"] == "B0-phase1" and one["proposal"] != two["proposal"][:horizon]:
                    raise ValueError("The frozen recurrent checkpoint changed its early proposals")
        key = fit["rank"], horizon, longer_horizon, fit["arm"]
        group = replay.setdefault(key, {"shorter": {}, "longer": {}})
        group["shorter"][fit["seed"]] = fit
        group["longer"][fit["seed"]] = paired

    return [
        dict(
            rank=rank, fitted_proposals=horizon, reference_fitted_proposals=longer_horizon, arm=arm,
            reference_summary_sha256=reference_digest,
            shorter_fit_minus_truncated_longer_fit=paired_prefix(
                group, "shorter", "longer", 74293 + 10 * rank + horizon, prefix_limit=horizon
            ),
        ) for (rank, horizon, longer_horizon, arm), group in replay.items()
    ]

def summarize(run_path, truncate=None):
    dest = run_path / "summary.json"
    summary = json.loads(dest.read_text())
    reconstructed = paired_results(summary["records"])
    if reconstructed != summary["paired"]:
        raise ValueError("Stored prompt-paired gate data differ from recomputed results")
    groups = {}
    for rec in summary["records"]:
        groups.setdefault((rec["rank"], rec["horizon"]), []).append(rec)
    result = []
    for (rank, horizon), rows in sorted(groups.items()):
        arms = by_arm(rows)
        abi = []
        for arm, seeds in arms.items():
            fits = list(seeds.values())
            average = np.array([
                [audit_score(r["shortlist"][a], horizon) for a in ("0", "12")]
                for r in fits
            ]).mean(axis=0)
            per_anchor = {}
            for anchor in ("0", "12"):
                metrics = [r["shortlist"][anchor] for r in fits]
                per_anchor[anchor] = {
                    k: np.mean([m[k] for m in metrics], axis=0).tolist()
                    for k in ("accuracy_by_horizon", "prefix_survival", "shortlist_coverage_by_horizon")
                }
                full = [r.get("full_vocabulary", {}).get(anchor) for r in fits]
                if all(full):
                    per_anchor[anchor]["full_head_mean_free_prefix"] = float(
                        np.mean([audit_score(r, horizon) for r in full])
                    )
            by_batch = {}
            for batch in fits[0].get("timing", {}):
                values = [r["timing"][batch] for r in fits]
                medians = [v["median_gpu_us"] for v in values]
                sample = values[0]["launches"]
                draft_us_per_issued_token = [
                    timing["median_gpu_us"] / (int(batch) * (1 + np.mean([
                        record["shortlist"][a]["mean_free_prefix"] for a in ("0", "12")
                    ]))) for timing, record in zip(values, fits, strict=True)
                ]
                by_batch[batch] = dict(
                    bf16_gpu_us=float(np.median(medians)),
                    draft_us_per_estimated_issued_token=float(np.median(draft_us_per_issued_token)),
                    stage_us={k: float(np.median([v["stage_us"][k] for v in values])) for k in values[0]["stage_us"]},
                    launch_profile_seed=fits[0]["seed"],
                    cuda_kernel_activities_per_round=sample["cuda_kernel_activities_per_round"],
                    cuda_launch_api_calls_per_round=sample["cuda_launch_api_calls_per_round"],
                )
            abi.append(dict(
                arm=arm, seeds=sorted(seeds),
                mean_prefix=float(average.mean()), anchor0=float(average[0]), anchor12=float(average[1]),
                gradient_params=fits[0]["gradient_parameters"], closure_params=fits[0]["closure_parameters"],
                learned_head_params=fits[0]["independent_vocabulary_head_parameters"],
                persistent_bytes=fits[0]["storage_bytes"]["inference_total_extra"],
                head_calls=fits[0]["logical_head_calls_per_round"],
                frozen_network_parameters=fits[0].get("frozen_network_parameters", 0),
                unique_train_draws=fits[0]["unique_window_draws"],
                fit_seconds=[r.get("fit_seconds") for r in fits],
                train_support=[dict(
                    seed=r["seed"], archived=r.get("archived_valid_draws_by_horizon"),
                    conditioned=r.get("self_conditioning_valid_draws_by_horizon"),
                    with_shortlist_labels=r.get("shortlist_ce_draws_by_horizon")
                ) for r in fits],
                timings=by_batch, anchors=per_anchor,
            ))
        ablations = {}
        pairs = (
            ("B1", "B1-token"), ("B1", "B5"), ("B1-token", "B5"), ("B2", "B1"), ("B3", "B1"), ("B4", "B1"),
            ("B1-warm", "B1-token-warm"), ("B1-warm", "B5-warm"), ("B1-token-warm", "B5-warm"), ("B1-warm", "B1"),
        )
        for a, b in pairs:
            if a in arms and b in arms and arms[a].keys() & arms[b].keys():
                ablations[f"{a}_minus_{b}"] = paired_prefix(arms, a, b, 18781 + 10 * rank + horizon)
        gate = [
            u for u in summary["paired"] if (u["rank"], u["proposals"], u["anchor"])
            == (rank, horizon, "paired_anchors")
        ]
        matches = {}
        for cell in gate:
            matches.setdefault(cell["arm"], []).append(cell)
        selected = [
            arm for arm, cells in matches.items()
            if ("B0-warm" if arm.endswith("-warm") else "B0") in {c["control"] for c in cells}
            and all(c["development_integration_screen"] for c in cells)
        ]
        qualified = [
            arm for arm in selected
            if len(set.intersection(*(set(cell["training_seeds"]) for cell in matches[arm]))) >= MINIMUM_FIT_SEEDS
        ]
        group = dict(rank=rank, proposals=horizon, arms=abi, ablations=ablations,
                     preliminary_screen_candidates=selected, allowed_online_candidates=qualified, gating=gate)
        if truncate is not None:
            group["truncated_prefix_sensitivity"] = prefix_sensitivity(arms, horizon, truncate,
                                                                      74293 + 10 * rank + truncate)
        result.append(group)
    status = run_path / "status"
    wall = run_path / "wall_seconds"
    return dict(
        run=str(run_path), raw_sha256=file_digest(dest), scope="Offline fixed archive prefix and standalone timings",
        run_status=status.read_text().strip() if status.exists() else None,
        gpu_wrapper_wall_seconds=int(wall.read_text()) if wall.exists() else None,
        execution_seconds=summary["execution_seconds"], groups=result,
    )



def markdown(reports):
    lines = [
        "# Block-ROM screening tables", "",
        "A prompt-paired interval uses both archived anchors and conditions on the fitted seeds. "
        "Timing covers standalone BF16 drafting and the FP32 input projection. "
        "Cost per estimated issued token uses the batch's total accepted-prefix estimate and one target token per request.",
    ]
    for report in reports:
        lines += ["", f"## {Path(report['run']).name}", ""]
        for group in report["groups"]:
            lines += [
                "", f"### Rank {group['rank']}, {group['proposals']} unknown proposals", "",
                "| Arm | Optimized / added frozen parameters | Prefix at 0 / 12 | Mean prefix | B1 / B8 µs | B1 / B8 launch calls | B1 / B8 estimated µs per issued token |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for row in group["arms"]:
                timings = row["timings"]
                formulas = (
                    ("bf16_gpu_us", ".1f"), ("cuda_launch_api_calls_per_round", ".0f"),
                    ("draft_us_per_estimated_issued_token", ".2f"),
                )
                columns = []
                for field, fmt in formulas:
                    numbers = [timings.get(batch, {}).get(field) for batch in ("1", "8")]
                    columns.append(" / ".join("—" if value is None else format(value, fmt) for value in numbers))
                lines.append(
                    f"| {row['arm']} | {row['gradient_params']:,} / {row['frozen_network_parameters']:,} | "
                    f"{row['anchor0']:.4f} / {row['anchor12']:.4f} | {row['mean_prefix']:.4f} | "
                    f"{' | '.join(columns)} |"
                )
            lines += ["", "| Comparison | Mean prefix delta | Paired 95% interval |", "|---|---:|---:|"]
            for key, ablation in group["ablations"].items():
                trial, reference = key.split("_minus_")
                result = ablation["paired_anchors"]
                low, high = result["paired_ci95"]
                lines.append(f"| {trial} − {reference} | {result['delta']:+.4f} | [{low:+.4f}, {high:+.4f}] |")
            for row in group["gating"]:
                low, high = row["prompt_stratified_ci95_conditional_on_fit_seeds"]
                lines.append(
                    f"| {row['arm']} − {row['control']} | {row['mean_paired_delta']:+.4f} | [{low:+.4f}, {high:+.4f}] |"
                )
            qualified = ", ".join(group["allowed_online_candidates"])
            lines += ["", f"The development gate advanced {qualified}." if qualified else
                      "No arm advanced past the development gate."]
            preliminary = ", ".join(sorted(set(group["preliminary_screen_candidates"])
                                           - set(group["allowed_online_candidates"])))
            if preliminary:
                lines.append(f"{preliminary} met the preliminary screen. Independent fits are pending.")
        effects = report.get("tied_fit_effect", [])
        if effects:
            lines += [
                "", "### Effect of fitting the shorter horizon", "",
                "| Drafter | Fit / reference depth | Prefix difference vs truncated reference | Paired 95% interval |",
                "|---|---:|---:|---:|",
            ]
            for row in effects:
                effect = row["shorter_fit_minus_truncated_longer_fit"]["paired_anchors"]
                low, high = effect["paired_ci95"]
                lines.append(
                    f"| {row['arm']} | {row['fitted_proposals']} / {row['reference_fitted_proposals']} | "
                    f"{effect['delta']:+.4f} | [{low:+.4f}, {high:+.4f}] |"
                )
    return "\n".join(lines) + "\n"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--truncate-proposals", type=int, choices=(2, 4))
    parser.add_argument("--window-reference", type=Path,
                        help="Compare shorter fits with the truncated longer fit using identical draw IDs")
    args = parser.parse_args()
    reports = [summarize(path, args.truncate_proposals) for path in args.runs]
    if args.window_reference is not None:
        for path, report in zip(args.runs, reports, strict=True):
            report["tied_fit_effect"] = tied_fit_effect(path, args.window_reference)
    output = args.output
    if output is None and "ROM_NEXT_RUN" in os.environ:
        output = Path(os.environ["ROM_NEXT_RUN"]) / "block_report.json"
    if output is not None:
        save_json(output, reports)
    if args.markdown is not None:
        destination = project_output(args.markdown)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(markdown(reports), encoding="utf-8")
    for report in reports:
        print(report["run"])
        for group in report["groups"]:
            print("rank",group["rank"],"K",group["proposals"],"qualified",group["allowed_online_candidates"])
            for a in group["arms"]:
                print(a["arm"], *(round(a[k], 6) for k in ("mean_prefix", "anchor0", "anchor12")),
                      "parameters", a["gradient_params"],
                      "standalone µs", {k: round(v["bf16_gpu_us"], 2) for k, v in a["timings"].items()})
            for k, v in group["ablations"].items():
                effect = v["paired_anchors"]
                print(k, round(effect["delta"], 4), [round(x, 4) for x in effect["paired_ci95"]])


if __name__ == "__main__":
    main()
