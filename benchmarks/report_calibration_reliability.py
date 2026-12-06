"""Summarize held-out ratio reliability and draw the paper's vector figure."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

OUTPUT = Path("results/icml-upgrade/calibration-reliability")
MANUSCRIPT = Path("results/paper_artifacts/icml_latex")
MODELS = {
    "qwen": ("Qwen3-8B", "#0072B2", "o"),
    "llama": ("Llama-3.1-8B", "#C04E00", "s"),
    "q14": ("Qwen3-14B", "#008568", "^"),
}
EDGES = (0, 0.5, 4, 12, 24, 80, np.inf)
BIN_LABELS = (
    r"$[0,0.5)$", r"$[0.5,4)$", r"$[4,12)$",
    r"$[12,24)$", r"$[24,80)$", r"$[80,\infty)$",
)
DRAWS = 20_000
SEED = 1808


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(samples):
    valid = samples[np.isfinite(samples)]
    if not len(valid):
        return None, None
    return tuple(float(x) for x in np.quantile(valid, (0.025, 0.975)))


def resample_domains(domains):
    rng = np.random.default_rng(SEED)
    weights = np.zeros((DRAWS, len(domains)), dtype=np.int64)
    for domain in np.unique(domains):
        pool = np.flatnonzero(domains == domain)
        samples = rng.choice(pool, (DRAWS, len(pool)))
        np.add.at(weights, (np.arange(DRAWS)[:, None], samples), 1)
    return weights


def summarize(selected, hits, cluster, domains, weights, coverage_scope, max_depth):
    n_per_problem = np.bincount(cluster[selected], minlength=len(domains))
    h_per_problem = np.bincount(cluster[selected & hits], minlength=len(domains))
    n, h = int(n_per_problem.sum()), int(h_per_problem.sum())
    contributing = n_per_problem > 0
    coverage_n = np.bincount(cluster[coverage_scope], minlength=len(domains))
    resampled_n, resampled_h = weights @ n_per_problem, weights @ h_per_problem
    with np.errstate(divide="ignore", invalid="ignore"):
        hit_draws = resampled_h / resampled_n
        coverage_draws = resampled_n / (weights @ coverage_n)
    cover_lo, cover_hi = interval(coverage_draws)
    method = "stratified_problem_bootstrap"
    lo, hi = interval(hit_draws)
    if n > 0 and h in (0, n):
        # Conditional on contributing problems within each stratum, bound the
        # chance of any adverse position in a problem. A cluster can carry at
        # most max_depth adverse positions and a non-adverse cluster carries
        # at least one position. This bounds the position-weighted hit rate.
        strata = np.unique(domains)
        min_all_favorable_rate = 1.0
        for domain in strata:
            k = np.count_nonzero(contributing & (domains == domain))
            upper = 1 - (0.05 / len(strata)) ** (1 / k) if k else 1.0
            min_all_favorable_rate = min(
                min_all_favorable_rate, (1 - upper) / (1 + (max_depth - 1) * upper)
            )
        lo, hi = (min_all_favorable_rate, 1.0) if h == n else (0.0, 1 - min_all_favorable_rate)
        method = "conservative_boundary_cluster_bound"
    elif not n:
        method = "no_positions"
    stats = {
        "positions": n,
        "hits": h,
        "problems": int(np.count_nonzero(contributing)),
        "coverage_denominator": int(coverage_n.sum()),
        "coverage": n / int(coverage_n.sum()),
        "coverage_ci95_low": cover_lo,
        "coverage_ci95_high": cover_hi,
        "hit_rate": h / n if n else None,
        "hit_ci95_low": lo,
        "hit_ci95_high": hi,
        "hit_ci_method": method,
        "nonempty_bootstrap_draws": int(np.count_nonzero(resampled_n)),
    }
    return stats, hit_draws


def agreement_auc(ratios, hits, cluster, weights):
    hit_ratio, miss_ratio = ratios[hits, None], ratios[None, ~hits]
    wins = (hit_ratio < miss_ratio) + 0.5 * (hit_ratio == miss_ratio)
    num_problems = weights.shape[1]
    pairs = np.zeros((num_problems, num_problems))
    np.add.at(pairs, (cluster[hits, None], cluster[None, ~hits]), wins)
    n_hit = np.bincount(cluster[hits], minlength=num_problems)
    n_miss = np.bincount(cluster[~hits], minlength=num_problems)
    bootstrap = ((weights @ pairs) * weights).sum(axis=1) / ((weights @ n_hit) * (weights @ n_miss))
    lo, hi = interval(bootstrap)
    return {"auc": float(wins.mean()), "auc_ci95_low": lo, "auc_ci95_high": hi}


def analyze_target(target, rows, audit):
    problem_ids, cluster = np.unique([row["problem_id"] for row in rows], return_inverse=True)
    domain_by_id = {row["problem_id"]: row["domain"] for row in rows}
    domains = np.array([domain_by_id[key] for key in problem_ids])
    weights = resample_domains(domains)
    ratios = np.array([float(row["ratio"]) for row in rows])
    hits = np.array([row["bf16_teacher_hit"] == "1" for row in rows])
    depth = np.array([int(row["draft_depth"]) for row in rows])
    all_rows = np.ones_like(hits)

    bins, bin_draws = [], []
    for j, (lower, upper) in enumerate(zip(EDGES, EDGES[1:])):
        stats, draws = summarize(
            (ratios >= lower) & (ratios < upper), hits, cluster, domains, weights, all_rows, audit["depth"]
        )
        bins.append({"target": target, "bin": BIN_LABELS[j][1:-1].replace(r"\infty", "inf"),
                     "lower": lower, "upper": upper, **stats})
        bin_draws.append(draws)
    adjacent = []
    for j, (a, b) in enumerate(zip(bins, bins[1:])):
        lo, hi = interval(bin_draws[j + 1] - bin_draws[j])
        adjacent.append({
            "lower_bin": a["bin"], "upper_bin": b["bin"],
            "difference": b["hit_rate"] - a["hit_rate"],
            "difference_ci95_low": lo, "difference_ci95_high": hi,
        })

    cutoffs, cumulative = [], []
    for threshold in EDGES[1:]:
        stats, _ = summarize(ratios < threshold, hits, cluster, domains, weights, all_rows, audit["depth"])
        cumulative.append({"target": target, "threshold": threshold, "operator": "<", **stats})
    for threshold in sorted({24.0, audit["prune_ratio"]}):
        deployed = threshold == audit["prune_ratio"]
        for label, scope in (("all", all_rows), ("depths_5_6", depth > audit["protected_depth"])):
            max_depth = audit["depth"] if label == "all" else audit["depth"] - audit["protected_depth"]
            kept, kept_draws = summarize(
                scope & (ratios <= threshold), hits, cluster, domains, weights, scope, max_depth
            )
            tail, tail_draws = summarize(
                scope & (ratios > threshold), hits, cluster, domains, weights, scope, max_depth
            )
            lo, hi = interval(kept_draws - tail_draws)
            cutoffs.append({
                "target": target, "cutoff": threshold, "deployed": deployed, "depth_scope": label,
                "exactly_at_cutoff": int(np.count_nonzero(scope & (ratios == threshold))),
                **{f"kept_{key}": value for key, value in kept.items()},
                **{f"tail_{key}": value for key, value in tail.items()},
                "kept_minus_tail_hit_rate": kept["hit_rate"] - tail["hit_rate"],
                "difference_ci95_low": lo, "difference_ci95_high": hi,
            })
            if deployed and label == "all":
                cumulative.append({"target": target, "threshold": threshold, "operator": "<=", **kept})

    order = np.argsort(ratios, kind="stable")
    endpoints = np.r_[np.flatnonzero(np.diff(ratios[order])), len(rows) - 1]
    curve = ((endpoints + 1) / len(rows), hits[order].cumsum()[endpoints] / (endpoints + 1))
    strict_hi = np.count_nonzero(ratios < .5)
    if (
        sum(row["positions"] for row in bins) != audit["matched_positions"]
        or sum(row["hits"] for row in bins) != audit["recorded_teacher_greedy_matches"]
        or len(problem_ids) != audit["heldout_problems"]
        or strict_hi != audit["strict_approvals"]
    ):
        raise ValueError(f"{target}: analysis totals diverge from the held-out replay audit")
    return {
        "bins": bins,
        "cutoffs": cutoffs,
        "cumulative": cumulative,
        "curve": curve,
        "trend": {**agreement_auc(ratios, hits, cluster, weights), "adjacent_bin_differences": adjacent},
    }


def plot(results, destination):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#212A31",
        "text.color": "#212A31",
        "xtick.color": "#40484E",
        "ytick.color": "#40484E",
        "pdf.fonttype": 42,
    })
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(6.75, 2.45),
                                     gridspec_kw={"width_ratios": (1.14, 1)})
    fig.subplots_adjust(left=.086, right=.975, bottom=.194, top=.803, wspace=.18)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.set_ylim(0, 106)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#DCE2E7", linewidth=.6)
        ax.tick_params(axis="both", length=2.5, width=.6, pad=2)
    left.set_title("A   Agreement by ratio bin", loc="left", fontweight="bold")
    right.set_title("B   Cumulative agreement", loc="left", fontweight="bold")
    left.set_ylabel("BF16 teacher agreement (%)")
    left.set_xlabel(r"Error-to-margin ratio $r$")
    left.set_xticks(range(len(BIN_LABELS)), BIN_LABELS, fontsize=7)
    left.set_xlim(-.44, len(BIN_LABELS) - .56)
    right.set_xlabel("Selection coverage (% of eligible positions)")
    right.set_xlim(0, 100.8)
    right.set_xticks((0, 25, 50, 75, 100))
    right.tick_params(labelleft=False)

    legend = []
    for offset, (tag, (name, color, marker)) in zip((-.20, 0, .20), MODELS.items()):
        row = results[tag]
        legend.append(Line2D([], [], color=color, marker=marker, markersize=4.2, linewidth=1.2, label=name))
        for number, b in enumerate(row["bins"]):
            x = number + offset
            rate, lo, hi = (100 * b[k] for k in ("hit_rate", "hit_ci95_low", "hit_ci95_high"))
            boundary = b["hit_ci_method"] == "conservative_boundary_cluster_bound"
            if not boundary:
                left.vlines(x, lo, hi, color=color, linewidth=1, alpha=.82)
                left.hlines((lo, hi), x - .038, x + .038, color=color, linewidth=.8, alpha=.82)
            left.plot(x, rate, marker, color=color, markersize=4.4, linewidth=0,
                      markerfacecolor="white" if boundary else color)

        coverage, agreement = row["curve"]
        right.plot(100 * coverage, 100 * agreement, color=color, linewidth=1.3)
        point = next(item for item in row["cutoffs"] if item["deployed"] and item["depth_scope"] == "all")
        x, y = 100 * point["kept_coverage"], 100 * point["kept_hit_rate"]
        right.scatter(x, y, color=color, marker="D", edgecolor="white", linewidth=.65, s=24, zorder=4)
        label_layout = {"xytext": (2, 5), "ha": "left"}
        if tag in ("qwen", "q14"):
            label_layout = {
                "xytext": (0, -20),
                "ha": "center",
                "va": "center",
                "bbox": {"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none"},
                "arrowprops": {"arrowstyle": "-", "color": color, "linewidth": .7,
                               "shrinkA": 1.5, "shrinkB": 6},
            }
        right.annotate(f"{point['cutoff']:g}", (x, y), textcoords="offset points",
                       color=color, fontsize=7, fontweight="bold", zorder=6, **label_layout)

    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.53, .995), ncol=3,
               frameon=False, handlelength=1.4, borderaxespad=.15, columnspacing=1.7)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, metadata={"Title": "ROM-Spec held-out ratio reliability", "CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, default=MANUSCRIPT / "figures/fig_calibration_reliability.pdf")
    args = parser.parse_args()
    with (OUTPUT / "positions.csv").open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    audit = json.loads((OUTPUT / "replay_audit.json").read_text())
    results = {
        tag: analyze_target(tag, [row for row in raw if row["target"] == tag and row["eligible"] == "1"], audit[tag])
        for tag in MODELS
    }
    for name in ("bins", "cutoffs", "cumulative"):
        write_csv(OUTPUT / f"{name}.csv", [item for row in results.values() for item in row[name]])
    (OUTPUT / "trends.json").write_text(json.dumps({
        "bootstrap_draws": DRAWS, "bootstrap_seed": SEED,
        "intervals": "95% pointwise stratified whole-problem percentile bootstrap, except marked boundary rates",
        "targets": {tag: r["trend"] for tag, r in results.items()},
    }, indent=2) + "\n")
    plot(results, args.figure)


if __name__ == "__main__":
    main()
