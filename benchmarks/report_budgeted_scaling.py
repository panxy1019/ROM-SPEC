"""Render calibrated throughput and prompt-cohort replication on the A40."""

import csv
import json

from benchmarks.paired_rom import ROOT


MODELS = (
    ("Qwen3-8B", "certified-tree", "tree-budgeted"),
    ("Llama-3.1-8B", "transfer-study/llama8b", "tree-llama-budgeted"),
    ("Qwen3-14B", "transfer-study/qwen14b", "tree-q14-budgeted"),
)
BATCHES = ((1, "wide", 1.85, "#176a72"), (4, "compact", 1.40, "#554c8b"))
SUPPLEMENT = (
    ("Qwen3-8B", 1, "replication", "paired-qwen-refined-original-b1.json"),
    ("Qwen3-8B", 4, "replication", "paired-qwen-refined-original-b4.json"),
    ("Qwen3-8B", 4, "alternate policy", "certified-tree/tree-budgeted-wide-b4.json"),
    ("Qwen3-8B", 1, "alternate policy", "certified-tree/tree-budgeted-dynamic16-28-graph-original-b1.json"),
    ("Llama-3.1-8B", 1, "replication", "llama-budgeted-independent-b1.json"),
    ("Llama-3.1-8B", 4, "replication", "llama-budgeted-independent-b4.json"),
    ("Llama-3.1-8B", 1, "alternate policy", "transfer-study/llama8b/tree-llama-graph-onpolicy-packed-independent-b1.json"),
    ("Llama-3.1-8B", 4, "alternate policy", "transfer-study/llama8b/tree-llama-graph-stacked-packed8-independent-b4.json"),
    ("Llama-3.1-8B", 4, "confirmation", "transfer-study/llama8b/tree-llama-confirmation-offset48-b4.json"),
)


def measurements(model, batch, report_path, cohort):
    if not report_path.exists():
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report["complete"]:
        return None
    settings = report["rom_settings"]
    if not settings["tree_certificate"]["rank_routing"]:
        raise ValueError(f"{report_path.name} does not contain a rank-routed query-budget protocol")
    score = next(row for row in report["metrics"] if row["dataset_or_suite"] == "gsm8k_humaneval")
    work = score["counters"]["rom"]
    speed = score["speedup"]
    draft = score["profile"]["draft_plus_head_per_rollout_ratio"]["median"]
    threshold = None if model == "Qwen3-14B" else (1.85 if batch == 1 else 1.40)
    matches = work["matched_draft"] / work["verify_calls"]
    return {
        "model": model, "batch": batch, "cohort": cohort, "prompt_offset": report["dataset_offset"],
        "query_cap": settings["tree_query_budget"], "target_graph": bool(report["target_graph_capture"]),
        "layer_stacked_kv": "stacked_kv_source_sha256" in settings,
        "packed_stage": "packed_stage_source_sha256" in settings,
        "pairs": speed["n"], "median_speedup": speed["median"], "q1": speed["q1"], "q3": speed["q3"],
        "throughput_target_met": None if threshold is None else speed["median"] >= threshold,
        "target_tokens_per_second": score["tokens_per_second_per_pair"]["target"]["median"],
        "rom_tokens_per_second": score["tokens_per_second_per_pair"]["rom"]["median"],
        "draft_head_fraction": draft, "rom_peak_allocated_gib": score["peak_vram_bytes"]["rom"] / 1024**3,
        "matches_per_verify": matches, "matches_per_verify_per_row": matches / batch,
        "match_target_per_verify_met": matches >= 3.2, "match_target_per_row_met": matches / batch >= 3.2,
        "source": str(report_path.relative_to(ROOT)),
    }


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none"})
    labels = [model for model, _, _ in MODELS]
    markers = {"comparison": ("o", True, -.09), "replication": ("o", False, -.03),
               "alternate policy": ("D", False, .03), "confirmation": ("s", False, .09)}
    fig, (left, batch_matches, row_matches) = plt.subplots(1, 3, figsize=(11.7, 4.1), sharey=True, layout="constrained")
    legend = []
    for index, (batch, _, threshold, color) in enumerate(BATCHES):
        left.axvline(threshold, color=color, alpha=.45, linestyle="--", linewidth=1.0)
        legend.append(Line2D([], [], color=color, marker="o", linestyle="none", label=f"B={batch}"))
        for row in (item for item in rows if item["batch"] == batch):
            marker, filled, jitter = markers[row["cohort"]]
            y = labels.index(row["model"]) + (2 * index - 1) * .16 + jitter
            x = row["median_speedup"]
            options = dict(marker=marker, markerfacecolor=color if filled else "white",
                           markeredgecolor=color, markersize=4.8, linestyle="none", zorder=3)
            left.errorbar(x, y, xerr=[[x - row["q1"]], [row["q3"] - x]], capsize=2,
                          color=color, elinewidth=.8, **options)
            batch_matches.plot(row["matches_per_verify"], y, **options)
            row_matches.plot(row["matches_per_verify_per_row"], y, **options)
    for role, (marker, filled, _) in markers.items():
        if any(row["cohort"] == role for row in rows):
            legend.append(Line2D([], [], color="#4b545e", marker=marker, linestyle="none",
                                 markerfacecolor="#4b545e" if filled else "white", label=role.capitalize()))
    left.set_yticks(range(len(labels)), labels=labels)
    left.set_ylim(len(labels) - .5, -.5)
    left.set_xlabel("Paired speedup, median and IQR")
    batch_matches.set_xlabel("Matched drafts per target pass")
    batch_matches.axvline(3.2, color="#778090", alpha=.6, linestyle="--", linewidth=1.0)
    row_matches.set_xlabel("Matched drafts per row per pass")
    for axis in (left, batch_matches, row_matches):
        axis.grid(axis="x", alpha=.18)
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=legend, loc="outside lower center", ncols=len(legend), frameon=False)
    fig.suptitle("ROM-Spec throughput across frozen 8B and 14B targets on the A40")
    for suffix in ("svg", "png"):
        fig.savefig(output / f"rom_query_budget_scaling.{suffix}", dpi=300)
    plt.close(fig)


def main():
    results = ROOT / "results"
    rows = []
    for model, folder, stem in MODELS:
        for batch, shape, _, _ in BATCHES:
            path = results / folder / f"{stem}-{shape}-b{batch}.json"
            if model == "Llama-3.1-8B" and batch == 4:
                packed = path.with_name("tree-llama-budgeted-stacked-packed12-b4.json")
                if packed.is_file() and json.loads(packed.read_text(encoding="utf-8"))["complete"]:
                    path = packed
            row = measurements(model, batch, path, "comparison")
            if row is not None:
                rows.append(row)
    for model, batch, cohort, path in SUPPLEMENT:
        row = measurements(model, batch, results / path, cohort)
        if row is not None:
            rows.append(row)
    if rows:
        output = results / "paper_artifacts"
        with (output / "rom_query_budget_scaling.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        plot(rows, output)
    print(f"Rendered {len(rows)} sealed model, query budget and cohort conditions")


if __name__ == "__main__":
    main()
