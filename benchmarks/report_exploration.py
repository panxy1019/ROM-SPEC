"""Summarize matched Qwen/Llama pilot comparisons on the A40."""

import csv
import json
from pathlib import Path

from benchmarks.paired_rom import ROOT, file_digest, save_json


VARIANTS = {
    "paired-qwen-scaled.json": "Scaled chain",
    "paired-qwen-scaled-beam.json": "Scaled tree",
    "paired-scaled-tensor-beam-b1.json": "Compiled tensor tree",
    "paired-scaled-tensor-beam-b4.json": "Compiled tensor tree",
    "optional-attentive/paired-cosine.json": "Cosine memory",
    "optional-attentive/paired-attentive.json": "Learned attention",
    "paired-qwen-history.json": "Recurrent memory chain",
    "paired-qwen-history-beam.json": "Recurrent memory tree",
    "paired-qwen-enriched-head-beam.json": "Enriched rank-256 tree",
    "paired-qwen-top2-b1.json": "Top-two prefix loss",
    "paired-qwen-top2-b4.json": "Top-two prefix loss",
    "paired-llama-scaled.json": "Scaled chain",
    "paired-llama-scaled-beam.json": "Scaled tree",
}


def collect():
    rows = []
    for file, variant in VARIANTS.items():
        path = ROOT / "results" / file
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        if not report["complete"]:
            continue
        assert report["budget"] == 64 and report["repeats"] == 2 and report["k"] == 6
        for item in report["metrics"]:
            if item["dataset_or_suite"] != "gsm8k_humaneval":
                continue
            work = item["counters"]["rom"]
            batch = item["batch_size"]
            calls = work["verify_calls"]
            profile = item["profile"]["draft_plus_head_per_rollout_ratio"]
            row = {
                "model": Path(report["model"]).name,
                "variant": variant,
                "batch": batch,
                "paired_observations": item["speedup"]["n"],
                "speed_median": item["speedup"]["median"],
                "speed_q1": item["speedup"]["q1"],
                "speed_q3": item["speedup"]["q3"],
                "draft_matched_per_call_per_row": work["matched_draft"] / (calls * batch),
                "committed_per_call_per_row": work["committed_by_verification"] / (calls * batch),
                "draft_fraction": profile["median"],
                "exact_sequences": item["exact_sequences"],
                "sequences": item["sequences"],
                "exact_tokens": item["exact_tokens"],
                "tokens": item["generated_tokens"],
                "report": str(path.relative_to(ROOT)),
                "report_sha256": file_digest(path),
            }
            rows.append(row)
    return rows


def render(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "svg.fonttype": "none", "axes.spines.top": False,
                                 "axes.spines.right": False})
    variants = list(dict.fromkeys(row["variant"] for row in rows if row["model"] == "Qwen3-8B"))
    qwen = [row for row in rows if row["model"] == "Qwen3-8B"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True, layout="constrained")
    colors = {1: "#136d73", 4: "#4c50a2"}
    for idx, b in enumerate((1, 4)):
        batch = [r for r in qwen if r["batch"] == b]
        y = [variants.index(r["variant"]) + .11 * (2*idx-1) for r in batch]
        center = [r["speed_median"] for r in batch]
        bounds = [[center[i] - r["speed_q1"] for i, r in enumerate(batch)],
                  [r["speed_q3"] - center[i] for i, r in enumerate(batch)]]
        axes[0].errorbar(center, y, xerr=bounds, fmt="o", ms=4.8, capsize=2, color=colors[b], label=f"B={b}")
        axes[1].scatter([r["draft_matched_per_call_per_row"] for r in batch], y, s=25, color=colors[b])
    axes[0].axvline(1, color="#8c9ca4", lw=1.0)
    for b, threshold in ((1, 1.85), (4, 1.40)):
        axes[0].axvline(threshold, color=colors[b], linestyle="--", lw=1.0, alpha=.5)
    axes[0].legend(frameon=False)
    axes[0].set(xlabel="Median paired speedup (IQR)", yticks=range(len(variants)), yticklabels=variants)
    axes[1].set_xlabel("Matched draft tokens per target call per row")
    axes[0].invert_yaxis()
    axes[1].axvline(3.2, color="#8c9ca4", linestyle="--", lw=1.0)
    axes[1].set_xlim(left=0, right=3.35)
    fig.suptitle("Qwen3-8B latent closure and tree ablations", fontsize=13)
    for ax in axes:
        ax.grid(axis="x", alpha=.18)
    for ext in ("svg", "png"):
        fig.savefig(output / f"rom_closure_ablations.{ext}", dpi=300)
    plt.close(fig)


def main():
    output = ROOT / "results/paper_artifacts"
    rows = collect()
    if not rows:
        return
    save_json(output / "rom_closure_ablations.json", {
        "protocol": "Eight GSM8K and eight HumanEval prompts, 64 tokens, K=6, two repeats. Paired pilot.",
        "rows": rows,
    })
    with (output / "rom_closure_ablations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render(rows, output)
    print(f"Rendered closure ablations with {len(rows)} completed rows")


if __name__ == "__main__":
    main()
