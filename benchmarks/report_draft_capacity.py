"""Plot conditional draft coverage and the six-step query budget study."""

import csv
import json

from benchmarks.paired_rom import ROOT


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none"})
    folder = ROOT / "results"
    target = folder / "paper_artifacts/tree_certificate_routing"
    potentials = json.loads((folder / "qwen-topk-potential.json").read_text())
    budgets = json.loads((folder / "qwen-budgeted-tree-pilot.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 3.6), layout="constrained")
    for mode, label, color in (("rollout", "Autoregressive ROM", "#176a72"),
                               ("exact-state projection", "Exact-state projection", "#a45135")):
        group = next(row["coverage"] for row in potentials["results"] if row["split"] == 2 and row["mode"] == mode)
        left.plot([row["top_k"] for row in group], [row["mean_matched_prefix"] for row in group],
                  color=color, marker="o", label=label)
    left.axhline(3.2, color="#73788a", linestyle="--", lw=1, label="3.2-token objective")
    left.set_xscale("log", base=2)
    left.set_xticks((1, 2, 4, 8, 16, 32), labels=(1, 2, 4, 8, 16, 32))
    left.set(xlabel="Candidates per branch", ylabel="Mean matched draft tokens",
             title="Unbounded 12-step trees on held-out paths")
    left.legend(frameon=False, fontsize=8)

    colors = {2: "#677791", 4: "#b17c47", 8: "#176a72"}
    for fanout, color in colors.items():
        entries = [r for r in budgets["calibration"] if r["horizon"] == 6 and r["fanout"] == fanout]
        right.scatter([r["queries"] for r in entries], [r["matched_draft"] for r in entries],
                      s=20, color=color, alpha=.65, label=f"Calibration, fanout {fanout}")
    hold = [row["heldout"] for row in budgets["six_step"]]
    right.scatter([r["queries"] for r in hold], [r["matched_draft"] for r in hold],
                  s=72, marker="D", facecolor="none", edgecolor="#9b4428", label="Selected, held-out", zorder=5)
    right.set(xlabel="Mean target queries per tree", ylabel="Mean matched draft tokens",
              title="Capped six-step trees")
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Qwen3-8B draft coverage conditional on an exact anchor")
    for suffix in ("svg", "png"):
        fig.savefig(target / f"tree_draft_capacity.{suffix}", dpi=300)
    plt.close(fig)

    deep_path = folder / "qwen-enriched-deep-budget.json"
    if deep_path.is_file():
        report = json.loads(deep_path.read_text())
        enriched = target.parent / "tree_certificate_enriched"
        rows = []
        for part in report["comparisons"]:
            for split, entry in part.items():
                rows.append(dict(split=split, **entry))
        with (enriched / "tree_deep_budget.csv").open("w", newline="", encoding="utf-8") as output:
            columns = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

        fig, axis = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
        for split, label, color in (
            ("calibration_selected", "Calibration", "#52768d"), ("heldout", "Held-out", "#176a72"),
        ):
            selected = [row for row in rows if row["split"] == split]
            axis.plot([row["query_budget"] for row in selected], [row["matched_draft"] for row in selected],
                      color=color, marker="o", label=label)
        axis.axhline(3.2, color="#a45135", linestyle="--", lw=1, label="3.2-token objective")
        axis.set_xscale("log", base=2)
        ticks = [row["query_budget"] for row in rows if row["split"] == "heldout"]
        axis.set_xticks(ticks, labels=ticks)
        axis.set(xlabel="Target-query cap", ylabel="Mean matched draft tokens",
                 title="Rank-256 Qwen3-8B, 12-step offline planning")
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
        for suffix in ("svg", "png"):
            fig.savefig(enriched / f"tree_deep_budget.{suffix}", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
