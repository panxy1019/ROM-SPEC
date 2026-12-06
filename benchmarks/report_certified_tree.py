"""Render the paired A40 certificate and target-graph ablations."""

import csv
import json
from pathlib import Path
from statistics import median

from benchmarks.paired_rom import ROOT, file_digest, save_json


TITLES = {
    "ungated": "Ungated compiled tree",
    "winner-only": "Strict winner certificate",
    "protected": "Certificate and subtree pruning",
    "graph-rom": "Pruning and ROM-arm target graphs",
    "graph-both": "Pruning and target graphs in both arms",
    "budgeted-compact": "Capped tree with 12 target queries",
    "budgeted-wide": "Capped tree with 28 target queries",
}


def collect():
    rows = []
    for stage in sorted((ROOT / "results/certified-tree").glob("tree-*-b*.json")):
        record = json.loads(stage.read_text())
        if not record["complete"]:
            continue
        mode = stage.stem.removeprefix("tree-").rsplit("-b", 1)[0]
        for item in record["metrics"]:
            if item["dataset_or_suite"] != "gsm8k_humaneval":
                continue
            draft, ref = item["counters"]["rom"], item["counters"]["target"]
            profiles = [row["rom"] for row in record["profile_pairs"]]
            step_latency = {
                arm: median([1000 * pair[arm]["verify_wall_seconds"] / pair[arm]["verify_calls"]
                             for pair in record["profile_pairs"] if pair[arm]["verify_calls"]])
                for arm in ("target", "rom")
            }
            calls = draft["verify_calls"]
            batch = item["batch_size"]
            checks = draft.get("certificate_checks", 0)
            graph_calls = {}
            for pair in record["pairs"]:
                for key, count in pair["rom"].items():
                    if key.startswith("target_graph_width_"):
                        graph_calls[key] = graph_calls.get(key, 0) + count
            rows.append({
                "policy": mode,
                "batch": batch,
                "observations": item["speedup"]["n"],
                "median": item["speedup"]["median"],
                "q1": item["speedup"]["q1"],
                "q3": item["speedup"]["q3"],
                "median_target_tokens_per_second": item["tokens_per_second_per_pair"]["target"]["median"],
                "median_rom_tokens_per_second": item["tokens_per_second_per_pair"]["rom"]["median"],
                "matched_drafts_per_batched_call": draft["matched_draft"] / calls,
                "matched_drafts_per_row_call": draft["matched_draft"] / (calls * batch),
                "committed_per_row_call": draft["committed_by_verification"] / (calls * batch),
                "target_passes_avoided": ref["verify_calls"] - calls,
                "native_verify_ms_profile": step_latency["target"],
                "tree_verify_ms_profile": step_latency["rom"],
                "target_queries_per_row_call": draft["verify_active_row_tokens"] / (calls * batch),
                "scheduled_target_queries_per_row_call": draft["verify_scheduled_row_tokens"] / (calls * batch),
                "draft_overhead": item["profile"]["draft_plus_head_per_rollout_ratio"]["median"],
                "peak_rom_gib": item["peak_vram_bytes"]["rom"] / 1024**3,
                "certified_of_checked": draft.get("certified_top_one", 0) / checks if checks else None,
                "certified_top_one": draft.get("certified_top_one", 0),
                "certificate_checks": checks,
                "pruned_tails": draft.get("ratio_pruned_tails", 0),
                "copied_kv_slots_profile": sum(r.get("copied_kv_slots", 0) for r in profiles),
                "graph_width_calls": graph_calls,
                "rom_settings": record["rom_settings"],
                "source": str(stage.relative_to(ROOT)),
                "source_sha256": file_digest(stage),
            })
    return rows


def plot(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none"})
    modes = [mode for mode in TITLES if any(row["policy"] == mode for row in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), sharey=True, layout="constrained")
    for idx, b in enumerate((1, 4)):
        subset = [row for row in rows if row["batch"] == b]
        y = [modes.index(row["policy"]) + .12 * (2 * idx - 1) for row in subset]
        colors = {1: "#14727b", 4: "#554f94"}
        x = [row["median"] for row in subset]
        error = [[v - row["q1"] for v, row in zip(x, subset)], [row["q3"] - v for v, row in zip(x, subset)]]
        axes[0].errorbar(x, y, xerr=error, fmt="o", capsize=2.4, color=colors[b], label=f"B={b}")
        axes[1].scatter([row["target_queries_per_row_call"] for row in subset], y, s=27, color=colors[b])
        axes[0].axvline(1.85 if b == 1 else 1.40, color=colors[b], linestyle="--", alpha=.5)
    axes[0].legend(frameon=False)
    axes[0].set_yticks(range(len(modes)), [TITLES[mode] for mode in modes])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Median paired end-to-end speedup (IQR)")
    axes[1].set_xlabel("Actual target queries per verification and row")
    for axis in axes:
        axis.grid(axis="x", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Qwen3-8B error-to-margin tree pruning on the A40")
    for suffix in ("svg", "png"):
        fig.savefig(output / f"tree_paired_performance.{suffix}", dpi=300)
    plt.close(fig)


def main():
    rows = collect()
    if not rows:
        print("No completed certificate timing reports")
        return
    output = ROOT / "results/paper_artifacts/tree_certificate_routing"
    save_json(output / "tree_paired_performance.json", {"rows": rows, "expected_core_conditions": 6})
    flat = [{key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
             for key, value in row.items()} for row in rows]
    with (output / "tree_paired_performance.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    plot(output, rows)
    print(f"Rendered {len(rows)} completed certificate timing conditions")


if __name__ == "__main__":
    main()
