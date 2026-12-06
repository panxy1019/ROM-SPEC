"""Audit speed and full-task results for the compiled certificate runs."""

import argparse
import csv
import os
from tempfile import TemporaryDirectory
from pathlib import Path

from benchmarks.audit_targets import read, score_record
from benchmarks.paired_rom import ROOT, file_digest, save_json


def timing(path):
    report = read(path)
    if not report["complete"]:
        return []
    model = Path(report["model"]).name
    result = []
    for row in report["metrics"]:
        work = row["counters"]["rom"]
        batch = row["batch_size"]
        speedup = row["speedup"]
        calls = work["verify_calls"]
        ratio = row["profile"]["draft_plus_head_per_rollout_ratio"]["median"]
        threshold = None if model == "Qwen3-14B" else (1.85 if batch == 1 else 1.40)
        result.append({
            "model": model, "policy": path.stem.rsplit("-b", 1)[0],
            "suite": row["dataset_or_suite"], "batch": batch, "pairs": speedup["n"],
            "prompt_offset": report["dataset_offset"], "prompt_protocol": report["prompt_protocol"],
            "target_graph": "both" if f"target/B{batch}" in report["target_graph_capture"] else (
                "retire" if report["target_graph_capture"].get(f"rom/B{batch}", {}).get("retire_rows")
                else "rom" if f"rom/B{batch}" in report["target_graph_capture"] else "eager"
            ),
            "merged_target_mlp": (report.get("merged_target_mlp") or {}).get("arm"),
            "median": speedup["median"], "q1": speedup["q1"], "q3": speedup["q3"],
            "speed_target": threshold,
            "speed_target_met": None if threshold is None else speedup["median"] >= threshold,
            "matched_per_batch_call": work["matched_draft"] / calls,
            "matched_per_row_call": work["matched_draft"] / (batch * calls),
            "committed_per_row_call": work["committed_by_verification"] / (batch * calls),
            "draft_head_fraction": ratio, "draft_cost_target_met": ratio < 0.12,
            "matched_batch_target_met": work["matched_draft"] / calls >= 3.2,
            "matched_row_target_met": work["matched_draft"] / (batch * calls) >= 3.2,
            "target_queries_per_row_call": work["verify_active_row_tokens"] / (batch * calls),
            "scheduled_queries_per_row_call": work["verify_scheduled_row_tokens"] / (batch * calls),
            "source": str(path.relative_to(ROOT)), "source_sha256": file_digest(path),
        })
    return result


def check_quality_configuration(folder, additional=()):
    score = read(folder / "scores.json")
    manifest = read(folder / "manifest.json")
    selection = read(folder / "selection.json")
    reference = read(ROOT / selection["native_reference"] / "manifest.json")
    timing_file = ROOT / selection["paired_timing"]
    if file_digest(timing_file) != selection["paired_timing_sha256"]:
        raise ValueError("The paired timing provenance changed since quality evaluation")
    rom_settings = manifest["arms"]["rom"]["settings"]
    if manifest["protocol"] != reference["protocol"] or manifest["arms"]["target"] != reference["arms"]["target"]:
        raise ValueError("The full downstream comparison used a different native arm")
    if score["protocol"] != manifest["protocol"]:
        raise ValueError("The sealed quality report used a different protocol")
    verified = []
    comparisons = [timing_file, *additional]
    for path in comparisons:
        if not path.is_file():
            continue
        timed = read(path)
        if not timed["complete"]:
            continue
        for key, expected in timed["rom_settings"].items():
            if rom_settings.get(key) != expected:
                raise ValueError(f"The timed and scored ROM arms have different {key} in {path.name}")
        capture = timed["target_graph_capture"]
        graph = rom_settings.get("target_graph")
        if capture:
            batch, = timed["batch_sizes"]
            saved = capture[f"rom/B{batch}"]
            flags = selection["rom_argv"]
            capacity = int(flags[flags.index("--target-graph-capacity") + 1])
            if graph != {"mode": "rom", "source_sha256": saved["source_sha256"],
                         "widths": saved["widths"], "capacity": capacity}:
                raise ValueError("The timed and scored arms used different captured verification settings")
        elif graph is not None:
            raise ValueError("Eager timing cannot certify a captured quality arm")
        if timed["verifier_sha256"] != rom_settings["verifier_sha256"]:
            raise ValueError("The timed and scored arms used different verifier sources")
        for key in ("dtype", "attention_backend", "torch_version", "transformers_version"):
            if timed[key] != manifest["protocol"][key]:
                raise ValueError(f"The timed and scored arms have different {key}")
        verified.append({
            "timing": str(path.relative_to(ROOT)),
            "batch_sizes": timed["batch_sizes"],
            "prompt_offset": timed["dataset_offset"],
            "sha256": file_digest(path), "graph_quality_capacity": graph["capacity"] if graph else None,
        })
    return verified


def csv_rows(output, rows):
    if rows:
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def render_evidence(quality, timing):
    lines = [
        "# ROM-Spec certificate and throughput",
        "",
        "All timings use paired A40 runs on identical GSM8K and HumanEval prompts. "
        "The two arms alternate after warmup. Speed is the median of paired throughput ratios.",
        "",
        "## Full Qwen3-8B downstream scores",
        "",
        "The 28-query ROM policy matches the checkpoint, certificate and runtime from the corresponding wide timing records. "
        "The score protocol uses B=16, greedy nonthinking chat, EOS stopping and a 1,024-token ceiling.",
        "",
        "| Policy | Dataset | Native | ROM-Spec | Change (pp) | Paired gains | Paired losses |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in quality:
        count = row["n"]
        native, rom = (row[f"{arm}_passed"] for arm in ("target", "rom"))
        name = {"gsm8k": "GSM8K", "humaneval": "HumanEval"}[row["dataset"]]
        lines.append(f"| {row['policy']} | {name} | {native}/{count} ({100*native/count:.2f}%) | "
                     f"{rom}/{count} ({100*rom/count:.2f}%) | {row['quality_delta_percentage_points']:+.2f} | "
                     f"{row['gained']} | {row['lost']} |")
    lines += [
        "",
        "## Paired speed and draft efficiency",
        "",
        "The prompt offset identifies the input cohort separately from the detailed per-pair records. "
        "Matches exclude the known anchor, target corrections and bonus tokens.",
        "",
        "| Timing record | B | Offset | Pairs | Speedup [IQR] | Matches per pass | Matches per row | Draft + head |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    prefixes = ("tree-budgeted-", "paired-qwen-refined-original", "llama-budgeted-independent",
                "tree-llama-budgeted-wide", "tree-llama-budgeted-stacked-packed", "tree-llama-budgeted-compact-chat",
                "tree-llama-graph-", "tree-llama-confirmation-", "tree-q14-budgeted-")
    for row in timing:
        if row["suite"] != "gsm8k_humaneval" or not row["policy"].startswith(prefixes):
            continue
        source = Path(row["source"])
        lines.append(
            f"| [{source.stem}](../{source.relative_to('results')}) | {row['batch']} | {row['prompt_offset']} | {row['pairs']} | "
            f"{row['median']:.3f}× [{row['q1']:.3f}, {row['q3']:.3f}] | "
            f"{row['matched_per_batch_call']:.3f} | {row['matched_per_row_call']:.3f} | {row['draft_head_fraction']:.2%} |"
        )
    lines += [
        "", "## Certificate and reproducibility", "",
        "The scaled Qwen held-out error bound covers 47 of 48 problems and 287 of 288 aligned positions. "
        "A covered position is a strict winner approval only when the estimated error-to-margin ratio is below 0.5. "
        "The conformal guarantee is problem-level and requires exchangeable aligned paths. "
        "The frozen target still verifies the emitted path and its KV entries.",
        "",
        "- [Error by rollout depth](tree_certificate_routing/tree_error_horizons.csv)",
        "- [Acceptance by error-to-margin ratio](tree_certificate_routing/tree_acceptance_curve.svg)",
        "- [Interleaved throughput scaling](rom_query_budget_scaling.svg)",
        "- [Qwen physical query ablation](qwen_adaptive_query_ablation.svg)",
        "- [Full sealed fixed-tree scores](../refined-quality/qwen8b/scores.json)",
        "- [Derivation](../../THEORY.md)",
        "- [Reproduction commands](../../REPRODUCE.md)",
        "",
    ]
    if any(row["policy"] == "Dynamic cap and CUDA graph" for row in quality):
        lines.insert(-3, "- [Full sealed dynamic graph scores](../refined-quality/qwen8b-dynamic-graph/scores.json)")
    return "\n".join(lines)


def quality_figure(plt, paper, folder, filename, subtitle):
    from benchmarks.report_rom import quality_plot

    score = read(folder / "scores.json")
    plot_rows = [
        {**values, "model": score["protocol"]["model"], "dataset": dataset}
        for dataset, values in score["scores"].items()
    ]
    quality_plot(plt, paper, plot_rows, filename=filename, subtitle=subtitle)


def adaptive_query_figure(plt, paper, rows):
    scenarios = {
        "tree-budgeted-wide-ratio-control-b1.json": "Fixed cap, winner certificate",
        "paired-qwen-refined-original-b1.json": "Fixed cap, ratio cutoff",
        "tree-budgeted-dynamic16-28-original-b1.json": "16/28-query policy",
        "tree-budgeted-dynamic16-28-graph-original-b1.json": "16/28 queries, ROM graph",
        "tree-budgeted-dynamic16-28-both-graph-original-b1.json": "16/28 queries, both arms captured",
    }
    available = {
        Path(row["source"]).name: row for row in rows
        if row["suite"] == "gsm8k_humaneval" and row["batch"] == 1
    }
    if not scenarios.keys() <= available.keys():
        return
    selected = [available[path] for path in scenarios]
    fig, (speed, queries) = plt.subplots(1, 2, figsize=(10.4, 3.7), sharey=True, layout="constrained")
    for index, row in enumerate(selected):
        color = "#176a72" if "graph" in list(scenarios)[index] else "#60798d"
        median, lo, hi = (row[key] for key in ("median", "q1", "q3"))
        speed.errorbar(median, index, xerr=[[median - lo], [hi - median]], fmt="o",
                       capsize=3, color=color, markersize=5)
        queries.barh(index, row["scheduled_queries_per_row_call"], height=.22, color=color)
    speed.set_yticks(range(len(scenarios)), labels=list(scenarios.values()))
    speed.set_ylim(len(scenarios) - .5, -.5)
    speed.set_xlabel("Paired median speedup and IQR")
    speed.axvline(1.85, linewidth=1, linestyle="--", color="#929caa")
    queries.set_xlabel("Mean scheduled target queries per pass")
    queries.set_xlim(0, 30)
    for axis in (speed, queries):
        axis.grid(axis="x", color="#e4eaed", linewidth=.7)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Qwen3-8B query scheduling on the original B=1 prompts")
    for suffix in ("svg", "png"):
        fig.savefig(paper / f"qwen_adaptive_query_ablation.{suffix}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    results = ROOT / "results"
    paper = results / "paper_artifacts"
    inputs = [*(results / "certified-tree").glob("tree-*.json"),
              *(results / "transfer-study").glob("*/tree-*.json"),
              *results.glob("llama-budgeted-independent-b*.json"),
              *results.glob("paired-qwen-refined-original-b*.json")]
    rows = [row for path in sorted(inputs) for row in timing(path)]
    qwen = results / "refined-quality/qwen8b"
    dynamic = results / "refined-quality/qwen8b-dynamic-graph"
    fixed_quality = score_record(qwen, "scores.json", "Qwen3-8B")
    dynamic_quality = score_record(dynamic, "scores.json", "Qwen3-8B")
    paired = (results / "paired-qwen-refined-original-b1.json", results / "certified-tree/tree-budgeted-wide-b4.json")
    matched_timing = check_quality_configuration(qwen, paired) if fixed_quality else []
    matched_dynamic = check_quality_configuration(dynamic) if dynamic_quality else []
    quality = ([{"policy": "Fixed 28-query cap", **row} for row in fixed_quality]
               + [{"policy": "Dynamic cap and CUDA graph", **row} for row in dynamic_quality])
    save_json(paper / "refined_target_audit.json", {
        "timing": rows, "quality": quality,
        "qwen_full_quality_matched_timing": matched_timing,
        "qwen_dynamic_graph_matched_timing": matched_dynamic,
        "qwen_compiled_pruning_quality_complete": bool(fixed_quality),
        "qwen_dynamic_graph_quality_complete": bool(dynamic_quality),
        "matched_token_rule": "Only matched speculative tokens count. The guaranteed anchor, bonus and correction are excluded.",
        "quality_rule": "A nonnegative paired full-task score difference satisfies the no-degradation criterion.",
    })
    csv_rows(paper / "refined_timing.csv", rows)
    csv_rows(paper / "refined_quality.csv", quality)
    (paper / "rom_certified_refinement.md").write_text(render_evidence(quality, rows), encoding="utf-8")
    if args.figures and quality:
        with TemporaryDirectory(dir=ROOT / "runtime" / "tmp") as config:
            os.environ.setdefault("MPLCONFIGDIR", config)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
            adaptive_query_figure(plt, paper, rows)
            if fixed_quality:
                quality_figure(plt, paper, qwen, "qwen_certified_pruning_quality",
                               "28-query tree · B=16 · greedy chat with EOS stopping")
            if dynamic_quality:
                quality_figure(plt, paper, dynamic, "qwen_dynamic_graph_quality",
                               "16/28-query tree and CUDA graph · B=16 · greedy chat with EOS stopping")
    pooled = [row for row in rows if row["suite"] == "gsm8k_humaneval"]
    print(f"{len(pooled)} completed pooled A40 conditions and {len(quality)} full downstream comparisons")


if __name__ == "__main__":
    main()
