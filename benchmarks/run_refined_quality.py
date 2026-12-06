"""Evaluate a sealed compiled ROM policy on the full pinned task splits."""

import argparse
import fcntl
import json
from pathlib import Path
import sys

from benchmarks.paired_rom import ROOT, file_digest, project_output, save_json, source_module
from benchmarks.report_driver import TOTAL, locked, note, score, status
from benchmarks.reuse_target import prepare


def timing_options(report, *, include_target_runtime=False):
    if not report["complete"]:
        raise ValueError("Expected a sealed timing report")
    graph = report["target_graph_capture"]
    merged = report.get("merged_target_mlp")
    if (graph or merged) and not include_target_runtime:
        raise ValueError("The downstream driver expects the live eager target verifier")
    settings = report["rom_settings"]
    certificate = settings["tree_certificate"]
    for path, expected in ((settings["path"], settings["sha256"]), (certificate["path"], certificate["sha256"])):
        if file_digest(path) != expected:
            raise ValueError(f"Timing archive changed since evaluation: {path}")
    if report["verifier_sha256"] != source_module("verify")[1] or settings["rom_source_sha256"] != source_module("rom")[1]:
        raise ValueError("Live decoder source changed since the paired timing")
    flags = [
        "--model", report["model"], "--dtype", report["dtype"], "--attn-implementation", report["attention_backend"],
        "--rom", settings["path"], "--rom-dtype", settings["dtype"], "--tree",
        "--k", str(settings["k"]), "--tree-width", str(settings["tree_width"]),
        "--tree-branch-margin", str(settings["tree_branch_margin"]), "--tree-certificate", certificate["path"],
    ]
    if settings["primary_path_first"]:
        flags.append("--primary-path-first")
    if settings["compiled_draft"]:
        flags.append("--compile-drafter")
    if certificate["rank_routing"]:
        flags.append("--tree-rank-routing")
    if certificate["prune_ratio"] is not None:
        flags += ["--tree-prune-ratio", str(certificate["prune_ratio"]),
                  "--tree-protected-depth", str(certificate["protected_depth"])]
    if "tree_query_budget" in settings:
        if file_digest(ROOT / "src/budgeted_beam.py") != settings["budgeted_tree_source_sha256"]:
            raise ValueError("Budgeted tree source changed since the paired timing")
        flags += ["--tree-fanout", str(settings["tree_fanout"]), "--tree-query-budget", str(settings["tree_query_budget"])]
    adaptive_budget = settings.get("adaptive_tree_budget")
    if adaptive_budget is not None:
        if file_digest(adaptive_budget["path"]) != adaptive_budget["sha256"]:
            raise ValueError("Adaptive query policy changed since the paired timing")
        if file_digest(ROOT / "src/dynamic_budget.py") != adaptive_budget["source_sha256"]:
            raise ValueError("Adaptive query source changed since the paired timing")
        flags.extend(("--adaptive-tree-budget", adaptive_budget["path"]))
    if "stacked_kv_source_sha256" in settings:
        if file_digest(ROOT / "src/stacked_cache.py") != settings["stacked_kv_source_sha256"]:
            raise ValueError("Stacked cache source changed since the paired timing")
        flags.append("--stacked-kv")
    if "packed_stage_source_sha256" in settings:
        if file_digest(ROOT / "src/packed_stage.py") != settings["packed_stage_source_sha256"]:
            raise ValueError("Packed stage source changed since the paired timing")
        flags.append("--packed-stage")
    if graph:
        batch, = report["batch_sizes"]
        before = graph[f"rom/B{batch}"]
        if file_digest(ROOT / "src/target_graph.py") != before["source_sha256"]:
            raise ValueError("CUDA graph source changed since the paired timing")
        mode = "both" if f"target/B{batch}" in graph else "rom"
        if before.get("retire_rows"):
            if file_digest(ROOT / "src/retiring_verifier.py") != before["retirement_source_sha256"]:
                raise ValueError("Row retirement source changed since the paired timing")
            mode = "retire"
        flags.extend(("--target-graph", mode, "--target-graph-capacity", str(report["target_graph_capacity"])))
        if before.get("wide_tail"):
            flags.append("--retire-wide")
        if before.get("balanced_caps"):
            if file_digest(ROOT / "src/balanced_retirement.py") != before["balanced_source_sha256"]:
                raise ValueError("Balanced retirement source changed since the paired timing")
            flags.append("--balanced-retirement")
    if merged:
        if file_digest(ROOT / "src/merged_mlp.py") != merged["source_sha256"]:
            raise ValueError("Merged MLP source changed since the paired timing")
        flags.extend(("--merged-mlp", merged["arm"]))
    return flags


def run(timing, reference, output, chunk, *, graph_quality_capacity=None):
    timing = project_output(timing)
    output = project_output(output)
    reference = project_output(reference)
    report = json.loads(timing.read_text(encoding="utf-8"))
    flags = timing_options(report, include_target_runtime=graph_quality_capacity is not None)
    if graph_quality_capacity is not None:
        if "--target-graph" not in flags or flags[flags.index("--target-graph") + 1] != "rom" or report.get("merged_target_mlp"):
            raise ValueError("Expected a sealed ROM-only graph timing condition")
        batch, = report["batch_sizes"]
        graph = report["target_graph_capture"][f"rom/B{batch}"]
        flags[flags.index("--target-graph-capacity") + 1] = str(graph_quality_capacity)
        flags.extend(("--target-graph-widths", *map(str, graph["widths"])))
    reference_manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    protocol = reference_manifest["protocol"]
    if report["model"] != protocol["model"] or any(
        report[key] != protocol[key] for key in ("dtype", "attention_backend", "torch_version", "transformers_version")
    ):
        raise ValueError("Timing and quality reference used different target runtime settings")
    prepare(reference, output)
    plan = {"result_dir": str(output), "gpu": 0, "pause_between_grants_seconds": 3,
            "lock_request_timeout": 180}
    item = {"key": output.name}
    with (output / ".refined-driver.lock").open("a+b") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selection_path = output / "selection.json"
        selection = {
            "paired_timing": str(timing.relative_to(ROOT)), "paired_timing_sha256": file_digest(timing),
            "native_reference": str(reference.relative_to(ROOT)), "rom_argv": flags,
        }
        if selection_path.exists():
            if json.loads(selection_path.read_text()) != selection:
                raise ValueError("Existing downstream run was pinned to another timing condition")
        else:
            save_json(selection_path, selection)
        complete, before = status(output, "rom")
        while not complete:
            locked(plan, f"quality-{output.name}-rom", [
                sys.executable, "-B", "-u", "-m", "benchmarks.downstream", "predict", *flags,
                "--arms", "rom", "--output-dir", str(output), "--batch-size", str(protocol["batch_size"]),
                "--seed", str(protocol["seed"]), "--chunk-size", str(chunk),
                "--gsm8k-budget", str(protocol["budgets"]["gsm8k"]), "--humaneval-budget", str(protocol["budgets"]["humaneval"]),
            ])
            complete, after = status(output, "rom")
            if after == before and not complete:
                raise RuntimeError("Full quality generation stalled between checkpointed grants")
            before = after
            note(f"certified {output.name} ROM GSM8K {after['gsm8k']}/{TOTAL['gsm8k']} "
                 f"HumanEval {after['humaneval']}/{TOTAL['humaneval']}")
        score(plan, item, ["target", "rom"], output=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=ROOT / "results/predeclared/quality-qwen8b")
    parser.add_argument("--output", type=Path, default=ROOT / "results/refined-quality/qwen8b")
    parser.add_argument("--chunk-size", type=int, default=80)
    parser.add_argument("--graph-quality-capacity", type=int, help="Capture enough physical KV slots for the full task budgets")
    args = parser.parse_args()
    run(args.timing, args.reference, args.output, args.chunk_size, graph_quality_capacity=args.graph_quality_capacity)


if __name__ == "__main__":
    main()
