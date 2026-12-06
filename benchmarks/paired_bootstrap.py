"""Resample whole paired timing batches within each benchmark dataset."""

import csv
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import median

from benchmarks.paired_rom import ROOT


def bootstrap(pairs, samples=3000, seed=17921):
    strata = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        unit = tuple(pair["prompt_ids"])
        strata[pair["dataset"]][unit].append(pair["target"]["wall_seconds"] / pair["rom"]["wall_seconds"])
    draws = [list(units.values()) for _, units in sorted(strata.items())]
    randomizer = random.Random(seed)
    statistics = []
    for _ in range(samples):
        values = []
        for units in draws:
            for _ in units:
                values.extend(randomizer.choice(units))
        statistics.append(median(values))
    statistics.sort()
    return sum(map(len, draws)), statistics[int(.025 * samples)], statistics[int(.975 * samples)]


def main():
    root = ROOT / "results"
    sources = [*(root / "certified-tree").glob("tree-*.json"),
               *(root / "transfer-study").glob("*/tree-*.json"),
               *root.glob("llama-budgeted-independent-b*.json"),
               *root.glob("paired-qwen-refined-original-b*.json"),
               *root.glob("paired-scaled-tensor-beam-b*.json")]
    report = []
    for source in sorted(sources):
        if not source.is_file():
            continue
        raw = json.loads(source.read_text(encoding="utf-8"))
        if not raw["complete"]:
            continue
        for metric in raw["metrics"]:
            if metric["dataset_or_suite"] != "gsm8k_humaneval":
                continue
            batch = metric["batch_size"]
            pairs = [pair for pair in raw["pairs"] if pair["batch_size"] == batch and
                     pair["dataset"] in ("gsm8k","humaneval")]
            units, low, high = bootstrap(pairs)
            report.append({
                "model": Path(raw["model"]).name, "batch": batch, "condition": source.stem,
                "distinct_paired_batches": units, "paired_repeats": len(pairs),
                "median": metric["speedup"]["median"], "q1": metric["speedup"]["q1"], "q3": metric["speedup"]["q3"],
                "cluster_bootstrap_low": low, "cluster_bootstrap_high": high,
            })
    if report:
        output = root / "paper_artifacts/paired_prompt_bootstrap.csv"
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
        print(f"Bootstrap completed on {len(report)} timed conditions")


if __name__ == "__main__":
    main()
