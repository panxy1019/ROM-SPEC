"""Audit and render the predeclared ROM timing and downstream results."""

import argparse
import csv
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

from benchmarks.paired_rom import ARMS, ROOT, file_digest, project_output, quantiles, save_json


LABEL = {"gsm8k": "GSM8K", "humaneval": "HumanEval", "mt_bench": "MT-Bench",
         "gsm8k_humaneval": "GSM8K + HumanEval"}
COLORS = {1: "#176A71", 4: "#45688D", "target": "#617487", "rom": "#176A71"}
GIB = 1024 ** 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_configuration(plan, item, settings):
    expected = {
        "path": item["rom"], "sha256": item["rom_sha256"], "dtype": plan["rom_dtype"],
        "rank": item["rank"], "basis_mode": item["basis_mode"], "dynamics": item["dynamics"],
        "k": plan["k"], "tree": plan["tree"], "adaptive": plan["adaptive"], "gate": plan["margin"],
        "shortlist_requested_size": None, "rom_source_sha256": plan["source_sha256"]["rom.py"],
    }
    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"{item['key']} ROM setting {key!r} differs from the predeclared policy")


def occupancy(counters):
    result = {}
    for phase in ("prefill", "verify", "draft", "head"):
        active = counters.get(f"{phase}_active_row_tokens")
        total = counters.get(f"{phase}_scheduled_row_tokens")
        if active is None or not total:
            result[phase] = None
        else:
            if not 0 <= active <= total:
                raise ValueError(f"Invalid scheduled work for {phase}")
            result[phase] = active / total
    return result


def timing_rows(plan, item, path, batch):
    report = read(path)
    if not report["complete"]:
        return []
    require_configuration(plan, item, report["rom_settings"])
    if (report["model"] != item["model"] or report["dtype"] != plan["target_dtype"]
            or report["verifier_sha256"] != plan["source_sha256"]["verify.py"]
            or report["batch_sizes"] != [batch] or report["budget"] != plan["timing_budget"]
            or report["repeats"] != plan["timing_repeats"]):
        raise ValueError(f"Paired benchmark protocol mismatch in {path}")
    by_dataset = {}
    for suite, source in report["sources"].items():
        by_dataset.update(source["dataset_counts"])
        by_dataset[suite] = sum(source["dataset_counts"].values())
    if any(by_dataset.get(name) != plan["timing_items_per_domain"] for name in ("gsm8k", "humaneval", "mt_bench")):
        raise ValueError(f"Paired dataset coverage mismatch in {path}")
    return [{
        **row, "report": str(path), "model": item["model"], "model_key": item["key"],
        "example_count": by_dataset[row["dataset_or_suite"]],
        "row_slot_fill": {arm: occupancy(row["counters"][arm]) for arm in ARMS},
    } for row in report["metrics"]]


def quality_rows(plan, item, path):
    report = read(path)
    if not report["complete"]:
        return []
    protocol = report["protocol"]
    if (protocol["model"] != item["model"] or protocol["dtype"] != plan["target_dtype"]
            or protocol["batch_size"] != plan["quality_batch_size"]
            or protocol["budgets"] != {"gsm8k": plan["gsm8k_budget"], "humaneval": plan["humaneval_budget"]}):
        raise ValueError(f"Downstream protocol mismatch in {path}")
    for arm, status in report["arms"].items():
        settings = status["settings"]
        if settings["verifier_sha256"] != plan["source_sha256"]["verify.py"]:
            raise ValueError(f"Verifier digest mismatch in {path}")
        if arm == "rom":
            require_configuration(plan, item, settings)
    rows = []
    for dataset, result in report["scores"].items():
        if result["scope"] != "full":
            raise ValueError(f"Expected full downstream split in {path}")
        rows.append({
            **result, "dataset": dataset, "report": str(path), "model": item["model"],
            "model_key": item["key"], "batch_size": protocol["batch_size"],
            "budget": protocol["budgets"][dataset],
            "row_slot_fill": {arm: occupancy(work) for arm, work in result["decode_work"].items()},
        })
    return rows


def board_samples(directory):
    samples = defaultdict(list)
    for path in sorted(directory.glob("*.gpu-*.csv")):
        job = path.name.split(".gpu-")[0]
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if len(row) != 5:
                    continue
                try:
                    parsed = list(map(float, row[2:]))
                except ValueError:
                    continue
                samples[job].append(parsed)
    return {
        job: {field: quantiles(row[index] for row in values)
              for index, field in enumerate(("gpu_busy_percent", "memory_busy_percent", "memory_used_mib"))}
        for job, values in samples.items()
    }


def collect(plan_path):
    plan = read(plan_path)
    stage = Path(plan["result_dir"])
    paired, quality, pending, native = [], [], [], []
    for item in plan["models"]:
        for batch in (1, 4):
            path = stage / f"paired-{item['key']}-b{batch}.json"
            rows = timing_rows(plan, item, path, batch) if path.exists() else []
            paired.extend(rows)
            if not rows:
                pending.append(str(path))
        if item["quality"]:
            directory = stage / f"quality-{item['key']}"
            path = directory / "scores.json"
            rows = quality_rows(plan, item, path) if path.exists() else []
            if not rows:
                pending.append(str(path))
                target = directory / "scores.target.json"
                if target.exists():
                    rows = quality_rows(plan, item, target)
            quality.extend(rows)
            native_path = stage / f"native-{item['key']}.json"
            if native_path.exists():
                native.append({"file": str(native_path), **read(native_path)})
    return {
        "complete": not pending, "policy_path": str(plan_path.resolve()), "policy_sha256": file_digest(plan_path),
        "policy": plan, "paired": paired, "quality": quality, "native": native,
        "pending": pending, "board_utilization": board_samples(stage / "logs"),
    }


def interval(item):
    return "—" if item is None else f"{item['median']:.3f} [{item['q1']:.3f}, {item['q3']:.3f}]"


def point(value):
    return "—" if value is None else f"{value:.3f}"


def gib(value):
    return "—" if value is None else f"{value / GIB:.2f}"


def markdown(report):
    policy = report["policy"]
    rows = [
        "# Predeclared ROM evaluation",
        "",
        "The ROM uses a rank-128 basis on final-layer states, SwiGLU dynamics, a float32 full vocabulary head, "
        "K=4, tree verification, and an adaptive numeric margin of 0.25. The margin is "
        "an empirical heuristic. The target verifies each committed token.",
        "",
        f"The paired timing uses {policy['timing_items_per_domain']} prompts per domain, "
        f"{policy['timing_budget']} fixed generated tokens, and {policy['timing_repeats']} AB/BA repeats. "
        f"Downstream uses B={policy['quality_batch_size']} with independent EOS stopping and a "
        f"{policy['gsm8k_budget']}-token GSM8K and {policy['humaneval_budget']}-token HumanEval budget.",
        "",
        "NVIDIA board busy percentages are sampled across locked subprocesses, including model load and warmup. "
        "Decoder row-slot fill uses active and scheduled slots. Kernel-level SM warp occupancy is unavailable.",
        "",
        "## Paired performance",
        "",
        "| Model | Dataset | B | Prompts | Speedup median [Q1,Q3] | Target tok/s | ROM tok/s | Exact tokens | "
        "Exact sequences | Match / emitted | Draft incl head / target step median [Q1,Q3] | Target / ROM peak GiB | "
        "Verify slot fill target / ROM |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["paired"]:
        work = row["counters"]["rom"]
        pivot = row["profile"]["draft_plus_head_per_rollout_ratio"]
        rows.append(
            f"| {Path(row['model']).name} | {LABEL[row['dataset_or_suite']]} "
            f"| {row['batch_size']} | {row['example_count']} | {interval(row['speedup'])} "
            f"| {row['tokens_per_second']['target']:.1f} | {row['tokens_per_second']['rom']:.1f} "
            f"| {row['exact_tokens']}/{row['generated_tokens']} | {row['exact_sequences']}/{row['sequences']} "
            f"| {work.get('matched_draft',0)}/{row['generated_tokens']} | {interval(pivot)} "
            f"| {gib(row['peak_vram_bytes']['target'])} / {gib(row['peak_vram_bytes']['rom'])} "
            f"| {point(row['row_slot_fill']['target']['verify'])} / {point(row['row_slot_fill']['rom']['verify'])} |"
        )
    rows.extend((
        "",
        "Paired target peaks include the resident ROM. The JSON includes the estimated target-only peaks.",
        "",
        "## Full downstream quality",
        "",
        "| Model | Dataset | B | Arm | Passed / total | Exact sequences across arms | Emitted tokens "
        "| Matched drafts | Hit token budget | Verify slot fill |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ))
    for row in report["quality"]:
        parity = row["token_exact_sequences"]
        parity_label = "—" if parity is None else f"{parity}/{row['examples']}"
        for arm, score in row["methods"].items():
            work = row["decode_work"][arm]
            rows.append(
                f"| {Path(row['model']).name} | {LABEL[row['dataset']]} | {row['batch_size']} "
                f"| {arm} | {score['passed']}/{row['examples']} "
                f"| {parity_label} | {work['emitted_tokens']} "
                f"| {work.get('matched_draft',0)} | {score['stops'].get('budget',0)} "
                f"| {point(row['row_slot_fill'][arm]['verify'])} |"
            )
    format_rows = [row for row in report["quality"] if row.get("secondary_format_sensitivity")]
    if format_rows:
        rows.extend((
            "", "## Secondary GSM8K format sensitivity", "",
            "The predeclared secondary rules apply only to responses that the frozen primary rubric "
            "could not parse. The primary scores above remain under their original rubric.",
            "", "| Model | Arm | Primary-unparseable | Recovery | Wrong | Abstention |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ))
        for row in format_rows:
            for arm, counts in row["secondary_format_sensitivity"].items():
                rows.append(
                    f"| {Path(row['model']).name} | {arm} | {sum(counts.values())} "
                    f"| {counts['recovery']} | {counts['wrong']} | {counts['abstention']} |"
                )
    rows.extend((
        "", "## Board utilization", "",
        "| Locked job | Samples | GPU busy % median [Q1,Q3] | Memory busy % median [Q1,Q3] |",
        "| --- | ---: | ---: | ---: |",
    ))
    for job, metrics in report["board_utilization"].items():
        busy = metrics["gpu_busy_percent"]
        rows.append(f"| {job} | {busy['n']} | {interval(busy)} | {interval(metrics['memory_busy_percent'])} |")
    rows.extend(("", "## Native static-cache controls", ""))
    for run in report["native"]:
        rows.append(f"- {Path(run['model']).name} matched {run['exact_sequences']}/{run['examples']} "
                    f"sequences, with {run['native_eos_cases']} native EOS stops.")
    if report["pending"]:
        rows.extend(("", "## Pending reports", ""))
        rows.extend(f"- {name}" for name in report["pending"])
    return "\n".join(rows) + "\n"


def save_figure(fig, output, name):
    for extension in ("svg", "png"):
        fig.savefig(output / f"{name}.{extension}", dpi=300, bbox_inches="tight", pad_inches=.15)


def paired_plot(plt, output, rows):
    selected = [row for row in rows if row["dataset_or_suite"] != "gsm8k_humaneval"]
    if not selected:
        return
    count = len(selected)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, max(4.0, 1.7 + .32 * count)), sharey=True,
                             gridspec_kw={"wspace": .14})
    fig.subplots_adjust(left=.32, right=.98, bottom=.12, top=.80 if count < 8 else .83)
    labels = [
        f"{Path(row['model']).name} · {LABEL[row['dataset_or_suite']]}\n"
        f"B={row['batch_size']} · {row['example_count']} prompts"
        for row in selected
    ]
    for col, ax in enumerate(axes):
        upper = [row["profile"]["draft_plus_head_per_rollout_ratio"]["q3"]
                 for row in selected if row["profile"]["draft_plus_head_per_rollout_ratio"]]
        if col == 0 or (upper and max(upper) >= .8):
            ax.axvline(1 if col == 0 else 100, color="#647485", linewidth=1, linestyle="--", zorder=0)
        ax.grid(axis="x", color="#E1E8EC", linewidth=.7, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=8)
        ax.set_title(("Paired speedup (×)", "Draft with head (% of one target step)")[col],
                     loc="left", fontsize=10, weight="bold", pad=10)
        for idx, row in enumerate(selected):
            value = row["speedup"] if col == 0 else row["profile"]["draft_plus_head_per_rollout_ratio"]
            color = COLORS[row["batch_size"]]
            if value is None:
                ax.text(.03, idx, "—", transform=ax.get_yaxis_transform(), va="center", color="#828C95")
                continue
            scale = 100 if col else 1
            mid, low, high = (scale * value[key] for key in ("median", "q1", "q3"))
            ax.errorbar(mid, idx, xerr=[[mid - low], [high - mid]], color=color, fmt="o",
                        markersize=4.5, capsize=3, elinewidth=1.3)
        ax.set_xlim(left=0)
    axes[0].set_yticks(range(count), labels)
    axes[0].set_ylim(count - .5, -.5)
    fig.text(.025,.969,"ROM speculative decoding on paired prompts",fontsize=15,
             weight="bold",va="top",color="#182C3A")
    fig.text(.025,.92,"Median and interquartile interval · K=4 · 48 output tokens · heuristic margin 0.25",
             fontsize=9,va="top",color="#52606A")
    save_figure(fig, output, "rom_paired_comparison")
    plt.close(fig)


def quality_plot(plt, output, rows, *, filename="rom_downstream_quality",
                 subtitle="B=16 · EOS stopping · frozen greedy chat protocol"):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8.5, max(3.7, 2.0 + .53 * len(rows))))
    fig.subplots_adjust(left=.34, right=.95, top=.74, bottom=.15)
    for idx, row in enumerate(rows):
        for arm, value in row["methods"].items():
            shift = .11 if arm == "rom" else -.11
            ax.scatter(100 * value["score"], idx + shift, color=COLORS[arm], zorder=3, s=35,
                       label={"target": "Native", "rom": "ROM-Spec"}[arm] if idx == 0 else None)
            ax.annotate(f"{value['passed']}/{row['examples']}", (100 * value["score"], idx + shift),
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                        color=COLORS[arm])
    ax.set_yticks(range(len(rows)), [
        f"{Path(row['model']).name}\n{LABEL[row['dataset']]} · {row['examples']} tasks"
        for row in rows
    ], fontsize=8)
    ax.set_ylim(len(rows) - .5, -.5)
    ax.set_xlim(0, 109)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("GSM8K accuracy or HumanEval pass@1 (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.22), fontsize=9)
    ax.grid(axis="x", color="#E1E8EC", linewidth=.7, zorder=0)
    fig.text(.025,.97,"Full downstream quality",fontsize=15,weight="bold",va="top",color="#182C3A")
    fig.text(.025,.888,subtitle,fontsize=9,va="top",color="#52606A")
    save_figure(fig, output, filename)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "runtime" / "predeclared" / "policy.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "paper_artifacts")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    report = collect(args.plan)
    output = project_output(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "rom_evaluation.json", report)
    (output / "rom_evaluation.md").write_text(markdown(report), encoding="utf-8")
    if not args.summary_only:
        with tempfile.TemporaryDirectory(dir=ROOT / "runtime" / "tmp") as config:
            os.environ.setdefault("MPLCONFIGDIR", config)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
            paired_plot(plt, output, report["paired"])
            quality_plot(plt, output, report["quality"])
    print(f"Saved {len(report['paired'])} paired and {len(report['quality'])} quality rows")


if __name__ == "__main__":
    main()
