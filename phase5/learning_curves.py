"""Plot the paired development learning histories for the three Phase V routes."""

import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json


RAW = Path("results/raw")
RUNS = {
    "warm": (
        "P5-R4-D20-C2-shared-late-001",
        "P5-R3-D20-student-dspark-r2048-001",
        "P5-R4-D20-eagle-shared-late-001",
    ),
    "full": (
        "P5-R4-full-d20-fit-c2-001",
        "P5-R4-full-d20-fit-dspark-001",
        "P5-R4-full-d20-fit-eagle-001",
    ),
    "scaling": (
        "P5-R6-eagle-fit-d20-001",
        "P5-R6-eagle-fit-d50-001",
    ),
}


def load(path, sources):
    sources[str(path)] = file_digest(path)
    return json.loads(path.read_text(encoding="utf-8"))


def point(step, all_metrics, late_metrics, field):
    return dict(step=step, all=all_metrics[field], late=late_metrics[field],
                all_anchors=all_metrics["anchors"], late_anchors=late_metrics["anchors"])


def c2_curves(run, sources):
    recipe = load(run / "fit_protocol.json", sources)
    stats = load(run / "fit_summary.json", sources)
    period, budget = recipe["eval_every"], recipe["updates"]
    arms = {}
    for name, label in (("C2Local", "Local history"), ("C2G", "Local + global summaries")):
        rows = []
        for step in [*range(period, budget, period), budget]:
            metrics = load(run / f"{name}-val-{step:05d}.json", sources)["metrics"]
            rows.append(point(step, metrics["all"], metrics["late_offsets_128plus"], "tree_accepted"))
        arm = stats["arms"][name]
        arms[name] = dict(label=label, trainable_parameters=arm["trainable_params"],
                          best_step=arm["periodic_best_dev"]["update"], points=rows)
    return dict(name="Independent C2", run=run.name, arms=arms, batch=recipe["batch"],
                steps=budget, train_index_sha256=recipe["train_index_sha256"])


def student_curves(run, title, sources, *, late_scope="late_128"):
    stats = load(run / "student_fit.json", sources)
    arms, teacher = {}, None
    for name, label in (("operator", "POD/operator init."), ("learned", "Learned init.")):
        arm = stats["arms"][name]
        evaluations = [(row["step"], row["eval"], row["scored_training_positions"])
                       for row in arm["curves"]]
        if arm["initial_dev"] is not None:
            evaluations.insert(0, (0, arm["initial_dev"], 0))
        rows = []
        for step, metrics, scored_positions in evaluations:
            all_metrics, late = metrics["all"], metrics[late_scope]
            current_teacher = (all_metrics["teacher_A"], late["teacher_A"])
            if teacher is None:
                teacher = current_teacher
            if teacher != current_teacher:
                raise ValueError(f"The frozen teacher endpoint changed during {run.name}")
            rows.append(dict(**point(step, all_metrics, late, "A"), scored_training_positions=scored_positions))
        arms[name] = dict(label=label, trainable_parameters=arm["trainable_parameters"],
                          best_step=arm["best_step"], points=rows)
    if arms["operator"]["trainable_parameters"] != arms["learned"]["trainable_parameters"]:
        raise ValueError(f"The student initialization controls have different sizes in {run.name}")
    recipe = stats["recipe"]
    return dict(name=title, run=run.name, arms=arms, batch=recipe["batch"], steps=recipe["steps"],
                train_index_sha256=recipe.get("train_index_sha256"),
                initial_weights=stats.get("initial_weights", {}),
                teacher=dict(all=teacher[0], late=teacher[1]))


def collect(stage):
    runs = [RAW / name for name in RUNS[stage]]
    for run in runs:
        if (run / "status").read_text().strip() != "passed":
            raise ValueError(f"Learning curves require a completed two-arm fit at {run}")
    sources = {}
    late_offset = 512 if stage == "scaling" else 128
    if stage == "scaling":
        panels = [student_curves(run, label, sources, late_scope="late_512")
                  for run, label in zip(runs, ("D20 continuation", "D50 continuation"), strict=True)]
    else:
        c2, dspark, eagle = runs
        panels = [
            c2_curves(c2, sources),
            student_curves(dspark, "POD-DSpark", sources),
            student_curves(eagle, "POD-EAGLE-3", sources),
        ]

    def cases(arm):
        return [(p["step"], p["all_anchors"], p["late_anchors"]) for p in arm["points"]]

    for panel in panels:
        left, right = panel["arms"].values()
        if cases(left) != cases(right) or cases(left)[-1][0] != panel["steps"]:
            raise ValueError(f"The development endpoint schedule differs in {panel['run']}")
    if stage == "full":
        contracts = {(p["train_index_sha256"], p["steps"], p["batch"]) for p in panels}
        if len(contracts) != 1 or any(p["train_index_sha256"] is None for p in panels):
            raise ValueError("The full D20 curves require the shared data index and update budget")
    if stage == "scaling":
        d20, d50 = panels
        if (d20["batch"] != d50["batch"] or d20["steps"] != d50["steps"]
                or d20["teacher"] != d50["teacher"]
                or set(d20["initial_weights"]) != {"operator", "learned"}
                or d20["initial_weights"] != d50["initial_weights"]
                or any(cases(old) != cases(new) or old["points"][0]["step"] != 0
                       or old["trainable_parameters"] != new["trainable_parameters"]
                       for old, new in zip(d20["arms"].values(), d50["arms"].values(), strict=True))):
            raise ValueError("Scaling curves need shared development anchors, warm starts and budgets")
    return dict(stage=stage, panels=panels, sources=sources, late_offset=late_offset,
                scope=f"Development trajectories. Dashed curves use offsets of at least {late_offset}. "
                      "Teacher means describe the same development cohort as the student curves.")


def plot(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        count = len(data["panels"])
        fig, axes = plt.subplots(1, count, figsize=(4 * count, 3.7), layout="constrained",
                                 sharey=data["stage"] == "scaling")
        title = {
            "full": "Full D20 development learning",
            "warm": "Warm-stage development learning",
            "scaling": "EAGLE development learning at matched continuation budgets",
        }[data["stage"]]
        fig.suptitle(title, fontsize=12)
        late_offset = data.get("late_offset", 128)
        for panel, ax in zip(data["panels"], axes, strict=True):
            for arm, color in zip(panel["arms"].values(), ("#006e9d", "#bd4d21"), strict=True):
                rows = arm["points"]
                updates = [row["step"] for row in rows]
                ax.plot(updates, [row["all"] for row in rows], color=color, marker="o",
                        markersize=3, label=arm["label"])
                ax.plot(updates, [row["late"] for row in rows], color=color, linestyle="--")
            if "teacher" in panel:
                ax.axhline(panel["teacher"]["all"], color="#5d6a73", linestyle=":",
                           label="Teacher (all anchors)")
            late = Line2D([], [], color="#5d6a73", linestyle="--", label=f"Offsets ≥{late_offset}")
            handles, _ = ax.get_legend_handles_labels()
            ax.legend(handles=[*handles, late], loc="best", frameon=False, fontsize=8)
            ax.set(title=panel["name"], xlabel="Optimizer updates", ylim=(0, None))
            ax.grid(axis="y", color="#dfe4e8", linewidth=.6)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Mean accepted draft tokens")
        fig.savefig(path, metadata={"Title": title, "CreationDate": None})
        plt.close(fig)


def write(output, stage):
    data = collect(stage)
    table, figure = output / "learning_curves.json", output / "learning_curves.pdf"
    save_json(table, data)
    plot(data, figure)
    return {path.name: file_digest(path) for path in (table, figure)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=RUNS)
    args = parser.parse_args()
    print(write(Path(os.environ["ROM_NEXT_RUN"]), args.stage), flush=True)


if __name__ == "__main__":
    main()
