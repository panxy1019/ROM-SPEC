"""Plot top-one and top-two availability by calibrated error-to-margin ratio."""

import csv
import json
from pathlib import Path

import torch

from benchmarks.fit_rom import load_frozen_head, load_states
from benchmarks.paired_rom import file_digest
from benchmarks.state_certificate import bin_interval, problem_anchors, problem_metadata
from benchmarks.tree_calibration import observe_path
from src.certificate import StateCertificate
from src.rom import ROMSpec


def main():
    root = Path("results/paper_artifacts/tree_certificate_routing")
    archive = Path("artifacts/qwen-scaled-tree-cert-rank-routing.pt")
    rom_path = Path("artifacts/qwen-scaled.pt")
    policy = json.loads((root / "tree_policy_selection.json").read_text())
    if policy["certificate_sha256"] != file_digest(archive) or policy["model_sha256"] != file_digest(rom_path):
        raise ValueError("policy and fitted archives differ")
    certificate = StateCertificate.load(archive)
    rom = ROMSpec.load(rom_path)
    certificate.validate(rom)
    torch.set_num_threads(4)
    bank = load_states(Path("artifacts/qwen-states.pt"))
    metadata = problem_metadata(bank, Path("artifacts/qwen-states.json"))
    shortlist = rom.shortlist_ids(size=policy["shortlist"])
    _, head, bias = load_frozen_head(Path("models/Qwen3-8B"))
    horizon = policy["depth"] + 1
    cutoff = policy["selected_calibration"]["cutoff"]
    limits = sorted({0.0, .5, 1., 2., 4., 8., 16., cutoff, 32., 64., 128., float("inf")})
    result = []
    for split, label in ((1, "Calibration"), (2, "Held-out")):
        _, anchors = problem_anchors(bank, metadata, split, horizon, 1771 + split)
        read = observe_path(rom, bank, anchors, shortlist, head, bias, horizon, 4096, oracle=False)
        scaled = certificate.predict(read["latent"], read["scores"], torch.arange(horizon))
        ratio = scaled / read["margin"]
        reference = read["matched"]
        coverage = read["routing_outcome"]
        generator = torch.Generator().manual_seed(2717 + split)
        draws = torch.randint(len(anchors), (4500, len(anchors)), generator=generator)
        sets = [
            (f"{lo:g}–{hi:g}", reference & ratio.ge(lo) & ratio.lt(hi))
            for lo, hi in zip(limits[:-1], limits[1:])
        ]
        sets.append(("Tie or unavailable", reference & ~ratio.isfinite()))
        assert sum(int(mask.sum()) for _, mask in sets) == int(reference.sum())
        for index, (name, mask) in enumerate(sets):
            eligible = int(mask.sum())
            for arm, goal in (("Top one", coverage.eq(0)), ("Top two", coverage.lt(2))):
                lower, upper = bin_interval(mask, goal, draws)
                result.append(dict(
                    split=label, rank=arm, bin=name, index=index, positions=eligible,
                    problems=int(mask.any(1).sum()), matches=int((mask & goal).sum()),
                    proportion=float((mask & goal).sum() / eligible) if eligible else None,
                    ci95_low=lower, ci95_high=upper,
                ))
    with (root / "tree_acceptance_curve.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 3.8), sharey=True, layout="constrained")
    for label, panel in zip(("Calibration", "Held-out"), axes):
        for offset, rank, color in ((-.12, "Top one", "#14727b"), (.12, "Top two", "#554f94")):
            arm = [row for row in result if row["split"] == label and row["rank"] == rank]
            for row in arm:
                y = row["proportion"]
                if y is None:
                    continue
                x = row["index"] + offset
                if row["ci95_low"] is not None:
                    panel.vlines(x, row["ci95_low"], row["ci95_high"], color=color, alpha=.7)
                panel.scatter(x, y, color=color, s=19, zorder=3)
            panel.scatter([], [], color=color, s=19, label=rank)
        panel.axvline(.5, linestyle=":", color="#c27046", alpha=.8)
        panel.axvline(limits.index(cutoff)-.5, linestyle="--", color="#666e88", alpha=.8)
        panel.set_xticks([row["index"] for row in arm], [f"{row['bin']}\n{row['positions']}" for row in arm],
                         fontsize=7, rotation=25, ha="right")
        panel.set(xlabel="Estimated ε/γ and aligned positions", title=label, ylim=(-.035, 1.04))
        panel.grid(axis="y", alpha=.25)
        panel.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Recorded teacher choice in proposal set")
    axes[-1].legend(frameon=False)
    fig.suptitle("Availability of the target token across tree pruning ratios")
    for extension in ("svg", "png"):
        fig.savefig(root / f"tree_acceptance_curve.{extension}", dpi=300)
    plt.close(fig)
    print(f"Rendered {len(result)} ratio/rank observations with problem-level intervals")


if __name__ == "__main__":
    main()
