"""Choose a tree-pruning pilot on calibration data and report held-out planning work."""

import argparse
import csv
import json
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest
from benchmarks.plan_acceptance import choose_windows, run
from src.certificate import StateCertificate
from src.rom import ROMSpec


ROM = Path("artifacts/qwen-scaled.pt")
CERTIFICATE = Path("artifacts/qwen-scaled-tree-certificate.pt")
RESULTS = Path("results/paper_artifacts/tree_certificate")


def utility(row, extra_query_cost):
    # This planning proxy treats incremental target queries as a fraction
    # of the singleton latency. Actual throughput comes from AB/BA timing.
    return (1 + row["matched_mean"]) / (1 + extra_query_cost * (row["mean_query_nodes"] - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=ROM)
    parser.add_argument("--states", type=Path, default=Path("artifacts/qwen-states.pt"))
    parser.add_argument("--certificate", type=Path, default=CERTIFICATE)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--rank-routing", action="store_true")
    parser.add_argument("--wide-search", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    bank = torch.load(args.states, map_location="cpu", weights_only=True, mmap=True)
    rom = ROMSpec.load(args.rom)
    certificate = StateCertificate.load(args.certificate)
    certificate.validate(rom)
    if certificate.metadata["rom_sha256"] != file_digest(args.rom):
        raise ValueError("tree certificate and ROM archive have different digests")
    args.output.mkdir(parents=True, exist_ok=True)
    routing = certificate.routing_parameters("cpu") if args.rank_routing else None
    depth = certificate.metadata["depth"]
    shortlist = certificate.metadata["shortlist_size"]
    records = []
    settings = [(width, flag, 0) for width in (4, 8) for flag in ("ungated", "certificate")]
    settings += [
        (width, value, protect)
        for width in (4, 8)
        for value in (6.0, 10.0, 16.0, 24.0, 48.0, 96.0)
        for protect in (0, 2, 4, 6)
    ]
    margins = (3.0,) if not args.wide_search else (3.0, 6.0, 9.0)
    costs = (.004, .008, .012) if not args.wide_search else (.0005, .0015, .003)
    if args.wide_search:
        settings = [(width, flag, 0) for width in (4, 8) for flag in ("ungated", "certificate")]
        settings += [
            (width, value, protect)
            for width in (4, 8) for value in (24.0, 48.0, 96.0, 160.0, 256.0) for protect in (0, 2, 4)
        ]
    for split in (1, 2):
        indices = choose_windows(bank, split, depth, 160)
        for margin in margins:
            for width, setting, protect in settings:
                use = certificate if setting != "ungated" else None
                cutoff = float(setting) if isinstance(setting, (float, int)) else None
                record = run(rom, bank, indices, depth, width, margin, shortlist, use, cutoff, protect,
                             routing if use is not None else None)
                record.update(split=split, width=width, setting=setting, cutoff=cutoff, protect_depth=protect,
                              branch_margin=margin, rank_routing=bool(routing is not None and use is not None))
                records.append(record)
                print(record, flush=True)
    # Candidate choice uses split 1 only. Keep a sensitivity range for the
    # incremental query cost, since the hardware dependence is material.
    alternatives = [row for row in records if row["split"] == 1 and row["cutoff"] is not None]
    selected = max(alternatives, key=lambda row: sum(utility(row, cost) for cost in costs))
    heldout = next(row for row in records
                   if row["split"] == 2 and row["width"] == selected["width"] and all(row[key] == selected[key] for key in ("setting", "protect_depth", "branch_margin")))
    details = dict(
        selection="Largest mean estimated progress/call across specified incremental query costs on split 1", cost_fractions=costs,
        units="Cost fractions are a planning sensitivity study, with no hardware speed claim.",
        model=str(args.rom), model_sha256=file_digest(args.rom), certificate_sha256=file_digest(args.certificate),
        depth=depth, branch_margin=selected["branch_margin"], shortlist=shortlist,
        selected_calibration=selected, selected_heldout=heldout, observations=records,
    )
    (args.output / "tree_policy_selection.json").write_text(json.dumps(details, indent=2) + "\n")
    with (args.output / "tree_policy_selection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print("Selected", selected, flush=True)
    print("Held out", heldout, flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.55), sharey=True, layout="constrained")
    for split, panel in zip((1, 2), axes):
        for width, color in ((4, "#14727b"), (8, "#554f94")):
            points = [row for row in records if row["split"] == split and row["width"] == width]
            panel.plot([row["mean_query_nodes"] for row in points],
                       [row["matched_mean"] for row in points], "o", ms=4.5, color=color, label=f"Width {width}")
            choice = next((r for r in points if r["width"] == selected["width"] and all(r[key] == selected[key] for key in ("setting", "protect_depth", "branch_margin"))), None)
            if choice:
                panel.scatter(choice["mean_query_nodes"], choice["matched_mean"], s=100,
                              marker="*", color="#bb5c39", label="Selected cutoff", zorder=4)
        panel.set_title("Calibration" if split == 1 else "Held-out")
        panel.set_xlabel("Mean target query nodes per tree")
        panel.grid(alpha=.18)
    axes[0].set_ylabel("Mean matched draft tokens per tree")
    axes[-1].legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle(f"Error-to-margin pruning on aligned {Path(rom.config['target_model']).name} paths")
    for extension in ("svg", "png"):
        fig.savefig(args.output / f"tree_policy_planning.{extension}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
