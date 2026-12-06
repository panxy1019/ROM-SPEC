"""Export two vector plots from frozen prompt and real serving receipts."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = dict(native="#64748b", rom="#2563eb", rom_ft="#0891b2", v2="#be123c",
               dflash="#a16207", eagle3="#047857", dspark="#6d28d9")
NAMES = dict(native="Native", rom="Original Q6", rom_ft="Q6 retrained", v2="Context B3",
             dflash="DFlash", eagle3="EAGLE-3", dspark="DSpark (static)")


def save(fig, path):
    fig.savefig(path, metadata={"Creator": "ROM-Spec Phase III experiment pipeline"}, bbox_inches="tight")
    plt.close(fig)


def survival(paths, out):
    # Group all available anchors and training seeds by held-out prompt before resampling.
    shown = {"A0": "Original Q6", "A0-FT": "Q6 retrained",
             "B3": "Context B3", "B3-shuffle": "B3 shuffled context"}
    colors = [PALETTE["rom"], PALETTE["rom_ft"], PALETTE["v2"], "#6b7280"]
    rows = {arm: {} for arm in shown}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["arm"] not in rows:
                    continue
                if not all(row["available"]):
                    raise ValueError("This complete-trajectory figure requires equal depth support")
                rows[row["arm"]].setdefault(row["prompt_id"], []).append(
                    (row["chain_match"], row["q6_accepted"]))
    ids = sorted(rows["A0"])
    if len(ids) != 64 or any(set(by_id) != set(ids) for by_id in rows.values()):
        raise ValueError("Unpaired prompt support")
    draws = np.random.default_rng(290311).integers(len(ids), size=(7500, len(ids)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.3, 3.1), layout="constrained", width_ratios=(1.5, 1))
    for color, (arm, label) in zip(colors, shown.items(), strict=True):
        data = [
            (np.asarray([chain for chain, _ in rows[arm][prompt]]).mean(axis=0),
             np.mean([tree for _, tree in rows[arm][prompt]]))
            for prompt in ids
        ]
        chain = np.stack([row[0] for row in data])
        depths = np.arange(1, chain.shape[1]+1)
        point = chain.mean(axis=0)
        low, high = np.quantile(chain[draws].mean(axis=1), (.025, .975), axis=0)
        left.plot(depths, 100*point, color=color, lw=1.8, marker="o", ms=3, label=label,
                  ls="--" if arm.endswith("shuffle") else "-")
        left.fill_between(depths, 100*low, 100*high, alpha=.07, color=color, linewidth=0)
        tree = np.asarray([row[1] for row in data])
        avg = tree.mean()
        lo, hi = np.quantile(tree[draws].mean(axis=1), (.025, .975))
        y = list(shown).index(arm)
        right.errorbar(avg, y, xerr=[[avg-lo], [hi-avg]], fmt="o", ms=5,
                       color=color, elinewidth=1.5, capsize=3)
    left.set(xlabel="Consecutive verified draft depth", ylabel="Surviving prefixes (%)", xticks=np.arange(1, 9))
    right.set(xlabel="Accepted draft tokens per anchor", yticks=np.arange(4), yticklabels=list(shown.values()))
    right.invert_yaxis()
    left.legend(loc="upper right", frameon=False, fontsize=8)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=.2)
    save(fig, out / "closed_loop_survival.pdf")


def serving(path, out):
    whole = json.loads(path.read_text())
    if whole["workload"] != "natural" or whole["diagnostic"]:
        raise ValueError("Need the sealed natural service results")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.7, 3.2), layout="constrained")
    rates = [row["rate"] for row in whole["rates"]]
    for arm, label in NAMES.items():
        if arm not in whole["rates"][0]["arms"]:
            continue
        points = [row["arms"][arm]["median"] for row in whole["rates"]]
        g = [point["slo_tokens_s"] for point in points]
        ttft = [1000*point["ttft_s_p95"] for point in points]
        style = dict(color=PALETTE[arm], label=label, marker="o", ms=3.4, lw=1.5)
        left.plot(rates, g, **style)
        right.plot(g, ttft, **style)
    left.set(xlabel="Offered requests/s", ylabel="SLO-qualified output tokens/s", xticks=rates)
    left.set_xticklabels([f"{rate:.2f}" for rate in rates])
    right.set(xlabel="SLO-qualified output tokens/s", ylabel="P95 time to first token (ms)")
    right.axhline(1000*whole["ttft_slo_s"], color="#9ca3af", ls=":", lw=1)
    left.legend(frameon=False, ncol=2, fontsize=7)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=.2)
    save(fig, out / "natural_serving_curves.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-rows", type=Path, nargs="+")
    parser.add_argument("--serving", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path(os.environ["ROM_NEXT_RUN"])
    if args.paired_rows:
        survival(args.paired_rows, out)
    if args.serving:
        serving(args.serving, out)


if __name__ == "__main__":
    main()
