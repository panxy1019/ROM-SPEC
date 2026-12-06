"""Main-text figure of archived matched-size representation measurements."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/final-dense/summary.json"
OUT = ROOT / "results/paper_artifacts/icml_latex/figures/fig_pod_dense.pdf"


def main():
    data = json.loads(SOURCE.read_text())
    online = data["online"]["batches"]
    heads = data["head_median_microseconds"]
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8.5})
    fig, (acc, latency) = plt.subplots(1, 2, figsize=(6.75, 2.03))
    fig.subplots_adjust(left=.10, right=.992, bottom=.20, top=.80, wspace=.40)
    for j, (arm, color) in enumerate([("pod", "#236972"), ("dense", "#916441")]):
        delta = (j-.5)*.35
        kwargs = dict(width=.34, color=color, label=arm.upper())
        values = [online[str(b)]["arms"][arm]["drafts_per_active_pass"] for b in (1, 4)]
        acc.bar(np.arange(2)+delta, values, **kwargs)
        keys = ["1/float32", "1/bfloat16", "4/float32", "4/bfloat16"]
        latency.bar(np.arange(4)+delta, [heads[k][arm] for k in keys], **kwargs)
    acc.set(xticks=[0,1], xticklabels=["B = 1", "B = 4"], ylabel="Matches per active pass",
            ylim=(0,.21))
    latency.set(xticks=range(4), xticklabels=["B=1\nFP32","B=1\nBF16","B=4\nFP32","B=4\nBF16"],
                ylabel="Readout latency (µs)")
    for ax in (acc,latency):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",linewidth=.4,color="#d6d9db")
        ax.set_axisbelow(True)
    handles, labels = acc.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.savefig(OUT)
    plt.close(fig)


if __name__ == "__main__":
    main()
