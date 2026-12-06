"""Render the archived projection/rollout oracle, including problem-level bootstrap contrasts."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RANKS = np.array([16, 32, 64, 128, 256, 512, 1024])


def main(inpath, out, title=None):
    source = json.loads((inpath/"summary.json").read_text())
    totals = {(r["arm"], r["rank"], r["shortlist"]): r for r in source["metrics"]
              if r["domain"] == "all" and r["depth"] == "all"}
    with (inpath/"positions.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    domains = ("math", "code")
    groups = {d: sorted({r["problem"] for r in rows if r["domain"] == d}) for d in domains}
    group_index = {p: i for i, p in enumerate(sum(groups.values(), []))}
    rng = np.random.default_rng(144713)
    boot = np.concatenate(
        [rng.choice([group_index[p] for p in groups[d]], size=(10000, len(groups[d])), replace=True)
         for d in domains], axis=1)
    arm_keys = [("O0_full_state",4096,"full"), ("O1_full_state",4096,"8192"),
                ("O2_v0",128,"full"), ("O3_v0",128,"8192"), ("O4_v0",128,"full"), ("O5_v0",128,"8192")]
    values = np.zeros((len(arm_keys), len(group_index), 2), dtype=int)
    for row in rows:
        key = (row["arm"], int(row["rank"]), row["shortlist"])
        if key in arm_keys:
            i, j = arm_keys.index(key), group_index[row["problem"]]
            values[i,j,0] += row["hit"]=="True"
            values[i,j,1] += 1
    rates = values[:, boot].sum(axis=2)
    bootstrap = rates[:,:,0] / rates[:,:,1]
    central = values.sum(axis=1)
    theta = central[:,0] / central[:,1]
    interval = np.quantile(bootstrap, [.025,.975], axis=1)
    deltas = {(arm_keys[a][0],arm_keys[b][0]): (theta[a]-theta[b], np.quantile(bootstrap[a]-bootstrap[b],[.025,.975]))
              for a,b in [(2,4),(3,5),(2,3),(4,5)]}
    result = dict(
        unit="problem; resampled within archived source", problems=len(group_index),
        positions=int(central[0,1]), draws=len(boot),
        arms=[dict(arm=arm_keys[i][0], accuracy=theta[i], count=int(central[i,0]), pointwise_ci=interval[:,i].tolist())
              for i in range(len(theta))],
        paired_differences=[dict(lhs=a, rhs=b, delta=delta, pointwise_ci=ci.tolist())
                            for (a,b),(delta,ci) in deltas.items()])
    out.mkdir(parents=True, exist_ok=True)
    (out/"oracle_intervals.json").write_text(json.dumps(result, indent=2)+"\n")

    plt.rcParams.update({"pdf.fonttype":42, "font.size":8.6, "axes.labelsize":8.7})
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(7.35,2.85), gridspec_kw={"width_ratios":[1.04,1]})
    fig.subplots_adjust(left=.075, bottom=.23, top=.80 if title else .86, right=.987, wspace=.32)
    if title:
        fig.suptitle(title, fontsize=10, fontweight="semibold", y=.97)
    ax.plot(RANKS,[float(source["retained_energy"][str(k)])*100 for k in RANKS],
            marker="^",color="#677482",label="Fit state energy")
    ax.plot(RANKS,[totals["O2_refit_POD",int(k),"full"]["winner_accuracy"]*100 for k in RANKS],
            marker="o",color="#14686a",label="Full vocabulary")
    ax.plot(RANKS,[totals["O3_refit_POD",int(k),"8192"]["winner_accuracy"]*100 for k in RANKS],
            marker="s",color="#9C502B",label="8,192 shortlist")
    ax.set(xscale="log", xticks=RANKS, xticklabels=[str(r) for r in RANKS],
           xlabel="POD rank", ylabel="Percent", ylim=(0,103), title="A  Projection oracle")
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    colors = ["#a6adae","#a6adae","#2E7679","#2E7679","#ad6145","#ad6145"]
    bars.bar(np.arange(6), theta*100, color=colors, width=.75,
             yerr=np.maximum(0,np.vstack([theta-interval[0],interval[1]-theta]))*100,
             capsize=2.4, error_kw=dict(lw=.9))
    bars.set(xticks=np.arange(6), xticklabels=["O0\nFull","O1\n8k","O2\nFull","O3\n8k","O4\nFull","O5\n8k"],
             ylabel="Top-1 agreement (%)", ylim=(0,109), xlabel="Full state     Exact POD       Rollout",
             title="B  v0 state and readout comparisons")
    for panel in (ax, bars):
        panel.grid(axis="y", color="#e3e4e5", linewidth=.6)
        panel.set_axisbelow(True)
        panel.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"fig_projection_rollout_oracle.pdf")
    fig.savefig(out/"fig_projection_rollout_oracle.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--title")
    a = cli.parse_args()
    main(a.input,a.output,a.title)
