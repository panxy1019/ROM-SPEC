"""Show the measured relationship between true-coordinate prediction and free rollout."""

import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase2.performance_figures import plt, np, render


RAW=Path("results/raw")
STYLES={
    "M0":("Frozen POD", "#2F597F","o"),
    "M1":("Decision-trained coordinates", "#8D76AC","s"),
    "M3P_uniform":("Joint, uniform replay", "#C37B36","D"),
    "M3P_stratified":("Joint, stratified replay", "#249777","^"),
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    path=RAW/"P2-M1-targeted-replay-001"/"summary.json"
    file=json.loads(path.read_text())
    values={x["arm"]:x for x in file["records"] if x["arm"] in STYLES}
    if set(values)!=set(STYLES) or {v["seed"] for v in values.values()}!={98171}:
        raise ValueError("The joint-run figure requires paired arms of the same trained seed")
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.5),layout="constrained")
    for index,(ax,offset) in enumerate(zip(axes,(0,12),strict=True)):
        for name,(label,color,marker) in STYLES.items():
            data=values[name]["anchors"][str(offset)]
            pct=data["O1"]["top1"]*100
            u=data["O4"]["mean_prefix"]
            ax.scatter(pct,u,label=label if index==0 else None,c=color,marker=marker,s=55,zorder=3)
        ax.set(title=f"Anchor +{offset}",xlabel="Top-1 with true coordinates (%)",
               ylabel="Mean correct prefix in BF16 rollout (tokens)")
        ax.grid(alpha=.25)
        ax.set_ylim(.65,1.48)
        ax.set_xlim(26,82)
    axes[0].legend(loc="lower right",frameon=False,fontsize=7)
    render(fig,out,"fig_representation_rollout_gap")
    save_json(out/"figure_sources.json",{str(path):file_digest(path)})


if __name__=="__main__":
    main()
