"""Vector summary of draft learning and held-out continuous batching."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS={"AR3":"#006e9d","C2":"#c64b22","AR2":"#4b8c47","A4":"#855496",
        "native":"#536170","rom":"#677e30","rom_ft":"#b07860","dflash":"#6e45a4",
        "eagle3":"#be6f13","dspark":"#b8323f","v3":"#006e9d"}


def plot(data,names,target: Path):
    style={"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
           "axes.labelcolor":"#1f2933","xtick.color":"#1f2933","ytick.color":"#1f2933","svg.fonttype":"none"}
    with plt.rc_context(style):
        fig,axes=plt.subplots(1,3,figsize=(13.8,3.9),layout="constrained")
        first,second,third=axes
        for arm in data["training"]:
            name=arm["arm"]
            if arm["run"] not in ("P4-R3-256-affine-main-001","P4-R3-256-warm-main-001"):
                continue
            curve=arm["validation"]
            label={"AR3":"Attention + affine","C2":"Attention without affine",
                   "AR2":"Warm-start attention","A4":"Distilled ROM"}[name]
            xs=[v["update"] for v in curve]
            first.plot(xs,[v["all"] for v in curve],label=label,c=COLORS[name],marker="o",ms=3)
            first.plot(xs,[v["late"] for v in curve],c=COLORS[name],alpha=.62,ls="--")
        first.set(xlabel="Optimizer updates",ylabel="Accepted draft tokens per tree",title="D1 development learning")
        first.legend(frameon=False,fontsize=7,loc="lower right")
        first.text(.05,.95,"Dashed = offsets ≥128",transform=first.transAxes,va="top",fontsize=8)
        conf=data["confirmation"]
        shape=next(iter(conf["arms"]["v3"]["scores"]))
        for arm,r in conf["arms"].items():
            if arm not in ("v3","Q6","A0FT") and not arm.startswith(("C2","A4")):
                continue
            full=r["scores"][shape]["metrics"]["all"]
            ys=np.array(full["survival"],dtype=float)
            k="rom" if arm=="Q6" else "rom_ft" if arm=="A0FT" else "C2" if arm.startswith("C2") else (
                "A4" if arm.startswith("A4") else "v3")
            second.plot(np.arange(1,len(ys)+1),ys,ls="-" if arm=="v3" else "--",
                        color=COLORS[k],lw=2.3 if arm=="v3" else 1.2,marker="o",ms=3,
                        label=names["v3"] if arm=="v3" else arm)
        second.set(xlabel="Free-rollout depth",ylabel="Probability all tokens match",title="Independent 512-task confirmation",
                   xticks=np.arange(1,9),ylim=(0,1))
        second.legend(frameon=False,fontsize=7)
        rates=data["natural"]["rates"]
        x=[r["rate"] for r in rates]
        for arm in ("native","rom","rom_ft","dflash","eagle3","dspark","v3"):
            y=[r["arms"][arm]["median"]["slo_tokens_s"] for r in rates]
            third.plot(x,y,marker="o",c=COLORS[arm],label=names[arm],ms=4 if arm=="v3" else 3,
                       lw=2.5 if arm=="v3" else 1.25)
        third.set(xlabel="Offered requests per second",ylabel="SLO-qualified tokens per second",
                  title="Real natural-EOS batch service",xticks=x,xticklabels=[f"{i:.1f}" for i in x])
        third.legend(frameon=False,fontsize=7,ncol=2)
        for ax in axes:
            ax.grid(axis="y",color="#d9e0e5",linewidth=.6,zorder=0)
            ax.set_axisbelow(True)
        fig.savefig(target,metadata={"Title":"ROM-Spec v3 learning, confirmation and service"})
        plt.close(fig)
