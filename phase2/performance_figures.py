"""Render vector diagnostics from recorded engine data with source fingerprints."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from benchmarks.paired_rom import file_digest, save_json


RAW = Path("results/raw")
STYLES = {
    "native": ("Native AR", "#637184", "o"),
    "dflash": ("DFlash", "#B45C1B", "s"),
    "eagle3": ("EAGLE-3", "#8871BB", "^"),
    "rom8": ("ROM Q8", "#217D6B", "o"),
    "rom16": ("ROM Q16", "#3B9D8C", "^"),
    "rom28": ("ROM Q28", "#8FC9B9", "v"),
}
plt.rcParams.update({"svg.fonttype":"none","pdf.fonttype":42,"font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"grid.alpha":.2,"axes.titleweight":"regular"})


def render(fig,out,name):
    for ext in ("pdf","svg"):
        fig.savefig(out/f"{name}.{ext}",bbox_inches="tight",facecolor="white")
    plt.close(fig)


def common(report,out):
    stats=report["summary"]
    draws=report["original_and_rerun"]
    modes=("native","dflash","eagle3","rom8","rom16","rom28")
    fig,axes=plt.subplots(1,3,figsize=(11.8,3.0),layout="constrained")
    for name in modes:
        label,color,mark=STYLES[name]
        selected=[r for r in stats if r["arm"]==name]
        rates=[r["rate"] for r in selected]
        for axis, Y, field, caption in (
                (axes[0],"raw_median","raw_tokens_s","Delivered tokens/s"),
                (axes[1],"goodput_median","slo_tokens_s","SLO-qualified tokens/s"),
                (axes[2],None,"ttft_p95_s","P95 TTFT (s)"),
        ):
            grid=draws[name]["rerun"].values()
            by_rate=[[record[field] for record in grid if record["rate"]==rate] for rate in rates]
            center=[median(cell) for cell in by_rate] if Y is None else [r[Y] for r in selected]
            for x, samples in zip(rates,by_rate,strict=True):
                axis.scatter([x]*len(samples),samples,marker=mark,s=15,alpha=.3,color=color,zorder=2)
            axis.plot(rates,center,color=color,marker=mark,label=label,linewidth=1.7,markersize=4,zorder=3)
            axis.set(xlabel="Offered requests/s",ylabel=caption,xticks=np.round(rates,2))
            axis.grid(axis="y")
    axes[2].axhline(1.,color="#333",linestyle=":",linewidth=1)
    axes[1].legend(loc="upper left",fontsize=8,frameon=False)
    render(fig,out,"fig_common_eager_serving")


def efficiency(report,out):
    data=report["original_and_rerun"]
    cells=[]
    for key in ("native","dflash","eagle3","rom8","rom16","rom28"):
        rates=sorted({item["rate"] for item in data[key]["rerun"].values()})
        high=[item for item in data[key]["rerun"].values() if item["rate"]==rates[-1]]
        cells.append((key,high))
    categories=("ok","ttft","tpot","both")
    colors=("#217D6B","#D1913C","#AD6F80","#606678")
    names=("Meets both","TTFT miss only","TPOT miss only","Both miss")
    fig,ax=plt.subplots(figsize=(6.6,2.8),layout="constrained")
    position=np.arange(len(cells))
    lower=np.zeros(len(cells))
    for key,color,name in zip(categories,colors,names,strict=True):
        mean=np.array([np.mean([row["by_reason_tokens"][key]/sum(row["by_reason_tokens"].values()) for row in r])
                       for _,r in cells])
        ax.bar(position,mean,bottom=lower,color=color,label=name)
        lower+=mean
    ax.set(xticks=position,xticklabels=[STYLES[key][0] for key,_ in cells],
           ylabel="Fraction of output tokens",ylim=(0,1.04))
    ax.legend(loc="upper left",bbox_to_anchor=(0,1.20),ncol=4,frameon=False)
    render(fig,out,"fig_eager_high_slo_decomposition")


def surface(files,out):
    fig,axes=plt.subplots(1,2,figsize=(9,3.1),layout="constrained")
    colors=plt.get_cmap("tab10")
    for i,path in enumerate(files):
        report=json.loads(path.read_text())
        spec=report["protocol"]
        cap=spec["q"] if spec["q"] else 8 if spec["arm"]=="rom8" else 1
        name= f"Q{cap}, K{spec['depth']}, fanout {spec['lanes']}" if cap>1 else "Native AR"
        for ctx,axis in zip((120,768),axes,strict=True):
            points=[r for r in report["cells"] if r["input_length"]==ctx]
            if len(points)!=3:
                raise ValueError(f"{path} omits a controlled batch")
            points=sorted(points,key=lambda r:r["batch"])
            X=np.arange(len(points))
            center=[r["median_raw_tokens_s"] for r in points]
            axis.plot(X,center,marker="o",label=name,color=colors(i%10),linewidth=1.4,markersize=4)
            for x,cell in zip(X,points,strict=True):
                tt=[q["raw_tokens_s"] for q in cell["runs"]]
                axis.vlines(x,min(tt),max(tt),color=colors(i%10),alpha=.55)
            axis.set(title=f"{ctx}-token context",xlabel="Ingress requests",ylabel="Output tokens/s",
                     xticks=X,xticklabels=[str(r["batch"]) for r in points])
            axis.grid(axis="y")
    axes[0].legend(loc="upper left",fontsize=7,frameon=False,ncol=2)
    render(fig,out,"fig_serving_shape_cost")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--eager",default="P2-R1-eager-reproduction-001")
    p.add_argument("--surface",nargs="*",default=[])
    args=p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    p1=RAW/args.eager/"replay_decomposition.json"
    report=json.loads(p1.read_text())
    common(report,out)
    efficiency(report,out)
    shapes=[RAW/r/"surface_results.json" for r in args.surface]
    if shapes:
        surface(shapes,out)
    save_json(out/"figure_sources.json",{str(p):file_digest(p) for p in [p1,*shapes]})
    print(f"Rendered and fingerprinted {len(list(out.glob('fig_*.pdf')))} vector figures.",flush=True)


if __name__=="__main__":
    main()
