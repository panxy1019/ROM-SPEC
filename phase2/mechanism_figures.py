"""Replot paired Oracle results and Block-ROM draft-cost tradeoffs from their raw receipts."""

import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase2.performance_figures import plt, np, render


RAW=Path("results/raw")
COLORS=("#2F597F","#249777","#C37B36","#8D76AC")


def oracle(proofs,out):
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.2),layout="constrained")
    for i,(cap,fixed,perfect) in enumerate(proofs):
        x=np.arange(len(fixed["cells"])) + 3*i
        positions={row["width"]:x[j] for j,row in enumerate(fixed["cells"])}
        for j,(label,key) in enumerate((("Live draft","real_p50"),("Recorded draft","replay_p50"))):
            axs[0].bar(x+(.35*j-.175),[row[key]["worker_ms"] for row in fixed["cells"]],width=.32,
                       color=COLORS[j],label=label if i==0 else None)
        for j,(label,arm) in enumerate((("Recorded plan","probe-recorded"),("Same tree, ideal tokens","probe-tree"),
                                       ("Ideal chain","probe-chain"))):
            xx=[positions[row["width"]]+(.23*j-.23) for row in perfect["cells"]]
            yy=[row["arms"][arm]["committed_per_request_round"] for row in perfect["cells"]]
            axs[1].bar(xx,yy,width=.21,color=COLORS[j],label=label if i==0 else None)
    titles=("Matched-work replay","Same-prefix ideal draft verification")
    positions=[j+3*i for i,(_,a,_) in enumerate(proofs) for j in range(len(a["cells"]))]
    labels=[f"Q{cap} B{cell['width']}" for cap,a,_ in proofs for cell in a["cells"]]
    for i,ax in enumerate(axs):
        ax.set(title=titles[i],xticks=positions,xticklabels=labels)
        ax.set_ylabel("Median worker time (ms)" if i==0 else "Mean commits per request round")
        ax.legend(frameon=False,fontsize=7,loc="upper left")
        ax.grid(axis="y")
    axs[0].set_ylim(0,1.22*max(row["real_p50"]["worker_ms"] for _,f,_ in proofs for row in f["cells"]))
    axs[1].set_ylim(0,8.7)
    render(fig,out,"fig_oracle_diagnostics")


def block(report,out):
    experiments={}
    for r in report:
        for g in r["groups"]:
            if g["rank"]==128:
                experiments[(r["run"].rsplit("/",1)[-1],g["proposals"])]=g["arms"]
    requested=(("P2-block-screen-002",4),("P2-block-screen-k2-001",2))
    styles={"B0":("Recurrent","#2F597F","o"),
            "B0-warm":("Recurrent, shared first","#2F597F","D"),
            "B1":("Parallel ROM","#249777","o"),
            "B1-warm":("Parallel ROM, shared first","#249777","D"),
            "B1-token":("Token-only parallel","#8D76AC","o"),
            "B1-token-warm":("Token-only, shared first","#8D76AC","D"),
            "B5":("Matched MTP","#C37B36","o"),
            "B5-warm":("Matched MTP, shared first","#C37B36","D")}
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.4),layout="constrained")
    for i,((run,horizon),ax) in enumerate(zip(requested,axs,strict=True)):
        for row in experiments[(run,horizon)]:
            if row["arm"] not in styles:
                continue
            label,color,marker=styles[row["arm"]]
            x1=row["timings"]["1"]["bf16_gpu_us"]
            x8=row["timings"]["8"]["bf16_gpu_us"]
            y=row["mean_prefix"]
            ax.hlines(y,min(x1,x8),max(x1,x8),color=color,alpha=.5)
            ax.scatter(x1,y,color=color,marker=marker,label=label if i==0 else None,zorder=3,s=24)
            ax.scatter(x8,y,facecolors="none",edgecolors=color,marker=marker,zorder=3,s=24)
        ax.set(title=f"Fit horizon K={horizon}",xlabel="Standalone draft time (μs)",ylabel="Mean correct prefix (tokens)",
               ylim=(0,1.01))
        ax.grid()
    axs[0].legend(frameon=False,fontsize=7,ncol=2,loc="upper center",bbox_to_anchor=(1.02,-.22))
    fig.text(.5,-.12,"Filled markers B=1, open markers B=8. Correct prefixes use the same 64 prompts at two anchors.",
             ha="center",fontsize=8)
    render(fig,out,"fig_block_quality_cost")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q8-only",action="store_true")
    a=p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    proofs=[]
    receipts={}
    for q in ((8,) if a.q8_only else (8,16)):
        paths=[RAW/f"P2-R1-oracle-{name}-q{q}-001"/f"{name}_summary.json" for name in ("fixed","perfect")]
        proofs.append((q,*(json.loads(part.read_text()) for part in paths)))
        receipts.update({str(path):file_digest(path) for path in paths})
    oracle(proofs,out)
    src=RAW/"P2-block-horizon-report-001"/"block_report.json"
    block(json.loads(src.read_text()),out)
    receipts[str(src)]=file_digest(src)
    save_json(out/"figure_sources.json",receipts)


if __name__=="__main__":
    main()
