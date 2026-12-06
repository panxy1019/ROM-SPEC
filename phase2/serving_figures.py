"""Render best-to-best fixed and independent natural serving from validated comparisons."""

import argparse
import json
import os
from pathlib import Path

from benchmarks.paired_rom import file_digest, save_json
from phase2.performance_figures import STYLES, np, plt, render


def plot(rows,endpoint,out):
    natural=endpoint=="natural"
    labels={"native":STYLES["native"],"dflash":STYLES["dflash"],"eagle3":STYLES["eagle3"],
            "rom":("Selected ROM",STYLES["rom8"][1],STYLES["rom8"][2])}
    fig,axes=plt.subplots(2,2,figsize=(9.0,6.15),layout="constrained")
    panels=(("raw","raw_tokens_s","Raw tokens/s",1.),("goodput","slo_tokens_s","SLO-qualified tokens/s",1.),
            ("p95_ttft","ttft_p95_s","P95 TTFT (s)",1.),("p95_tpot","tpot_p95_s","P95 TPOT (ms)",1000.))
    xs=[row["rate"] for row in rows]
    for (keynat,keyfixed,title,scale),ax in zip(panels,axes.flat,strict=True):
        key=keynat if natural else keyfixed
        for method,(name,color,marker) in labels.items():
            all_y=[row["arms"][method].get(key) for row in rows]
            ys=[v*scale if v is not None else float("nan") for v in all_y]
            ax.plot(xs,ys,color=color,label=name,marker=marker,linewidth=1.7,markersize=4.)
        ax.set(xlabel="Offered requests/s",ylabel=title,xticks=xs,xticklabels=[f"{x:.2f}" for x in xs])
        ax.grid(axis="y")
        if keynat=="p95_ttft":
            ax.axhline(1.,color="#414758",linestyle=":",linewidth=1.)
        if keynat=="p95_tpot":
            ax.axhline(80.,color="#414758",linestyle=":",linewidth=1.)
    axes[0,0].legend(loc="best",frameon=False,fontsize=8)
    fig.suptitle("Independent natural EOS" if natural else "Original fixed-output serving")
    render(fig,out,f"fig_best_to_best_{endpoint}")

    if natural:
        rates=[]
        minimum=[]
        center=[]
        maximum=[]
        for row in rows:
            band=row["strongest_paired_ci"]
            paired=row["pairs"][row["fastest_measured_baseline"]]["median"]
            if band is not None and paired is not None:
                rates.append(row["rate"])
                center.append(paired)
                minimum.append(band[0])
                maximum.append(band[1])
        if rates:
            fig,ax=plt.subplots(figsize=(5.4,2.65),layout="constrained")
            ax.vlines(rates,minimum,maximum,color="#217D6B",linewidth=1.7,alpha=.75)
            ax.scatter(rates,center,color="#217D6B",zorder=3,marker="o",s=23)
            ax.axhline(1.,color="#414758",linestyle=":",linewidth=1.)
            ax.set(xlabel="Offered requests/s",ylabel="Paired ROM / strongest goodput",
                   xticks=rates,xticklabels=[f"{x:.2f}" for x in rates])
            ax.grid(axis="y")
            render(fig,out,"fig_heldout_paired_goodput")


def natural_mechanisms(rows, out):
    labels = {"native": STYLES["native"], "dflash": STYLES["dflash"], "eagle3": STYLES["eagle3"],
              "rom": ("Selected ROM", STYLES["rom8"][1], STYLES["rom8"][2])}
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.15), layout="constrained")
    for axis, key, bound, unit, scale in ((axes[0], "p95_ttft", 1., "P95 TTFT (s)", 1.),
                                           (axes[1], "p95_tpot", 80., "P95 TPOT (ms)", 1000.)):
        for family, (label, color, marker) in labels.items():
            pairs = [(r["arms"][family][key], r["arms"][family]["goodput"]) for r in rows]
            seen = [(x * scale, y) for x, y in pairs if x is not None]
            if seen:
                x, y = zip(*seen)
                axis.plot(x, y, color=color, marker=marker, markersize=4., linewidth=1.4, label=label)
        axis.axvline(bound, color="#414758", linestyle=":", linewidth=1.)
        axis.set(xlabel=unit, ylabel="SLO-qualified tokens/s")
        axis.grid(axis="y")
    axes[0].legend(loc="best", frameon=False, fontsize=8)
    render(fig, out, "fig_heldout_latency_goodput")

    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.15), layout="constrained")
    rates = [r["rate"] for r in rows]
    panels = ((axes[0], "slo_request_fraction", "SLO-qualified requests (%)", 100.),
              (axes[1], "realized_u", "Decode tokens / sequence pass", 1.))
    for axis, key, label_y, scale in panels:
        for family, (label, color, marker) in labels.items():
            trace_sets = [r["arms"][family]["raw_cells"] for r in rows]
            observed = [[trace[key] for trace in traces if trace[key] is not None] for traces in trace_sets]
            if any(observed):
                values = [float(np.median(v)) * scale if v else float("nan") for v in observed]
                axis.plot(rates, values, color=color, marker=marker, markersize=4., linewidth=1.4, label=label)
        axis.set(xlabel="Offered requests/s", ylabel=label_y, xticks=rates,
                 xticklabels=[f"{x:.2f}" for x in rates])
        axis.grid(axis="y")
    axes[0].legend(loc="best", frameon=False, fontsize=8)
    render(fig, out, "fig_heldout_slo_commit")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixed",type=Path,help="Combined serving_gate_evidence.json")
    p.add_argument("natural",type=Path,help="natural_heldout_comparison.json")
    args=p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    both=json.loads(args.fixed.read_text())
    natural=json.loads(args.natural.read_text())
    if both["selection_sha256"]!=natural["selection_sha256"]:
        raise ValueError("Figures require one frozen serving selection")
    plot(both["fixed"],"fixed",out)
    plot(natural["rows"],"natural",out)
    natural_mechanisms(natural["rows"], out)
    save_json(out/"figure_sources.json",{str(path):file_digest(path) for path in (args.fixed,args.natural)})


if __name__=="__main__":
    main()
