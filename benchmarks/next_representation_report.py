"""Produce publication vector curves and paired development tables from saved runs."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from benchmarks.paired_rom import file_digest, save_json

RESULTS = Path("results/raw")
FIT = RESULTS/"E4-E5-Q8-full-bank-001"
TRACE = RESULTS/"E5-Q8-rollout-decomposition-001"
ANCHOR = RESULTS/"E5-Q8-anchor-closure-001"
BASES = ("POD","OutputMetric","LearnedLinear")
MODE_STYLES = {
    "projection": ("Exact projected state","#213a71","o","-"),
    "reset_each_step": ("One-step reset","#a04b15","s","--"),
    "rollout": ("Multi-step rollout","#287975","^","-"),
    "linear_only": ("Ridge only","#555555","d",":"),
}


def summarize(source):
    buckets=defaultdict(list)
    with source.open() as fh:
        for row in csv.DictReader(fh):
            if row["dynamics"]=="RidgeClosure":
                key = (int(row["anchor"]),row["basis"],row["mode"],int(row["depth"]))
                buckets[key].append(row)
    result={}
    for key, rows in sorted(buckets.items()):
        if len(rows)!=192 or len({(v["seed"],v["prompt_row"]) for v in rows})!=192:
            raise ValueError(f"Incomplete per-depth seed or question coverage for {key}")
        pairs = [float(r["pair_error"]) for r in rows if r["covered"]=="True"]
        result[key]=dict(rows=len(rows),hits=sum(r["hit"]=="True" for r in rows),
                         top1=mean(r["hit"]=="True" for r in rows),
                         normalized_rmse=mean(float(r["latent_rmse"]) for r in rows),
                         covered=len(pairs),mean_pair_error=mean(pairs))
    return result


def figure(summary, out):
    names = ("Standard POD","Output-metric POD","Learned linear")
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,3,figsize=(7.0,4.0),sharex=True,sharey=True)
    fig.subplots_adjust(left=.103,right=.991,top=.936,bottom=.19,wspace=.09,hspace=.18)
    depths=list(range(1,7))
    for i,anchor in enumerate((0,12)):
        for j,(basis,name) in enumerate(zip(BASES,names,strict=True)):
            ax=axes[i,j]
            for mode,(label,color,marker,style) in MODE_STYLES.items():
                ax.plot(depths,[100*summary[(anchor,basis,mode,k)]["top1"] for k in depths], label=label,
                        color=color,marker=marker,linestyle=style,linewidth=1.35,markersize=3.7)
            ax.grid(axis="y",alpha=.25)
            ax.set(ylim=(0,90),xticks=depths,yticks=(0,20,40,60,80))
            if i==0:
                ax.set_title(name,weight="semibold")
            if j==0:
                ax.set_ylabel(f"Anchor +{anchor} tokens\nTop-1 agreement (%)")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.supxlabel("Rollout depth",y=.085,fontsize=9)
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.005),ncols=4,frameon=False)
    fig.savefig(out/"fig_rollout_decomposition.pdf",metadata={"Title":"Decision agreement by projection and rollout depth"})
    plt.close(fig)


def sci(v, signed=False):
    return f"{v:+.3f}" if signed else f"{v:.3f}"


def report(summary, fit, anchor):
    entries = fit["results"]
    rows = []
    for basis,method in ((b,"RidgeClosure") for b in BASES):
        selected = [r for r in entries if (r["basis"],r["dynamics"])==(basis,method)]
        zeros = [r["anchors"]["0"] for r in selected]
        late = [r["anchors"]["12"] for r in selected]
        rows.append(f"| {basis} | {100 * mean(r['oracle_top1'] for r in zeros):.2f}% "
                    f"| {100 * mean(r['oracle_top1'] for r in late):.2f}% "
                    f"| {sci(mean(r['mean_prefix'] for r in zeros))} | {sci(mean(r['mean_prefix'] for r in late))} "
                    f"| {median(r['basis_info']['basis_seconds'] for r in selected):.2f} s "
                    f"| {median(r['fit_seconds'] for r in selected):.2f} s "
                    f"| {selected[0]['basis_info']['gradient_parameters']:,} |")
    effects = []
    for row in fit["paired"]:
        lo,hi=row["condition_on_fit_seeds_ci95"]
        effects.append(f"| {' '.join(row['method'])} / {' '.join(row['control'])} | +{row['anchor']} "
                       f"| {sci(row['mean_paired_delta'],True)} [{sci(lo,True)}, {sci(hi,True)}] "
                       f"| {100 * row['relative_to_control']:+.1f}% "
                       f"| {sci(row['first_32_gsm8k_delta'],True)} / {sci(row['second_32_mbpp_delta'],True)} |")
    diag=[]
    for a in (0,12):
        for basis in BASES:
            scored = []
            for m in MODE_STYLES:
                top1 = mean(summary[(a,basis,m,d)]["top1"] for d in range(1,7))
                tail = summary[(a,basis,m,6)]["top1"]
                scored.append(f"{100*top1:.2f}% / {100*tail:.2f}%")
            diag.append("| +%d | %s | %s |"%(a,basis," | ".join(scored)))
    ank=[]
    for row in anchor["paired"]:
        lo,hi=row["ci95"]
        ank.append(f"| {row['basis']} | +{row['anchor']} | {sci(row['candidate_prefix'])} "
                   f"| {sci(row['control_prefix'])} | {sci(row['delta'],True)} [{sci(lo,True)}, {sci(hi,True)}] "
                   f"| {100*row['relative']:+.1f}% "
                   f"| {sci(row['gsm8k_delta'],True)} / {sci(row['mbpp_delta'],True)} |")
    return "\n".join([
        "# ROM-Spec 全档案表征与递推诊断", "",
        "Qwen3-8B 的三种子开发对照使用 554,501 条目标状态与 533,765 个合法四步窗口。"
        "各拟合共享冻结 8,192 token 读出、rank 128、输入嵌入和种子内窗口顺序。"
        "开发集包含 32 道 GSM8K 和 32 道 MBPP，每题在生成起始及消费 12 个 token 后各评估六步。"
        "目标 winner 用同一 BF16 全阶状态配 FP32 词表读出取得。", "",
        "| 表征 | 真实投影 top-1 +0 | 真实投影 top-1 +12 | rollout 匹配前缀 +0 | rollout 匹配前缀 +12 | 拟合基底中位耗时 | 闭合拟合中位耗时 | 基底训练参数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",*rows,"",
        "表中的耗时来自同一 A40 拟合。基底耗时计入相应协方差求解，动力学耗时计入 2,600 次梯度更新。"
        "共用的档案验签、状态读取和冻结词表准备排除在两列之外。", "",
        "| 候选 / 对照 | 锚点 | 平均配对前缀差 [95% CI] | 相对差 | GSM8K / MBPP |",
        "|---|---:|---:|---:|---:|",*effects,"",
        "区间按任务域分层重采样问题，条件于既有三种子。前缀步数只在首个预测错误前累加。"
        "输出度量和学习投影提高了真实投影的命中率，候选 rollout 在两个锚点均未稳定超过标准 POD，当前不晋级。","",
        "## 递推误差分解","",
        "单步重置在每个位置访问该前缀的真实潜状态。多步递推只在开头访问真实潜状态。两种条件都消费观察到的目标 token。"
        "逐位置对照用于定位错误，在线树接受率还需要独立测量。每格依次为六步合计与第六步 top-1。", "",
        "| 锚点 | 基底 | 真实投影 | 单步重置 | 多步递推 | 仅 ridge |","|---|---|---:|---:|---:|---:|",*diag,"",
        "学习式投影的收益已在单步预测明显缩小。移除闭合后，按状态 MSE 拟合的 ridge 即便保持类似潜状态误差，"
        "赢家决策准确率仍然较低。跨基底的潜状态范数取决于坐标，逐位置 CSV 另外保存对同一固定竞争 token 的读出差误差。","",
        "## 验证锚点输入", "",
        "| 基底 | 锚点 | 候选匹配前缀 | 原闭合匹配前缀 | 配对差 [95% CI] | 相对差 | GSM8K / MBPP |",
        "|---|---:|---:|---:|---:|---:|---:|",*ank,"",
        f"固定锚点作为残差闭合的额外输入，闭合参数为 {anchor['results'][0]['closure_parameters']:,}"
        f"，原闭合为 {anchor['results'][0]['control_parameters']:,}。"
        "此结果沿用冻结的两个开发锚点。候选仍须满足双锚点晋级门槛，在线加速与质量留待独立验证。",""])


def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    for path in (FIT,TRACE,ANCHOR):
        if (path/"status").read_text().strip()!="passed":
            raise ValueError(f"Missing a passed source run: {path}")
    files=[FIT/"summary.json",TRACE/"position_rows.csv",ANCHOR/"summary.json"]
    summary=summarize(files[1])
    f,a=(json.loads(files[j].read_text()) for j in (0,2))
    figure(summary,out)
    (out/"representation_results.md").write_text(report(summary,f,a))
    with (out/"depth_metrics.csv").open("w",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=["anchor_tokens","basis","mode","depth",*next(iter(summary.values()))])
        writer.writeheader()
        for (anchor,basis,mode,depth),values in summary.items():
            writer.writerow(dict(anchor_tokens=anchor,basis=basis,mode=mode,depth=depth,**values))
    generated=("representation_results.md","depth_metrics.csv","fig_rollout_decomposition.pdf")
    save_json(out/"report_manifest.json",dict(inputs={str(p):file_digest(p) for p in files},
                  outputs={n:file_digest(out/n) for n in generated}))
    print(f"Published {len(summary)} depth/candidate cells and paired development tables",flush=True)


if __name__ == "__main__":
    main()
