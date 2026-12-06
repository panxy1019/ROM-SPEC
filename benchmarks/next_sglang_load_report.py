"""Summarize measured open-loop traces with explicit pairing and SLO denominators."""
import argparse
import json
import os
import re
from pathlib import Path
from itertools import combinations, groupby

import numpy as np

from benchmarks.paired_rom import file_digest, save_json


def server_summary(root, receipt):
    log=root/"server.log"
    if file_digest(log)!=receipt["server_sha256"]:
        raise ValueError("The server log differs from the measurement receipt")
    content=log.read_text(errors="replace")
    decode=re.findall(r"Decode batch, #running-req: (\d+).*?cuda graph: (True|False)",content)
    pool=re.search(r"max_total_num_tokens=(\d+)",content)
    return dict(server_sha256=receipt["server_sha256"],
                readiness_seconds=receipt["protocol"]["readiness_seconds"],
                reported_kv_token_capacity=int(pool[1]) if pool else None,
                sampled_decode_batches=len(decode),
                sampled_peak_active=max((int(size) for size,_ in decode),default=None),
                sampled_cuda_graph_batches=sum(graph=="True" for _,graph in decode))


def paired_outputs(entries, reference, traces):
    unequal=[]
    requests=0
    common_fields=("id","problem","prompt_row","planned_s")
    for trace in traces:
        observed={r["id"]:r for r in entries[trace]["rows"]}
        paired={r["id"]:r for r in reference[trace]["rows"]}
        if (observed.keys()!=paired.keys() or len(observed)!=len(entries[trace]["rows"])
                or len(paired)!=len(reference[trace]["rows"])):
            raise ValueError("An arm did not time the same set of unique requests")
        for rid, baseline in paired.items():
            row=observed[rid]
            if any(row[key]!=baseline[key] for key in common_fields):
                raise ValueError("Paired requests disagree about prompt identity or planned arrival")
            actual=row["output_ids"]
            expect=baseline["output_ids"]
            if len(actual)!=len(expect):
                raise ValueError("Paired requests ended at different forced lengths")
            requests+=1
            if actual!=expect:
                k=next(i for i,(a,b) in enumerate(zip(actual,expect,strict=True)) if a!=b)
                unequal.append(dict(trace=trace,id=rid,problem=row["problem"],first_token_index=k,
                                    native=expect[k],observed=actual[k]))
    return requests,unequal


def native_arrival_replay(entries):
    """Compare native greedy output at different arrivals for the same seed and input."""
    fixed_seeds={}
    for key in entries:
        fixed_seeds.setdefault(key.partition("-")[0],[]).append(key)
    results=[]
    for traces in fixed_seeds.values():
        for left,right in combinations(sorted(traces),2):
            a={r["id"]:r for r in entries[left]["rows"]}
            b={r["id"]:r for r in entries[right]["rows"]}
            if a.keys()!=b.keys():
                raise ValueError("Expected the same seed's native traces to share request identities")
            diff=[]
            for rid in a:
                x,y=a[rid],b[rid]
                if (x["prompt_row"],x["problem"],len(x["output_ids"])) != (y["prompt_row"],y["problem"],len(y["output_ids"])):
                    raise ValueError("Native replay pairing changed input identity or output length")
                k=next((i for i,(u,v) in enumerate(zip(x["output_ids"],y["output_ids"],strict=True)) if u!=v),None)
                if k is not None:
                    diff.append(dict(id=rid,problem=x["problem"],first_token_index=k,
                                     left=x["output_ids"][k],right=y["output_ids"][k]))
            results.append(dict(left_trace=left,right_trace=right,requests=len(a),exact=len(a)-len(diff),
                                first_divergences=diff))
    return results


def compare(runs):
    files={}
    all_results={}
    trace_hashes=set()
    protocol_keys=set()
    for run in runs:
        root=Path("results/raw")/run
        if (root/"status").read_text().strip()!="passed":
            raise ValueError(f"Registered serving run is not complete: {run}")
        raw=root/"load_results.json"
        receipt=json.loads(raw.read_text())
        protocol=receipt["protocol"]
        trace_hashes.add(protocol["trace_sha256"])
        protocol_keys.add(tuple(protocol[k] for k in ("input_sha256","graph","ttft_slo","tpot_slo")))
        mode=protocol["mode"]
        if mode in all_results:
            raise ValueError("Use one completed comparison arm per mode")
        files[mode]=dict(run=run,sha256=file_digest(raw),graph=protocol["graph"],
                         **server_summary(root,receipt))
        entries=receipt["results"]
        all_results[mode]={record["trace"]:record for record in entries}
        if len(all_results[mode])!=len(entries):
            raise ValueError("Duplicate measured trace in an arm")
    if len(trace_hashes)!=1 or len(protocol_keys)!=1 or None in trace_hashes or "native" not in all_results:
        raise ValueError("Every arm must share the registered non-capacity trace")
    expected=set(all_results["native"])
    cells=[]
    disagreements=[]
    rates=[]
    for trace,entry in all_results["native"].items():
        rates.append((entry["requested_rate"],trace))
    for rate,group in groupby(sorted(rates),key=lambda x:x[0]):
        traces=[trace for _,trace in group]
        native=all_results["native"]
        for mode, entries in all_results.items():
            if set(entries)!=expected:
                raise ValueError(f"Not all paired traces are present for {mode}")
            requests,unequal=paired_outputs(entries,native,traces)
            disagreements.extend(dict(mode=mode,request_rate=rate,**row) for row in unequal)
            stats=[]
            for key in traces:
                record=entries[key]
                data=record["stats"]
                measured=record["rows"]
                good_requests=sum(r["slo"] for r in measured)
                stats.append(dict(data,requests_s=len(measured)/data["seconds"],
                                  goodput_requests_s=good_requests/data["seconds"],
                                  e2e_p99_s=float(np.quantile([r["e2e_s"] for r in measured],.99))))
            passes=sum(s["speculative"]["verification_row_passes"] for s in stats)
            accepted=sum(s["speculative"]["accepted_draft_tokens"] for s in stats)
            post_prefill=sum(s["generated_tokens"]-s["requests"] for s in stats)
            metrics=("tokens_s","goodput_tokens_s","requests_s","goodput_requests_s","request_slo_rate",
                     "ttft_p50_s","ttft_p95_s","tpot_p50_s","tpot_p95_s","e2e_p50_s","e2e_p95_s",
                     "e2e_p99_s","stream_gap_p95_s","max_dispatch_lag_s")
            times=np.array([s["seconds"] for s in stats])
            base_times=np.array([native[t]["stats"]["seconds"] for t in traces])
            gains=base_times/times
            absolute=[s["goodput_tokens_s"]-native[t]["stats"]["goodput_tokens_s"]
                      for s,t in zip(stats,traces,strict=True)]
            cells.append(dict(mode=mode,request_rate=rate,measured_traces=len(traces),
                              median={m:float(np.median([s[m] for s in stats])) for m in metrics},
                              metric_iqr={m:np.quantile([s[m] for s in stats],[.25,.75]).tolist()
                                          for m in ("goodput_tokens_s","ttft_p95_s")},
                              goodput_delta_to_native=float(np.median(absolute)),
                              exact_sequences=requests-len(unequal),paired_requests=requests,
                              verification_row_passes=passes,accepted_draft_tokens=accepted,
                              accepted_per_sequence_pass=accepted/passes if passes else None,
                              nominal_tau=1+accepted/passes if passes else None,
                              realized_u=post_prefill/passes if passes else None,
                              tokens_s_speedup_to_native=float(np.median(gains)),
                              speedup_iqr=np.quantile(gains,[.25,.75]).tolist()))
    by_rate={}
    for row in cells:
        by_rate.setdefault(row["request_rate"],{})[row["mode"]]=row
    for rate,arms in by_rate.items():
        comparisons=[m for m in ("native","eagle3","dflash") if m in arms]
        best=max(comparisons,key=lambda m:arms[m]["median"]["goodput_tokens_s"])
        for mode,row in arms.items():
            if not mode.startswith("rom"):
                continue
            traces=sorted(t for t in expected if all_results[mode][t]["requested_rate"]==rate)
            current=[all_results[mode][t]["stats"] for t in traces]
            controls=[all_results[best][t]["stats"] for t in traces]
            changes=[x["goodput_tokens_s"]-y["goodput_tokens_s"] for x,y in zip(current,controls,strict=True)]
            relative=[x["goodput_tokens_s"]/y["goodput_tokens_s"]-1
                      for x,y in zip(current,controls,strict=True) if y["goodput_tokens_s"]>0]
            row["best_ordinary_control"]=best
            row["paired_goodput_delta"]=float(np.median(changes))
            row["paired_goodput_fraction"]=float(np.median(relative)) if relative else None
    return files,cells,disagreements,native_arrival_replay(all_results["native"])



def figure(out,cells):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    styles={
        "native":("Native","#263780","o"),
        "eagle3":("EAGLE-3","#8e3d20","s"),
        "dflash":("DFlash","#19714b","^"),
        "rom8":("ROM 8","#22656d","v"),
        "rom16":("ROM 16","#814287","D"),
        "rom28":("ROM 28","#8b631f","P"),
    }
    plt.rcParams.update({"pdf.fonttype":42,"font.size":8,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(7,3.2))
    fig.subplots_adjust(left=.096,right=.986,top=.965,bottom=.235,wspace=.315)
    metrics=("goodput_tokens_s","ttft_p95_s")
    rates=sorted({r["request_rate"] for r in cells})
    for mode,(label,color,mark) in styles.items():
        series=sorted((r for r in cells if r["mode"]==mode),key=lambda x:x["request_rate"])
        if not series:
            continue
        for ax,name in zip(axes,metrics,strict=True):
            y=np.array([r["median"][name] for r in series])
            quartiles=np.array([r["metric_iqr"][name] for r in series])
            ax.errorbar([r["request_rate"] for r in series],y,
                        yerr=[y-quartiles[:,0],quartiles[:,1]-y],
                        label=label,color=color,marker=mark,markersize=4,capsize=2,linewidth=1.25)
    for ax in axes:
        ax.set_xticks(rates,labels=[f"{r:.2f}" for r in rates])
        ax.set_xlabel("Offered load (requests/s)")
        ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("SLO goodput (tokens/s)")
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel("P95 time to first token (s)")
    axes[1].set_yscale("log")
    axes[1].axhline(1.,linewidth=1.0,color="#555555",linestyle=(0,(2,3)))
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=len(handles),loc="lower center",bbox_to_anchor=(.5,.026),frameon=False)
    fig.savefig(out/"fig_openloop_goodput.pdf",metadata={"Title":"Qwen3-8B A40 development serving study"})
    plt.close(fig)

    pareto,axes=plt.subplots(1,2,figsize=(7,3.2))
    pareto.subplots_adjust(left=.103,right=.987,top=.962,bottom=.235,wspace=.355)
    endpoints=(("ttft_p95_s","P95 time to first token (s)",1.,True),
               ("tpot_p95_s","P95 mean time per output token (ms)",80.,False))
    for mode,(label,color,mark) in styles.items():
        series=sorted((r for r in cells if r["mode"]==mode),key=lambda x:x["request_rate"])
        if not series:
            continue
        throughput=[r["median"]["tokens_s"] for r in series]
        for ax,(metric,_,_,seconds) in zip(axes,endpoints,strict=True):
            latency=[r["median"][metric]*(1 if seconds else 1000) for r in series]
            ax.plot(latency,throughput,marker=mark,markersize=4,linewidth=1.15,label=label,color=color)
    for ax,(_,xlabel,slo,seconds) in zip(axes,endpoints,strict=True):
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Output throughput (tokens/s)")
        if seconds:
            ax.set_xscale("log")
        ax.axvline(slo,linewidth=1.,color="#555555",linestyle=(0,(2,3)))
        ax.grid(axis="y",alpha=.25)
    handles,labels=axes[0].get_legend_handles_labels()
    pareto.legend(handles,labels,ncols=len(handles),loc="lower center",bbox_to_anchor=(.5,.026),frameon=False)
    pareto.savefig(out/"fig_openloop_pareto.pdf",metadata={"Title":"Throughput and latency on matched arrival traces"})
    plt.close(pareto)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+")
    args=parser.parse_args()
    files,cells,disagreements,native_replay=compare(args.runs)
    out=Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"aggregate.json",dict(files=files,cells=cells,
              scope="development screen, descriptive medians and IQR across independently seeded arrival traces"))
    save_json(out/"sequence_audit.json",dict(
        files=files,first_divergences=disagreements,native_arrival_replay=native_replay,
        index="zero-based position in generated continuation",
        scope="forced-length exact sequence agreement, compared against native on matching request traces"))
    md=["# 开环服务开发筛查","",
        "| 请求/s | 路径 | 配对轨迹 | tokens/s | goodput tokens/s | goodput 请求/s | vs native | TTFT P95 s | TPOT P95 s | 最佳基线 | 配对 goodput 差 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for row in cells:
        m=row["median"]
        chosen=row.get("best_ordinary_control","—")
        diff=f"{row['paired_goodput_delta']:+.2f}" if "paired_goodput_delta" in row else "—"
        md.append(f"| {row['request_rate']:.3f} | {row['mode']} | {row['measured_traces']} | {m['tokens_s']:.2f} "
                  f"| {m['goodput_tokens_s']:.2f} | {m['goodput_requests_s']:.3f} | {row['tokens_s_speedup_to_native']:.3f} "
                  f"| {m['ttft_p95_s']:.3f} | {m['tpot_p95_s']:.3f} | {chosen} | {diff} |")
    md.extend(["","以各条到达轨迹为配对单位，延迟列为逐轨迹 P95 的中位数。吞吐与 goodput 使用相同的请求上限和观测排空边界。"
               "本筛查汇总描述性统计，最终实用收益需在固定候选的更多独立轨迹上确认。","",
               "| 请求/s | 路径 | 完全一致 | 验证行次 | 接受草稿 | 每序列每轮接受 | 名义 τ | 实测 u |",
               "|---:|---|---:|---:|---:|---:|---:|---:|"])
    for row in cells:
        a,tau,u=(f"{row[key]:.3f}" if row[key] is not None else "—" for key in
                 ("accepted_per_sequence_pass","nominal_tau","realized_u"))
        md.append(f"| {row['request_rate']:.3f} | {row['mode']} | "
                  f"{row['exact_sequences']}/{row['paired_requests']} | {row['verification_row_passes']} "
                  f"| {row['accepted_draft_tokens']} | {a} | {tau} | {u} |")
    md.extend(["","验证行次对活跃序列求和。u 的分子排除每个请求的第一个 prefill token。"
               "完全一致是固定长度 token 审计，逐条首次分歧单独保存。","",
               "| 路径 | 报告 KV token 容量 | 活跃解码峰值（日志抽样） | 启动就绪秒数 | graph 抽样轮次 |",
               "|---|---:|---:|---:|---:|"])
    for mode,info in files.items():
        md.append(f"| {mode} | {info['reported_kv_token_capacity']} | {info['sampled_peak_active']} "
                  f"| {info['readiness_seconds']:.1f} | {info['sampled_cuda_graph_batches']}/{info['sampled_decode_batches']} |")
    if native_replay:
        exact=sum(row["exact"] for row in native_replay)
        comparisons=sum(row["requests"] for row in native_replay)
        md.extend(["",f"相同原生引擎在同一随机种子不同到达节奏间，"
                   f"序列完全一致 {exact}/{comparisons} 对。每个种子的提示及生成长度固定。"
                   "部分请求进入多个负载对，合计数仅用于数值诊断。"])
    md.append("")
    (out/"open_loop_results.md").write_text("\n".join(md))
    figure(out,cells)
    generated=("open_loop_results.md","aggregate.json","sequence_audit.json",
               "fig_openloop_goodput.pdf","fig_openloop_pareto.pdf")
    save_json(out/"report_manifest.json",dict(files=files,artifacts={n:file_digest(out/n) for n in generated}))


if __name__=="__main__":
    main()
