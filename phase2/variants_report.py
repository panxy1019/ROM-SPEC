"""Compare exact replay traces for qualified SGLang development configurations."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median

import numpy as np

from benchmarks.paired_rom import file_digest, save_json
from phase2.serving_repro import measure


def bootstrap(values, seed):
    q = np.asarray(values, dtype=np.float64)
    if len(q) < 3:
        return None
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(q), size=(20000, len(q)))
    return np.quantile(np.median(q[samples], axis=1), (.025,.975)).tolist()


def strongest_bootstrap(candidate,controls,seed):
    """Re-select the strongest measured family within each paired trace resample."""
    a=np.asarray(candidate,dtype=np.float64)
    b=np.asarray(tuple(controls),dtype=np.float64)
    if len(a)<3 or b.ndim!=2 or b.shape[1]!=len(a):
        return None
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(b<=0):
        return None
    rng=np.random.default_rng(seed)
    draws=rng.integers(len(a),size=(20000,len(a)))
    resampled=np.transpose(b[:,draws],axes=(1,0,2))
    winners=np.argmax(np.median(resampled,axis=2),axis=1)
    denominator=resampled[np.arange(len(draws)),winners]
    ratio=np.median(a[draws]/denominator,axis=1)
    return np.quantile(ratio,(.025,.975)).tolist()


def load(run):
    path = Path("results/raw")/run
    state = (path/"status").read_text().strip()
    if state!="passed":
        return None, state
    feed = json.loads((path/"load_results.json").read_text())
    protocol = feed["protocol"]
    log = path/"server.log"
    if file_digest(log) != feed["server_sha256"]:
        raise ValueError(f"Server log does not match the result: {run}")
    if (path/"variant_protocol.json").exists():
        settings = json.loads((path/"variant_protocol.json").read_text())
        parent = settings["trace_sha256"]
    else:
        settings = dict(mode=protocol["mode"],target_graph=protocol["graph"])
        parent = protocol["trace_sha256"]

    text = log.read_text(errors="replace")
    pool = re.search(r"max_total_num_tokens=(\d+)",text)
    decode = re.findall(r"Decode batch,.*?cuda graph: (True|False)",text)
    startup = protocol.get("readiness_seconds")
    rows = {row["trace"]:row for row in feed["results"]}
    return dict(rows=rows, settings=settings, parent=parent,
                receipt=dict(run=run, data_sha256=file_digest(path/"load_results.json"),
                             kv_token_capacity=int(pool[1]) if pool else None,
                             sampled_graph_hits=decode.count("True"), sampled_decode_batches=len(decode),
                             readiness_seconds=startup)),state


def align(a,b):
    x={r["id"]:r for r in a["rows"]}
    y={r["id"]:r for r in b["rows"]}
    if x.keys()!=y.keys() or a["requested_rate"]!=b["requested_rate"]:
        raise ValueError("Trace arrivals or request IDs differ")
    matches = sum(x[k]["output_ids"]==y[k]["output_ids"] for k in x)
    for k in x:
        if (len(x[k]["output_ids"])!=len(y[k]["output_ids"]) or
                any(x[k][field]!=y[k][field] for field in ("planned_s","problem","prompt_row"))):
            raise ValueError(f"Matched time, prompt or output length changed for {k}")
    return matches,len(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    ref,state=load(args.reference)
    if ref is None:
        raise ValueError(f"Reference not complete: {state}")
    entries=[]
    receipts={}
    for i,run in enumerate(args.runs):
        arm, state = load(run)
        if arm is None:
            receipts[run]=dict(state=state)
            continue
        if arm["parent"] != ref["parent"]:
            raise ValueError(f"Different registered arrivals for {run}")
        traces=sorted(set(arm["rows"]) & set(ref["rows"]))
        if len(traces)!=len(arm["rows"]):
            raise ValueError("Incomplete reference trace membership")
        receipts[run]=dict(state=state, settings=arm["settings"], **arm["receipt"])
        for rate in sorted({arm["rows"][t]["requested_rate"] for t in traces}):
            cell=[]
            for t in traces:
                a,b=arm["rows"][t],ref["rows"][t]
                if a["requested_rate"]!=rate:
                    continue
                distinct,total=align(a,b)
                left,right=measure(a),measure(b)
                goodput=left["slo_tokens_s"]/right["slo_tokens_s"] if right["slo_tokens_s"]>0 else None
                cell.append(dict(trace=t,arm=left,reference=right,exact_sequences=distinct,requests=total,
                                 goodput_ratio=goodput,raw_ratio=left["raw_tokens_s"]/right["raw_tokens_s"]))
            ratios=[r["goodput_ratio"] for r in cell if r["goodput_ratio"] is not None]
            host=lambda name:median(r["arm"][name] for r in cell)
            entries.append(dict(run=run,rate=rate,n=len(cell),
                                goodput_tokens_s=host("slo_tokens_s"), raw_tokens_s=host("raw_tokens_s"),
                                ttft_p95_s=host("ttft_p95_s"),tpot_p95_s=host("tpot_p95_s"),
                                goodput_ratio=median(ratios) if ratios else None,
                                goodput_ratio_ci=bootstrap(ratios,34493+i),raw_ratio=median(r["raw_ratio"] for r in cell),
                                exact_sequences=sum(r["exact_sequences"] for r in cell),
                                requests=sum(r["requests"] for r in cell),trace_pairs=cell))
    out=Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"variant_comparisons.json",dict(reference=ref["receipt"], configurations=receipts, operating_points=entries,
              scope="Frozen development traffic. Whole trace paired bootstrap with at least three pairs. "
                    "Log-based graph counts sample decode rounds; dedicated profiles capture exact replay counts."))
    lines=["# 原生与 ROM 开发配置比较","",
           f"固定参照为 {args.reference}。","",
           "| 运行 | 请求/s | 配对轨迹 | 输出 tokens/s | SLO tokens/s | 配对比值 | TTFT P95 s | TPOT P95 ms |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in entries:
        ratio=f"{r['goodput_ratio']:.3f}" if r["goodput_ratio"] is not None else "NA"
        lines.append(f"| {r['run']} | {r['rate']:.3f} | {r['n']} | {r['raw_tokens_s']:.2f} "
                     f"| {r['goodput_tokens_s']:.2f} | {ratio} | {r['ttft_p95_s']:.3f} | {1000*r['tpot_p95_s']:.1f} |")
    (out/"variants_dev.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
