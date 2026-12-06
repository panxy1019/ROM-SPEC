"""Pair genuinely held-out natural completions by frozen prompt panel and trace seed."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
from statistics import median, StatisticsError

import numpy as np

from benchmarks.paired_rom import file_digest, save_json
from phase2.variants_report import bootstrap, strongest_bootstrap


RAW=Path("results/raw")


def read(run, expected):
    src=RAW/run/"natural_results.json"
    answer=json.loads(src.read_text())
    protocol=answer["protocol"]
    if (RAW/run/"status").read_text().strip()!="passed":
        raise ValueError(f"Natural deployment not complete: {run}")
    if protocol["trace_sha256"]!=expected:
        raise ValueError(f"Held-out arrivals or cap changed in {run}")
    if file_digest(RAW/run/"server.log")!=answer["server_log_sha256"]:
        raise ValueError(f"Unverified source log in {run}")
    performance=[row for row in answer["traces"] if not row.get("quality_only")]
    traces={row["trace"]:row for row in performance}
    if len(traces)!=len(performance):
        raise ValueError("Repeated measurement trace")
    return traces,dict(source=protocol["source"],run=run,sha256=file_digest(src),
                       source_fingerprints=protocol.get("source_fingerprints"),
                       frozen_selection_sha256=protocol.get("frozen_selection_sha256"),
                       graph=protocol["graph"],sampled_graph_hits=answer["graph_samples"].count("True"),
                       sampled_decode_batches=len(answer["graph_samples"]))


def alignment(left,right):
    arm={x["id"]:x for x in left["rows"]}
    ref={x["id"]:x for x in right["rows"]}
    if arm.keys()!=ref.keys() or left["requested_rate"]!=right["requested_rate"]:
        raise ValueError("Unpaired requests or offered rate")
    lengths=[]
    exact=valid=both_stopped=0
    first=Counter()
    for name,row in arm.items():
        other=ref[name]
        if any(row[k]!=other[k] for k in ("problem","cap","input_length","planned_s","prompt_row")):
            raise ValueError(f"Prompt or sequence protocol changed at {name}")
        if row["failure"] is None and other["failure"] is None:
            valid+=1
            aa,bb=row["output_ids"],other["output_ids"]
            agree=aa==bb
            exact+=agree
            both_stopped+=(row["finish_reason"]["type"]==other["finish_reason"]["type"]=="stop")
            lengths.append(len(aa)-len(bb))
            if not agree:
                offset=next((i for i,(a,b) in enumerate(zip(aa,bb)) if a!=b),min(len(aa),len(bb)))
                first[str(offset)]+=1
    return dict(requests=len(arm),completed_both=valid,exact_sequences=exact,both_stop=both_stopped,
                first_divergence_histogram=first,mean_output_length_delta=float(np.mean(lengths)) if lengths else None)


def finite_median(values):
    try:
        return median(x for x in values if x is not None)
    except StatisticsError:
        return None


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("selection",type=Path)
    p.add_argument("runs",nargs="+",help="family=completed run ID")
    p.add_argument("--traces",type=Path,default=RAW/"P2-R3-holdout-arrivals-003"/"holdout_natural.json")
    a=p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    spec=json.loads(a.selection.read_text())
    expected=file_digest(a.traces)
    selection_sha=file_digest(a.selection)
    contract=json.loads(a.traces.read_text())
    registered={x["trace"]:x for x in contract["traces"] if not x.get("quality_only")}
    by_arm={}
    receipts={}
    for pair in a.runs:
        arm,run=pair.split("=",1)
        traces,meta=read(run,expected)
        if arm in by_arm or spec["selected"].get(arm)!=meta["source"]:
            raise ValueError(f"Deployment choice changed after seeing held-out results: {pair}")
        if (meta["frozen_selection_sha256"]!=selection_sha or
                meta["source_fingerprints"]!=spec["deployment_fingerprints"][arm]):
            raise ValueError(f"Measurement {run} lacked the exact configuration frozen before evaluation")
        if traces.keys()!=registered.keys():
            raise ValueError("The formal natural comparison requires all frozen seeds and rates")
        by_arm[arm],receipts[arm]=traces,meta

    if set(by_arm)!={"native","dflash","eagle3","rom"}:
        raise ValueError("All three independent controls and the selected ROM are required")
    rows=[]
    for rate in contract["rates"]:
        keys=[t for t in registered if registered[t]["rate"]==rate]
        by_rate={}
        for arm,records in by_arm.items():
            series=[records[k]["stats"] for k in keys]
            field=lambda metric:median(x[metric] for x in series)
            q=lambda metric:finite_median(x[metric]["p95"] for x in series)
            by_rate[arm]=dict(run=receipts[arm]["run"],raw=field("raw_tokens_s"),goodput=field("slo_tokens_s"),
                              completed_req_s=field("completed_req_s"),failures=sum(x["failures"] for x in series),
                              natural_stops=sum(x["natural_stops"] for x in series),cap_finishes=sum(x["cap_finishes"] for x in series),
                              peak_nvml_bytes=max(x["peak_nvml_used_bytes"] or 0 for x in series) or None,
                              p95_ttft=q("ttft_s"),p95_tpot=q("tpot_s"),p95_e2e=q("e2e_s"),p95_stream_gap=q("stream_gap_s"),
                              median_length=finite_median(x["length_tokens"]["p50"] for x in series),raw_cells=series)

        best=max(("native","dflash","eagle3"),key=lambda name:by_rate[name]["goodput"])
        all_pairs={}
        for n,name in enumerate(("native","dflash","eagle3")):
            pair=[]
            for key in keys:
                a,b=by_arm["rom"][key],by_arm[name][key]
                m=alignment(a,b)
                g1,g0=a["stats"]["slo_tokens_s"],b["stats"]["slo_tokens_s"]
                raw0=b["stats"]["raw_tokens_s"]
                raw_quotient=a["stats"]["raw_tokens_s"]/raw0 if raw0>0 else None
                pair.append(dict(trace=key,alignment=m,ratio=g1/g0 if g0>0 else None,raw_ratio=raw_quotient))
            defined=[x["ratio"] for x in pair if x["ratio"] is not None]
            all_pairs[name]=dict(pairs=pair,median=median(defined) if defined else None,
                                 paired_ci=bootstrap(defined,88298+n) if len(defined)==len(keys) else None,
                                 paired_iqr=np.quantile(defined,(.25,.75)).tolist() if defined else None,
                                 defined_pairs=len(defined),total_pairs=len(keys),
                                 paired_raw=finite_median(x["raw_ratio"] for x in pair))
        ordered=("native","dflash","eagle3")
        band=strongest_bootstrap([by_arm["rom"][k]["stats"]["slo_tokens_s"] for k in keys],
                                 [[by_arm[arm][k]["stats"]["slo_tokens_s"] for k in keys] for arm in ordered],9241)
        rows.append(dict(rate=rate,arms=by_rate,fastest_measured_baseline=best,pairs=all_pairs,strongest_paired_ci=band))
    out=Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"natural_heldout_comparison.json",dict(rows=rows,receipts=receipts,arrival_sha256=expected,
              selection_sha256=selection_sha,
              scope="Natural-EOS deployment under frozen independent arrival traces. Comparison of fixed development-selected "
              "deployments; per-rate maximum across the measured controls explicitly reported. Endpoint scope excludes task scoring."))
    lines=["# Independent natural-EOS serving","",
           "| Offered req/s | Arm | Raw tokens/s | Goodput | P95 TTFT s | P95 TPOT ms | Natural / capped / failed |",
           "|---:|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        for arm,x in row["arms"].items():
            ttft=f"{x['p95_ttft']:.3f}" if x["p95_ttft"] is not None else "NA"
            tpot=f"{1000*x['p95_tpot']:.2f}" if x["p95_tpot"] is not None else "NA"
            lines.append(f"| {row['rate']:.3f} | {arm} | {x['raw']:.2f} | {x['goodput']:.2f} | {ttft} | "
                         f"{tpot} | {x['natural_stops']} / {x['cap_finishes']} / {x['failures']} |")
    lines.extend(["","| Offered req/s | Fastest observed control | Paired ROM/control | Paired IQR | 95% whole-trace bootstrap |",
                  "|---:|---|---:|---:|---:|"])
    for row in rows:
        strongest=row["fastest_measured_baseline"]
        pair=row["pairs"][strongest]
        band=row["strongest_paired_ci"]
        ci=f"[{band[0]:.3f}, {band[1]:.3f}]" if band is not None else "NA"
        ratio=f"{pair['median']:.3f}" if pair["median"] is not None else "NA"
        iq=pair["paired_iqr"]
        iqr=f"[{iq[0]:.3f}, {iq[1]:.3f}]" if iq else "NA"
        lines.append(f"| {row['rate']:.3f} | {strongest} | {ratio} | {iqr} | {ci} |")
    lines.extend(["","The intervals resample three matched independent panels and re-select the strongest measured family for each draw. Exact-sequence agreement, stop counts, output-length effects and failed requests are preserved in the raw records.",""])
    (out/"natural_heldout_comparison.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()
