"""Recompute isolated runtime changes and their controlled shape evidence."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import re

from benchmarks.paired_rom import file_digest, save_json
from phase2.variants_report import align, load
from phase2.serving_repro import measure


RAW=Path("results/raw")
OFFICIAL={
    "native_eager":"P2-R1-eager-native-001",
    "dflash_eager":"P2-R1-eager-dflash-001",
    "eagle3_eager":"P2-R1-eager-eagle3-001",
    "rom8_eager":"P2-R1-eager-rom8-001",
}
OPTIONS={
    "native_eager":("P2-R2-graph-native-s1-001","P2-R2-native-fi-n1-001","P2-R2-native-fi-page16-n1-001"),
    "dflash_eager":("P2-R2-graph-dflash-s1-001","P2-R2-dflash-q12-n1-001","P2-R2-dflash-q8-n1-001"),
    "eagle3_eager":("P2-R2-graph-eagle3-v2-s1-001","P2-R2-eagle3-tree-n1-001"),
    "rom8_eager":(
        "P2-R2-graph-rom8-s1-001","P2-R2-rom8-draftgraph-n1-001","P2-R2-rom8-bothgraph-n1-001",
        "P2-R2-rom8-compact-n1-001","P2-R2-rom8-device-geometry-n1-001","P2-R2-rom8-device-stable-n1-001",
        "P2-R2-rom8-fused-n1-001",
        "P2-R2-rom8-packed-commit-n1-001","P2-R2-rom6-eager-n1-001","P2-R2-rom4-eager-n1-001",
        "P2-R2-rom6-cumulative-n1-001","P2-R2-rom6-cumulative-graph-n1-001","P2-R2-rom8-cumulative-n1-001",
    )
}
SHAPE_RUNS=("native","rom2","rom3","rom4","rom6","rom8-k2","rom8-k4","rom8","rom12")


def available(run):
    path=RAW/run/"status"
    return path.read_text().strip() if path.exists() else "not_dispatched"


def paired_results():
    comparisons=[]
    receipt={}
    for family,candidates in OPTIONS.items():
        baseline,_=load(OFFICIAL[family])
        for run in (OFFICIAL[family],*candidates):
            item=dict(run=run,state=available(run),eager=OFFICIAL[family])
            if item["state"]=="passed":
                current,_=load(run)
                if baseline["parent"]!=current["parent"]:
                    raise ValueError(f"Unequal parent arrivals in {run}")
                pairs=[]
                for trace in sorted(current["rows"]):
                    if trace.split("-")[0]!="90281":
                        continue
                    a,b=current["rows"][trace],baseline["rows"][trace]
                    matches,count=align(a,b)
                    active,ref=measure(a),measure(b)
                    p=active["slo_tokens_s"]/ref["slo_tokens_s"] if ref["slo_tokens_s"]>0 else None
                    pairs.append(dict(trace=trace,rate=a["requested_rate"],arm=active,eager=ref,goodput_ratio=p,
                                      exact_sequences=matches,paired_requests=count))
                item.update(pairs=pairs,settings=current["settings"])
                receipt[run]=current["receipt"]
            comparisons.append(item)
    return comparisons,receipt


def shape_results():
    result={}
    for name in SHAPE_RUNS:
        run=f"P2-R2-surface-{name}-001"
        if available(run)!="passed":
            result[run]=dict(state=available(run))
            continue
        p=RAW/run/"surface_results.json"
        record=json.loads(p.read_text())
        cells=[]
        for x in record["cells"]:
            groups=x["runs"]
            values=[g["realized_u"] for g in groups if g["realized_u"] is not None]
            taus=[g["nominal_tau"] for g in groups if g["nominal_tau"] is not None]
            cells.append(dict(batch=x["batch"],context=x["input_length"],speed=x["median_raw_tokens_s"],
                              u=median(values) if values else None,
                              tau=median(taus) if taus else None,
                              physical_configuration=dict(q=record["protocol"]["q"] or
                                  (8 if record["protocol"]["arm"]=="rom8" else 1),
                                  depth=record["protocol"]["depth"],fanout=record["protocol"]["lanes"])))
        result[run]=dict(state="passed",source=str(p),sha256=file_digest(p),cells=cells)
    return result


def scoped_metrics():
    reports={
        "draft_graph":("P2-R2-proposer-proof-gpu-001","proposer_proof.json"),
        "resident_geometry":("P2-R2-device-geometry-proof-001","device_geometry_real.json"),
        "stable_geometry_shape":("P2-R2-device-geometry-proof-002","device_geometry_real.json"),
        "fused":("P2-R2-fused-transition-001","fusion_proof.json"),
        "packed_eager":("P2-R2-oracle-packed-eager-001","g0_packed_summary.json"),
        "packed_graph":("P2-R2-oracle-packed-graph-001","g0_packed_graph_summary.json"),
        "lifecycle":("P2-R2-g0-lifecycle-rom8-001","lifecycle_summary.json"),
    }
    result={}
    for name,(run,filename) in reports.items():
        path=RAW/run/filename
        state=available(run)
        result[name]=dict(run=run,state=state,artifact=str(path) if path.exists() else None,
                          sha256=file_digest(path) if path.exists() else None)
        if path.exists() and name in ("fused","resident_geometry","draft_graph"):
            result[name]["result"]=json.loads(path.read_text())
    return result


def matched_width_profile():
    run="P2-R2-cost-width-report-001"
    src=RAW/run/"timeline_summary.json"
    if available(run)!="passed":
        return None
    rows=[]
    for arm in json.loads(src.read_text())["runs"]:
        cell=max((x for x in arm["cells"] if x["occupancy"]=="all"),key=lambda v:v["trace_index"])
        log=RAW/arm["run"]/"server.log"
        stops=[]
        for line in log.read_text(errors="replace").splitlines():
            if "Stop profiling..." in line or "Profiling done." in line:
                stamp=re.search(r"\[([0-9-]+ [0-9:]+)\]",line)
                if stamp:
                    stops.append(stamp[1])
        maximum=0
        trace_id=cell["trace_index"]
        with (RAW/arm["run"]/"rounds.jsonl").open() as stream:
            for line in stream:
                event=json.loads(line)
                if event["mode"]=="DECODE" and int(event["active"][0].split("-")[2])==trace_id:
                    maximum=max(maximum,event["run_ns"])
        rows.append(dict(mode=arm["mode"],source_run=arm["run"],decode=cell,
                         profiler_export_timestamps=stops,largest_inclusive_decode_ns=maximum))
    return dict(source=str(src),sha256=file_digest(src),high_load=rows)


def markdown(arms,receipts,shapes,proofs,profile):
    lines=["# SGLang runtime optimization diagnostics","",
           "Scoped comparisons use the original development seed 90281, all three loads, the same BF16 Qwen3-8B verifier, "
           "and common A40, SLO and concurrency budget. Each row remains exploratory until repeated checks confirm it. "
           "Sampled SGLang graph status is separate from direct graph replay evidence.","",
           "| Configuration | Status | Goodput at 2.962 / 4.739 / 6.516 req/s | High-load P95 TTFT / TPOT | Sampled target graph |",
           "|---|---|---:|---:|---:|"]
    for item in arms:
        name=item["run"]
        values=item.get("pairs")
        if values:
            good=" / ".join(f"{x['arm']['slo_tokens_s']:.2f}" for x in values)
            high=values[-1]["arm"]
            delay=f"{high['ttft_p95_s']:.3f}s / {high['tpot_p95_s']*1000:.2f}ms"
            receipt=receipts[name]
            graph=f"{receipt['sampled_graph_hits']}/{receipt['sampled_decode_batches']}"
        else:
            good=delay=graph="—"
        lines.append(f"| {name} | {item['state']} | {good} | {delay} | {graph} |")
    lines.extend(["","## Atomic-ingress width and depth surface","",
                  "Fixed 48 outputs per request. Inputs are length-controlled. Each cell has two prompt groups. "
                  "The first observer row is generated by prefill. The realized decode commit per verification row is "
                  "computed as (generated outputs minus prefill anchors) / verification row passes.","",
                  "| Run | Q / K / fanout | Ingress B | Input tokens | Raw tokens/s | Realized u |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name,shape in shapes.items():
        for cell in shape.get("cells",[]):
            s=cell["physical_configuration"]
            qk="1 / AR" if s["q"]==1 else f"{s['q']} / {s['depth']} / {s['fanout']}"
            u=f"{cell['u']:.3f}" if cell["u"] is not None else "NA"
            lines.append(f"| {name} | {qk} | {cell['batch']} | {cell['context']} | {cell['speed']:.2f} | {u} |")
    lines.extend(["","## Scope of standalone runtime checks","",
                  "| Qualification | Run | State | Artifact |","|---|---|---|---|"])
    for name,value in proofs.items():
        path=value["artifact"]
        lines.append(f"| {name} | {value['run']} | {value['state']} | {path or 'NA'} |")
    for name,data in (("resident_geometry",proofs["resident_geometry"]),("fused",proofs["fused"])):
        cells=data.get("result",{}).get("cells",[])
        if not cells:
            continue
        lines.extend(["",f"Completed {name} controls","","| B | Per-cell matched rows | Reference μs | Variant μs |","|---:|---:|---:|---:|"])
        for c in cells:
            if name=="resident_geometry":
                if c["cap"]!=8:
                    continue
                a,b=c["median_complete_us"]["reference"],c["median_complete_us"]["resident"]
                matches=c["exact_real_rows"]
            else:
                a,b=(c["median"][m]["host_completion_us"] for m in ("unfused","fused"))
                matches=c["complete_tree_rows_identical"]
            lines.append(f"| {c['batch']} | {matches} | {a:.2f} | {b:.2f} |")
    if profile:
        lines.extend(["","## High-load paired width profiling","",
                      "The archived CUPTI runs separately include profiler start, stop and trace export. "
                      "Inclusive scheduling spans can therefore include profiler work. Target and proposer ranges below "
                      "retain the engine instrumentation timing, and original-arrival goodput uses the uninstrumented run.","",
                      "| Arm | Actual output after prefill | Target calls | Physically evaluated rows | Target host ms/token | "
                      "Proposer host ms/token | Layout host ms/token |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for arm in profile["high_load"]:
            c=arm["decode"]
            stages=c["accounted_inclusive_stage_ms_per_token"]
            row=f"| {arm['mode']} | {c['consumed_tokens']} | {c['target_calls']} | {c['physical_query_rows']} | "
            a=stages.get("rom.propose",stages.get("dflash.propose"))
            b=stages.get("rom.layout")
            layout=f"{b:.3f}" if b is not None else "NA"
            lines.append(row+f"{c['target_host_ms_per_token']:.3f} | {a:.3f} | {layout} |")
        for arm in profile["high_load"]:
            timings=arm["profiler_export_timestamps"]
            longest=arm["largest_inclusive_decode_ns"]/1e9
            if timings and longest>1.:
                lines.extend(["",f"{arm['mode']} had a {longest:.3f}-s maximum inclusive decode span. "
                              f"The server explicitly logged profiler stop and export completion at "
                              f"{timings[0]} and {timings[-1]}. For this profile the inclusive mean is reported in the "
                              f"raw ledger with this instrumentation cost intact."])
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    arms,receipts=paired_results()
    shapes=shape_results()
    proofs=scoped_metrics()
    out=Path(os.environ["ROM_NEXT_RUN"])
    profile=matched_width_profile()
    data=dict(original_seed=90281,comparisons=arms,receipts=receipts,shapes=shapes,proofs=proofs,profile=profile)
    save_json(out/"runtime_evidence.json",data)
    (out/"sglang_optimization_report.md").write_text(markdown(arms,receipts,shapes,proofs,profile),encoding="utf-8")
    print(f"Audited {len(arms)} registrations and {len(receipts)} completed deployments",flush=True)


if __name__=="__main__":
    main()
