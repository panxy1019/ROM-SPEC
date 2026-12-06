"""Summarize actual serving points and record the narrow numerical gate outcomes."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.paired_rom import file_digest, save_json
from phase2.serving_repro import measure
from phase2.variants_report import align, load, strongest_bootstrap
from phase2.serving_selection import check_frozen_source


RAW=Path("results/raw")
BASELINES=("native","eagle3","dflash")
ROM="rom"
SLO_SPEEDUP=1.10
LATENCY_MAX_RATIO=1.05


def selected(config, selection_sha):
    result={}
    for family,source in config["selected"].items():
        frozen=check_frozen_source(source,config)
        name=f"P2-R3-fixed-{family}-001"
        measured,state=load(source)
        if state!="passed":
            raise ValueError(f"Selected development arm disappeared: {source}")
        if len(measured["rows"])==9:
            result[family]=measured
            continue
        kept,state=load(name)
        if state!="passed" or kept["settings"].get("source_run")!=source or len(kept["rows"])!=9:
            raise ValueError(f"Frozen family {family} lacks all original traces")
        if (kept["settings"].get("frozen_selection_sha256")!=selection_sha or
                kept["settings"].get("source_fingerprints")!=frozen):
            raise ValueError(f"Fixed {family} replay lacks the frozen exact deployment fingerprint")
        result[family]=kept
    return result


def fixed_points(records):
    original=records["native"]["rows"]
    trace_sha={r["parent"] for r in records.values()}
    if len(trace_sha)!=1 or any(v["rows"].keys()!=original.keys() for v in records.values()):
        raise ValueError("Selected best-to-best deployment inputs differ")
    points=[]
    for rate in sorted({x["requested_rate"] for x in original.values()}):
        keys=[k for k,t in original.items() if t["requested_rate"]==rate]
        cells={}
        for name,run in records.items():
            values=[]
            for key in keys:
                row=run["rows"][key]
                counts=align(row,original[key])
                values.append(dict(trace=key,**measure(row),exact_to_native=counts[0],requests=counts[1]))
            fields=("raw_tokens_s","slo_tokens_s","ttft_p95_s","tpot_p95_s","slo_token_fraction")
            cells[name]=dict(**{field:median(x[field] for x in values) for field in fields},samples=values,
                             run=run["receipt"]["run"],raw_sha256=run["receipt"]["data_sha256"],
                             nominal_tau=median([run["rows"][key]["stats"]["speculative"]["nominal_tau"]
                                                for key in keys]) if name!="native" else None,
                             realized_u=median([run["rows"][key]["stats"]["speculative"]["realized_u"]
                                               for key in keys]) if name!="native" else None)
        control=max(BASELINES,key=lambda k:cells[k]["slo_tokens_s"])
        samples=[a["slo_tokens_s"]/b["slo_tokens_s"] for a,b in
                 zip(cells[ROM]["samples"],cells[control]["samples"],strict=True) if b["slo_tokens_s"]>0]
        interval=strongest_bootstrap([x["slo_tokens_s"] for x in cells[ROM]["samples"]],
                                    [[x["slo_tokens_s"] for x in cells[name]["samples"]] for name in BASELINES],7733)
        points.append(dict(rate=rate,arms=cells,control=control,goodput_ratio=median(samples) if samples else None,
                           ratio_ci=interval,
                           paired_iqr=np.quantile(samples,(.25,.75)).tolist() if samples else None,
                           defined_pairs=len(samples),total_pairs=len(keys)))
    return points


def reevaluate_g3(rows,natural=False):
    qualifiers=[]
    for row in rows:
        if natural:
            label=row["fastest_measured_baseline"]
            norm=row["pairs"][label]
            ratio,ci=norm["median"],row.get("strongest_paired_ci")
            a,b=row["arms"][ROM],row["arms"][label]
            keyttft,keytpot="p95_ttft","p95_tpot"
        else:
            label=row["control"]
            ratio,ci=row["goodput_ratio"],row["ratio_ci"]
            a,b=row["arms"][ROM],row["arms"][label]
            keyttft,keytpot="ttft_p95_s","tpot_p95_s"
        good=(ratio is not None and ci is not None and ratio>=SLO_SPEEDUP and ci[0]>1.)
        latency=all(a[m] is not None and b[m] is not None and a[m]<=LATENCY_MAX_RATIO*b[m]
                    for m in (keyttft,keytpot))
        qualifiers.append(dict(rate=row["rate"],numeric_goodput_gate=good,latency_gate=latency,
                               passes_both=good and latency))
    adjacency=any(a["passes_both"] and b["passes_both"] for a,b in zip(qualifiers,qualifiers[1:]))
    return dict(working_points=qualifiers,two_adjacent_points=adjacency)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection",type=Path)
    p.add_argument("--natural",type=Path)
    p.add_argument("--quality",type=Path)
    p.add_argument("--lifecycle",type=Path)
    args=p.parse_args()
    choice=json.loads(args.selection.read_text())
    selection_sha=file_digest(args.selection)
    records=selected(choice,selection_sha)
    values=fixed_points(records)
    output=dict(config=choice["selected"],fixed=values,
                fixed_gate=reevaluate_g3(values), natural=None,quality=None,
                primary_fixed_g2_numeric=((values[-1]["goodput_ratio"] or 0.)>=1.0
                                          if values[-1]["defined_pairs"]==values[-1]["total_pairs"] else None),
                selection_sha256=selection_sha,
                scope="Numerical gates under the current A40 endpoint. Scientific GO requires "
                      "functional, downstream and transfer evidence reviewed with these operating points.")
    if args.natural:
        q=json.loads(args.natural.read_text())
        if q["selection_sha256"]!=selection_sha:
            raise ValueError("The natural comparison was evaluated under a different selection")
        output["natural"]=dict(receipt=file_digest(args.natural),gate=reevaluate_g3(q["rows"],natural=True),
                              scope=q["scope"],points=q["rows"])
    if args.quality:
        q=json.loads(args.quality.read_text())
        if not args.natural or q["frozen_selection_sha256"]!=selection_sha:
            raise ValueError("Official scoring may join only the same natural service selection")
        natural=json.loads(args.natural.read_text())
        if (q["trace_sha256"]!=natural["arrival_sha256"] or
                q["rom"]["raw_sha256"]!=natural["receipts"]["rom"]["sha256"] or
                set(v["family"] for v in q["comparisons"])!=set(BASELINES) or
                any(v["control"]["raw_sha256"]!=natural["receipts"][v["family"]]["sha256"]
                    for v in q["comparisons"])):
            raise ValueError("Quality and timing must refer to the same completed requests and configurations")
        output["quality"]={"receipt":file_digest(args.quality),"comparisons":q["comparisons"],"scope":q["scope"]}
    if args.lifecycle:
        proof=json.loads(args.lifecycle.read_text())
        current=choice["selected"]["rom"]
        if proof["tested_deployment"]!=current:
            raise ValueError("Lifecycle audit must match the exact selected ROM")
        protocol_file=args.lifecycle.with_name("lifecycle_protocol.json")
        if file_digest(protocol_file)!=proof["protocol_sha256"]:
            raise ValueError("Selected lifecycle protocol receipt changed")
        if args.lifecycle.parent.name!="P2-R2-g0-lifecycle-rom8-001":
            protocol=json.loads(protocol_file.read_text())
            if (protocol["spec"]["frozen_selection_sha256"]!=selection_sha or
                    protocol["spec"]["source_fingerprints"]!=choice["deployment_fingerprints"]["rom"]):
                raise ValueError("Lifecycle audit does not belong to the frozen deployment")
        output["selected_lifecycle_sha256"]=file_digest(args.lifecycle)
    out=Path(os.environ["ROM_NEXT_RUN"])
    save_json(out/"serving_gate_evidence.json",output)
    lines=["# Matched best-to-best SGLang serving","",
           "The selected configurations were frozen on development traffic. The original fixed-output comparison repeats "
           "nine matched traces on the same A40 and pinned BF16 target. The separate natural endpoint uses independent IFEval panels.","",
           "| Offered req/s | Deployment | Raw tokens/s | SLO tokens/s | P95 TTFT s | P95 TPOT ms | Realized u |",
           "|---:|---|---:|---:|---:|---:|---:|"]
    for row in values:
        for arm,metric in row["arms"].items():
            u=f"{metric['realized_u']:.3f}" if metric["realized_u"] is not None else "NA"
            lines.append(f"| {row['rate']:.3f} | {metric['run']} | {metric['raw_tokens_s']:.2f} | "
                         f"{metric['slo_tokens_s']:.2f} | {metric['ttft_p95_s']:.3f} | "
                         f"{1000*metric['tpot_p95_s']:.2f} | {u} |")
    lines.extend(["","| Offered req/s | Fastest measured control | Paired median ROM / control | Paired IQR | 95% paired interval |",
                  "|---:|---|---:|---:|---:|"])
    for row in values:
        ci=row["ratio_ci"]
        interval=f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "NA"
        fmt=f"{row['goodput_ratio']:.3f}" if row["goodput_ratio"] is not None else "NA"
        iq=row["paired_iqr"]
        iqr=f"[{iq[0]:.3f}, {iq[1]:.3f}]" if iq else "NA"
        lines.append(f"| {row['rate']:.3f} | {row['control']} | {fmt} | {iqr} | {interval} |")
    lines.extend(["","The interval resamples complete paired arrival traces and selects the strongest measured family within each draw. The fixed replay includes the original tuning seed. "
                  "The natural endpoint has distinct prompt panels and arrival seeds. The natural comparison states its "
                  "output-length distribution, finish reasons and quality evidence independently.",""])
    (out/"serving_best_to_best_report.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()
