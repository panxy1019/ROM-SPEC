"""Freeze one deployment from paired live development measurements."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median

from benchmarks.paired_rom import file_digest, save_json
from phase4.horizon_report import align, index, runtime


def qualified(path):
    p,cases,root=index(path)
    if p.get("workload_role")!="development" or p["horizons"]!=[128] or set(p["widths"])!={1,4}:
        raise ValueError("Deployment selection consumes only the pinned live D1 development panel")
    if p["family"]!="rom" or p["graph"] or root["draft_graph_replay_shapes"]<2:
        raise ValueError("Use the same Qwen3-8B eager verifier with measured proposal CUDA graphs")
    return p,cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("control",type=Path)
    parser.add_argument("variants",nargs="+",type=Path)
    args=parser.parse_args()
    dev=json.loads(args.weights.read_text())
    pool={row["sha256"]:row for row in dev["candidates"]}
    p,baseline=qualified(args.control)
    scores=[]
    for folder in args.variants:
        q,cases=qualified(folder)
        if runtime(p)!=runtime(q) or baseline.keys()!=cases.keys():
            raise ValueError("Serving tuning panels must have the same batching, model, prompt and device contract")
        v=q["v3"]
        if v["lifecycle_audit"] or v["dtype"]!="bfloat16":
            raise ValueError("Select using the uninstrumented production-format checkpoint")
        target=pool[v["checkpoint_sha256"]]
        if file_digest(target["path"])!=target["sha256"]:
            raise ValueError("Candidate checkpoint bytes changed")
        stats={}
        for B in (1,4):
            rows=[(cases[k],baseline[k]) for k in baseline if k[0]==B]
            seq=[align(a,b) for a,b in rows]
            slots=sum(a["verification_row_passes"] for a,_ in rows)
            accepted=sum(a["accepted_drafts"] for a,_ in rows)
            stats[B]=dict(pairs=len(rows),ratio=median(a["raw_tokens_s"]/b["raw_tokens_s"] for a,b in rows),
                          tokens_s=median(a["raw_tokens_s"] for a,_ in rows),realized_accepts=accepted/slots,
                          paired_identical=sum(x for x,_ in seq),paired_sequences=sum(y for _,y in seq))
        overall=math.sqrt(stats[1]["ratio"]*stats[4]["ratio"])
        scores.append(dict(checkpoint=target["path"],sha256=target["sha256"],label=target["label"],
                        tree=[v["depth"],v["lanes"],v["physical_width"]],geometric_mean_ratio=overall,
                        scope="16 independent D1 dev tasks, 8 whose inputs end at true generated position 256.",
                        batch_stats=stats,run=str(folder),receipt=file_digest(folder/"horizon_results.json")))
    scores.sort(key=lambda score:(-score["geometric_mean_ratio"],score["tree"][2],score["label"]))
    out=Path(os.environ["ROM_NEXT_RUN"])
    selected=scores[0]
    save_json(out/"deployment_selection.json",dict(
        selected=selected, all=scores, matched_control=str(args.control),
        initial_offline_receipt=file_digest(args.weights),
        selection_rule="Geometric mean of paired median B1 and B4 ratios; smaller width breaks ties."))
    print(selected["label"],selected["tree"],round(selected["geometric_mean_ratio"],4),flush=True)


if __name__=="__main__":
    main()
