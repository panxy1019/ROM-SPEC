"""Inspect actual same-prefix target scores where paired BF16 generations first differ."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import subprocess

from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.oracle_contract import digest
from phase2.oracle_g0 import completion
from phase3.serving_deployment import configured, set_option
from phase4.deployment import configure
from phase4.horizon_report import align, index


def fixtures(candidate,control,limit):
    left_p,left,_=index(candidate)
    right_p,right,_=index(control)
    if left.keys()!=right.keys() or left_p["inputs_sha256"]!=right_p["inputs_sha256"]:
        raise ValueError("Consequence analysis requires a paired horizon benchmark")
    found=[]
    seen_groups=set()
    for key,case in sorted(left.items(),key=lambda pair:(pair[0][1],pair[0][0],pair[0])):
        B,h,rep,g=key
        peers=right[key]
        align(case,peers)
        group=case["input_and_length"]
        for i,(r,s) in enumerate(zip(case["rows"],peers["rows"],strict=True)):
            first=next((j for j,(a,b) in enumerate(zip(r["output_ids"],s["output_ids"],strict=True)) if a!=b),None)
            name=group[i]["problem"]
            if first is None or name in seen_groups:
                continue
            # Repeat the exact batch, prompt and output cap. Select one focus per width/horizon group.
            seen_groups.add(name)
            fixture_id=f"witness-{B}-{h}-{rep}-{g}"
            requests=[dict(id=f"{fixture_id}-{j}",input_ids=row["input_ids"],output_length=h)
                      for j,row in enumerate(group)]
            found.append(dict(id=fixture_id,focus=requests[i]["id"],group=key,requests=requests,case=name,
                              first=first,decision_prefix=[*group[i]["input_ids"],*r["output_ids"][:first]],
                              candidate_ids=[r["output_ids"][first],s["output_ids"][first]]))
            break
    # Include different batch widths before taking extra witnesses from any width.
    by_width=defaultdict(list)
    for job in found:
        by_width[job["group"][0]].append(job)
    ordered=[]
    while by_width:
        for b in sorted(by_width):
            ordered.append(by_width[b].pop(0))
            if not by_width[b]:
                del by_width[b]
    return left_p,right_p,ordered[:limit],len(found)


def run_arm(args,out,receipt,jobs,arm,manifest):
    report=out/arm
    report.mkdir()
    v3=arm=="candidate"
    args.v3_checkpoint=args.checkpoint if v3 else None
    args.v3_basis=args.basis if v3 else None
    v=receipt.get("v3")
    args.v3_dtype=v["dtype"] if v3 else "bfloat16"
    args.v3_tree=(v["depth"],v["lanes"],v["physical_width"]) if v3 else None
    args.v3_proposal_eager=bool(v3 and not v["draft_graph"])
    args.v3_audit=False
    port=engine.port_number()
    family="rom" if v3 else receipt["family"]
    if family not in ("native","rom") or (not v3 and receipt["checkpoint_sha256"]):
        raise ValueError("The control witness must replay a frozen Native or original Q6 run")
    argv,env,p=configured(family,port,report,
                          overlay=Path(receipt["source_overlay"]),force_eager=not receipt["graph"])
    configure(argv,env,p,args,report)
    if v3 and p["v3"]["checkpoint_sha256"]!=v["checkpoint_sha256"]:
        raise ValueError("The witness run must replay the same trained checkpoint")
    set_option(argv,"--context-length",receipt["context_limit"])
    events=report/"events.jsonl"
    prior=[v for v in env.get("ROM_PHASE2_PLUGINS","").split(",") if v]
    env["ROM_PHASE2_PLUGINS"]=",".join([*prior,"rom_phase2_drift"])
    env.update(ROM_PHASE2_DRIFT_NATURAL=str(manifest),ROM_PHASE2_DRIFT_NATURAL_EVENTS=str(events),
               ROM_PHASE2_DRIFT_VECTOR_DIR=str(report),ROM_PHASE2_DRIFT_NATIVE_DECODE="1" if family=="native" else "0")
    client={}
    with (report/"server.log").open("x") as log:
        proc=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            engine.wait_ready(proc,port,480)
            for job in jobs:
                results=completion(port,job["requests"])["rows"]
                client[job["id"]]=next(row for row in results if row["meta_info"]["id"]==job["focus"])
        finally:
            engine.stop_server(proc)
    save_json(report/"client.json",client)
    measurements=defaultdict(list)
    if events.is_file():
        for line in events.open():
            v=json.loads(line)
            key=v["id"]
            fixture=next(row for row in jobs if row["id"]==key)
            if v["prefix"]!=fixture["decision_prefix"] or v["prefix_sha256"]!=digest(v["prefix"]):
                raise ValueError("Observed witness did not score the given logical prefix")
            w=v["witness"]
            if file_digest(report/w["vector"])!=w["vector_sha256"]:
                raise ValueError("Raw target-logit bytes mismatch")
            signed_gap=w["candidate_scores"][0]-w["candidate_scores"][1]
            scale=max(abs(x) for x in w["candidate_scores"])
            ulp=math.ldexp(1.,math.floor(math.log2(scale))-7) if scale>0 else None
            measurements[key].append(dict(mode=v["kind"],winner=w["winner"],candidate_scores=w["candidate_scores"],
                                           signed_gap=signed_gap,bf16_spacing_at_larger_score=ulp,
                                           abs_gap_in_bf16_steps=abs(signed_gap)/ulp if ulp else None,
                                           vocab=w["vocab_size"],logits_dtype=w["native_dtype"],
                                           width=v["width"],vector=str(report/w["vector"])))
    outcomes={}
    for job in jobs:
        key=job["id"]
        tokens=client[key]["output_ids"]
        req=next(r for r in job["requests"] if r["id"]==job["focus"])
        reached=req["input_ids"]+tokens[:job["first"]]==job["decision_prefix"]
        emitted=tokens[job["first"]] if reached else None
        recorded=measurements[key]
        outcomes[key]=dict(
            reached_archived_prefix=reached,emitted_at_frontier=emitted,scores=recorded,
            observed_target_winner=(emitted in {score["winner"] for score in recorded} if reached else None),
            reproduces_archived_choice=(emitted==job["candidate_ids"][0 if v3 else 1] if reached else None))
    return outcomes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("control",type=Path)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--basis",type=Path)
    p.add_argument("--limit",type=int,default=4)
    args=p.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"]).resolve()
    cp,control,jobs,total=fixtures(args.candidate,args.control,args.limit)
    manifest=out/"fixtures.json"
    save_json(manifest,{row["focus"]:dict(id=row["id"],decision_prefix=row["decision_prefix"],
                                        candidate_ids=row["candidate_ids"]) for row in jobs})
    results=dict(archived_unique_divergences=total,scored=len(jobs),fixtures=jobs,arms={},
                 scope="Focused same-prefix diagnostics only. A mismatch is resolved only with actual logits at the recorded frontier.")
    for arm,p in (("candidate",cp),(control["family"],control)) if jobs else ():
        results["arms"][arm]=run_arm(args,out,p,jobs,arm,manifest)
    faithful=0
    for job in jobs:
        pair=[arm[job["id"]] for arm in results["arms"].values()]
        if all(point["observed_target_winner"] and point["reproduces_archived_choice"] for point in pair):
            faithful+=1
    results["replicated_with_observed_target_winners"]=faithful
    save_json(out/"first_divergences.json",results)
    print(f"Measured {len(jobs)} of {total} unique frontiers. Reproduced both observed target winners for {faithful}.",
          flush=True)


if __name__=="__main__":
    main()
