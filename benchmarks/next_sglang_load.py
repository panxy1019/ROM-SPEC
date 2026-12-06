"""Run paired open-loop, mixed-length requests against one pinned SGLang variant."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import aiohttp
import numpy as np

from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json

SEEDS=(90281,90283,90287)
LOAD_FRACTIONS=(.50,.80,1.10)
LENGTHS=(32,64,96,128)
TTFT_SLO=1.0
TPOT_SLO=.080


def planned_requests(prompts, seed, target_rate):
    rng=np.random.default_rng(seed)
    if len(prompts)!=64:
        raise ValueError("Serving development protocol expects the 64 frozen prompts")
    lengths=np.empty(len(prompts),dtype=int)
    for indices in (np.arange(32),np.arange(32,64)):
        choices=np.repeat(LENGTHS,8)
        rng.shuffle(choices)
        lengths[indices]=choices
    order=rng.permutation(len(prompts))
    if target_rate is None:
        offsets=np.zeros(len(prompts))
    else:
        gaps=rng.exponential(1/target_rate,len(prompts)-1)
        # Normalize the trace so all arms get the exact same offered rate.
        offsets=np.r_[0,np.cumsum(gaps)*((len(prompts)-1)/(target_rate*gaps.sum()))]
    return [dict(id=f"{seed}-{position}",prompt_row=int(i),problem=prompts[i]["id"],
                 input_ids=prompts[i]["input_ids"],output_length=int(lengths[i]),planned_s=float(t))
            for position,(i,t) in enumerate(zip(order,offsets,strict=True))]


async def request_one(session, url, row, origin):
    await asyncio.sleep(max(0,origin+row["planned_s"]-perf_counter()))
    sent=perf_counter()-origin
    body=dict(input_ids=row["input_ids"],rid=row["id"],stream=True,
              sampling_params=dict(temperature=0,max_new_tokens=row["output_length"],ignore_eos=True))
    received,events=[],[]
    ended=False
    meta={}
    async with session.post(url+"/generate",json=body) as reply:
        if reply.status!=200:
            raise RuntimeError(f"Serving HTTP status {reply.status}: {(await reply.text())[:500]}")
        async for frame in reply.content:
            if not frame.startswith(b"data: "):
                continue
            content=frame[6:].strip()
            if content==b"[DONE]":
                ended=True
                break
            event=json.loads(content)
            tokens=event.get("output_ids",[])
            if tokens[:len(received)]!=received:
                raise ValueError(f"Cumulative output prefix changed for {row['id']}")
            if len(tokens)>len(received):
                events.append((perf_counter()-origin,len(tokens)))
                received=tokens
            meta=event.get("meta_info",{})
    finish=perf_counter()-origin
    if not ended or len(received)!=row["output_length"]:
        raise ValueError(f"Incomplete output for {row['id']}")
    ttft=events[0][0]-sent
    tpot=(events[-1][0]-events[0][0])/max(1,len(received)-1)
    gaps=[a[0]-b[0] for a,b in zip(events[1:],events[:-1])]
    return dict(id=row["id"],problem=row["problem"],prompt_row=row["prompt_row"],
                planned_s=row["planned_s"],sent_s=sent,finish_s=finish,output_ids=received,
                output_events=events,ttft_s=ttft,tpot_s=tpot,e2e_s=finish-sent,
                largest_stream_gap_s=max(gaps,default=0.),slo=ttft<=TTFT_SLO and tpot<=TPOT_SLO,
                engine_spec={k:v for k,v in meta.items() if k.startswith("spec_")})


async def serve_requests(port, requests):
    endpoint=f"http://127.0.0.1:{port}"
    client_timeout=aiohttp.ClientTimeout(total=240,connect=20,sock_read=180)
    async with aiohttp.ClientSession(timeout=client_timeout,
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        start=perf_counter()+.075
        return await asyncio.gather(*(request_one(session,endpoint,x,start) for x in requests))


def aggregate(rows):
    drain=max(x["finish_s"] for x in rows)
    output=sum(len(x["output_ids"]) for x in rows)
    good=sum(len(x["output_ids"]) for x in rows if x["slo"])
    p95=lambda key:float(np.quantile([x[key] for x in rows],.95))
    p50=lambda key:float(np.median([x[key] for x in rows]))
    counts=[r["engine_spec"] for r in rows]
    verified=sum(int(x.get("spec_verify_ct",0)) for x in counts)
    accepted=sum(int(x.get("spec_num_correct_drafts",x.get("spec_accepted_drafts",0))) for x in counts)
    speculative=dict(verification_row_passes=verified,accepted_draft_tokens=accepted,
                     accepted_per_sequence_pass=accepted/verified if verified else None,
                     nominal_tau=1+accepted/verified if verified else None,
                     realized_u=(output-len(rows))/verified if verified else None)
    return dict(requests=len(rows),generated_tokens=output,seconds=drain,tokens_s=output/drain,
                speculative=speculative,
                goodput_tokens_s=good/drain,request_slo_rate=sum(x["slo"] for x in rows)/len(rows),
                ttft_p50_s=p50("ttft_s"),ttft_p95_s=p95("ttft_s"),
                tpot_p50_s=p50("tpot_s"),tpot_p95_s=p95("tpot_s"),
                e2e_p50_s=p50("e2e_s"),e2e_p95_s=p95("e2e_s"),
                stream_gap_p95_s=p95("largest_stream_gap_s"),
                max_dispatch_lag_s=max(x["sent_s"]-x["planned_s"] for x in rows))


def main(args):
    out=Path(os.environ["ROM_NEXT_RUN"])
    inputs=json.loads(engine.INPUTS.read_text())
    if inputs["panel_sha256"]!=file_digest(engine.PANEL):
        raise ValueError("The measured trace must use the frozen development inputs")
    prompts=inputs["prompts"]
    if args.capacity and args.mode!="native":
        raise ValueError("Only the native arm sets the offered-load scale")
    if args.capacity:
        traces=[dict(trace="native-capacity",rate=None,requests=planned_requests(prompts,77101,None))]
    else:
        contract=json.loads(args.trace.read_text())
        if contract["input_sha256"]!=file_digest(engine.INPUTS) or contract["graph"]!=args.graph:
            raise ValueError("The measured comparisons must share the same inputs and native capacity reference")
        traces=contract["traces"]
    port=engine.port_number()
    command=engine.server_command(args.mode,port,graph=args.graph,log_interval=40)
    log=out/"server.log"
    env=engine.serving_env(args.mode)
    spec=dict(mode=args.mode,argv=command,graph=args.graph,capacity=args.capacity,
              input_sha256=file_digest(engine.INPUTS),ttft_slo=TTFT_SLO,tpot_slo=TPOT_SLO,
              trace_sha256=None if args.capacity else file_digest(args.trace))
    save_json(out/"load_protocol.json",spec)
    output=[]
    with log.open("w") as fh:
        server=subprocess.Popen(command,env=env,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            spec["readiness_seconds"]=engine.wait_ready(server,port,390)
            warm=planned_requests(prompts,77103,None)[:16]
            warm_shapes=[]
            for width in (1,2,4,8,16):
                requests=[{**row,"id":f"warm-{width}-{i}","output_length":12}
                          for i,row in enumerate(warm[:width])]
                warmed=asyncio.run(serve_requests(port,requests))
                if len(warmed)!=width:
                    raise ValueError("Incomplete common warmup")
                warm_shapes.append(width)
            spec["unmeasured_warmup_shapes"]=warm_shapes
            for trace in traces:
                rows=asyncio.run(serve_requests(port,trace["requests"]))
                stats=aggregate(rows)
                output.append(dict(trace=trace["trace"],requested_rate=trace["rate"],stats=stats,rows=rows))
                save_json(out/"progress.json",output)
                print(trace["trace"],round(stats["tokens_s"],2),round(stats["goodput_tokens_s"],2),flush=True)
        finally:
            engine.stop_server(server)
    save_json(out/"load_results.json",dict(protocol=spec,results=output,server_sha256=file_digest(log)))
    if args.capacity:
        samples=output[0]["stats"]
        sustainable=samples["tokens_s"]/(samples["generated_tokens"]/samples["requests"])
        traces=[dict(trace=f"{seed}-{load:.2f}",rate=sustainable*load,
                     requests=planned_requests(prompts,seed,sustainable*load))
                for seed in SEEDS for load in LOAD_FRACTIONS]
        save_json(out/"paired_traces.json",dict(native_capacity_requests_s=sustainable,graph=args.graph,
                  input_sha256=file_digest(engine.INPUTS),traces=traces))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=engine.MODES)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capacity",action="store_true")
    group.add_argument("--trace",type=Path)
    parser.add_argument("--graph",action="store_true")
    main(parser.parse_args())
