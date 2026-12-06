"""Measure unprofiled SGLang serving with natural EOS on a held-out arrival panel."""

import argparse
import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Event, Thread
from time import perf_counter

import aiohttp
import numpy as np
import pynvml

from benchmarks import next_sglang_load as traffic
from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.variant_load import deployment_environment
from phase2.serving_selection import check_frozen_source, source_fingerprints


async def request_one(session, url, row, origin):
    await asyncio.sleep(max(0,origin+row["planned_s"]-perf_counter()))
    sent=perf_counter()-origin
    body=dict(input_ids=row["input_ids"],rid=row["id"],stream=True,
              sampling_params=dict(temperature=0,max_new_tokens=row["output_length"],ignore_eos=False))
    received, events, meta = [], [], {}
    failure, ended, http_accepted = None, False, False
    try:
        async with session.post(url+"/generate",json=body) as reply:
            if reply.status!=200:
                raise RuntimeError(f"HTTP {reply.status}: {(await reply.text())[:240]}")
            http_accepted=True
            async for frame in reply.content:
                if not frame.startswith(b"data: "):
                    continue
                content=frame[6:].strip()
                if content==b"[DONE]":
                    ended=True
                    break
                payload=json.loads(content)
                tokens=payload.get("output_ids",[])
                if tokens[:len(received)]!=received or len(tokens)>row["output_length"]:
                    raise ValueError("Generated prefix or length differs from the shared contract")
                if len(tokens)>len(received):
                    events.append((perf_counter()-origin,len(tokens)))
                    received=tokens
                meta=payload.get("meta_info",{})
        reason=meta.get("finish_reason")
        if not ended or not events or not reason or reason["type"] not in ("stop","length"):
            raise ValueError(f"Incomplete stream or missing finish reason: {reason}")
    except (aiohttp.ClientError,asyncio.TimeoutError,RuntimeError,ValueError) as failure_event:
        failure=dict(type=type(failure_event).__name__,detail=str(failure_event))
    reason=meta.get("finish_reason")
    finish=perf_counter()-origin
    ttft=events[0][0]-sent if events else None
    tpot=(events[-1][0]-events[0][0])/max(1,len(received)-1) if events else None
    return dict(id=row["id"],problem=row["problem"],prompt_row=row["prompt_row"],
                planned_s=row["planned_s"],sent_s=sent,finish_s=finish,cap=row["output_length"],
                input_length=len(row["input_ids"]),output_ids=received,output_events=events,
                failure=failure,http_accepted=http_accepted,finish_reason=reason,ttft_s=ttft,tpot_s=tpot,e2e_s=finish-sent,
                slo=failure is None and ttft<=traffic.TTFT_SLO and tpot<=traffic.TPOT_SLO,
                engine_spec={k:v for k,v in meta.items() if k.startswith("spec_")})


async def play(port, rows):
    endpoint=f"http://127.0.0.1:{port}"
    limit=aiohttp.ClientTimeout(total=240,connect=20,sock_read=180)
    async with aiohttp.ClientSession(timeout=limit,connector=aiohttp.TCPConnector(limit=0)) as client:
        origin=perf_counter()+.075
        return await asyncio.gather(*(request_one(client,endpoint,row,origin) for row in rows))


@contextmanager
def monitor_memory():
    """Sample NVML device-wide used memory/clock while each trace is active."""
    values=[]
    stop=Event()
    pynvml.nvmlInit()
    device=pynvml.nvmlDeviceGetHandleByIndex(0)

    def sample():
        while not stop.is_set():
            memory=pynvml.nvmlDeviceGetMemoryInfo(device)
            clock=pynvml.nvmlDeviceGetClockInfo(device,pynvml.NVML_CLOCK_SM)
            values.append([perf_counter(),memory.used,clock])
            stop.wait(.25)

    observer=Thread(target=sample,daemon=True)
    observer.start()
    try:
        yield values
    finally:
        stop.set()
        observer.join(timeout=2)
        pynvml.nvmlShutdown()


def summarize(rows):
    duration=max(x["finish_s"] for x in rows)
    good=[x for x in rows if x["slo"]]
    completed=[x for x in rows if x["failure"] is None]
    output=sum(len(x["output_ids"]) for x in rows)
    measured=len(completed)
    offsets=sorted((when,delta) for x in rows for when,delta in ((x["planned_s"],1),(x["finish_s"],-1)))
    outstanding=peak=0
    for _,delta in offsets:
        outstanding+=delta
        peak=max(peak,outstanding)
    p=lambda v: {f"p{int(q*100)}":float(np.quantile(v,q)) if v else None
                 for q in (.5,.95,.99)}
    gaps=[b[0]-a[0] for x in completed for a,b in zip(x["output_events"][:-1],x["output_events"][1:])]
    verified=sum(int(x["engine_spec"].get("spec_verify_ct",0)) for x in completed)
    final_tokens=sum(len(x["output_ids"]) for x in completed)
    pre_stop=sum(int(x["engine_spec"].get("spec_num_correct_drafts",0)) for x in completed)

    return dict(offered=len(rows),http_accepted=sum(x["http_accepted"] for x in rows),
                completed=measured, failures=len(rows)-measured,
                timed_out=sum(x["failure"] is not None and "Timeout" in x["failure"]["type"] for x in rows),
                slo_requests=len(good),slo_request_fraction=len(good)/len(rows),
                seconds=duration,completed_req_s=measured/duration,slo_req_s=len(good)/duration,
                raw_tokens_s=output/duration,slo_tokens_s=sum(len(x["output_ids"]) for x in good)/duration,
                delivered_output_tokens=output,peak_scheduled_inflight=peak,
                max_dispatch_lag_s=max(x["sent_s"]-x["planned_s"] for x in rows),
                length_tokens=p([len(x["output_ids"]) for x in completed]),
                ttft_s=p([x["ttft_s"] for x in completed]),tpot_s=p([x["tpot_s"] for x in completed]),
                stream_gap_s=p(gaps),e2e_s=p([x["e2e_s"] for x in completed]),
                natural_stops=sum(x["finish_reason"]["type"]=="stop" for x in completed),
                cap_finishes=sum(x["finish_reason"]["type"]=="length" for x in completed),
                verification_row_passes=verified,
                realized_u=(final_tokens-measured)/verified if verified else None,
                engine_accepted_count_pre_stop=pre_stop if verified else None)


def deployment(reference, port, out, base_environment=None, selection=None):
    receipt=Path("results/raw")/reference
    if (receipt/"status").read_text().strip()!="passed":
        raise ValueError(f"Cannot replay an unavailable deployment: {reference}")
    selection_sha=None
    if selection is not None:
        actual_hashes=check_frozen_source(reference,json.loads(selection.read_text()))
        selection_sha=file_digest(selection)
    else:
        actual_hashes=source_fingerprints(receipt)
    protocol=receipt/"load_protocol.json"
    command=json.loads(protocol.read_text())
    result_path=receipt/"load_results.json"
    result=json.loads(result_path.read_text())
    if file_digest(receipt/"server.log")!=result["server_sha256"]:
        raise ValueError("Serving log hash differs from the deployment")
    argv=command["argv"].copy()
    argv[argv.index("--port")+1]=str(port)
    if (argv[argv.index("--context-length")+1]!="1024"
            or argv[argv.index("--max-running-requests")+1]!="16"
            or argv[argv.index("--mem-fraction-static")+1]!="0.60"):
        raise ValueError("The natural serving contract uses the original GPU limits")
    mode=command["mode"]
    variant=receipt/"variant_protocol.json"
    settings=json.loads(variant.read_text()) if variant.exists() else {}
    original_env=base_environment or engine.serving_env
    env=deployment_environment(mode,original_env(mode),settings,out)
    return argv,env,dict(mode=mode,source=reference,argv=argv,source_protocol_sha256=file_digest(protocol),
                         source_result_sha256=file_digest(result_path),graph=command["graph"],
                         frozen_selection_sha256=selection_sha,source_fingerprints=actual_hashes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",help="Completed exact deployment from the common development phase")
    parser.add_argument("--trace",type=Path,default=Path("results/raw/P2-R3-holdout-arrivals-003/holdout_natural.json"))
    parser.add_argument("--first-seed",action="store_true",help="Run only the first 64-request panel")
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--selection",type=Path)
    args=parser.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    contract=json.loads(args.trace.read_text())
    if not contract["obey_eos"] or (contract["ttft_slo_s"],contract["tpot_slo_s"])!=(traffic.TTFT_SLO,traffic.TPOT_SLO):
        raise ValueError("Held-out workload diverges from the frozen SLO/stop contract")
    port=engine.port_number()
    command,env,protocol=deployment(args.reference,port,out,selection=args.selection)
    protocol.update(trace_sha256=file_digest(args.trace),only_first_seed=args.first_seed,ignore_eos=False)
    save_json(out/"natural_protocol.json",protocol)
    if args.preflight:
        return

    output=[]
    log=out/"server.log"
    with log.open("w") as handle:
        proc=subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            protocol["ready_s"]=engine.wait_ready(proc,port,480)
            for width in (1,2,4,8,16):
                warm=[dict(id=f"warm-{width}-{i}",problem=prompt["id"],prompt_row=i,
                           input_ids=prompt["input_ids"],planned_s=0.,output_length=16)
                      for i,prompt in enumerate(contract["selection"][:width])]
                if any(x["failure"] for x in asyncio.run(play(port,warm))):
                    raise RuntimeError(f"Natural-EOS warmup returned failures at width {width}")
            for trace in contract["traces"]:
                if args.first_seed and trace["seed"]!=contract["seeds"][0]:
                    continue
                with monitor_memory() as memory:
                    rows=asyncio.run(play(port,trace["requests"]))
                point=summarize(rows)
                point["peak_nvml_used_bytes"]=max(v[1] for v in memory) if memory else None
                point["median_sm_clock_mhz"]=float(np.median([v[2] for v in memory])) if memory else None
                output.append(dict(trace=trace["trace"],requested_rate=trace["rate"],seed=trace["seed"],
                                   quality_only=trace.get("quality_only",False),
                                   stats=point, rows=rows,memory_samples=memory))
                save_json(out/"progress.json",output)
                print(f"{trace['trace']} offered {trace['rate']:.3f} req/s, {point['slo_tokens_s']:.2f} "
                      f"qualified tok/s, {point['failures']} failures, {point['natural_stops']} natural stops",flush=True)
        finally:
            engine.stop_server(proc)
    logs=log.read_text(errors="replace")
    hits=re.findall(r"Decode batch,.*?cuda graph: (True|False)",logs)
    if protocol["graph"] and "True" not in hits:
        raise ValueError("There were no logged decode graph replays")
    save_json(out/"natural_results.json",dict(protocol=protocol,traces=output,graph_samples=hits,
                                               server_log_sha256=file_digest(log)))


if __name__=="__main__":
    main()
