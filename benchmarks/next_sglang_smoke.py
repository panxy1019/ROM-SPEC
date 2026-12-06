"""Exercise the pinned server on staggered, independent loopback token requests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import sys
from time import perf_counter, sleep

from benchmarks.paired_rom import file_digest, save_json
from benchmarks.next_sglang_inputs import MODEL, PANEL

PROJECT = Path.cwd()
MODES = {
    "native": [],
    **{f"rom{cap}": ["--speculative-algorithm","ROMNEXT","--chunked-prefill-size","-1",
                    "--page-size","1","--speculative-num-draft-tokens",str(cap)] for cap in (8,16,28)},
    "eagle3": ["--speculative-algorithm","EAGLE3","--speculative-draft-model-path",
               str(PROJECT/"assets/upstream/eagle3-safetensors"),"--speculative-num-steps","3",
               "--speculative-eagle-topk","1","--speculative-num-draft-tokens","4",
               "--speculative-draft-attention-backend","triton"],
    "dflash": ["--speculative-algorithm","DFLASH","--speculative-draft-model-path",
               str(PROJECT/"assets/upstream/dflash"),"--speculative-num-draft-tokens","16",
               "--speculative-draft-attention-backend","triton"],
}
INPUTS=Path("results/raw/E1-Q8-serving-inputs-001/workload.json")
SETTING = re.compile(r"(?:#\s*running-req|running_reqs)\s*[:=]\s*(\d+)", re.I)


def port_number():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        return listener.getsockname()[1]


def wait_ready(proc, port, timeout):
    start = perf_counter()
    while perf_counter()-start < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited with status {proc.returncode} during startup")
        conn = http.client.HTTPConnection("127.0.0.1",port,timeout=2)
        try:
            conn.request("GET","/health")
            response = conn.getresponse()
            response.read()
            if response.status==200:
                return perf_counter()-start
        except (OSError,http.client.HTTPException):
            pass
        finally:
            conn.close()
        sleep(.5)
    raise TimeoutError("Pinned server did not become healthy")


def completion(port, row, origin):
    wait = origin + row["planned_s"] - perf_counter()
    if wait>0:
        sleep(wait)
    start = perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1",port,timeout=90)
    sent = dict(input_ids=row["input_ids"],rid=row["id"],stream=True,
                sampling_params=dict(temperature=0,max_new_tokens=row["output_length"],ignore_eos=True))
    chunks = []
    tokens = []
    done = False
    try:
        conn.request("POST","/generate",body=json.dumps(sent).encode(),headers={"Content-Type":"application/json"})
        response = conn.getresponse()
        if response.status!=200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(1200)!r}")
        for entry in response:
            if not entry.startswith(b"data: "):
                continue
            packet = entry[6:].strip()
            if packet == b"[DONE]":
                done = True
                break
            stream = json.loads(packet)
            cumulative = stream.get("output_ids",[])
            if cumulative[:len(tokens)] != tokens:
                raise ValueError(f"Token stream changed a committed prefix for {row['id']}")
            if cumulative:
                tokens = cumulative
                chunks.append((perf_counter()-origin,len(tokens)))
        if not done or len(tokens)!=row["output_length"]:
            raise ValueError(f"Request {row['id']} returned {len(tokens)} tokens, expected {row['output_length']}")
    finally:
        conn.close()
    exit_time = perf_counter()-origin
    return dict(id=row["id"],input_tokens=len(row["input_ids"]),
                planned_s=row["planned_s"],sent_s=start-origin,finish_s=exit_time,events=chunks,output_ids=tokens,
                ttft_s=chunks[0][0]-(start-origin),meta_info=stream.get("meta_info",{}))


def stop_server(server):
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    # A failed launcher can leave a child in its dedicated process group.
    try:
        os.killpg(server.pid,signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid,signal.SIGKILL)
        server.wait(timeout=12)


def server_command(mode,port,*,graph=False,log_interval=1):
    flags = ["--model-path",str(MODEL.resolve()),"--host","127.0.0.1","--port",str(port),
             "--dtype","bfloat16","--context-length","1024","--mem-fraction-static","0.60","--max-running-requests","16",
             "--attention-backend","triton","--sampling-backend","pytorch",
              "--disable-piecewise-cuda-graph","--disable-radix-cache","--disable-overlap-schedule",
             "--skip-server-warmup","--decode-log-interval",str(log_interval),"--log-level-http","warning",
             *MODES[mode]]
    if graph:
        flags.extend(["--cuda-graph-max-bs","16","--cuda-graph-bs","1","2","4","8","16"])
        if mode.startswith("rom"):
            flags.append("--enable-return-hidden-states")
    else:
        flags.append("--disable-cuda-graph")
    return ["bash","-c",'source reproduce/sglang-env.sh; exec "$python" -m sglang.launch_server "$@"',
               "local_sglang",*flags]


def serving_env(mode,out=None,lifecycle_trace=False,profile=False):
    child_env=os.environ.copy()
    if mode.startswith("rom"):
        child_env["ROM_NEXT_LOAD_SERVING_PLUGIN"]="1"
        if out is not None:
            child_env["ROM_NEXT_SERVING_TRACE"]=str(out/"rom_trace.jsonl")
    if lifecycle_trace:
        child_env["ROM_NEXT_LIFECYCLE"]=str(out/"lifecycle.jsonl")
    if profile:
        child_env["ROM_NEXT_SERVING_PROFILE"]=str(out/"rom_profile.jsonl")
    return child_env


def main(mode,lifecycle_trace,graph=False,profile=False):
    if profile and not mode.startswith("rom"):
        raise ValueError("The stage profiler attaches only to the fixed-cap ROM worker")
    out=Path(os.environ["ROM_NEXT_RUN"])
    frozen=json.loads(INPUTS.read_text())
    if frozen["panel_sha256"]!=file_digest(PANEL):
        raise ValueError("The registered serving inputs no longer match the development manifest")
    arrivals=frozen["slots"]
    port = port_number()
    command = server_command(mode,port,graph=graph)
    save_json(out/"smoke_protocol.json",dict(mode=mode,argv=command,panel_sha256=file_digest(PANEL),
              arrivals=arrivals,graph=graph,profile=profile,
              scope="Triton capability pilot, fixed greedy paths, no throughput claims"))
    log = out/"server.log"
    with tempfile.TemporaryDirectory(prefix="rom-spec-trace-",dir="/tmp") as spooled:
        spool=Path(spooled)
        child_env=serving_env(mode,spool,lifecycle_trace,profile)
        with log.open("w") as fh:
            server = subprocess.Popen(command,env=child_env,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                ready_seconds = wait_ready(server,port,480 if profile else 360)
                warmup = {**arrivals[0],"id":"warmup","output_length":4}
                completion(port,warmup,perf_counter())
                start = perf_counter()+.1
                with ThreadPoolExecutor(max_workers=len(arrivals)) as executor:
                    futures = [executor.submit(completion,port,row,start) for row in arrivals]
                    requests = [future.result() for future in futures]
                if lifecycle_trace:
                    sleep(.75)
            finally:
                stop_server(server)
                for name in ("rom_trace.jsonl","lifecycle.jsonl","rom_profile.jsonl"):
                    local=spool/name
                    if local.exists():
                        shutil.copyfile(local,out/name)
    batch_sizes=[int(matches[0]) for line in log.read_text(errors="replace").splitlines()
                 if "Decode batch" in line and (matches:=SETTING.findall(line))]
    server_peak = max(batch_sizes,default=0)
    lifecycle=None
    if lifecycle_trace:
        from benchmarks.next_sglang_lifecycle import check
        lifecycle=check(out/"lifecycle.jsonl",{r["id"] for r in arrivals})
    save_json(out/"smoke_result.json",dict(mode=mode,ready_seconds=ready_seconds,rows=requests,
              lifecycle=lifecycle,
              logged_decode_batch_sizes=batch_sizes,peak_logged_decode_batch=server_peak,server_log_sha256=file_digest(log)))
    if profile:
        from benchmarks.next_sglang_rom_profile import summarize
        timing=summarize(out/"rom_profile.jsonl")
        save_json(out/"rom_profile_summary.json",timing)
        if graph and timing["graph_passes"]!=timing["passes"]:
            raise ValueError("The target graph did not replay every profiled decode")
    if server_peak<2:
        raise ValueError("The scheduler logs did not show an overlapping decode batch")
    print(f"{mode}: {len(requests)} completed, decode batch peak {server_peak}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=MODES)
    parser.add_argument("--lifecycle-trace",action="store_true")
    parser.add_argument("--graph",action="store_true")
    parser.add_argument("--profile",action="store_true")
    args=parser.parse_args()
    main(args.mode,args.lifecycle_trace,graph=args.graph,profile=args.profile)
