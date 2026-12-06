"""Collect a CPU/CUDA timeline on separate live loopback diagnostic traces."""

import argparse
import asyncio
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import aiohttp

from benchmarks import next_sglang_load as traffic
from benchmarks import next_sglang_smoke as engine
from benchmarks.paired_rom import file_digest, save_json
from phase2.baseline_manifest import TRACE


async def profile_capture(session, base_url, output_dir, delay, cpu_only):
    await asyncio.sleep(delay)
    body = dict(
        output_dir=str(output_dir), num_steps=40, activities=["CPU"] if cpu_only else ["CPU", "GPU"],
        with_stack=False, record_shapes=False, profile_by_stage=False, profile_prefix="p2",
    )
    async with session.post(base_url+"/start_profile", json=body) as response:
        if response.status != 200:
            raise ValueError(f"SGLang profiling request returned HTTP {response.status}")
        return dict(body=body, response=await response.text())


async def play(port, requests, capture_dir, capture, cpu_only):
    base = f"http://127.0.0.1:{port}"
    timeout = aiohttp.ClientTimeout(total=300, connect=20, sock_read=240)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        now = traffic.perf_counter()+.075
        all_requests = asyncio.gather(*(
            traffic.request_one(session, base, row, now) for row in requests))
        if capture:
            rows, receipt = await asyncio.gather(
                all_requests, profile_capture(session, base, capture_dir, 2., cpu_only))
            return rows, receipt
        return await all_requests, None


def check_timeline(trace, require_gpu):
    with gzip.open(trace, "rt", encoding="utf-8") as file:
        events = json.load(file)["traceEvents"]
    stages = sum(e.get("name") == "phase2::target" for e in events)
    kernels = sum(e.get("cat") == "kernel" for e in events)
    if not stages:
        raise RuntimeError("No real target stage reached the captured timeline")
    if require_gpu and not kernels:
        raise RuntimeError("CUPTI emitted no GPU kernel ranges for this profiled run")
    return dict(events=len(events), target_ranges=stages, kernels=kernels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=engine.MODES)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--one-trace", action="store_true")
    parser.add_argument("--deployment", help="Use the exact passed production command and opt-in environment")
    parser.add_argument("--label", help="Report a physical shape variant separately")
    args = parser.parse_args()
    out = Path(os.environ["ROM_NEXT_RUN"])
    frozen = json.loads(TRACE.read_text())
    inputs = json.loads(engine.INPUTS.read_text())
    if frozen["input_sha256"] != file_digest(engine.INPUTS):
        raise ValueError("The original trace no longer matches the frozen tokenized inputs")
    trace_specs = frozen["traces"][:3]
    if args.one_trace:
        trace_specs = trace_specs[-1:]
    for i, trace in enumerate(trace_specs):
        expected_order = [x["planned_s"] for x in trace["requests"]]
        if expected_order != sorted(expected_order):
            raise ValueError(f"Chronological order differs in the frozen trace {i}")

    port = engine.port_number()
    if args.deployment:
        from phase2.natural_service import deployment

        command,env,configured=deployment(args.deployment,port,out)
        if configured["mode"]!=args.mode or configured["graph"]!=args.graph:
            raise ValueError("The passed deployment mode or execution graph differs from the profiling request")
        if "--disable-overlap-schedule" not in command or env.get("ROM_PHASE2_DEVICE_GEOMETRY")=="1":
            raise ValueError("This iteration-owner instrumentation requires the v1 loop and reference host plans")
    else:
        command=engine.server_command(args.mode,port,graph=args.graph,log_interval=55)
        env=engine.serving_env(args.mode)
        configured=None
    protocol = dict(mode=args.label or args.mode, graph=args.graph, argv=command, trace_sha256=file_digest(TRACE),
                    source_deployment=configured,
                    selected=[x["trace"] for x in trace_specs],
                    scope="profile diagnostic only; separate instrumented schedules with full request drain")
    save_json(out/"timeline_protocol.json", protocol)
    records = []
    with tempfile.TemporaryDirectory(prefix="rom-phase2-profile-", dir="/tmp") as scratch:
        scratch = Path(scratch)
        ledger = scratch / "rounds.jsonl"
        enabled=env.get("ROM_PHASE2_PLUGINS")
        plugins=f"{enabled},rom_phase2_timeline" if enabled else "rom_phase2_timeline"
        env.update(ROM_PHASE2_PLUGINS=plugins,ROM_PHASE2_ROUND_LEDGER=str(ledger))
        with (out/"server.log").open("w", encoding="utf-8") as fh:
            server = subprocess.Popen(command, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                protocol["ready_s"] = engine.wait_ready(server, port, 480)
                warm = traffic.planned_requests(inputs["prompts"], 77103, None)[:16]
                for width in (1, 2, 4, 8, 16):
                    rows = [{**row, "id": f"warm-{width}-{i}", "output_length": 12}
                            for i, row in enumerate(warm[:width])]
                    asyncio.run(traffic.serve_requests(port, rows))
                for index, spec in enumerate(trace_specs):
                    requests = [{**row, "id": f"p2-trace-{index}-{row['id']}"} for row in spec["requests"]]
                    rows, profile = asyncio.run(play(port, requests, scratch, index==len(trace_specs)-1, args.cpu_only))
                    records.append(dict(trace=spec["trace"], rows=rows, profile=profile))
            finally:
                engine.stop_server(server)
                if ledger.exists():
                    shutil.copy2(ledger, out/"rounds.jsonl")
                for created in scratch.glob("*.trace.json.gz"):
                    shutil.copy2(created, out/created.name)
    paths = sorted(out.glob("*.trace.json.gz"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one bounded SGLang trace, received {len(paths)}")
    checks = check_timeline(paths[0], not args.cpu_only)
    if not (out/"rounds.jsonl").exists():
        raise ValueError("The scheduler did not write a per-iteration ledger")
    save_json(out/"timeline_results.json", dict(protocol=protocol, traces=records, checks=checks,
              round_sha256=file_digest(out/"rounds.jsonl"),
              timeline_file=paths[0].name, timeline_sha256=file_digest(paths[0])))
    print(f"Traced {len(records)} open-loop workloads, {checks['target_ranges']} target ranges and {checks['kernels']} CUDA kernels.",
          flush=True)


if __name__ == "__main__":
    main()
