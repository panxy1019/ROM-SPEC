"""Run the pinned SGLang fixed-work, open-loop and serial-reference oracle experiments."""

import argparse
import asyncio
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter

from benchmarks import next_sglang_smoke as engine
from benchmarks.next_sglang_load import SEEDS, aggregate, serve_requests
from benchmarks.next_sglang_rom import DEPTH
from benchmarks.paired_rom import file_digest, save_json
from phase2.oracle_contract import ideal_candidates, read_jsonl, request_id

TRACE = Path("results/raw/E2-Q8-native-capacity-eager-001/paired_traces.json")


@contextmanager
def serving(mode, out, *, probe_file=None, phase=None):
    """Launch the same Qwen3-8B BF16/triton eager target as Phase I."""
    port = engine.port_number()
    command = engine.server_command(mode, port, graph=False, log_interval=40)
    env = engine.serving_env(mode)
    for cleanup in ("ROM_NEXT_SERVING_TRACE", "ROM_NEXT_LIFECYCLE", "ROM_NEXT_SERVING_PROFILE",
                    "ROM_PHASE2_PLUGINS", "ROM_PHASE2_ORACLE_EVENTS", "ROM_PHASE2_ORACLE_PROBES"):
        env.pop(cleanup, None)
    label = phase or mode
    if mode.startswith("rom"):
        command[command.index("ROMNEXT")] = "ROMORACLE"
        env["ROM_PHASE2_PLUGINS"] = "rom_phase2_oracle"
        env["ROM_PHASE2_ORACLE_EVENTS"] = str((out / f"{label}_events.jsonl").resolve())
        if probe_file:
            env["ROM_PHASE2_ORACLE_PROBES"] = str(probe_file.resolve())
    with (out / f"{label}_server.log").open("w") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            ready_s = engine.wait_ready(proc, port, 390)
            save_json(out / f"{label}_server.json",
                      dict(argv=command, startup_s=ready_s, mode=mode,
                           target_dir=str(engine.MODEL.resolve()),
                           graph=False, oracle_probes=None if not probe_file else file_digest(probe_file)))
            yield port
        finally:
            engine.stop_server(proc)


def completion(port, requests, *, logprobs=False, ignore_eos=True):
    """A pretokenized batched ingress groups all rows into one message to the scheduler."""
    sampling = [dict(temperature=0, ignore_eos=ignore_eos, max_new_tokens=r["output_length"])
                for r in requests]
    body = dict(rid=[r["id"] for r in requests], input_ids=[r["input_ids"] for r in requests],
                sampling_params=sampling, stream=False, return_logprob=logprobs,
                top_logprobs_num=2 if logprobs else 0)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    started = perf_counter()
    try:
        conn.request("POST", "/generate", body=json.dumps(body), headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        packet = response.read()
        if response.status != 200:
            raise RuntimeError(f"Oracle generate HTTP {response.status}: {packet[:1400]!r}")
        result = json.loads(packet)
    finally:
        conn.close()
    if len(result) != len(requests):
        raise ValueError("The engine responded with a different request batch size")
    for row, request in zip(result, requests, strict=True):
        metadata = row["meta_info"]
        generated = len(row["output_ids"])
        cap = request["output_length"]
        done = generated == cap
        if not ignore_eos:
            reason = (metadata.get("finish_reason") or {}).get("type")
            done = 0 < generated <= cap and (reason == "stop" or (reason == "length" and done))
        if metadata["id"] != request["id"] or not done:
            raise ValueError(f"Incomplete or reordered HTTP result for {request['id']}: {metadata}")
    return dict(duration_s=perf_counter() - started, rows=result)


def warm(port, prompt_rows, widths):
    for width in widths:
        completion(port, [dict(input_ids=prompt["input_ids"], id=f"warm-{width}-{i}", output_length=8)
                          for i, prompt in enumerate(prompt_rows[:width])])


def fixed(args, out, inputs):
    jobs = []
    for seed in args.seeds:
        rng = random.Random(seed)
        n = args.groups * sum(args.widths)
        chosen = iter(rng.sample(range(len(inputs)), n))
        for width in args.widths:
            for group in range(args.groups):
                ident = f"{seed}-{width}-{group}"
                rows = []
                for i in range(width):
                    prompt = next(chosen)
                    rows.append(dict(id=f"{ident}.{i}", prompt_row=prompt,
                                     input_ids=inputs[prompt]["input_ids"], output_length=args.output_length))
                order = ["real", "replay"]
                rng.shuffle(order)
                jobs.append(dict(group_id=ident, seed=seed, width=width, rows=rows, arms=["seed", *order]))
    save_json(out / "fixed_protocol.json", dict(cap=args.cap, seeds=args.seeds, groups=args.groups,
              output_length=args.output_length, width=args.widths, input_sha256=file_digest(engine.INPUTS),
              workload=jobs, scope="Paired fixed-work diagnostic, with non-overlapping atomic request groups"))
    history = []
    with serving(f"rom{args.cap}", out, phase="fixed") as port:
        warm(port, inputs, args.widths)
        for job in jobs:
            results = {}
            for arm in job["arms"]:
                requests = [{**row, "id": request_id(arm, row["id"])} for row in job["rows"]]
                results[arm] = completion(port, requests)
            history.append(dict(group_id=job["group_id"], results=results))
            print(f"Q{args.cap} fixed group {job['group_id']} completed", flush=True)
            save_json(out / "fixed_client.json", history)

    from phase2.oracle_report import report_fixed
    report = report_fixed(out)
    print(json.dumps(report["cells"]), flush=True)


def online(args, out, inputs):
    contract = json.loads(TRACE.read_text())
    if contract["input_sha256"] != file_digest(engine.INPUTS) or contract["graph"]:
        raise ValueError("The open-loop comparison requires the original eager trace")
    traces = [trace for trace in contract["traces"] if trace["trace"] == args.trace]
    if len(traces) != 1:
        raise ValueError(f"Open-loop trace {args.trace} is absent or ambiguous")
    trace = traces[0]
    save_json(out / "online_protocol.json", dict(cap=args.cap, trace=trace["trace"], rate=trace["rate"],
              trace_sha256=file_digest(TRACE), input_sha256=file_digest(engine.INPUTS),
              scope="One original open-loop trace for replay coverage and fallback characterization"))
    history = {}
    with serving(f"rom{args.cap}", out, phase="online") as port:
        warm(port, inputs, [1, 2, 4, 8, 16])
        for arm in ("online-record", "online-replay"):
            requests = [{**row, "id": request_id(arm, row["id"])} for row in trace["requests"]]
            results = asyncio.run(serve_requests(port, requests))
            history[arm] = dict(observed_instrumented_service=aggregate(results), rows=results)
            save_json(out / "online_client.json", history)
            print(f"Q{args.cap} {arm}: {len(results)} requests completed on {trace['trace']}", flush=True)
    from phase2.oracle_report import report_online
    print(json.dumps(report_online(out)["coverage"]), flush=True)


def select_probes(fixed_path, expected_cap):
    report = json.loads((fixed_path / "fixed_summary.json").read_text())
    protocol = json.loads((fixed_path / "fixed_protocol.json").read_text())
    if protocol["cap"] != expected_cap:
        raise ValueError("Perfect draft must reuse the same fixed-work physical Q")
    valid_groups = {group["group_id"] for group in report["pairs"] if group["valid"]}
    events = read_jsonl(fixed_path / "fixed_events.jsonl")
    captures = {}
    for e in events:
        if e["arm"] == "seed" and e["phase"] == "decode":
            group_id = e["rows"][0]["id"].rpartition(".")[0]
            if group_id in valid_groups:
                captures.setdefault(group_id, []).append(e)
    chosen = []
    represented = set()
    for job in protocol["workload"]:
        key = job["seed"], job["width"]
        if key in represented or job["group_id"] not in captures:
            continue
        rounds = [event for event in captures[job["group_id"]] if len(event["rows"]) == job["width"]]
        if not rounds:
            continue
        represented.add(key)
        chosen.append((job, "first", rounds[0]))
        later = [event for event in rounds[1:] if all(row["remaining"] >= DEPTH + 1 for row in event["rows"])]
        if later:
            chosen.append((job, "interior", later[len(later) // 2]))
    if not chosen:
        raise ValueError("No qualified fixed-work capture is available for a perfect draft probe")
    return chosen


def perfect(args, out, inputs):
    selected = select_probes(args.fixed_run, args.cap)
    probes = []
    with serving("native", out, phase="serial") as port:
        warm(port, inputs, [1])
        for job, timepoint, event in selected:
            ident = f"{job['group_id']}.{timepoint}"
            rows = []
            for i, row in enumerate(event["rows"]):
                req = dict(id=f"serial-{ident}.{i}", input_ids=row["prefix"], output_length=DEPTH + 1)
                serial = completion(port, [req], logprobs=True)["rows"][0]
                rows.append(dict(id=f"{ident}.{i}", recorded=row, serial=serial))
            probes.append(dict(group_id=ident, source_group=job["group_id"], seed=job["seed"],
                               width=job["width"], timepoint=timepoint, rows=rows))
            save_json(out / "serial_references.json", probes)
            print(f"Q{args.cap} native serial reference {ident} completed", flush=True)

    by_arm = {arm: {} for arm in ("probe-recorded", "probe-tree", "probe-chain")}
    for probe in probes:
        for row in probe["rows"]:
            record = row["recorded"]
            future = row["serial"]["output_ids"]
            for arm, candidates in by_arm.items():
                if arm == "probe-recorded":
                    tokens, parents, path = record["tokens"], record["parents"], []
                else:
                    tokens, parents, path = ideal_candidates(
                        record["tokens"], record["parents"], future, args.cap, DEPTH,
                        record["remaining"], chain=arm == "probe-chain")
                candidates[row["id"]] = dict(prefix_sha256=record["prefix_sha256"],
                                              tokens=tokens, parents=parents, serial_future=future,
                                              ideal_path=path)
    probe_path = out / "perfect_candidates.json"
    save_json(probe_path, by_arm)
    save_json(out / "perfect_protocol.json", dict(cap=args.cap, depth_limit=DEPTH,
              fixed_trace_sha256=file_digest(args.fixed_run / "fixed_events.jsonl"),
              fixed_summary_sha256=file_digest(args.fixed_run / "fixed_summary.json"),
              candidates_sha256=file_digest(probe_path), input_sha256=file_digest(engine.INPUTS),
              precision="Same model and SGLang BF16 native greedy serial request per exact prefix",
              scope="First verification after fresh prefill of each recorded prefix without its emitted anchor"))
    history = []
    with serving(f"rom{args.cap}", out, probe_file=probe_path, phase="perfect") as port:
        warm(port, inputs, sorted({probe["width"] for probe in probes}))
        for probe in probes:
            arms = list(by_arm)
            random.Random(probe["group_id"]).shuffle(arms)
            results = {}
            for arm in arms:
                rows = [dict(id=request_id(arm, row["id"]), input_ids=row["recorded"]["prefix"][:-1],
                             output_length=row["recorded"]["remaining"] + 1) for row in probe["rows"]]
                results[arm] = completion(port, rows)
            history.append(dict(group_id=probe["group_id"], results=results))
            save_json(out / "perfect_client.json", history)
            print(f"Q{args.cap} perfect-draft probes {probe['group_id']} completed", flush=True)

    from phase2.oracle_report import report_perfect
    print(json.dumps(report_perfect(out)["cells"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixed", "online", "perfect"))
    parser.add_argument("--cap", type=int, choices=(8, 16), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--widths", type=int, nargs="+", choices=(1, 4), default=(1, 4))
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--output-length", type=int, default=24)
    parser.add_argument("--trace", default="90281-1.10")
    parser.add_argument("--fixed-run", type=Path)
    args = parser.parse_args()
    if args.groups < 1 or args.output_length < DEPTH + 2:
        parser.error("Use positive groups and a length sufficient to test the full speculative depth")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.widths)) != len(args.widths):
        parser.error("Trace seeds and requested batch widths must be unique")
    if args.mode == "perfect" and not args.fixed_run:
        parser.error("Perfect-draft probes require a qualified fixed run")
    out = Path(os.environ["ROM_NEXT_RUN"])
    workload = json.loads(engine.INPUTS.read_text())
    if workload["panel_sha256"] != file_digest(engine.PANEL):
        raise ValueError("The frozen workload no longer matches its source panel")
    {"fixed": fixed, "online": online, "perfect": perfect}[args.mode](args, out, workload["prompts"])


if __name__ == "__main__":
    main()
